"""Train the network that drives by itself, in two stages.

    1. follow   the network copies a simple line follower. The follower's hand on the wheel fades from all of it to
                none over this stage; by the end the network drives every tick itself.
    2. race     reinforcement learning (PPO). Only the network drives. Nothing from the follower is left, in the
                actions, the loss or the reward.

    python -m neural_racer_train.driver.train --run-dir RUN --courses courses.npz --steps 5e6 --envs 256

Checkpoints are complete (weights, optimizers, simulator and random state). SIGUSR1 or SIGTERM makes it save and exit 85,
so a cluster job can be resubmitted with --resume; exit 0 means the steps are done. RUN/DONE and RUN/log.jsonl say so.
"""
import argparse
import json
import math
import signal
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn

from neural_racer.driver import inputs
from neural_racer_train.driver import courses, net, world

RESUBMIT = 85
HELPER_PACE = 0.65                          # of the planned speed: what both cars' followers hold without touching


@dataclass(frozen=True)
class TrainConfig:
    envs: int = 256
    cars: int = 2
    horizon: int = 64                           # ticks per update
    steps: float = 5e6                          # learner ticks in all
    follow_share: float = 0.2                   # of the steps, spent copying the follower while it fades out
    epochs: int = 3
    batch: int = 6144
    lr: float = 3e-4
    lr_least: float = 3e-5                      # in the race stage the rate follows how far each update moves the driver
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.002
    target_kl: float = 0.02
    most_blame: float = 4.0                     # standard deviations: how much one tick can count. A touch is rare and costs a lot, and the
                                                # few ticks before one would otherwise outvote everything else
    cars_loss: float = 0.05
    past_selves: int = 0                        # older copies of the network kept as opponents (world seats PAST), race stage
    past_every: float = 2e7                     # steps between copies
    seed: int = 0
    save_every_s: float = 600.0


def target_raw(command, steer_limit):
    """The raw action that makes a command."""
    steer = (command[..., 0] / steer_limit).clamp(-0.97, 0.97)
    speed = (command[..., 1] / inputs.SPEED_SPAN).clamp(0.02, 0.97)
    return torch.stack([torch.atanh(steer), torch.log(speed / (1 - speed))], -1)


def cars_target(w, slots: int):
    """(E, slots, 3) truth for the auxiliary head: present, x / 5, y / 5 of the nearest others to car 0."""
    x, y, yaw = w.rear_axle()
    out = torch.zeros(w.E, slots, 3, device=w.device)
    if w.C == 1:
        return out
    dx, dy = x[:, 1:] - x[:, :1], y[:, 1:] - y[:, :1]
    d = torch.where(w.active[:, 1:], torch.hypot(dx, dy), math.inf)
    order = d.argsort(1)[:, :slots]
    c, s = torch.cos(yaw[:, :1]), torch.sin(yaw[:, :1])
    lx, ly = (c * dx + s * dy) / 5, (-s * dx + c * dy) / 5
    near = torch.gather(d, 1, order) < 6.0
    k = order.shape[1]
    out[:, :k] = torch.stack([near.float(), torch.gather(lx, 1, order), torch.gather(ly, 1, order)], -1) * near.unsqueeze(-1)
    return out


def cars_loss(guess, truth):
    there = truth[..., 0]
    return (nn.functional.binary_cross_entropy_with_logits(guess[..., 0], there)
            + (nn.functional.smooth_l1_loss(guess[..., 1:], truth[..., 1:], reduction='none').sum(-1) * there).mean())


class Trainer:
    def __init__(self, cfg: TrainConfig, wcfg: world.WorldConfig, library, device='cpu', reward=world.Reward()):
        torch.manual_seed(cfg.seed)
        self.cfg, self.device = cfg, device
        self.w = world.World(cfg.envs, cfg.cars, library, wcfg, device, cfg.seed + 1, reward)
        self.actor, self.critic = net.DriverNet().to(device), net.Critic(self.w.PRIVILEGED).to(device)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=cfg.lr, eps=1e-5)
        self.step, self.lr = 0, cfg.lr / 3
        self.scale = torch.ones((), device=device)                      # a running size for the returns
        self.obs = None
        self.stats = {}
        self.past, self.past_at = [], 0

    @property
    def follow_steps(self):
        return self.cfg.follow_share * self.cfg.steps

    @property
    def follower_share(self) -> float:
        """How much of each command the follower still gives. 0 for good once the follow stage is over."""
        done = self.step / max(self.follow_steps, 1.0)
        return max(0.0, 1.0 - done / 0.8) if done < 1.0 else 0.0

    def rollout(self):
        cfg, w, T = self.cfg, self.w, self.cfg.horizon
        share = self.follower_share
        keep = {k: [] for k in ('raw', 'logp', 'value', 'reward', 'terminal', 'end', 'priv', 'teach', 'cars', 'next')}
        blocks = []
        totals = {k: torch.zeros((), device=self.device) for k in ('progress', 'wall', 'car', 'passed', 'done', 'end', 'speed', 'reward')}
        self._remember()
        for _ in range(T):
            obs = w.observe() if self.obs is None else self.obs
            mine = {k: v[:, 0].clone() for k, v in obs.items()}         # a reset clears the simulator's own history in place
            with torch.no_grad():
                mean, _ = self.actor(mine)
                raw = mean + torch.exp(self.actor.log_std) * torch.randn(mean.shape, device=self.device)
                priv = w.privileged()
                value = self.critic(priv)
                lim, cap = w.steer_limit, w.v_cap
                command = w.others_drive()
                lead = w.follow_line(torch.full((w.E, w.C), HELPER_PACE, device=self.device), torch.zeros(w.E, w.C, device=self.device))[:, 0]
                own = net.squash(raw, lim, cap)
                command[:, 0] = share * lead + (1 - share) * own if share > 0.0 else own
                self._past_drive(obs, command)
            keep['teach'].append(target_raw(lead, lim))
            keep['cars'].append(cars_target(w, 3))
            out = w.step(command)
            with torch.no_grad():
                after = self.critic(w.privileged())                     # before the reset, to bootstrap a cut run
            w.reset(out['end'])
            self.obs = None
            blocks.append(mine)
            for k, v in (('raw', raw), ('logp', net.log_prob(raw, mean, self.actor.log_std).detach()), ('value', value),
                         ('reward', out['reward']), ('terminal', out['terminal']), ('end', out['end']), ('priv', priv),
                         ('next', after)):
                keep[k].append(v)
            for k in totals:
                totals[k] += out[k].float().sum()
        self.step += T * w.E
        totals = {k: float(v) for k, v in totals.items()}               # one wait for the GPU per rollout, not per tick
        data = {k: torch.stack(v) for k, v in keep.items()}
        data['obs'] = {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}
        n = T * w.E
        self.stats = {'share': share, 'speed': totals['speed'] / n, 'progress': totals['progress'] / (n * world.CONTROL_DT),
                      'reward': totals['reward'] / n, 'runs': totals['end'], 'wall': totals['wall'] / max(totals['end'], 1),
                      'car': totals['car'] / max(totals['end'], 1), 'passes': totals['passed'],
                      'm_per_crash': totals['progress'] / max(totals['wall'] + totals['car'], 1)}
        return data

    def _remember(self):
        """Keep a frozen copy of the driver now and then, to race against."""
        cfg = self.cfg
        if cfg.past_selves and self.follower_share == 0.0 and (not self.past or self.step - self.past_at >= cfg.past_every):
            self.past = (self.past + [{k: v.detach().clone() for k, v in self.actor.state_dict().items()}])[-cfg.past_selves:]
            self.past_at = self.step

    def _past_drive(self, obs, command):
        """Fill in the commands of the seats an older copy drives. Until there is one, the line follower keeps them."""
        w = self.w
        for j, state in enumerate(self.past):
            mine = (w.driver == world.PAST) & ((w.trait[..., 0] * len(self.past)).long() == j)
            env, seat = mine.nonzero(as_tuple=True)
            if len(env):
                raw = torch.func.functional_call(self.actor, state, ({k: v[env, seat] for k, v in obs.items()},))[0]
                command[env, seat] = net.squash(raw, w.steer_limit[env], w.v_cap[env])

    def update(self, data):
        cfg = self.cfg
        T = cfg.horizon
        with torch.no_grad():                                           # generalized advantage estimate, values in return units
            r, v, nxt = data['reward'], data['value'] * self.scale, data['next'] * self.scale
            adv, g = torch.zeros_like(r), torch.zeros_like(r[0])
            for t in reversed(range(T)):
                delta = r[t] + cfg.gamma * nxt[t] * (~data['terminal'][t]) - v[t]
                g = delta + cfg.gamma * cfg.lam * g * (~data['end'][t])
                adv[t] = g
            ret = adv + v
            self.scale = 0.99 * self.scale + 0.01 * ret.std().clamp(min=1.0) if self.step > T * cfg.envs else ret.std().clamp(min=1.0)
            ret = (ret / self.scale).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).clamp(-cfg.most_blame, cfg.most_blame).flatten()
        flat = {k: data[k].flatten(0, 1) for k in ('raw', 'logp', 'priv', 'teach', 'cars')}
        follow = self.step <= self.follow_steps
        for group in self.opt.param_groups:
            group['lr'] = cfg.lr if follow else self.lr
        n, stop = len(ret), False
        sums = {k: 0.0 for k in ('copy', 'policy', 'value', 'kl', 'cars')}
        count = 0
        for _ in range(cfg.epochs):
            # Copying gains from more, smaller steps; racing needs big ones, because a touch is rare.
            for idx in torch.randperm(n, device=self.device).split(max(cfg.batch // 4, 1) if follow else cfg.batch):
                mean, guess = self.actor({k: v[idx] for k, v in data['obs'].items()})
                value = self.critic(flat['priv'][idx])
                vloss = 0.5 * (value - ret[idx]).pow(2).mean()
                closs = cars_loss(guess, flat['cars'][idx])
                loss = vloss + cfg.cars_loss * closs
                if follow:
                    copy = nn.functional.smooth_l1_loss(mean, flat['teach'][idx])
                    loss = loss + copy
                    sums['copy'] += float(copy)
                else:
                    logp = net.log_prob(flat['raw'][idx], mean, self.actor.log_std)
                    ratio = torch.exp((logp - flat['logp'][idx]).clamp(-20.0, 20.0))    # one odd tick must not end a run of days
                    a = adv[idx]
                    ploss = -torch.minimum(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                    loss = loss + ploss - cfg.entropy * self.actor.log_std.sum()
                    kl = float(((ratio - 1) - torch.log(ratio)).mean())
                    sums['policy'] += float(ploss)
                    sums['kl'] += kl
                    stop = kl > 4 * cfg.target_kl
                    if kl > 2 * cfg.target_kl:
                        self.lr = max(self.lr / 1.3, cfg.lr_least)
                    elif kl < 0.5 * cfg.target_kl:
                        self.lr = min(self.lr * 1.05, cfg.lr)
                    for group in self.opt.param_groups:
                        group['lr'] = self.lr
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt.step()
                with torch.no_grad():
                    self.actor.log_std.clamp_(-3.0, -1.0)
                sums['value'] += float(vloss)
                sums['cars'] += float(closs)
                count += 1
                if stop:
                    break
            if stop:
                break
        self.stats.update({k: v / count for k, v in sums.items()}, lr_e6=round(1e6 * self.lr, 1), std=[round(x, 3) for x in torch.exp(self.actor.log_std).tolist()])

    # --- saving -----------------------------------------------------------------------------------------------------------

    def state(self):
        w = self.w
        sim = {k: v for k, v in vars(w).items() if isinstance(v, torch.Tensor) and k not in ('lines', 'length', 'heading', 'angles',
                                                                                            'map_angles', 'limits', 'heights', 'eyes',
                                                                                            'eye_angles', 'eye_up')}
        return {'step': self.step, 'lr': self.lr, 'scale': self.scale, 'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                'opt': self.opt.state_dict(), 'rng': torch.get_rng_state(), 'gen': w.gen.get_state(), 'sim': sim,
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'params': {k: v for k, v in vars(w.p).items() if isinstance(v, torch.Tensor)},
                'dicts': {k: getattr(w, k) for k in ('grip', 'have', 'fails_at')},
                'lines': {k: {n: v for n, v in vars(getattr(w, k)).items() if n != 'device'}
                          for k in ('steer_line', 'speed_line', 'imu_line')},
                'land': {n: v for n, v in vars(w.land).items() if isinstance(v, torch.Tensor)}, 'ticks': w.ticks,
                'past': self.past, 'past_at': self.past_at, 'cfg': asdict(self.cfg), 'world': asdict(w.cfg)}

    def restore(self, s):
        if {**s['cfg'], 'save_every_s': 0} != {**asdict(self.cfg), 'save_every_s': 0} or s['world'] != asdict(self.w.cfg):
            raise SystemExit('the checkpoint was made with other settings; start a new run directory')
        self.step, self.lr, self.scale = s['step'], s['lr'], s['scale'].to(self.device)
        self.actor.load_state_dict(s['actor'])
        self.critic.load_state_dict(s['critic'])
        self.opt.load_state_dict(s['opt'])
        torch.set_rng_state(s['rng'].cpu())
        if s['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([r.cpu() for r in s['cuda']])
        self.past, self.past_at = s['past'], s['past_at']
        self.w.gen.set_state(s['gen'].cpu())
        for k, v in s['sim'].items():
            setattr(self.w, k, v.to(self.device))
        for k, v in s['params'].items():
            setattr(self.w.p, k, v.to(self.device))
        for k, v in s['dicts'].items():
            setattr(self.w, k, {n: t.to(self.device) for n, t in v.items()})
        for n, v in s['land'].items():
            setattr(self.w.land, n, v.to(self.device))
        self.w.land.p, self.w.ticks = replace(self.w.land.p, lean=self.w.leans), s['ticks']
        for k, v in s['lines'].items():
            for n, t in v.items():
                setattr(getattr(self.w, k), n, t.to(self.device) if isinstance(t, torch.Tensor) else t)


def save_atomic(obj, path: Path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg: TrainConfig, wcfg: world.WorldConfig, library, run_dir: Path, *, device='cpu', resume=False, minutes=math.inf,
          archive: Path | None = None, archive_every: float = 1e8, reward=world.Reward(), log=print) -> int:
    """Train until the steps are done (0) or it is told to stop (85). Never both writes DONE and leaves work."""
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(cfg, wcfg, library, device, reward)
    last = run_dir / 'last.pt'
    if resume and last.exists():
        trainer.restore(torch.load(last, map_location=device, weights_only=False))
        log(f'resumed at step {trainer.step}')
    stop = []
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(1))
    start = saved = time.time()
    first = trainer.step

    def snapshot(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        save_atomic({'actor': trainer.actor.state_dict(), 'step': trainer.step, 'cfg': asdict(cfg), 'world': asdict(wcfg)}, path)

    with open(run_dir / 'log.jsonl', 'a') as rows:
        while trainer.step < cfg.steps:
            before = trainer.step
            trainer.update(trainer.rollout())
            now = time.time()
            row = {'step': trainer.step, 'per_s': round((trainer.step - first) / (now - start)),
                   **{k: round(v, 4) if isinstance(v, float) else v for k, v in trainer.stats.items()}}
            if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                raise SystemExit(f'training broke at step {trainer.step}: {row}')
            rows.write(json.dumps(row) + '\n')
            rows.flush()
            if archive is not None and before // archive_every != trainer.step // archive_every:
                snapshot(archive / f'{trainer.step:012d}.pt')
            over = bool(stop) or now - start > 60 * minutes
            if over or now - saved > cfg.save_every_s or trainer.step >= cfg.steps:
                save_atomic(trainer.state(), last)
                saved = time.time()
            if over and trainer.step < cfg.steps:
                log(f'saved at step {trainer.step}; run again with --resume')
                return RESUBMIT
    snapshot(run_dir / 'final.pt')
    if archive is not None:
        snapshot(archive / f'{trainer.step:012d}.pt')
    (run_dir / 'DONE').write_text(f'{trainer.step}\n')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--courses', type=Path, required=True)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--car', action='append', choices=sorted(world.STEER_LIMIT), help='default: both')
    ap.add_argument('--beams', type=int, default=world.WorldConfig.beams)
    ap.add_argument('--v-cap-max', type=float, default=world.WorldConfig.v_cap[1])
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=math.inf, help='save and exit 85 after this long')
    for name, default in asdict(TrainConfig()).items():
        ap.add_argument('--' + name.replace('_', '-'), type=type(default), default=default)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = TrainConfig(**{k: getattr(a, k) for k in asdict(TrainConfig())})
    wcfg = world.WorldConfig(cars=tuple(a.car or ('rb1', 'rb2')), beams=a.beams, v_cap=(1.0, a.v_cap_max),
                             sensing=cfg.cars if cfg.past_selves else 1)
    return train(cfg, wcfg, courses.load(a.courses), a.run_dir, device=a.device, resume=a.resume, minutes=a.minutes)


if __name__ == '__main__':
    sys.exit(main())
