"""Record per-process resource use and, when available, Jetson statistics."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def node_name(argv) -> str | None:
    """Return the fully qualified name specified by ROS command-line remaps."""
    try:
        args = argv[argv.index('--ros-args') + 1:]
    except ValueError:
        return None
    name = None
    namespace = ''
    for index, arg in enumerate(args[:-1]):
        if arg not in ('-r', '--remap'):
            continue
        key, sep, value = args[index + 1].partition(':=')
        if not sep:
            continue
        key = key.split(':')[-1]
        if key == '__node':
            name = value
        elif key == '__ns':
            namespace = value
    if not name:
        return None
    return '/' + '/'.join(part.strip('/') for part in (namespace, name) if part.strip('/'))


def _stat_fields(text):
    end = text.rfind(')')
    if end < 0 or '(' not in text[:end]:
        raise ValueError('invalid proc stat comm')
    fields = text[end + 1:].split()
    if len(fields) < 20:
        raise ValueError('truncated proc stat')
    return fields


def parse_stat(text) -> tuple:
    """Return CPU ticks and thread count from proc(5) stat fields."""
    fields = _stat_fields(text)
    return int(fields[11]) + int(fields[12]), int(fields[17])


def parse_rss_kb(status_text) -> int | None:
    """Return VmRSS in kB, or None when the kernel omits it."""
    for line in status_text.splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1])
    return None


def cpu_percent(prev_ticks, ticks, dt_s, clk_tck) -> float:
    """Return CPU usage, with 100 percent equal to one core."""
    if dt_s <= 0:
        raise ValueError('elapsed time must be positive')
    return 100.0 * (ticks - prev_ticks) / clk_tck / dt_s


class ProcSampler:
    def __init__(self, proc_root='/proc', clk_tck=None, clock=time.monotonic,
                 wall=time.time):
        self.root = Path(proc_root)
        self.clk_tck = clk_tck if clk_tck is not None else os.sysconf('SC_CLK_TCK')
        self.clock = clock
        self.wall = wall
        self.cache = {}

    def sample(self) -> list:
        now = self.clock()
        timestamp = float(self.wall())
        records = []
        seen = set()
        for directory in sorted((p for p in self.root.iterdir() if p.name.isdigit()),
                                key=lambda p: int(p.name)):
            pid = int(directory.name)
            try:
                stat = (directory / 'stat').read_text()
                fields = _stat_fields(stat)
                start = int(fields[19])
                ticks, threads = parse_stat(stat)
                previous = self.cache.get(pid)
                if previous is None or previous[0] != start:
                    argv = (directory / 'cmdline').read_bytes().split(bytes([0]))
                    name = node_name([part.decode(errors='replace') for part in argv if part])
                    previous = None
                else:
                    name = previous[1]
                rss = parse_rss_kb((directory / 'status').read_text()) if name else None
            except (OSError, ValueError, IndexError):
                continue
            seen.add(pid)
            self.cache[pid] = (start, name, ticks, now)
            if name:
                cpu = None
                if previous is not None and now > previous[3]:
                    cpu = cpu_percent(previous[2], ticks, now - previous[3], self.clk_tck)
                records.append({'t': timestamp, 'pid': pid, 'node': name,
                                'cpu_pct': cpu, 'rss_kb': rss, 'threads': threads})
        self.cache = {pid: value for pid, value in self.cache.items() if pid in seen}
        return records


def set_parent_death_signal(sig=signal.SIGTERM) -> bool:
    """Ask Linux to send `sig` to the calling process when its parent dies."""
    if not sys.platform.startswith('linux'):
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    return libc.prctl(1, int(sig), 0, 0, 0) == 0  # PR_SET_PDEATHSIG


def follow_parent(sig=signal.SIGINT) -> bool:
    """For a node launch starts: have Linux send `sig` when our parent dies.

    rclpy turns SIGINT into the node's normal shutdown. Needed because
    record_run.py's last resort, when its own shutdown hangs, is os._exit
    (LAUNCH_EXIT_AFTER_SEC), which stops none of its children: they ran on under
    init (2026-12-02). False if the parent is already gone: then don't start.
    """
    parent = os.getppid()
    set_parent_death_signal(sig)
    return parent != 1 and os.getppid() == parent


def _set_parent_death_signal() -> bool:
    return set_parent_death_signal(signal.SIGTERM)


def _prepare_tegrastats_child(expected_parent):
    _set_parent_death_signal()
    if os.getppid() != expected_parent:
        os._exit(1)


def start_tegrastats(out_path, binary='tegrastats', interval_ms=1000, log=print):
    """Start tegrastats, warning once rather than failing the recording."""
    parent = os.getpid()
    preexec_fn = (lambda: _prepare_tegrastats_child(parent)) if sys.platform.startswith('linux') else None
    try:
        with open(out_path, 'a') as output:
            return subprocess.Popen([binary, '--interval', str(interval_ms)], stdout=output,
                                    preexec_fn=preexec_fn)
    except OSError as exc:
        log(f'Warning: could not start {binary}: {exc}')
        return None


class _StopRequest:
    """A stop flag a signal handler can set safely.

    The handler only assigns an attribute: no lock. threading.Event.set() takes a
    lock, and a parent's death delivers two signals at once (setpriv's SIGINT and
    our own SIGTERM). The second handler, run inside the first one's Event.set(),
    waited forever on the lock its own thread held (2026-12-02, faulthandler dump
    of a logger left running for good). The sleep wakes through signal.set_wakeup_fd,
    which the interpreter writes from C, also without a lock.
    """

    def __init__(self):
        self.requested = False
        self._read, self._write = os.pipe()
        os.set_blocking(self._read, False)
        os.set_blocking(self._write, False)
        self._previous_wakeup = signal.set_wakeup_fd(self._write, warn_on_full_buffer=False)

    def set(self, *_):
        self.requested = True

    def wait(self, timeout):
        if not self.requested and timeout > 0:
            select.select([self._read], [], [], timeout)
        try:
            while os.read(self._read, 512):
                pass
        except BlockingIOError:
            pass

    def close(self):
        signal.set_wakeup_fd(self._previous_wakeup)
        os.close(self._read)
        os.close(self._write)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--proc-root', default='/proc')
    parser.add_argument('--tegrastats', default='tegrastats')
    parser.add_argument('--duration', type=float, default=math.inf)
    parser.add_argument('--parent-pid', type=int, default=None,
                        help='The process that started this one (record_run.py passes '
                             "launch's pid). Stop as soon as it is not our parent, including "
                             'if it died before this process got far enough to notice.')
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0 or args.duration < 0 or math.isnan(args.duration):
        parser.error('interval must be positive and finite; duration must be nonnegative')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stop = _StopRequest()
    previous_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, stop.set)
    # The parent (launch, or a `ros2 run` wrapper) can die without signalling
    # us. Linux delivers SIGTERM if it does, but only once registered, and only
    # when the forking *thread* exits. So also compare against the parent we were
    # meant to have: if launch died during our ~1 s Python startup, os.getppid()
    # is already init and would look normal, and we would run forever.
    parent = args.parent_pid if args.parent_pid is not None else os.getppid()

    def orphaned():
        return os.getppid() != parent

    if sys.platform.startswith('linux'):
        if not _set_parent_death_signal():
            print('Warning: cannot register parent-death signal', file=sys.stderr, flush=True)
    if orphaned():
        stop.set()
    tegra = None
    try:
        tegra = start_tegrastats(output / 'tegrastats.log', binary=args.tegrastats,
                                 log=lambda message: print(message, file=sys.stderr, flush=True))
        sampler = ProcSampler(args.proc_root)
        start = time.monotonic()
        with (output / 'proc.jsonl').open('a') as handle:
            while not stop.requested and time.monotonic() - start < args.duration:
                if orphaned():
                    break
                try:
                    for record in sampler.sample():
                        handle.write(json.dumps(record) + '\n')
                    handle.flush()
                except Exception as exc:  # a bad tick must not stop the run
                    print(f'Warning: system sampler failed: {exc}', file=sys.stderr, flush=True)
                remaining = args.duration - (time.monotonic() - start)
                stop.wait(max(0.0, min(args.interval, remaining)))
    finally:
        if tegra is not None:
            if tegra.poll() is None:
                tegra.terminate()
            try:
                tegra.wait(timeout=3)
            except subprocess.TimeoutExpired:
                tegra.kill()
                tegra.wait()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        stop.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
