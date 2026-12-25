#!/bin/bash
# The work inside fir_driver.sh's own jobs: prepare, shakedown, benchmark, finish. Not run by hand.
set -euo pipefail
STEP="${1:?}"
: "${NR_REPO:?}" "${NR_BASE:?}" "${NR_SETUP:?}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
KEPT_PATHS="${PYTHONPATH:-}"
mkdir -p "${NR_BASE}"
if [[ "${STEP}" == prepare || "${STEP}" == finish ]]; then export NR_NO_GPU=1; fi
# shellcheck source=fir_env.sh
source "${NR_REPO}/tools/neural_racer/slurm/fir_env.sh"
export PYTHONPATH="${KEPT_PATHS}" OMP_NUM_THREADS=1
cd "${NR_REPO}"
M=neural_racer_train
DEVICE="${NR_DEVICE:-cuda}"

case "${STEP}" in
    prepare)
        [[ -f "${NR_BASE}/courses.npz" ]] || python -m ${M}.driver_train --setup "${NR_SETUP}" --make-courses "${NR_BASE}/courses.npz" --cpu-workers "${CPUS}"
        python -m ${M}.driver.prepare --out "${NR_BASE}/settings" --workers "${CPUS}"
        touch "${NR_BASE}/prepared" ;;
    benchmark)
        OMP_NUM_THREADS=2 python -m ${M}.driver_train --setup "${NR_SETUP}" --benchmark --device "${DEVICE}" \
            --run-dir "${NR_BASE}/bench" --courses "${NR_BASE}/courses.npz" ${NR_BENCH_ARGS:-} ;;
    shakedown)
        R="${NR_BASE}/shakedown-${SLURM_JOB_ID:-local}"; mkdir -p "${R}"; results=()
        run() { local label="$1"; shift; echo; echo "== ${label}"; if "$@"; then results+=("PASS  ${label}"); else results+=("FAIL  ${label}"); fi; }
        small="--courses ${NR_BASE}/courses.npz --run-dir ${R}/seed0 --device ${DEVICE} --envs 256 --horizon 16 --batch 1024 --steps ${NR_SHAKE_STEPS:-2e6} --save-every-s 20"
        run "tests: training" python -m pytest -q -p no:cacheprovider tools/neural_racer/tests/test_driver_parity.py tools/neural_racer/tests/test_driver_training.py
        run "tests: car code" python -m pytest -q -p no:cacheprovider src/neural_racer/test/test_driver.py
        # shellcheck disable=SC2086
        run "train, then stop" bash -c "python -m ${M}.driver.train ${small} --minutes 0.5; test \$? -eq 85"
        # shellcheck disable=SC2086
        run "restart and finish" python -m ${M}.driver.train ${small} --resume
        run "export and check" python -m ${M}.driver.export "${R}/seed0/final.pt" --out "${R}/models"
        run "race it" bash -c "python -m ${M}.driver.race --model ${R}/models/* --settings ${NR_BASE}/settings/rb2 --out ${R}/races.jsonl --tracks car2_course_2026_11_11 --floors usual_sliding --scales 1.0 --seeds 1 --laps 1 --workers ${CPUS} && ! grep -q error ${R}/races.jsonl"
        echo; echo "================ shakedown summary"; printf '%s\n' "${results[@]}"
        ! printf '%s\n' "${results[@]}" | grep -q FAIL ;;
    finish)
        python -m ${M}.driver_eval --archive "${NR_BASE}/archive" --settings "${NR_BASE}/settings" --workers "${CPUS}" --once
        best="$(python -c "
from pathlib import Path
from neural_racer_train import driver_eval
print(driver_eval.best(Path('${NR_BASE}/archive'))['snapshot'])")"
        echo "best snapshot: ${best}"
        model="$(python -m ${M}.driver.export "${NR_BASE}/archive/${best}" --out "${NR_BASE}/models" | tail -1)"
        verdict=0
        python -m ${M}.driver.gate --model "${model}" --settings "${NR_BASE}/settings" --workers "${CPUS}" ${NR_GATE_ARGS:-} || verdict=$?
        # Do the brake, turn-in and speed-up points beat practised speeds alone, with this model? The guide says what follows from it.
        python -W ignore -m ${M}.driver.practise --model "${model}" --settings "${NR_BASE}/settings/rb2" --workers "${CPUS}" \
            --out "${model}/practice.jsonl" ${NR_PRACTISE_ARGS:-} | tail -14 | tee "${model}/practice.txt" || true
        # Temporary storage is cleared of old files: keep the models, their reports, the logs and the best checkpoint.
        keep="${NR_KEEP:?}/$(basename "${NR_BASE}")"; mkdir -p "${keep}/checkpoints"
        cp -r "${NR_BASE}/models" "${NR_BASE}/archive/eval" "${NR_BASE}/bench" "${keep}/" 2>/dev/null || true
        cp "${NR_BASE}/archive/${best}" "${keep}/checkpoints/$(echo "${best}" | tr / -)"
        for d in "${NR_BASE}"/seed*/; do mkdir -p "${keep}/$(basename "${d}")"; cp "${d}"log.jsonl "${d}"final.pt "${keep}/$(basename "${d}")/" 2>/dev/null || true; done
        cp "${NR_SETUP}" "${keep}/"
        (cd "${keep}" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
        echo "kept in ${keep}: $(du -sh "${keep}" | cut -f1)"
        echo "gate: $([[ ${verdict} == 0 ]] && echo PASS || echo "FAIL, see ${keep}/models/$(basename "${model}")/race_report.json")" ;;
esac
