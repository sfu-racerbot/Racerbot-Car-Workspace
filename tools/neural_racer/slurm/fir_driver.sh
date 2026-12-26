#!/bin/bash
# Training the Neural Racer that drives by itself, on Fir. Run the steps in this order, on a login node:
#
#   tools/neural_racer/slurm/fir_driver.sh preflight     read-only: the account, the GPU type, time limits, free space
#   tools/neural_racer/slurm/fir_run.sh setup            once: the simulator and the Python environment
#   tools/neural_racer/slurm/fir_driver.sh prepare       CPU job, about 1 h: courses, floors and racing lines
#   tools/neural_racer/slurm/fir_driver.sh shakedown     GPU job, 1 h: tests, a tiny training, a restart, a race, an export
#   tools/neural_racer/slurm/fir_driver.sh benchmark     GPU job, 30 min: how many cars fill the GPU, and hours per seed
#   tools/neural_racer/slurm/fir_driver.sh train         GPU jobs, one chain per seed. Needs a signed driver_training.yaml
#   tools/neural_racer/slurm/fir_driver.sh status        jobs, progress, and how each snapshot raced
#   tools/neural_racer/slurm/fir_driver.sh finish        CPU job: exports the best snapshot, runs the full gate, copies
#                                                        everything that matters off the temporary storage
#
# Settings: fir.conf. NR_DRY_RUN=1 prints every sbatch command instead of submitting. Rerun any step to continue it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"
# shellcheck source=fir.conf
source "${HERE}/fir.conf"
RUNS="${NR_RUNS_ROOT:-${SCRATCH:-/scratch/${USER:-you}}/neural_racer/runs}"
RUN="${NR_DRIVER_RUN:-driver-v1}"
KEEP="${NR_KEEP:-${HOME}/projects/${NR_ACCOUNT}/${USER:-you}/neural_racer}"
SETUP="${REPO}/${NR_DRIVER_SETUP:-tools/neural_racer/driver_training.yaml}"
BASE="${RUNS}/${RUN}"
DRY="${NR_DRY_RUN:-0}"
PATHS="${REPO}/tools/neural_racer:${REPO}/tools/f1tenth_sim:${REPO}/src/neural_racer:${REPO}/src/gap_follow:${REPO}/src/pure_pursuit"
PATHS="${PATHS}:${REPO}/src/ramp_support:${REPO}/src/racerbot_car:${REPO}/src/car_explorer:${REPO}/src/drive_intent:${REPO}/src/imu_bridge:${REPO}/.sim/f1tenth_gym:${REPO}/.sim/python"
JOB_ENV="NR_REPO=${REPO},NR_PYTHON_MODULE=${NR_PYTHON_MODULE},NR_RUNS_ROOT=${RUNS},PYTHONPATH=${PATHS}"

sb() {
    if [[ "${DRY}" == "1" ]]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"
    else (cd "${REPO}" && sbatch --parsable --account="${NR_ACCOUNT}" "$@"); fi
}

py() {   # the login node's own environment; no GPU
    local venv="${NR_LOGIN_PYTHON:-${HOME}/.venvs/neural_racer/bin/python}"
    [[ -x "${venv}" ]] || { echo "No ${venv}: run ${HERE}/fir_run.sh setup first." >&2; exit 2; }
    set +u; module load StdEnv/2023 "${NR_PYTHON_MODULE}" >/dev/null 2>&1 || true; set -u
    PYTHONPATH="${PATHS}" "${venv}" "$@"
}

job() {  # job <name> <time> <cpus> <memory> <gpus> <step>: one node running fir_driver_job.sh
    local gpu=(); [[ "$5" != 0 ]] && gpu=(--gpus-per-node=h100:"$5")
    sb --job-name="nr-$1" --time="$2" --cpus-per-task="$3" --mem="$4" "${gpu[@]}" --output="%x-%j.out" \
       --export="ALL,${JOB_ENV},NR_BASE=${BASE},NR_SETUP=${SETUP},NR_KEEP=${KEEP}" "${HERE}/fir_driver_job.sh" "$6"
}

need() { [[ "${DRY}" == "1" || -e "$1" ]] || { echo "$1 is not there yet: run '$0 $2' first and wait for it to end." >&2; exit 2; }; }

case "${1:-help}" in
    prepare|shakedown|benchmark|train|finish)
        if [[ "${NR_ACCOUNT}" == "def-CHANGEME" && "${DRY}" != "1" ]]; then
            echo "Set NR_ACCOUNT in ${HERE}/fir.conf first (your def-... allocation)." >&2; exit 2
        fi ;;
esac

case "${1:-help}" in
    preflight)
        echo "account in fir.conf: ${NR_ACCOUNT}"
        echo; echo "accounts you may use:"; sacctmgr -nP show assoc user="${USER}" format=account | sort -u || echo "  sacctmgr failed"
        echo; echo "GPU types on this cluster (fir.conf's jobs ask for h100:1):"; sinfo -h -o "%G" | sort -u || true
        echo; echo "partitions and their longest job:"; sinfo -h -o "%P %l" | sort -u || true
        echo; echo "planned outages:"; scontrol show reservation 2>/dev/null | grep -E "ReservationName|StartTime" | head -20 || true
        echo; echo "space:"; (diskusage_report || quota -s) 2>/dev/null || true
        echo; echo "runs go to ${BASE} (temporary storage, cleared of old files)"; echo "results are kept in ${KEEP}"
        [[ -d "$(dirname "${KEEP}")" ]] || echo "  THAT FOLDER'S PARENT DOES NOT EXIST: set NR_KEEP in fir.conf to a folder in your project space" ;;
    check)
        py -m neural_racer_train.driver_train --setup "${SETUP}" --check ;;
    prepare)
        id="$(job prepare 03:00:00 32 64G 0 prepare)"; echo "prepare: job ${id}. Then: $0 shakedown" ;;
    shakedown)
        need "${BASE}/prepared" prepare
        id="$(job shakedown 01:00:00 12 64G 1 shakedown)"; echo "shakedown: job ${id}. Every line of its summary must say PASS" ;;
    benchmark)
        need "${BASE}/prepared" prepare
        id="$(job benchmark 00:30:00 12 64G 1 benchmark)"; echo "benchmark: job ${id}. 'status' then shows the hours each seed will take" ;;
    train)
        need "${BASE}/prepared" prepare
        need "${BASE}/bench/benchmark.json" benchmark
        if [[ "${DRY}" != "1" ]]; then
            said="$(py -m neural_racer_train.driver_train --setup "${SETUP}" --check)"; echo "${said}"
            if [[ "${said}" != *"signed off by: "* || "${said}" == *NOBODY* ]]; then
                echo "Not submitted: a person has to put their name on signed_off_by in ${SETUP}." >&2; exit 3
            fi
        fi
        envs=6144; [[ -f "${BASE}/bench/benchmark.json" ]] && envs="$(py -c "import json; print(json.load(open('${BASE}/bench/benchmark.json'))['chosen']['num_envs'])")"
        for seed in ${NR_DRIVER_SEEDS:-0 1 2}; do
            prev=""
            for (( k = 1; k <= NR_SEGMENTS; k++ )); do
                prev="$(sb ${prev:+--dependency=afterany:${prev}} --time="${NR_TIME}" --job-name="nr-drive-s${seed}" \
                    --export="ALL,${JOB_ENV},NR_ROLE=seed${seed},NR_EVAL_MODULE=driver_eval,NR_SETTINGS=${BASE}/settings,NR_TRACKGEN_WORKERS=0" \
                    "${HERE}/fir_train.sbatch" driver_train "${RUN}" --setup "${SETUP}" --courses "${BASE}/courses.npz" --num-envs "${envs}")"
                echo "seed ${seed}, part ${k} of ${NR_SEGMENTS}: job ${prev}"
            done
        done ;;
    status)
        squeue -u "${USER:-}" -o "%.10i %.20j %.8T %.10M %R" 2>/dev/null || true
        [[ -f "${BASE}/bench/benchmark.json" ]] && { echo; grep -E "num_envs|hours_per_seed" "${BASE}/bench/benchmark.json"; }
        for d in "${BASE}"/seed*/; do
            [[ -d "${d}" ]] || continue
            flag=""; [[ -f "${d}DONE" ]] && flag="DONE"; [[ -f "${d}FAILED" ]] && flag="FAILED: $(cat "${d}FAILED")"
            echo; echo "$(basename "${d}") ${flag}"; tail -n1 "${d}log.jsonl" 2>/dev/null | cut -c1-300 || true
        done
        echo; for f in "${BASE}"/archive/eval/rivals.json $(ls -t "${BASE}"/archive/eval/seed*.json 2>/dev/null | head -6); do
            [[ -f "${f}" ]] && { echo "$(basename "${f}" .json): $(tr -d '\n ' < "${f}" | cut -c1-260)"; }; done; true ;;
    finish)
        need "${BASE}/archive/eval" train
        id="$(job finish 12:00:00 48 96G 0 finish)"; echo "finish: job ${id}. Results go to ${KEEP}/${RUN}" ;;
    *)
        sed -n '2,16p' "$0" ;;
esac
