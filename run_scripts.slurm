#!/bin/bash
#SBATCH --job-name=decode_cpu
#SBATCH --partition=cpuPartition
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=5-00:00:00

set -euo pipefail

mkdir -p logs/slurm

# Activate virtual environment if PYTHON_BIN was not explicitly provided
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -f "venv/bin/activate" ]]; then
        source venv/bin/activate
    elif [[ -f ".venv/bin/activate" ]]; then
        source .venv/bin/activate
    fi
    PYTHON_BIN="python"
fi

# Concurrency & threading configuration
# Parallelizing across datasets (process-level) avoids Python/Numba GIL contention
# and keeps CPU Keras AE optimisations utilizing all allocated cores safely within 32G RAM.
TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-8}"
PARALLEL_DATASETS="${PARALLEL_DATASETS:-4}"
if (( PARALLEL_DATASETS < 1 )); then
    PARALLEL_DATASETS=1
fi
if (( PARALLEL_DATASETS > TOTAL_CPUS )); then
    PARALLEL_DATASETS=$TOTAL_CPUS
fi
CPUS_PER_WORKER=$(( TOTAL_CPUS / PARALLEL_DATASETS ))
if (( CPUS_PER_WORKER < 1 )); then
    CPUS_PER_WORKER=1
fi

SKIP_EXISTING="${SKIP_EXISTING:-1}"

# Base CPU-only threading & TensorFlow settings per worker process
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${CPUS_PER_WORKER}"
export MKL_NUM_THREADS="${CPUS_PER_WORKER}"
export OPENBLAS_NUM_THREADS="${CPUS_PER_WORKER}"
export NUMBA_NUM_THREADS="${CPUS_PER_WORKER}"
export TF_ENABLE_ONEDNN_OPTS=1
export TF_NUM_INTRAOP_THREADS="${CPUS_PER_WORKER}"
export TF_NUM_INTEROP_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=3

seeds=(5 29 47 71 97)
task_id="${SLURM_ARRAY_TASK_ID:-0}"
seed="${seeds[$task_id]}"
yaml_file="${DATASETS_YAML:-data/final_datasets.yaml}"

export PIPELINE_FAILURE_LOG="logs/slurm/failed_seed_${seed}_${SLURM_JOB_ID:-local}.tsv"
: > "${PIPELINE_FAILURE_LOG}"

echo "=========================================="
echo "Full Pipeline (CPU) | Job: ${SLURM_JOB_ID:-local} | Task: ${task_id}"
echo "Node: $(hostname) | Seed: ${seed} | CPUs: ${TOTAL_CPUS}"
echo "Parallel datasets: ${PARALLEL_DATASETS} | CPUs/worker: ${CPUS_PER_WORKER} | Skip existing: ${SKIP_EXISTING}"
echo "Failure log: ${PIPELINE_FAILURE_LOG}"
echo "Start time: $(date)"
echo "=========================================="

full_pipeline=(
    "scripts/run_framework/01_pre_process.py"
    "scripts/run_framework/02_baseline_opt.py"
    "scripts/run_framework/03_ae_opt.py"
    "scripts/run_framework/04_expanded_set_gen.py"
    "scripts/run_framework/05_decode_opt.py"
    "scripts/evaluate_framework/01_ae_reconstruction.py"
    "scripts/evaluate_framework/02_overall_testing.py"
)

if [[ -n "${DATASETS:-}" ]]; then
    read -r -a datasets <<< "${DATASETS}"
else
    mapfile -t datasets < <(
        "${PYTHON_BIN}" -c "import yaml; print('\n'.join(yaml.safe_load(open('${yaml_file}'))))"
    )
fi

total_datasets=${#datasets[@]}

# Rotate dataset order per array task so concurrent seeds operate on disjoint datasets
# (avoids cross-node NFS mkdir contention on shared <ds>/ parents and simultaneous PMLB fetches)
num_seeds=${#seeds[@]}
if (( total_datasets > 1 && task_id > 0 )); then
    rotate_offset=$(( (task_id * total_datasets) / num_seeds ))
    if (( rotate_offset > 0 && rotate_offset < total_datasets )); then
        datasets=("${datasets[@]:rotate_offset}" "${datasets[@]:0:rotate_offset}")
        echo "[$(date +%T)] Rotated dataset queue by offset ${rotate_offset} for task ${task_id} (first dataset: ${datasets[0]})."
    fi
fi

# Brief stagger across SLURM array tasks to avoid simultaneous top-level metadata bursts on shared FS
stagger_step="${STAGGER_SECONDS:-2}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] && (( task_id > 0 && stagger_step > 0 )); then
    stagger_delay=$(( task_id * stagger_step ))
    echo "[$(date +%T)] Staggering startup by ${stagger_delay}s for task ${task_id}..."
    sleep "${stagger_delay}"
fi

echo "[$(date +%T)] Queued ${total_datasets} dataset(s) for seed ${seed}."

extra_args=()
if [[ "${SKIP_EXISTING}" == "1" ]]; then
    extra_args=(--skip-existing)
fi

log_bash_failure() {
    local script_name="$1"
    local ds_name="$2"
    local exit_code="$3"
    local ts
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    local line="${ts}	seed_${seed}	${script_name}	${ds_name}	-	exit_code=${exit_code}"
    if command -v flock >/dev/null 2>&1; then
        flock "${PIPELINE_FAILURE_LOG}.lock" bash -c 'printf "%s\n" "$1" >> "$2"' _ "${line}" "${PIPELINE_FAILURE_LOG}"
    else
        printf "%s\n" "${line}" >> "${PIPELINE_FAILURE_LOG}"
    fi
}

run_dataset_pipeline() {
    local ds="$1"
    local script
    local rc=0

    echo "[$(date +%T)] [${ds}] Starting pipeline (seed ${seed})"

    for script in "${full_pipeline[@]}"; do
        local script_base
        script_base="$(basename "${script}")"
        echo "[$(date +%T)] [${ds}] Running ${script_base} (seed ${seed})"

        rc=0
        case "${script}" in
            *02_baseline_opt.py)
                # 1 thread per Optuna thread so PARALLEL_DATASETS x OPTUNA_BASELINE_N_JOBS <= TOTAL_CPUS
                OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
                OPTUNA_BASELINE_N_JOBS="${CPUS_PER_WORKER}" \
                    "${PYTHON_BIN}" "${script}" -s "${seed}" -d "${ds}" ${extra_args[@]+"${extra_args[@]}"} || rc=$?
                ;;
            *05_decode_opt.py)
                # Keep Optuna single-threaded per worker and give threads to Numba prange (avoids GIL contention)
                OPTUNA_DECODE_N_JOBS=1 NUMBA_NUM_THREADS="${CPUS_PER_WORKER}" \
                    "${PYTHON_BIN}" "${script}" -s "${seed}" -d "${ds}" ${extra_args[@]+"${extra_args[@]}"} || rc=$?
                ;;
            *)
                "${PYTHON_BIN}" "${script}" -s "${seed}" -d "${ds}" ${extra_args[@]+"${extra_args[@]}"} || rc=$?
                ;;
        esac

        if (( rc != 0 )); then
            echo "[$(date +%T)] [${ds}] FAILED in ${script_base} (exit code ${rc}); skipping remaining steps for ${ds}." >&2
            log_bash_failure "${script_base}" "${ds}" "${rc}"
            return "${rc}"
        fi

        echo "[$(date +%T)] [${ds}] Finished ${script_base} (seed ${seed})"
    done

    echo "[$(date +%T)] [${ds}] Completed full pipeline (seed ${seed})"
    return 0
}

# Portable parallel worker pool (works on Bash 4.0+, immune to zombie `kill -0` pitfalls)
status_dir="$(mktemp -d "${TMPDIR:-/tmp}/decode_slurm_seed_${seed}_XXXXXX")"
trap 'rm -rf "${status_dir}"' EXIT

active_pids=()
declare -A pid_to_ds=()
succeeded_datasets=()
failed_datasets=()

worker_is_done() {
    local pid="$1"
    local ds="$2"
    if [[ -f "${status_dir}/${ds}.rc" ]]; then
        return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
        return 0
    fi
    local st
    st="$(ps -o stat= -p "${pid}" 2>/dev/null | tr -d ' ' || true)"
    [[ -z "${st}" || "${st}" == Z* ]]
}

reap_finished_workers() {
    local remaining_pids=()
    local pid
    for pid in ${active_pids[@]+"${active_pids[@]}"}; do
        local ds="${pid_to_ds[$pid]}"
        if worker_is_done "${pid}" "${ds}"; then
            if wait "${pid}"; then
                succeeded_datasets+=("${ds}")
            else
                failed_datasets+=("${ds}")
            fi
            unset "pid_to_ds[$pid]"
        else
            remaining_pids+=("${pid}")
        fi
    done
    active_pids=(${remaining_pids[@]+"${remaining_pids[@]}"})
}

for ds in "${datasets[@]}"; do
    while (( ${#active_pids[@]} >= PARALLEL_DATASETS )); do
        reap_finished_workers
        if (( ${#active_pids[@]} >= PARALLEL_DATASETS )); then
            sleep 0.5
        fi
    done

    (
        rc=0
        run_dataset_pipeline "${ds}" || rc=$?
        printf "%s\n" "${rc}" > "${status_dir}/${ds}.rc"
        exit "${rc}"
    ) &
    worker_pid=$!
    active_pids+=("${worker_pid}")
    pid_to_ds["${worker_pid}"]="${ds}"
done

# Wait for all remaining workers
for pid in ${active_pids[@]+"${active_pids[@]}"}; do
    ds="${pid_to_ds[$pid]}"
    if wait "${pid}"; then
        succeeded_datasets+=("${ds}")
    else
        failed_datasets+=("${ds}")
    fi
    unset "pid_to_ds[$pid]"
done

echo "=========================================="
echo "Finished Full Pipeline (CPU) for seed ${seed} at $(date)"
echo "Summary: ${#succeeded_datasets[@]}/${total_datasets} succeeded, ${#failed_datasets[@]}/${total_datasets} failed"
if (( ${#failed_datasets[@]} > 0 )); then
    echo "Failed datasets: ${failed_datasets[*]}"
fi
if [[ -s "${PIPELINE_FAILURE_LOG}" ]]; then
    echo "Recorded errors (${PIPELINE_FAILURE_LOG}):"
    cat "${PIPELINE_FAILURE_LOG}"
fi
echo "=========================================="

if (( total_datasets > 0 && ${#succeeded_datasets[@]} == 0 )); then
    exit 1
fi
