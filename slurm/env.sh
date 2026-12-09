source .venv/bin/activate

# --- 3. Threading & GPU memory settings ---
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
