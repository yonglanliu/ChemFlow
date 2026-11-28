#!/bin/bash
# run_al.sh — launch the active-learning loop inside ONE SLURM allocation.
#
# This is the hand-editable copy. `chemflow active-learn submit <al.yaml>` writes
# the same job tailored to your config (modules, CPU check, scratch) from the
# presets in src/hpc/presets/active_learning.yaml, and queues it — use that
# unless you want to edit the script yourself.
#
# The loop driver (chemflow active-learn run) stays in this job for the whole
# campaign: each round it selects a batch, calls the oracle wrapper, waits for the
# docking to finish, trains the surrogate and predicts over the library. Because the
# oracle runs with -HOST localhost:N inside this allocation, nothing is submitted to
# the queue — `sjobs` shows this one job instead of a page of pending subjobs, and
# there is no second job-control layer to lose track of a subjob.
#
#   sbatch run_al.sh al.yaml
#
# Size the allocation for the DOCKING, since that dominates: --cpus-per-task is what
# the Glide/LigPrep subjobs use, and --time must cover every round.

#SBATCH --job-name=al_loop
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=120g
#SBATCH --time=240:00:00
#SBATCH --gres=lscratch:400
#SBATCH --output=%x_%j.out

set -euo pipefail

CONFIG="${1:?usage: sbatch run_al.sh <al.yaml>}"

source ~/bin/myconda
conda activate chemflow
module load schrodinger

# Scratch. /lscratch is node-local and fastest; it is also wiped when the job ends.
# Swap in your own path (e.g. /data/$USER/lscratch/$USER/$SLURM_JOB_ID) if you want
# the scratch to outlive the job — then mind your /data quota.
export SCHRODINGER_TMPDIR="/lscratch/${SLURM_JOB_ID}"
mkdir -p "$SCHRODINGER_TMPDIR"

cd "$SLURM_SUBMIT_DIR"

# The oracle wrapper reads these; unset means it falls back to localhost:<cpus>.
# export VSW_KEEP=1          # keep intermediate poses (for GNINA / MM-GBSA)
# export VSW_HOST=myqueue:32 # only if you deliberately want a queue entry

# Lightning/DDP leftovers from a previous step confuse the trainer.
unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "node $(hostname) | cpus ${SLURM_CPUS_PER_TASK} | scratch ${SCHRODINGER_TMPDIR}"
chemflow active-learn run "$CONFIG"

# /lscratch is removed automatically; uncomment if you pointed scratch at /data.
# rm -rf "$SCHRODINGER_TMPDIR"
