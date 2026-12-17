#!/bin/bash
#SBATCH --job-name=fasthmm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --partition=general
#SBATCH --mem=32G                       
#SBATCH --time=24:00:00 
#SBATCH --output=fasthmm_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

./build-release/fasthmm \
stepfit \
--mode llr \
--input ./T7-ampR_4su_control.bin \
--model ./T7-ampR_init.json \
--output ./T7-ampR_4su_control.tsv \
--model-1 ./T7-ampR_4su_control.json \
--model-2 ./T7-ampR_4su_1-10.json \
--batch-size "$SLURM_CPUS_PER_TASK" \
--method et \
--iter-max 100 \
--sampling-number 100 \
--band 80