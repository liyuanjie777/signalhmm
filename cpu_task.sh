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

./build/fasthmm \
stepfit \
--mode train \
--input "/beegfs/prj/nanopore_4sU/results/20261006_SLAM-4sU-IVTs/dataset/hmm_control.bin" \
--model "/beegfs/homes/yli/project/signalhmm/python/kmer_graph_with_mod.json" \
--output "/beegfs/homes/yli/project/signalhmm/python/test.json" \
--batch-size 30 \
--method et \
--iter-max 10 \
--sampling-number 100 \
--band 80


./build/fasthmm \
stepfit \
--mode infer \
--input "/beegfs/prj/nanopore_4sU/results/20261006_SLAM-4sU-IVTs/dataset/hmm_control.bin" \
--model "/beegfs/homes/yli/project/signalhmm/python/kmer_graph_with_mod.json" \
--output "/beegfs/homes/yli/project/signalhmm/python/test.bin" \
--batch-size 30 \
--method et \
--iter-max 10 \
--sampling-number 100 \
--band 80


./build/fasthmm \
viewbin \
"/beegfs/prj/nanopore_4sU/results/20261006_SLAM-4sU-IVTs/dataset/hmm_control.bin" \
show 5