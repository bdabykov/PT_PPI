#!/bin/bash
#SBATCH --job-name=dscript_
#SBATCH --time=0-23:59
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
##SBATCH --gres=gpu:1
#SBATCH --output="logs/dscript_%j.out"
#SBATCH --error="logs/dscript_%j.err"

# module load CUDA/11.7

# GETTING SEQUENCE EMBEDDINGS 

dscript embed --seqs test_sequences.fasta -o test_embedds.h5 -d 0 

# INFERENCE 
dscript evaluate --model human_v1.sav \
                 --test test_pairs.tsv \
                 --embedding test_embedds.h5 \
                 --outfile test_predictions

