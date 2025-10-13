#!/bin/bash
#SBATCH --job-name=str2grp_
#SBATCH --time=0-23:59
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output="logs/str2grp_%j.out"
#SBATCH --error="logs/str2grp_%j.err"

module load CUDA/11.7
python k_fold_CV.py 

