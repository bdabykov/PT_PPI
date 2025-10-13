#!/bin/bash
#SBATCH --job-name=gcn_test_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4       
#SBATCH --gres=gpu:1 
#SBATCH --output="logs/gcn_test_%j.out"
#SBATCH --error="logs/gcn_test_%j.err"

module load CUDA/10.2
python test.py
echo 'конец'