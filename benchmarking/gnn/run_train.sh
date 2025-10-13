#!/bin/bash
#SBATCH --job-name=gnn_train_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4       
#SBATCH --gres=gpu:1 
#SBATCH --output="logs/gnn_train_%j.out"
#SBATCH --error="logs/gnn_train_%j.err"

module load CUDA/10.2
python train_gnn.py
echo 'конец'