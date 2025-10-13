#!/bin/bash
#SBATCH --job-name=k16_graphs_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
##SBATCH --gres=gpu:1               
#SBATCH --output="logs/k16_graphs_%j.out"
#SBATCH --error="logs/k16_graphs_%j.err"


python knn_graphs.py \
  --input_dir /path/to/processed_pdb_\
  --output_dir /path/to/graphs_k16\
  --k 16 \
  --num_workers $SLURM_CPUS_PER_TASK \
  --downsample 0.25
