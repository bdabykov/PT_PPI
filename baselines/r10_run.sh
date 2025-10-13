#!/bin/bash
#SBATCH --job-name=r10_graphs_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
##SBATCH --gres=gpu:1               
#SBATCH --output="logs/r10_graphs_%j.out"
#SBATCH --error="logs/r10_graphs_%j.err"


python radial_cutoff_graphs.py \
  --input_dir /path/to/processed_pdb_ \
  --output_dir /path/to/graphs_r10 \
  --radius 10.0 \
  --max_neighbors 16 \
  --downsample 0.25 \
  --num_workers $SLURM_CPUS_PER_TASK \
