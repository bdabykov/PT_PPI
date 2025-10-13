#!/bin/bash
#SBATCH --job-name=schull_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
##SBATCH --gres=gpu:1               
#SBATCH --output="logs/schull_%j.out"
#SBATCH --error="logs/schull_%j.err"


module load CUDA/11.7

# graphs for training/validation
python graphs/graph_builder_schull.py --input_dir /path/to/dmasif_files --output_dir /path/to/schull_graphs_ --num_workers 8 

# graphs for testing
python graphs/graph_builder_schull.py --input_dir /path/to/testdata  --output_dir /path/to/SCHull/test --num_workers 8 

echo 'All done'
