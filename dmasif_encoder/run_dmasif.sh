#!/bin/bash
#SBATCH --job-name=dmasif_16d_full_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/dmasif_16d_full_%j.out"
#SBATCH --error="logs/dmasif_16d_full_%j.err"


# for PT_PPI model

module load CUDA/11.7
python encoder_dmasif_updated.py
echo 'Finished dMaSIF encoding'
