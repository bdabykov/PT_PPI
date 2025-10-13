#!/bin/bash
#SBATCH --job-name=full_emb_prostt5_
#SBATCH --time=0-23:59
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --output="logs/full_emb_prostt5_%j.out"
#SBATCH --error="logs/full_emb_prostt5_%j.err"

module load Python
conda activate bioembed
python /get_embeddings_prostt5.py
echo 'end bash' 