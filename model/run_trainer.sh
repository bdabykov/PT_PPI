#!/bin/bash
#SBATCH --job-name=train_pt_ppi_
#SBATCH --time=0-00:00             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/train_pt_ppi_%j.out"
#SBATCH --error="logs/train_pt_ppi_%j.err"


module load CUDA/11.7
python pt_ppi_train.py \ 
  --train_csv /train_labels_shuffled.csv \
  --val_csv /validation_labels_shuffled.csv \
  --graph_dir /schull_graphs_ \
  --embedding_file /prostt5_embs_full_.pt \
  --output_dir /pt_training \
  --batch_size 32 \
  --epochs 80 \
  --lr 1e-3 \
  --hidden_dim 64 \
  --num_layers 2 \
  --dropout 0.2

echo 'end'