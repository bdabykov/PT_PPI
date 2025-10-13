#!/bin/bash
#SBATCH --job-name=noseqs_train_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/noseqs_train_%j.out"
#SBATCH --error="logs/noseqs_train_%j.err"


module load CUDA/11.7
python /train_noseqs_emb.py\
  --train_csv /path/to/train_labels_filtered_shuffled.csv \
  --val_csv /path/to/validation_labels_filtered_shuffled.csv \
  --graph_dir /path/to/schull_graphs_32d_edge_attr \
  --output_dir /path/to/ablation_exp/out_ablation\
  --batch_size 32 \
  --epochs 80 \
  --lr 1e-3 \
  --hidden_dim 64 \
  --num_layers 3 \
  --dropout 0.2

echo 'конец'