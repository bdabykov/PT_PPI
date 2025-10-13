#!/bin/bash
#SBATCH --job-name=l05_pt_ppi_
#SBATCH --time=0-23:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/l05_pt_ppi_%j.out"
#SBATCH --error="logs/l05_pt_ppi_%j.err"


module load CUDA/11.7
python /pt_ppi/model/pt_ppi_train.py \
  --train_csv /path/to/train_labels_.csv \
  --val_csv/path/to/validation_labels_.csv \
  --graph_dir /path/to/schull_graphs_\
  --embedding_file /path/to/prostt5_embs_.pt \
  --output_dir /path/to//ablation_exp \
  --batch_size 32 \
  --epochs 80 \
  --lr 1e-4 \
  --hidden_dim 64 \
  --num_layers 5 \ # Adjusted number of layers
  --dropout 0.2

echo 'конец'