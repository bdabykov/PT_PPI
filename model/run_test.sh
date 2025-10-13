#!/bin/bash
#SBATCH --job-name=test_pt_ppi_
#SBATCH --time=0-01:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/test_pt_ppi_%j.out"
#SBATCH --error="logs/test_pt_ppi_%j.err"


module load CUDA/11.7
python /test_pt_ppi.py \
  --test_csv /test_labels_shuffled.csv \
  --graph_dir /schull_graphs_32_ \
  --embedding_file /prostt5_embs_full_.pt \
  --model_path /best_model.pt \
  --output_dir /pt_testing \
  --batch_size 32 \
  --hidden_dim 64 \
  --num_layers 2 \
  --dropout 0.2

echo 'end'
