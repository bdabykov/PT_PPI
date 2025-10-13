#!/bin/bash
#SBATCH --job-name=radial_10_test_
#SBATCH --time=0-01:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/l05_test_%j.out"
#SBATCH --error="logs/l05_test_%j.err"


# test model with graph r=3, r=10, k8, k16 
module load CUDA/11.7
python test_baselines_pt_ppi.py \
  --test_csv /path/to/test_labels_.csv \
  --graph_dir /path/to/schull_graphs_ \
  --embedding_file /path/to/prostt5_embs_.pt \
  --model_path /path/to/k_16/best_model.pt \ # change k_16 to k_8 or r_3 or r_10
  --output_dir /path/to/test_k16_output \
  --batch_size 32 \
  --hidden_dim 64 \
  --num_layers 2 \
  --dropout 0.2

echo 'конец'
