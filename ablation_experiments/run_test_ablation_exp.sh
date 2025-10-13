#!/bin/bash
#SBATCH --job-name=l05_test_
#SBATCH --time=0-01:59             
#SBATCH --ntasks=1                
#SBATCH --nodes=1                 
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1               
#SBATCH --output="logs/l05_test_%j.out"
#SBATCH --error="logs/l05_test_%j.err"


# test models ablation exps layers 01,02,04,05, no_pos_enc
module load CUDA/11.7
python /test_no_pos_encoder.py \
  --test_csv /path/to/test_labels_filtered_shuffled.csv \
  --graph_dir /path/to/schull_graphs_ \
  --embedding_file /path/to/prostt5_embs.pt \
  --model_path /path/to/best_model.pt \
  --output_dir /path/to/out_test \
  --batch_size 32 \
  --hidden_dim 64 \
  --num_layers 5 \
  --dropout 0.2

echo 'конец'

# # test model without sequence embeddings

module load CUDA/11.7
python /test_no_embeddings.py \
  --test_csv /path/to/test_labels_.csv \
  --graph_dir /path/to/schull_graphs_ \
  --checkpoint /path/to/best_model.pt\
  --output_dir /path/to/test_out\
  --batch_size 32 \

echo 'конец'


# # test model with graph r=3, r=10, k8, k16 
module load CUDA/11.7
python test_pt_ppi.py \
  --test_csv /path/to/test_labels_.csv \
  --graph_dir /path/to/schull_graphs_ \
  --embedding_file /path/to/prostt5_embs.pt \
  --model_path /path/to/k_16/best_model.pt \ # model path to k8 or k16, r-3 or r-10
  --output_dir /path/to/test_k16_output\
  --batch_size 32 \
  --hidden_dim 64 \
  --num_layers 3 \
  --dropout 0.2

echo 'конец'
