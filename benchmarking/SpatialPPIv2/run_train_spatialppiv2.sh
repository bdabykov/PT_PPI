#!/bin/bash
#SBATCH --job-name=SpatialPPI_
#SBATCH --time=0-10:00            
#SBATCH --ntasks=1                 
#SBATCH --nodes=1                  
#SBATCH --cpus-per-task=4        
#SBATCH --gres=gpu:1
#SBATCH --constraint="type_e"      
#SBATCH --output="logs/SpatialPPI_%j.out"
#SBATCH --error="logs/SpatialPPI_%j.err"

# echo "SLURM-assigned GPUs: $CUDA_VISIBLE_DEVICES"
# nvidia-smi

# module load singularity

# EVALAUTION

CHECKPOINT_PATH="path/to/checkpoints/epoch=9-step=30840.ckpt"

singularity exec --nv \
  --bind /home/user/spatialppi:/workspace \
  --bind /home/user/spatialppi/datasets/data_benchmark_spatialppi:/pinder \
  /home/user/spatialppi/env/spatialppi.sif \
  bash -c "cd /workspace && python main.py --task eval --config config/default.yaml --checkpoint ${CHECKPOINT_PATH}"


# TRAINING 

# #!/bin/bash
# #SBATCH --job-name=SpatialPPI_train_
# #SBATCH --time=4-23:59             
# #SBATCH --ntasks=1                
# #SBATCH --nodes=1                 
# #SBATCH --cpus-per-task=4       
# #SBATCH --gres=gpu:1
# #SBATCH --constraint="type_e"   # node type 
# #SBATCH --output="logs/SpatialPPI_train_%j.out"
# #SBATCH --error="logs/SpatialPPI_train_%j.err"


# echo "SLURM-assigned GPUs: $CUDA_VISIBLE_DEVICES"
# nvidia-smi

# module load singularity

singularity exec --nv \
  --bind /home/user/spatialppi:/workspace \
  --bind /home/user/spatialppi/datasets/data_benchmark_spatialppi:/pinder \
  /home/user/spatialppi/env/spatialppi.sif \
  bash -c "cd /workspace && python main.py --task train --config config/default.yaml"

