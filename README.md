# PT-PPI: Point Transformer for Protein–Protein Interaction Prediction

This repository contains the implementation of **PT-PPI**, a deep learning framework that combines protein surface point clouds with geometric graphs.
Protein surfaces are encoded as oriented point clouds enriched with geometric features, then transformed into sparse, well-connected graphs using the hyperparameter-free [Spherical Convex Hull (SCHull)](https://github.com/shihhsinwang0214/SCHull) method. 
These graphs are processed by a Point Transformer network.

---

## Pipeline Overview

<p align="center">
  <img src="pipeline.png" alt="PT-PPI Pipeline" width="80%">
</p>

---

## Usage
To replicate our results or use the model's architecture, please follow the next steps:

1. **Oriented Point Cloud** \
  To generate the point cloud representation of the protein structures, use the *dMaSIF encoder*.\
  Run: ```run_dmasif.sh```

3. **Sequence Embeddings** \
   To get the *sequence embeddings*, please follow these steps: \
   a. Run the script ```python extr_seqs.py``` to extract the protein sequences from PDB files using BioPython. \
   b. Run the script ```run_prostt5.sh``` to obtain the ProstT5 embeddings, dim 1024.
   
5. **SCHull Graphs** \
   Run the script ```run_schull.sh``` to generate the sparse and connected graph.
6. **Train and Test the PT-PPI model.**\
   Folder: *model*\
   Run the following script for **training** the model: ```run_trainer.sh```\
   Run the following script for **testing** the trained model: ```run_test.sh```
7. **Benchmarking**\
   To evaluate the models that we evaluated, please go to the folder *benchmarking* and select the respective model directory.
   - D-SCRIPT: Run the script: ```run_dscript.sh```
   - SpatialPPIv2: Run the script: ```run_train_spatilappiv2.sh```
   - Struct2Graph: Run the script: ```run_scripts.sh```
   - GCN and GAT: Run the scripts: ```run_train.sh``` to train the models, and ```run_test.sh``` to evaluate the models.
   The folder *metrics* contains the metrics reported in this study.
8. **Baselines**\
   To create the graphs using the radial cutoff and kNN methods, go to the directory *baselines*.\
   Run the scripts ```r3_run.sh```, ```r10_run.sh```, ```k8_run.sh```, and ```k16_run.sh```\
   Folder *test_baselines* contains the scripts for testing the models trained using the radial cutoff- and kNN-based graphs.
9. **Ablation Studies**\
   We provided several ablation experiments to determine the importance of some features and inputs.
   - **PT-PPI without positional encoder**: script ```run_train_no_pos_encoder.sh``` for training the model. 
   - **PT-PPI without sequence embeddings**: script ```run_train_noseqs.sh``` for training the model.
   - **PT-PPI with different number of layers**: script ```run_test_ablation_exp.sh``` for testing the model.
   
