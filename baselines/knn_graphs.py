import os
import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from torch_cluster import knn_graph
from tqdm import tqdm
import argparse
from pathlib import Path
import logging

def create_knn_graph(coords, features, k=16, downsample_ratio=1.0):
    if downsample_ratio < 1.0:
        num_nodes = len(coords)
        keep = np.random.choice(num_nodes, int(num_nodes * downsample_ratio), replace=False)
        coords = coords[keep]
        features = features[keep]
    
    pos = torch.tensor(coords, dtype=torch.float)
    x = torch.tensor(features, dtype=torch.float)
    
    # Create k-NN graph
    edge_index = knn_graph(
        pos,
        k=k,
        loop=False
    )
    
    edge_index = to_undirected(edge_index)
    
    return Data(x=x, pos=pos, edge_index=edge_index)

def process_file(input_path, output_dir, k, downsample_ratio=1.0):
    try:
        data = torch.load(input_path)
        
        graph = create_knn_graph(
            data['xyz'],
            data['surface_features'],
            k=k,
            downsample_ratio=downsample_ratio
        )
        
        # Save
        output_path = Path(output_dir) / Path(input_path).name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(graph, output_path)
        return True
        
    except Exception as e:
        logging.error(f"Error processing {input_path}: {str(e)}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Create k-NN graphs')
    parser.add_argument('--input_dir', type=str, required=True, help='input dir with .pt files')
    parser.add_argument('--output_dir', type=str, required=True, help='Output dir')
    parser.add_argument('--k', type=int, default=16, help='Number of nearest neighbors')
    parser.add_argument('--downsample', type=float, default=0.5, 
                       help='Fraction of nodes to keep')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    
    args = parser.parse_args()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, 'graph_creation.log')),
            logging.StreamHandler()
        ]
    )
    
    # Get input files
    input_files = list(Path(args.input_dir).glob('*.pt'))
    logging.info(f"Found {len(input_files)} input files")
    
    # Process files
    success = 0
    for file in tqdm(input_files, desc="Processing files"):
        if process_file(str(file), args.output_dir, args.k, args.downsample):
            success += 1
    
    logging.info(f"Processed {success}/{len(input_files)} files")

if __name__ == "__main__":
    main()