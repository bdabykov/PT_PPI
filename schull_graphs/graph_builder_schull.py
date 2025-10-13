import os
import torch
import numpy as np
import logging
import argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from SCHull import SCHull
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

def setup_logging(output_dir):

    log_file = output_dir / f"processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def validate_input(raw):
    required_keys = ['xyz', 'surface_features']
    for key in required_keys:
        if key not in raw:
            raise ValueError(f"Input file missing required key: {key}")
    if len(raw['xyz']) == 0:
        raise ValueError("No points found")
    if len(raw['surface_features']) == 0:
        raise ValueError("No surface features found")

def process_one_file(input_output):
    input_path, output_path = input_output
    logger = logging.getLogger(__name__)
    
    try:
        if output_path.exists():
            return None
        raw = torch.load(input_path)
        validate_input(raw)
        
        # Extract data
        pos = np.array(raw['xyz'])
        x = torch.tensor(raw['surface_features'], dtype=torch.float32)
        atoms = np.zeros(pos.shape[0], dtype=int)

        # Process with SCHull
        schull = SCHull()
        _, _, edge_index, edge_attr, _ = schull.get_schull(pos, atoms)
        
        # Create graph data
        edge_index = to_undirected(torch.tensor(edge_index, dtype=torch.long))
        edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
        
        data = Data(
            x=x,
            pos=torch.tensor(pos, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=edge_attr
        )
        
        # Save output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, output_path)
        return None
        
    except Exception as e:
        error_msg = f"Error processing {input_path}: {str(e)}"
        logger.error(error_msg)
        return error_msg
    finally:
        # Clean up
        import gc
        gc.collect()

def process_all_files(input_dir, output_dir, num_workers=8):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(output_dir)
    failed_log = []

    file_pairs = []
    for fname in input_dir.glob("*.pt"):
        file_pairs.append((
            input_dir / fname,
            output_dir / fname.name
        ))

    logger.info(f"Found {len(file_pairs)} files to process")
    logger.info(f"Using {num_workers} worker processes")

    # Process files in parallel
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_one_file, pair) for pair in file_pairs]
        
        with tqdm(total=len(futures), desc="Processing files") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result:
                    failed_log.append(result)
                pbar.update(1)
                pbar.set_postfix(failed=len(failed_log))

    # Log results
    if failed_log:
        error_log = output_dir / "failed_processing.log"
        with open(error_log, "w") as f:
            f.write("\n".join(failed_log))
        logger.warning(f"Failed to process {len(failed_log)} files. See {error_log}")
    else:
        logger.info('files processed successfully')

def parse_args():
    
    parser = argparse.ArgumentParser(description='SCHull graphs')
    
    parser.add_argument('--input_dir', type=str, required=True,
                      help='dMaSIF .pt files')
    parser.add_argument('--output_dir', type=str, required=True,
                      help='output graphs')
    parser.add_argument('--num_workers', type=int, default=8,
                      help='Number of workers')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    process_all_files(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        num_workers=args.num_workers
    )