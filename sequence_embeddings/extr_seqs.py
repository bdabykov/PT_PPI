import os
import json
from Bio.PDB import PDBParser, PPBuilder
from concurrent.futures import ProcessPoolExecutor, as_completed

def extract_chain_sequences(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("struct", pdb_path)
    ppb = PPBuilder()
    chain_seqs = {}

    for model in structure:
        for chain in model:
            seq = ''
            for pp in ppb.build_peptides(chain):
                seq += pp.get_sequence()
            if seq:
                pdb_id = os.path.basename(pdb_path).split(".")[0]
                chain_id = chain.id.strip()
                full_id = f"{pdb_id}"
                chain_seqs[full_id] = str(seq)
    return chain_seqs

def process_file(pdb_path):
    try:
        chain_seqs = extract_chain_sequences(pdb_path)
        return {"status": "success", "pdb_file": os.path.basename(pdb_path), "sequences": chain_seqs}
    except Exception as e:
        return {"status": "failed", "pdb_file": os.path.basename(pdb_path), "error": str(e)}

def extract_all_sequences_parallel(pdb_folder, output_file, extracted_log, failed_log, max_workers=4):
    all_sequences = {}
    pdb_files = [os.path.join(pdb_folder, f) for f in os.listdir(pdb_folder) if f.endswith(".pdb")]

    with open(extracted_log, "w") as success_log, open(failed_log, "w") as fail_log:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_file, path): path for path in pdb_files}
            for future in as_completed(futures):
                result = future.result()
                if result["status"] == "success":
                    all_sequences.update(result["sequences"])
                    print(f"Extracted from {result['pdb_file']}")
                    success_log.write(f"{result['pdb_file']}\n")
                else:
                    print(f"Failed {result['pdb_file']}: {result['error']}")
                    fail_log.write(f"{result['pdb_file']}\t{result['error']}\n")

    with open(output_file, "w") as f:
        json.dump(all_sequences, f)
    print(f"\nSaved {len(all_sequences)} chain sequences to {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb_folder", required=True, help="folder containing .pdb files")
    parser.add_argument("--output_file", default="sequences.json", help="output JSON")
    parser.add_argument("--extracted_log", default="extracted.log", help="og extracted seqs")
    parser.add_argument("--failed_log", default="failed.log", help="log failed seqs")
    parser.add_argument("--workers", type=int, default=4, help="number of workers")
    args = parser.parse_args()

    extract_all_sequences_parallel(
        pdb_folder=args.pdb_folder,
        output_file=args.output_file,
        extracted_log=args.extracted_log,
        failed_log=args.failed_log,
        max_workers=args.workers
    )
