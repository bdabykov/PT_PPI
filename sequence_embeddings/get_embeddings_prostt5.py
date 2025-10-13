''' 
USING PROST-T5 
locally download the weigths

Arteaga D.
'''

import json
import torch
import numpy as np
from transformers import T5Tokenizer, T5EncoderModel
from tqdm import tqdm

def embed_sequence(model, tokenizer, sequence):
    """
    Embed a protein sequence using ProtT5
    Out mean representations
    """
    ids = tokenizer(sequence, return_tensors='pt', add_special_tokens=True)
    with torch.no_grad():
        embedding = model(**ids).last_hidden_state.squeeze(0)  # Shape: (L, 1024)
    return embedding.mean(dim=0)  # Return average over sequence

def main(sequences_file="sequences_extracted.json", model_dir="/prostT5_model", output_file="/prostt5_embs_full.npy"):
    # Load sequences
    with open(sequences_file, 'r') as f:
        sequences = json.load(f)

    # Load tokenizer and model from local path
    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5EncoderModel.from_pretrained(model_dir)
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    embedding_dict = {}

    for pdb_id, sequence in tqdm(sequences.items(), desc="Embedding sequences"):
        try:
            emb = embed_sequence(model, tokenizer, sequence)
            embedding_dict[pdb_id] = emb.cpu().numpy()
        except Exception as e:
            print(f"Failed to embed {pdb_id}: {e}")

    # Save all embeddings
    # np.save(output_file, embedding_dict)
    torch.save(embedding_dict, output_file.replace(".npy", ".pt"))
    print(f"\nSaved {len(embedding_dict)} embeddings to {output_file}")

if __name__ == "__main__":
    main()