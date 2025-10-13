import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from Bio.PDB import PDBParser
from types import SimpleNamespace
from dmasif_encoder.protein_surface_encoder import dMaSIF
from dmasif_encoder.geometry_processing import atoms_to_points_normals


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ProteinSurfaceAnalyzer:
    def __init__(self, device='cuda'):
        self.args = SimpleNamespace(
            curvature_scales=[1, 2, 3, 5, 10], # different scales for capturing different geometry features
            in_channels=32, # 22 chemical features + 10 geometric = 32D input to encoder
            orientation_units=64,
            emb_dims=128, # final surface embedding size
            n_layers=3,
            radius=10.0, 
            dropout=0.1,
            atom_dims=22, # fixed 22 element types, see atom_type_list 
            emb_dim=128,
            residue=True
        )
        print(f'device: {device}')
        self.device = torch.device(device)
        self.dmasif = dMaSIF(self.args).to(self.device)
        print('Model initialized')

        # atom projector: maps from 22 one-hot to 22
        self.atomtype_projector = torch.nn.Linear(22, self.args.atom_dims).to(self.device)

        # atom list
        self.atom_type_list = ["H", "Li", "C", "N", "O", "Na", "Mg", "P", "S", "K", "Ca", "Mn", "Fe","Co", "Ni", "Cu", "Zn", "Se", "Sr", "Cd", "Cs", "Hg"]
        self.atom_type_to_int = {el: i for i, el in enumerate(self.atom_type_list)}

        self.parser = PDBParser(QUIET=True)

    def load_pdb(self, pdb_file):
        ''' 
        Load a PDB file and extract coordinates and types
        '''
        print(f"Loading PDB file: {pdb_file}")

        structure = self.parser.get_structure("protein", pdb_file)
        coords = []
        types = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        element = atom.element
                        if element == 'H': # exclude H
                            continue
                        if element not in self.atom_type_to_int:
                            print(f"Warning: Unknown atom type '{element}' found in {pdb_file}. Skipping.")
                            continue
                        coords.append(atom.get_coord())
                        types.append(self.atom_type_to_int[element])

        print(f"Found {len(coords)} atoms")
        print ('Coordinates: ')
        print (coords[:1])
        print ('Types: ')
        print (types[:1])
        return np.array(coords), np.array(types, dtype=np.int64)

    def process_protein(self, pdb_file):
        '''
        Process a single protein: extract surface features
        '''

        # load protein coordinates and types 
        coords, types = self.load_pdb(pdb_file)
        coords = torch.tensor(coords, dtype=torch.float32).to(self.device)
        types = torch.tensor(types, dtype=torch.long).to(self.device)

        atomtypes_onehot = torch.nn.functional.one_hot(types, num_classes=22).float().to(self.device)
        batch_atoms = torch.zeros(len(coords), dtype=torch.long).to(self.device)

        # Compute surface points and normals
        """
        Turns a collection of atoms into an oriented point cloud.
        Source: dMaSIF, Sverrinson et al., 2023 

    Args:
        atoms (Tensor): (N,3) coordinates of the atom centers `a_k`.
        batch (integer Tensor): (N,) batch vector, as in PyTorch_geometric.
        distance (float, optional): value of the level set to sample from
            the smooth distance function. Defaults to 1.05.
        smoothness (float, optional): radii of the atoms, if atom types are
            not provided. Defaults to 0.5.
        resolution (float, optional): side length of the cubic cells in
            the final sub-sampling pass. Defaults to 1.0.
        nits (int, optional): number of iterations . Defaults to 4.
        atomtypes (Tensor, optional): (N,6) one-hot encoding of the atom
            chemical types. Defaults to None.

    Returns:
        (Tensor): (M,3) coordinates for the surface points `x_i`.
        (Tensor): (M,3) unit normals `n_i`.
        (integer Tensor): (M,) batch vector, as in PyTorch_geometric.
    """
        xyz, normals, batch = atoms_to_points_normals(
            atoms=coords,
            batch=batch_atoms,
            atomtypes=atomtypes_onehot,
            num_atoms=22,
            resolution=1.0,
            distance=1.05,
            sup_sampling=20,
            nits=4,
            smoothness=0.5,
            variance=0.1
        )

        # Project one-hot atom types (here through a Linear layer)
        atomtypes = self.atomtype_projector(atomtypes_onehot)

        # dic of feautures 
        features = {
            'xyz': xyz.to(self.device),
            'normals': normals.to(self.device),
            'batch': batch.to(self.device),
            'atom_xyz': coords,
            'atomtypes': atomtypes,
            'batch_atoms': batch_atoms
        }

        with torch.no_grad():
            print("Extracting surface features...")
            surface_features = self.dmasif.features(features)  # shape (N_points, 32)

        return {
            'pdb_file': pdb_file,
            'surface_features': surface_features.cpu().numpy(),  # final shape: (N_points, 32)
            'xyz': xyz.cpu().numpy(),
            'normals': normals.cpu().numpy(),
            'atom_coords': coords.cpu().numpy(),
            'atom_types': types.cpu().numpy()
        }

    def save_features(self, features, output_dir):
        '''
        Output: 
        'surface_features': (N_points, 32)
        'xyz': (N_points, 3)
        'normals': (N_points, 3)
        'atom_coords': (N_atoms, 3)
        'atom_types': (N_atoms,)
        '''
        base_name = os.path.basename(features['pdb_file']).split('.')[0]
        output_file = os.path.join(output_dir, f"{base_name}.pt")
        os.makedirs(output_dir, exist_ok=True)
        torch.save(features, output_file)
        print(f"Saved features to {output_file}")

    def process_directory(self, input_dir, output_dir):
        pdb_files = [f for f in os.listdir(input_dir) if f.endswith('.pdb')]
        for pdb_file in tqdm(pdb_files, desc="Processing PDB files"):
            full_path = os.path.join(input_dir, pdb_file)
            try:
                features = self.process_protein(full_path)
                self.save_features(features, output_dir)
            except Exception as e:
                print(f"Error processing {pdb_file}: {str(e)}")

if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("Using CPU")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, '..'))

    input_dir = os.path.join(root_dir, "/path/to/pdbs4dmasif_by_chains")
    output_dir = os.path.join(root_dir, "/path/to/processed_upd_32d")

    analyzer = ProteinSurfaceAnalyzer(device=device)
    analyzer.process_directory(input_dir, output_dir)
