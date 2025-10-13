import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torch_geometric.data import Batch


# device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# datasets, requires a NPY file with pairs and labels 
train_npy = "/path/to/train_gnn.npy"
val_npy   = "/path/to/validation_gnn.npy"
test_npy  = "/path/to/test_gnn.npy"
processed_dir = "/path/to/processed_fullset/" # folder with graphs in .pt format 


# dataset class 
class LabelledDataset(Dataset):
    def __init__(self, npy_file, processed_dir):
        self.data = np.load(npy_file, allow_pickle=True)
        self.processed_dir = processed_dir
        self.protein_1 = self.data[:, 2].astype(str)
        self.protein_2 = self.data[:, 5].astype(str)
        self.labels = self.data[:, 6].astype(float)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        prot_1_path = os.path.join(self.processed_dir, self.protein_1[idx] + '.pt')
        prot_2_path = os.path.join(self.processed_dir, self.protein_2[idx] + '.pt')

        if not os.path.exists(prot_1_path):
            raise FileNotFoundError(f"Missing: {prot_1_path}")
        if not os.path.exists(prot_2_path):
            raise FileNotFoundError(f"Missing: {prot_2_path}")

        
        prot_1 = torch.load(prot_1_path, map_location='cpu', weights_only=False)
        prot_2 = torch.load(prot_2_path, map_location='cpu', weights_only=False)
        label = torch.tensor(self.labels[idx], dtype=torch.float)

        return prot_1, prot_2, label

# collate function 
def custom_collate(batch):
    prot_1_list, prot_2_list, label_list = zip(*batch)
    return (
        Batch.from_data_list(prot_1_list).to(device),
        Batch.from_data_list(prot_2_list).to(device),
        torch.stack(label_list).to(device)
    )

# load full dataset 
full_train_dataset = LabelledDataset(train_npy, processed_dir)
full_val_dataset   = LabelledDataset(val_npy, processed_dir)
full_test_dataset  = LabelledDataset(test_npy, processed_dir)


# # print dataset sizes 
# train_data = np.load(train_npy, allow_pickle=True)
# val_data   = np.load(val_npy, allow_pickle=True)    

print(f"Train full size: {len(full_train_dataset)}")
print(f"Val full size: {len(full_val_dataset)}")

# SUBSET FOR QUICK TESTING 

# def quick_subset(dataset, num_samples=200, random_seed=42):
#     np.random.seed(random_seed)
#     indices = np.random.choice(len(dataset), num_samples, replace=False)
#     return Subset(dataset, indices)

# # subsets for quick testing 
# SUBSET_SIZE_TRAIN = 200
# SUBSET_SIZE_VAL   = 50

# train_dataset = quick_subset(full_train_dataset, num_samples=SUBSET_SIZE_TRAIN)
# val_dataset   = quick_subset(full_val_dataset,   num_samples=SUBSET_SIZE_VAL)
# print(f"Train subset size: {len(train_dataset)}")
# print(f"Val subset size: {len(val_dataset)}") 

# TRAIN WITH FULL DATASET 

train_dataset = full_train_dataset
val_dataset = full_val_dataset
test_dataset = full_test_dataset 


# Create dataloaders
BATCH_SIZE = 32
print(f"\nCreating dataloaders with batch size {BATCH_SIZE}...")
train_loader = DataLoader(
    train_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True, 
    collate_fn=custom_collate,
    drop_last=True 
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=custom_collate
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=custom_collate
)

# backward compatibility
trainloader = train_loader
valloader = val_loader
testloader = test_loader

if __name__ == "__main__":
    # Quick test to verify the data loading
    print("\nTesting data loading...")
    prot1_batch, prot2_batch, labels = next(iter(train_loader))
    print(f"Batch shapes:")
    print(f"Protein 1 batch: {prot1_batch}")
    print(f"Protein 2 batch: {prot2_batch}")
    print(f"Labels: {labels.shape}")

# # dataloaders 
# train_dataset = LabelledDataset(train_npy, processed_dir)
# val_dataset   = LabelledDataset(val_npy, processed_dir)
# test_dataset  = LabelledDataset(test_npy, processed_dir)

# trainloader = DataLoader(train_dataset, batch_size=4, shuffle=True,  collate_fn=custom_collate)
# valloader   = DataLoader(val_dataset,   batch_size=4, shuffle=False, collate_fn=custom_collate)
# testloader  = DataLoader(test_dataset,  batch_size=4, shuffle=False, collate_fn=custom_collate)
