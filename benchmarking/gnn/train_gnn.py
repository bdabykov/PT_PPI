import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os

from data_prepare_gnn import train_loader, val_loader, custom_collate
from models import GCNN, AttGNN
from metrics import get_accuracy


print("\n===== Training Configuration =====")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def print_dataset_info(train_loader, val_loader):
    print("\n===== Dataset Information =====")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Batch size: {train_loader.batch_size}")

def train(model, optimizer, train_loader, epoch):
    model.train()
    loss_func = nn.BCELoss()
    total_loss = 0
    predictions = []
    labels_list = []

    for prot_1, prot_2, label in tqdm(train_loader, desc=f"Epoch {epoch}"):
        prot_1, prot_2 = prot_1.to(device), prot_2.to(device)
        label = label.float().to(device)

        optimizer.zero_grad()
        output = model(prot_1, prot_2)
        loss = loss_func(output.squeeze(), label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions.extend(output.detach().cpu().numpy())
        labels_list.extend(label.cpu().numpy())

    acc = get_accuracy(labels_list, predictions, threshold=0.5)
    return total_loss / len(train_loader), acc

@torch.no_grad()
def evaluate(model, loader, name="Validation"):
    model.eval()
    loss_func = nn.BCELoss()
    total_loss = 0
    predictions = []
    labels_list = []

    for prot_1, prot_2, label in loader:
        prot_1, prot_2 = prot_1.to(device), prot_2.to(device)
        label = label.float().to(device)
        
        output = model(prot_1, prot_2)
        loss = loss_func(output.squeeze(), label)
        
        total_loss += loss.item()
        predictions.extend(output.cpu().numpy())
        labels_list.extend(label.cpu().numpy())
    
    acc = get_accuracy(labels_list, predictions, threshold=0.5)
    avg_loss = total_loss / len(loader)
    print(f"[{name}] Loss: {avg_loss:.4f} | Accuracy: {acc:.4f}")
    return avg_loss, acc

def train_model(model_class, model_name, num_layers=2, heads=4, lr=0.001, weight_decay=1e-4, num_epochs=50):
    print(f"\n====== Training {model_name.upper()} ======")
    
    # # Create data loaders
    # train_loader = DataLoader(
    #     train_dataset, 
    #     batch_size=batch_size, 
    #     shuffle=True, 
    #     collate_fn=custom_collate
    # )
    # val_loader = DataLoader(
    #     val_dataset, 
    #     batch_size=batch_size, 
    #     shuffle=False, 
    #     collate_fn=custom_collate
    # )

    # Model initialization
    model_params = {
        "n_output": 1,
        "num_features_pro": 1024,
        "output_dim": 128,
        "dropout": 0.2,
        "num_layers": num_layers,
    }
    
    if model_name.upper() == "GAT":
        model_params["heads"] = heads
    
    model = model_class(**model_params).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Optimizer and scheduler
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # training setup 

    best_val_acc = 0
    early_stop_patience = 6
    early_stop_counter = 0
    best_epoch = 0

    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_acc = train(model, optimizer, train_loader, epoch)
        print(f"[{epoch}/{num_epochs}] Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc:.4f}")

        # Validate
        val_loss, val_acc = evaluate(model, val_loader, "Validation")
        scheduler.step(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), f"{model_name.lower()}_best_cpu.pth")
            print(f"Saved new best {model_name} model with accuracy: {best_val_acc:.4f}")
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        # Early stopping
        if early_stop_counter >= early_stop_patience:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"\nBest {model_name} validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    return model

if __name__ == "__main__":
    set_seed(42)
    
    # Train GCN
    print("\n" + "="*50)
    print("Training GCN Model")
    print("="*50)
    gcn_model = train_model(
        GCNN, 
        "GCN", 
        num_layers=3, 
        num_epochs=50
    )
    
    # Train GAT
    print("\n" + "="*50)
    print("Training GAT Model")
    print("="*50)
    gat_model = train_model(
        AttGNN, 
        "GAT", 
        num_layers=3, 
        heads=4, 
        num_epochs=50
    )

# # ======= FINAL TESTING =======
# def test_model(model_class, model_name):
#     print(f"\nTesting {model_name.upper()} Model")
#     model = model_class().to(device)
#     model.load_state_dict(torch.load(f"../masif_features/{model_name}_best.pth"))
#     evaluate(model, testloader, name=f"Test ({model_name})")


# ======= TEST THE MODELS =======
# test_model(GCNN, "GCN")
# test_model(AttGNN, "GAT")
