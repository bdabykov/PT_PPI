import os
import json
import torch
import argparse
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch_geometric.nn import PointTransformerConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,recall_score, f1_score, 
                             confusion_matrix,roc_curve, auc, precision_recall_curve,average_precision_score)
from sklearn.model_selection import train_test_split
from pathlib import Path

# seeds
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# process the dataset 
''' 
It receives as input: 
csv files with the protein complex and labels,
directory with geometric graphs (pt format),
directory with sequence embeddings (pt format)

'''

class PreprocessedPPIPairDataset(Dataset):
    def __init__(self, csv_file, graph_dir, embedding_dict):
        self.df = pd.read_csv(csv_file, sep=",", header=None, 
                             names=["chainA", "chainB", "label"])
        self.graph_dir = graph_dir
        self.embedding_dict = torch.load(embedding_dict) if isinstance(embedding_dict, str) else embedding_dict

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        chainA = row.chainA
        chainB = row.chainB 
        label = torch.tensor([row.label], dtype=torch.float32)
        
    
        graphA = torch.load(os.path.join(self.graph_dir, f"{row.chainA}.pt"))
        graphB = torch.load(os.path.join(self.graph_dir, f"{row.chainB}.pt"))
        

        for graph in [graphA, graphB]:
            if not hasattr(graph, 'batch'):
                graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)
        
        # Sequence embeddings
        seqA = self.embedding_dict[chainA].float().clone().detach()
        seqB = self.embedding_dict[chainB].float().clone().detach()
        
        return graphA, graphB, seqA, seqB, label

def collate_fn(batch):
    As, Bs, seqAs, seqBs, labels = zip(*batch)
    batchA = Batch.from_data_list(As)
    batchB = Batch.from_data_list(Bs)
    seqAs = torch.stack(seqAs)
    seqBs = torch.stack(seqBs)
    labels = torch.stack(labels)
    return batchA, batchB, seqAs, seqBs, labels


# PT-PPI model

class PPI_PointTransformer(nn.Module):
    def __init__(self, in_channels=32, hidden_dim=64, seq_dim=1024, pooling='mean', num_layers=2, dropout=0.2):
        super().__init__()
        
        # Input projection
        self.encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.pos_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # Transformer layers
        self.convs = nn.ModuleList([
            PointTransformerConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                add_self_loops=True
            ) for _ in range(num_layers)
        ])
        
        # Pooling
        self.pool = global_mean_pool if pooling == 'mean' else global_max_pool
        
        # Sequence projection
        self.seq_proj = nn.Sequential(
            nn.Linear(seq_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def encode(self, data):

        """
        Encode graph data into node embeddings
        """
        x, pos, edge_index, batch = (
            data.x, data.pos, data.edge_index, data.batch
        )
        
        h = self.encoder(x)
        
        # positional encoding
        pos_enc = self.pos_encoder(pos)
        h = h + pos_enc
        
        # transformer layers
        for conv in self.convs:
            h = conv(h, pos, edge_index)
            h = F.relu(h)
            h = self.dropout(h)
        
        # pooling
        return self.pool(h, batch)
    
    def forward(self, dataA, dataB, seqA, seqB):
      
        hA = self.encode(dataA)
        hB = self.encode(dataB)
        
        seqA = self.seq_proj(seqA)
        seqB = self.seq_proj(seqB)

        # concat reps
        h = torch.cat([hA, hB, seqA, seqB], dim=1)
        return self.classifier(h).squeeze(1)


# Training and Evaluation Utilities

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    progress_bar = tqdm(loader, desc='Training', leave=False)
    
    for dataA, dataB, seqA, seqB, labels in progress_bar:
        #device
        dataA = dataA.to(device)
        dataB = dataB.to(device)
        seqA, seqB = seqA.to(device), seqB.to(device)
        labels = labels.to(device).squeeze()
        
        # Forward
        optimizer.zero_grad()
        outputs = model(dataA, dataB, seqA, seqB)
        loss = criterion(outputs, labels)
    
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        probs = torch.sigmoid(outputs).cpu().detach().numpy()
        preds = (probs > 0.5).astype(int)
        
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix(loss=loss.item())
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return {
        'loss': total_loss / len(loader),
        'accuracy': acc,
        'f1': f1,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': torch.sigmoid(torch.tensor(probs)).numpy()
    }

def evaluate(model, loader, device, criterion=None):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    total_loss = 0
    
    with torch.no_grad():
        for dataA, dataB, seqA, seqB, labels in loader:
            #device
            dataA = dataA.to(device)
            dataB = dataB.to(device)
            seqA, seqB = seqA.to(device), seqB.to(device)
            labels = labels.squeeze().to(device)
            
            outputs = model(dataA, dataB, seqA, seqB)

            if criterion is not None:
                loss = criterion(outputs, labels.float())
                total_loss += loss.item()
            

            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    metrics = {
        'loss': total_loss / len(loader) if criterion is not None else None,
        'accuracy': accuracy_score(all_labels, all_preds),
        'auc': roc_auc_score(all_labels, all_probs),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }
    
    return metrics


# Plotting 

def save_training_history(history, output_dir):

    def convert_numpy(obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                          np.int16, np.int32, np.int64, np.uint8,
                          np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, 
                            np.float64, np.float128)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        elif isinstance(obj, (np.void)): 
            return None
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_numpy(x) for x in obj]
        else:
            return obj

    os.makedirs(output_dir, exist_ok=True)
    
    history_serializable = convert_numpy(history)
    
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history_serializable, f, indent=2)

def plot_diagnostic_curves(history, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    if 'val_loss' in history:
        plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'loss_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    if 'train_accuracy' in history:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history['train_accuracy'], 'b-', label='Training Accuracy')
        if 'val_accuracy' in history:
            plt.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.savefig(os.path.join(output_dir, 'accuracy_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()

    if 'train_f1' in history:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history['train_f1'], 'b-', label='Training F1')
        if 'val_f1' in history:
            plt.plot(epochs, history['val_f1'], 'r-', label='Validation F1')
        plt.title('Training and Validation F1 Score')
        plt.xlabel('Epochs')
        plt.ylabel('F1 Score')
        plt.legend()
        plt.savefig(os.path.join(output_dir, 'f1_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # if 'learning_rates' in history:
    #     plt.figure(figsize=(10, 6))
    #     plt.plot(epochs, history['learning_rates'], 'g-')
    #     plt.title('Learning Rate Schedule')
    #     plt.xlabel('Epochs')
    #     plt.ylabel('Learning Rate')
    #     plt.savefig(os.path.join(output_dir, 'learning_rate_schedule.png'), dpi=300, bbox_inches='tight')
    #     plt.close()

def plot_roc_curve(y_true, y_scores, output_dir):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_pr_curve(y_true, y_scores, output_dir):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.step(recall, precision, where='post', 
             label=f'AP={avg_precision:0.2f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(output_dir, 'pr_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(y_true, y_pred, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()

# main 
def main():
    parser = argparse.ArgumentParser(description='Training PT-PPI model')
    parser.add_argument('--train_csv', type=str, required=True,
                      help='Path to training set')
    parser.add_argument('--val_csv', type=str, required=True,
                      help='Path to validation set')
    parser.add_argument('--graph_dir', type=str, required=True,
                      help='Directory with graphs')
    parser.add_argument('--embedding_file', type=str, required=True,
                      help='Path to sequence embeddings')
    parser.add_argument('--output_dir', type=str, default='./results',
                      help='Output directory')
    parser.add_argument('--batch_size', type=int, default=16,
                      help='Batch size')
    parser.add_argument('--epochs', type=int, default=80,
                      help='Epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                      help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=64,
                      help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2,
                      help='Transformer-encoder layers')
    parser.add_argument('--dropout', type=float, default=0.2,
                      help='Dropout')
    
    args = parser.parse_args()
    
    # out dir 
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save args
    with open(os.path.join(args.output_dir, 'args.txt'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading datasets...")
    train_set = PreprocessedPPIPairDataset(args.train_csv, args.graph_dir, args.embedding_file)
    val_set = PreprocessedPPIPairDataset(args.val_csv, args.graph_dir, args.embedding_file)

    # data loaders
    train_loader = DataLoader(
        train_set, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_set, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize model
    print("Initializing model...")
    model = PPI_PointTransformer(
        in_channels=32,  # It should match the node feature dim 
        hidden_dim=args.hidden_dim,
        seq_dim=1024,    # It should match the sequence embedding dim
        pooling='mean',
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    # Loss function and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    # 
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_accuracy': [],
        'val_accuracy': [],
        'train_f1': [],
        'val_f1': [],
        'val_auc': [],
        'learning_rates': [],
        'all_val_labels': [],
        'all_val_probs': []
    }
    
    best_val_auc = 0
    
    # Training loop
    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, device, criterion)
        scheduler.step(val_metrics['auc'])
        
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        history['all_val_labels'].extend(val_metrics['labels'])
        history['all_val_probs'].extend(val_metrics['probabilities'])
        
        print(f"Train Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.4f} | F1: {train_metrics['f1']:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} | AUC: {val_metrics['auc']:.4f} | F1: {val_metrics['f1']:.4f}")
        
        save_training_history(history, args.output_dir)
        plot_diagnostic_curves(history, args.output_dir)
        
        if epoch % 5 == 0 or epoch == 1:
            plot_roc_curve(history['all_val_labels'], history['all_val_probs'], args.output_dir)
            plot_pr_curve(history['all_val_labels'], history['all_val_probs'], args.output_dir)
            if len(history['all_val_labels']) > 0 and len(history['all_val_probs']) > 0:
                plot_confusion_matrix(history['all_val_labels'], 
                                    [1 if p > 0.5 else 0 for p in history['all_val_probs']], 
                                    args.output_dir)
        
        # Save best model
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': best_val_auc,
                'args': vars(args)
            }, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"Saved best model with AUC: {best_val_auc:.4f}")
        
        # checkpoint
        if epoch % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_metrics['auc'],
                'args': vars(args)
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pt'))
    

    plot_roc_curve(history['all_val_labels'], history['all_val_probs'], args.output_dir)
    plot_pr_curve(history['all_val_labels'], history['all_val_probs'], args.output_dir)
    if len(history['all_val_labels']) > 0 and len(history['all_val_probs']) > 0:
        plot_confusion_matrix(history['all_val_labels'], 
                            [1 if p > 0.5 else 0 for p in history['all_val_probs']], 
                            args.output_dir)
    
    print("Training done.")
    print(f"Best validation AUC: {best_val_auc:.4f}")

if __name__ == "__main__":
    main()