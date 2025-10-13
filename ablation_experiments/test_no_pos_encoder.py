import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, confusion_matrix, 
    roc_curve, auc, precision_recall_curve, 
    average_precision_score
)
import argparse
from train_no_pos_encoder import (
    PreprocessedPPIPairDataset, collate_fn, PPI_PointTransformer,
    plot_roc_curve, plot_pr_curve, plot_confusion_matrix
)


def load_model(model_path, device, **model_kwargs):
    model = PPI_PointTransformer(**model_kwargs).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def evaluate_model(model, test_loader, device, output_dir):
    model.eval()
    test_metrics = {}
    all_labels = []
    all_probs = []
    all_preds = []
    
    with torch.no_grad():
        for batch in test_loader:
            dataA, dataB, seqA, seqB, labels = batch
            dataA, dataB = dataA.to(device), dataB.to(device)
            seqA, seqB = seqA.to(device), seqB.to(device)
            labels = labels.to(device)
            
            logits = model(dataA, dataB, seqA, seqB)
            probs = torch.sigmoid(logits).squeeze()
            preds = (probs > 0.5).float()
            
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
    
    # Concat
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    
    test_metrics['accuracy'] = accuracy_score(all_labels, all_preds)
    test_metrics['precision'] = precision_score(all_labels, all_preds, zero_division=0)
    test_metrics['recall'] = recall_score(all_labels, all_preds, zero_division=0)
    test_metrics['f1'] = f1_score(all_labels, all_preds, zero_division=0)
    test_metrics['auc'] = roc_auc_score(all_labels, all_probs)
    test_metrics['aupr'] = average_precision_score(all_labels, all_probs)
    
    # Save metrics
    with open(os.path.join(output_dir, 'test_metrics.json'), 'w') as f:
        json.dump(test_metrics, f, indent=4)
    
    # Generate and save plots
    plot_roc_curve(all_labels, all_probs, output_dir)
    plot_pr_curve(all_labels, all_probs, output_dir)
    plot_confusion_matrix(all_labels, all_preds, output_dir)
    
    # Print metrics
    print("\nTest Metrics:")
    print("-" * 30)
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    return test_metrics

def main():
    parser = argparse.ArgumentParser(description='Test PPI prediction model')
    parser.add_argument('--test_csv', type=str, required=True,
                      help='test CSV file')
    parser.add_argument('--graph_dir', type=str, required=True,
                      help='graph files')
    parser.add_argument('--embedding_file', type=str, required=True,
                      help='sequence embeddings file')
    parser.add_argument('--model_path', type=str, required=True,
                      help='trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./test_results',
                      help='output')
    parser.add_argument('--batch_size', type=int, default=16,
                      help='Batch size')
    
    # Model parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                      help='Hidden dimension size')
    parser.add_argument('--num_layers', type=int, default=2,
                      help='Number of transformer layers')
    parser.add_argument('--dropout', type=float, default=0.2,
                      help='Dropout')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load test dataset
    print("Loading test dataset...")
    test_set = PreprocessedPPIPairDataset(args.test_csv, args.graph_dir, args.embedding_file)
    
    # Create test data loader
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    # Model parameters
    model_kwargs = {
        'in_channels': 32,  
        'hidden_dim': args.hidden_dim,
        'seq_dim': 1024,   
        'pooling': 'mean',
        'num_layers': args.num_layers,
        'dropout': args.dropout
    }
    
    # Load trained model
    print("Loading trained model...")
    model = load_model(args.model_path, device, **model_kwargs)
    
    # Evaluate model on test set
    print("\nEvaluating model on test set...")
    test_metrics = evaluate_model(model, test_loader, device, args.output_dir)
    
    print("\nTesting complete! Results saved to:", args.output_dir)

if __name__ == "__main__":
    main()
