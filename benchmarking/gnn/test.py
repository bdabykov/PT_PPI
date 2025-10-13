import os
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score, confusion_matrix, 
    roc_curve, precision_recall_curve, ConfusionMatrixDisplay
)
from tqdm import tqdm
import argparse
from models import GCNN, AttGNN
from data_prepare_gnn import test_loader 

def parse_args():
    parser = argparse.ArgumentParser(description='Test GNN model')
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to the trained model')
    parser.add_argument('--model_type', type=str, required=True, 
                       choices=['GCN', 'GAT'], help='Type of model')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output dir')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Threshold')
    return parser.parse_args()

def load_model(model_path, model_type, device):
    """Load the trained model"""
    if model_type == 'GCN':
        model = GCNN()
    else:  # GAT
        model = AttGNN()
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    return model

def calculate_metrics(labels, probs, threshold=0.5):

    preds = (probs >= threshold).astype(int)
    metrics = {
        'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds, zero_division=0),
        'recall': recall_score(labels, preds, zero_division=0),
        'specificity': recall_score(1 - np.array(labels), 1 - preds, zero_division=0),
        'f1': f1_score(labels, preds, zero_division=0),
        'auc': roc_auc_score(labels, probs),
        'aupr': average_precision_score(labels, probs),
        'threshold': threshold
    }
    return metrics, preds

# def plot_roc_curve(labels, probs, save_path):
#     """Plot and save ROC curve"""
#     fpr, tpr, _ = roc_curve(labels, probs)
#     plt.figure(figsize=(8, 6))
#     plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(labels, probs):.4f}')
#     plt.plot([0, 1], [0, 1], 'k--')
#     plt.xlabel('False Positive Rate')
#     plt.ylabel('True Positive Rate')
#     plt.title('ROC Curve')
#     plt.legend()
#     plt.savefig(os.path.join(save_path, 'roc_curve.png'))
#     plt.close()

# def plot_pr_curve(labels, probs, save_path):
#     """Plot and save Precision-Recall curve"""
#     precision, recall, _ = precision_recall_curve(labels, probs)
#     plt.figure(figsize=(8, 6))
#     plt.plot(recall, precision, label=f'AUPR = {average_precision_score(labels, probs):.4f}')
#     plt.xlabel('Recall')
#     plt.ylabel('Precision')
#     plt.title('Precision-Recall Curve')
#     plt.legend()
#     plt.savefig(os.path.join(save_path, 'pr_curve.png'))
#     plt.close()

# def plot_confusion_matrix(labels, preds, save_path):
#     """Plot and save confusion matrix"""
#     cm = confusion_matrix(labels, preds)
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm)
#     disp.plot()
#     plt.title('Confusion Matrix')
#     plt.savefig(os.path.join(save_path, 'confusion_matrix.png'))
#     plt.close()

def find_optimal_threshold(labels, probs):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    return thresholds[optimal_idx]

def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    model = load_model(args.model_path, args.model_type, device)
    print(f"Loaded {args.model_type} model from {args.model_path}")
    
    # Get test loader
    test_loader = test_loader(batch_size=args.batch_size)
    
    # Get predictions
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for prot1, prot2, labels in tqdm(test_loader, desc="Testing"):
            prot1, prot2 = prot1.to(device), prot2.to(device)
            outputs = model(prot1, prot2)
            probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
            
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    
    # Convert to numpy arrays
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Find optimal threshold
    optimal_threshold = find_optimal_threshold(all_labels, all_probs)
    print(f"\nOptimal threshold: {optimal_threshold:.4f}")
    
    # Calculate metrics with both default and optimal thresholds
    default_metrics, default_preds = calculate_metrics(all_labels, all_probs, args.threshold)
    optimal_metrics, optimal_preds = calculate_metrics(all_labels, all_probs, optimal_threshold)
    
    # Save predictions
    predictions_dict = {
        'labels': all_labels.astype(int).tolist(),
        'probs': all_probs.tolist(),
        'preds_default': default_preds.tolist(),
        'preds_optimal': optimal_preds.tolist(),
        'thresholds': {
            'default': args.threshold,
            'optimal': float(optimal_threshold)
        }
    }
    
    # Save metrics
    results = {
        'default_threshold_metrics': default_metrics,
        'optimal_threshold_metrics': optimal_metrics,
        'class_distribution': {
            'positive': int(sum(all_labels)),
            'negative': len(all_labels) - int(sum(all_labels)),
            'total': len(all_labels)
        }
    }
    
    # Save results
    with open(os.path.join(args.output_dir, f'test_metrics_{args.model_type}.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    np.save(os.path.join(args.output_dir, f'test_predictions_{args.model_type}.npy'), predictions_dict)
    
    # # Generate plots
    # plot_roc_curve(all_labels, all_probs, args.output_dir)
    # plot_pr_curve(all_labels, all_probs, args.output_dir)
    # plot_confusion_matrix(all_labels, optimal_preds, args.output_dir)
    
    # Print summary
    print("\n" + "="*50)
    print(f"Test Results for {args.model_type}")
    print("="*50)
    print(f"Class Distribution: {results['class_distribution']['positive']} positive, "
          f"{results['class_distribution']['negative']} negative")
    
    print("\nMetrics with Default Threshold (0.5):")
    print("-" * 30)
    for k, v in default_metrics.items():
        print(f"{k}: {v:.4f}")
    
    print("\nMetrics with Optimal Threshold:")
    print("-" * 30)
    for k, v in optimal_metrics.items():
        print(f"{k}: {v:.4f}")
    
    print(f"\nResults and plots saved to {os.path.abspath(args.output_dir)}")

if __name__ == "__main__":
    main()