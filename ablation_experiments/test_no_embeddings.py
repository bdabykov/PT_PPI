import os
import json
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score


# Reuse from training
from train_noseqs_emb import (
    PreprocessedPPIPairDataset, collate_fn,
    PPI_PointTransformer, evaluate,
    plot_roc_curve, plot_pr_curve, plot_confusion_matrix
)

def main():
    parser = argparse.ArgumentParser(description="PT-PPI no seqs/emb")
    parser.add_argument('--test_csv', type=str, required=True,
                        help='test CSV file')
    parser.add_argument('--graph_dir', type=str, required=True,
                        help='graph files')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='saved model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./test_results',
                        help='Output')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load checkpoint and args
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model_args = checkpoint['args']


    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    print(f"Using device: {device}")


    # Load test set
    test_set = PreprocessedPPIPairDataset(args.test_csv, args.graph_dir)
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )


    # Initialize model
    model = PPI_PointTransformer(
        in_channels=32,  
        hidden_dim=model_args['hidden_dim'],
        pooling='mean',
        num_layers=model_args['num_layers'],
        dropout=model_args['dropout']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Evaluate
    criterion = torch.nn.BCEWithLogitsLoss()
    metrics = evaluate(model, test_loader, device, criterion)
    aupr = average_precision_score(metrics['labels'], metrics['probabilities'])


    # Print main metrics
    print("\n=== Test Metrics ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"AUC:       {metrics['auc']:.4f}")
    print(f"AUPR:      {aupr:.4f}")


    # Save metrics

    metrics['aupr'] = aupr 

    def convert_numpy(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (torch.Tensor,)):
            return obj.detach().cpu().numpy().tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_numpy(x) for x in obj]
        else:
            return obj

    with open(os.path.join(args.output_dir, 'test_metrics.json'), 'w') as f:
            json.dump(convert_numpy(metrics), f, indent=2)

    # ---------------------------
    # Plots
    # ---------------------------
    plot_roc_curve(metrics['labels'], metrics['probabilities'], args.output_dir)
    plot_pr_curve(metrics['labels'], metrics['probabilities'], args.output_dir)
    plot_confusion_matrix(metrics['labels'], metrics['predictions'], args.output_dir)

    print(f"\nTest results saved to {args.output_dir}")

if __name__ == "__main__":
    main()
