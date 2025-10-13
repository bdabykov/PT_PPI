# -*- coding: utf-8 -*-

import pickle
import timeit
import os
import random
import glob
import json
import numpy as np
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.model_selection import KFold

### Check if GPU is available ###
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

### Define k-folds ###
num_kfolds = 5
kfold = KFold(n_splits=num_kfolds, shuffle=True, random_state=1)

class CrossValidationResults:
    def __init__(self):
        self.all_metrics = {}
        self.all_predictions = []
        self.all_labels = []
        self.fold_metrics = []
        self.fold_predictions = []
    
    def add_fold_results(self, fold_num, metrics, predictions, labels):
        # Store metrics for this fold
        self.fold_metrics.append({
            'fold': fold_num,
            'metrics': metrics
        })
        
        # Store predictions and labels with fold info
        fold_preds = []
        for pred, label in zip(predictions, labels):
            self.all_predictions.append(pred)
            self.all_labels.append(label)
            fold_preds.append(pred)
        
        self.fold_predictions.append({
            'fold': fold_num,
            'predictions': fold_preds,
            'labels': labels.tolist() if hasattr(labels, 'tolist') else list(labels)
        })
    
    def get_final_metrics(self):
        # Calculate mean and std across folds for each metric
        metrics = {}
        metric_names = self.fold_metrics[0]['metrics'].keys()
        
        for metric in metric_names:
            if metric != 'confusion_matrix':
                values = [fold['metrics'][metric] for fold in self.fold_metrics]
                metrics[f'mean_{metric}'] = float(np.mean(values))
                metrics[f'std_{metric}'] = float(np.std(values))
        
        # Calculate overall metrics from all predictions
        y_pred = np.array([1 if p >= 0.5 else 0 for p in self.all_predictions])
        y_true = np.array(self.all_labels)
        
        # Calculate overall metrics
        tp, fp, tn, fn, accuracy, precision, sensitivity, recall, specificity, f1, q9, ppv, npv = \
            calculate_performace(len(y_pred), y_pred, y_true)
        
        overall_metrics = {
            'overall_accuracy': accuracy,
            'overall_precision': precision,
            'overall_recall': recall,
            'overall_sensitivity': sensitivity,
            'overall_specificity': specificity,
            'overall_f1': f1,
            'overall_auc_roc': roc_auc_score(y_true, self.all_predictions),
            'overall_q9': q9,
            'overall_ppv': ppv,
            'overall_npv': npv,
            'confusion_matrix': {
                'tp': int(tp),
                'fp': int(fp),
                'tn': int(tn),
                'fn': int(fn)
            }
        }
        
        return {**metrics, **overall_metrics}
    
    def save_results(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
        # Save final metrics
        final_metrics = self.get_final_metrics()
        with open(os.path.join(output_dir, 'final_metrics.json'), 'w') as f:
            json.dump(final_metrics, f, indent=4)
        
        # Save all predictions
        np.save(
            os.path.join(output_dir, 'all_predictions.npy'),
            {
                'predictions': np.array(self.all_predictions),
                'labels': np.array(self.all_labels)
            }
        )
        
        # Save per-fold metrics
        with open(os.path.join(output_dir, 'per_fold_metrics.json'), 'w') as f:
            json.dump(self.fold_metrics, f, indent=4)
            
        # Save per-fold predictions
        with open(os.path.join(output_dir, 'per_fold_predictions.json'), 'w') as f:
            json.dump(self.fold_predictions, f, indent=4)

### Define PPI class ###
class ProteinProteinInteractionPrediction(nn.Module):
    def __init__(self):
        super(ProteinProteinInteractionPrediction, self).__init__()
        self.embed_fingerprint = nn.Embedding(n_fingerprint, dim)
        self.W_gnn = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_gnn)])
        self.W1_attention = nn.Linear(dim, dim)
        self.W2_attention = nn.Linear(dim, dim)
        self.w = nn.Parameter(torch.zeros(dim))
        self.W_out = nn.Linear(2*dim, 2)
        
    def gnn(self, xs1, A1, xs2, A2):
        for i in range(layer_gnn):
            hs1 = torch.relu(self.W_gnn[i](xs1))            
            hs2 = torch.relu(self.W_gnn[i](xs2))
            xs1 = torch.matmul(A1, hs1)
            xs2 = torch.matmul(A2, hs2)
        return xs1, xs2
    
    def mutual_attention(self, h1, h2):
        x1 = self.W1_attention(h1)
        x2 = self.W2_attention(h2)
        m1 = x1.size()[0]
        m2 = x2.size()[0]
        c1 = x1.repeat(1,m2).view(m1, m2, dim)
        c2 = x2.repeat(m1,1).view(m1, m2, dim)
        d = torch.tanh(c1 + c2)
        alpha = torch.matmul(d,self.w).view(m1,m2)
        b1 = torch.mean(alpha,1)
        p1 = torch.softmax(b1,0)
        s1 = torch.matmul(torch.t(x1),p1).view(-1,1)
        b2 = torch.mean(alpha,0)
        p2 = torch.softmax(b2,0)
        s2 = torch.matmul(torch.t(x2),p2).view(-1,1)
        return torch.cat((s1,s2),0).view(1,-1), p1, p2
    
    def forward(self, inputs):
        fingerprints1, adjacency1, fingerprints2, adjacency2 = inputs
        x_fingerprints1 = self.embed_fingerprint(fingerprints1)
        x_fingerprints2 = self.embed_fingerprint(fingerprints2)
        x_protein1, x_protein2 = self.gnn(x_fingerprints1, adjacency1, x_fingerprints2, adjacency2)
        y, p1, p2 = self.mutual_attention(x_protein1, x_protein2)
        z_interaction = self.W_out(y)
        return z_interaction, p1, p2
    
    def __call__(self, data, train=True):
        inputs, t_interaction = data[:-1], data[-1]
        z_interaction, p1, p2 = self.forward(inputs)
        
        if train:
            loss = F.cross_entropy(z_interaction, t_interaction)
            return loss
        else:
            z = F.softmax(z_interaction, 1).to('cpu').data[0].numpy()
            t = int(t_interaction.to('cpu').data[0].numpy())
            return z, t, p1, p2

### Define Trainer Class ###
class Trainer(object):
    def __init__(self, model):
        self.model = model
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

    def train(self, dataset):
        sampling = random.choices(dataset, k=800)
        loss_total = 0
        for data in sampling:
            s1, i1 = file_ind(data[0])
            s2, i2 = file_ind(data[1])
            
            A1 = np.load(f'{dir_input}adjacencies_{s1+1}_{s1+10}.npy', allow_pickle=True)
            A2 = np.load(f'{dir_input}adjacencies_{s2+1}_{s2+10}.npy', allow_pickle=True)
            P1 = np.load(f'{dir_input}proteins_{s1+1}_{s1+10}.npy', allow_pickle=True)
            P2 = np.load(f'{dir_input}proteins_{s2+1}_{s2+10}.npy', allow_pickle=True)
            
            protein1 = torch.LongTensor(P1[i1])
            protein2 = torch.LongTensor(P2[i2])
            adjacency1 = torch.FloatTensor(A1[i1])
            adjacency2 = torch.FloatTensor(A2[i2])
            interaction = torch.LongTensor([data[2]])
            
            comb = (protein1.to(device), adjacency1.to(device), 
                   protein2.to(device), adjacency2.to(device), 
                   interaction.to(device))
            
            loss = self.model(comb)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            loss_total += loss.to('cpu').data.numpy()
        return loss_total

### Define Tester Class ###
class Tester(object):
    def __init__(self, model):
        self.model = model
        self.all_predictions = []
        self.all_labels = []

    def test(self, dataset):
        sampling = dataset
        z_list, t_list, pred_list = [], [], []
        
        for data in sampling:
            s1, i1 = file_ind(data[0])
            s2, i2 = file_ind(data[1])
            
            try:
                A1 = np.load(f'{dir_input}adjacencies_{s1+1}_{s1+10}.npy', allow_pickle=True)
                A2 = np.load(f'{dir_input}adjacencies_{s2+1}_{s2+10}.npy', allow_pickle=True)
                P1 = np.load(f'{dir_input}proteins_{s1+1}_{s1+10}.npy', allow_pickle=True)
                P2 = np.load(f'{dir_input}proteins_{s2+1}_{s2+10}.npy', allow_pickle=True)
                
                protein1 = torch.LongTensor(P1[i1])
                protein2 = torch.LongTensor(P2[i2])
                adjacency1 = torch.FloatTensor(A1[i1])
                adjacency2 = torch.FloatTensor(A2[i2])
                interaction = torch.LongTensor([data[2]])
                
                comb = (protein1.to(device), adjacency1.to(device), 
                       protein2.to(device), adjacency2.to(device), 
                       interaction.to(device))
                
                z, t, _, _ = self.model(comb, train=False)
                z_list.append(z[1])  # Probability of positive class
                t_list.append(t)
                pred_list.append(np.argmax(z))
                
            except Exception as e:
                print(f"Error processing pair {data[0]}-{data[1]}: {e}")
                continue

        # Calculate metrics
        y_pred = np.array(pred_list)
        y_true = np.array(t_list)
        y_scores = np.array(z_list)
        
        tp, fp, tn, fn, accuracy, precision, sensitivity, recall, specificity, f1, q9, ppv, npv = \
            calculate_performace(len(y_pred), y_pred, y_true)
        
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            auc_val = auc(fpr, tpr)
        except ValueError:
            roc_auc = 0.0
            auc_val = 0.0

        self.metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'sensitivity': float(sensitivity),
            'specificity': float(specificity),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'auc': float(auc_val),
            'q9': float(q9),
            'ppv': float(ppv),
            'npv': float(npv),
            'confusion_matrix': {
                'tp': int(tp),
                'fp': int(fp),
                'tn': int(tn),
                'fn': int(fn)
            }
        }
        
        # Store predictions and labels
        self.all_predictions = y_scores
        self.all_labels = y_true
        
        return self.metrics

    def save_metrics(self, file_path):
        """Save metrics to JSON file"""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(self.metrics, f, indent=4)

    def save_predictions(self, file_path):
        """Save predictions to NPY file"""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        np.save(file_path, {
            'predictions': self.all_predictions,
            'labels': self.all_labels
        })

### Utility functions ###
def load_tensor(file_name, dtype):
    return [dtype(d).to(device) for d in np.load(file_name + '.npy', allow_pickle=True)]

def load_pickle(file_name):
    with open(file_name, 'rb') as f:
        return pickle.load(f)

def shuffle_dataset(dataset, seed):
    np.random.seed(seed)
    np.random.shuffle(dataset)
    return dataset

def split_dataset(dataset, ratio):
    n = int(ratio * len(dataset))
    return dataset[:n], dataset[n:]

def file_ind(index):
    st_ind, in_ind = divmod(index, 10)
    return 10 * st_ind, in_ind

def calculate_performace(test_num, pred_y, labels):
    tp = fp = tn = fn = 0
    for index in range(test_num):
        if labels[index] == 1:
            if labels[index] == pred_y[index]:
                tp += 1
            else:
                fn += 1
        else:
            if labels[index] == pred_y[index]:
                tn += 1
            else:
                fp += 1
    
    if (tp + fn) == 0:
        q9 = float(tn - fp) / (tn + fp + 1e-06)
    if (tn + fp) == 0:
        q9 = float(tp - fn) / (tp + fn + 1e-06)
    if (tp + fn) != 0 and (tn + fp) != 0:
        q9 = 1 - float(np.sqrt(2)) * np.sqrt(
            float(fn * fn) / ((tp + fn) * (tp + fn)) + 
            float(fp * fp) / ((tn + fp) * (tn + fp))
        )
    
    Q9 = (1 + q9) / 2
    accuracy = float(tp + tn) / test_num
    precision = float(tp) / (tp + fp + 1e-06)
    sensitivity = float(tp) / (tp + fn + 1e-06)
    recall = float(tp) / (tp + fn + 1e-06)
    specificity = float(tn) / (tn + fp + 1e-06)
    ppv = float(tp) / (tp + fp + 1e-06)
    npv = float(tn) / (tn + fn + 1e-06)
    f1 = float(2 * tp) / (2 * tp + fp + fn + 1e-06)
    # mcc = float(tp * tn - fp * fn) / (np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + 1e-06)
    
    return tp, fp, tn, fn, accuracy, precision, sensitivity, recall, specificity, f1, Q9, ppv, npv

### Hyperparameters ###
radius = 1
dim = 20
layer_gnn = 2
lr = 1e-3
lr_decay = 0.5
decay_interval = 10
iteration = 25

### Dataset preparation and training ###
dir_input = f'/path/to/input{radius}/'
examples = np.load(dir_input + 'train_examples.npy')
fingerprint_dict = load_pickle(dir_input + 'fingerprint_dict.pickle')
n_fingerprint = len(fingerprint_dict) + 100

# Create output directories
os.makedirs('output/metrics', exist_ok=True)
os.makedirs('output/predictions', exist_ok=True)
os.makedirs('output/models', exist_ok=True)

# Initialize cross-validation results
cv_results = CrossValidationResults()

# Start cross-validation
fold_count = 1
for train_idx, test_idx in kfold.split(examples):
    print(f"\n\n=== Fold {fold_count}/{num_kfolds} ===")
    
    # Split data
    dataset_train = examples[train_idx]
    dataset_test = examples[test_idx]
    
    # Initialize model and trainers
    torch.manual_seed(1234)
    model = ProteinProteinInteractionPrediction().to(device)
    trainer = Trainer(model)
    tester = Tester(model)
    
    # Create fold-specific output directories
    fold_dir = f'output/fold_{fold_count}'
    os.makedirs(fold_dir, exist_ok=True)
    
    # Training loop
    print("Training...")
    start_time = timeit.default_timer()
    
    best_accuracy = 0.0
    best_epoch = 0
    
    for epoch in range(iteration):
        epoch_start = timeit.default_timer()
        
        # Adjust learning rate
        if (epoch + 1) % decay_interval == 0:
            for param_group in trainer.optimizer.param_groups:
                param_group['lr'] *= lr_decay
        
        # Train and test
        loss = trainer.train(dataset_train)
        metrics = tester.test(dataset_test)
        
        # Track best model
        if metrics['accuracy'] > best_accuracy:
            best_accuracy = metrics['accuracy']
            best_epoch = epoch
            # Save best model for this fold
            torch.save(model.state_dict(), f'output/best_model_fold_{fold_count}.pt')
        
        # Print progress
        epoch_time = timeit.default_timer() - epoch_start
        print(f"Epoch {epoch + 1}/{iteration} - Loss: {loss:.4f} - "
              f"Accuracy: {metrics['accuracy']:.4f} - AUC: {metrics['auc']:.4f} - "
              f"Time: {epoch_time:.2f}s")
    
    # Load best model for this fold
    model.load_state_dict(torch.load(f'output/best_model_fold_{fold_count}.pt'))
    
    # Final test with best model
    print("\nFinal evaluation on test set:")
    final_metrics = tester.test(dataset_test)
    
    # Save fold results
    cv_results.add_fold_results(
        fold_count,
        final_metrics,
        tester.all_predictions,
        np.array([d[2] for d in dataset_test])  # Assuming label is at index 2
    )
    
    # Save fold-specific results
    tester.save_metrics(f'output/metrics/metrics_fold_{fold_count}.json')
    tester.save_predictions(f'output/predictions/predictions_fold_{fold_count}.npy')
    
    fold_time = timeit.default_timer() - start_time
    print(f"\nFold {fold_count} completed in {fold_time/60:.2f} minutes")
    fold_count += 1

# Save cross-validation results
print("\nSaving cross-validation results...")
cv_results.save_results('output/cross_validation')

# Print final metrics
with open('output/cross_validation/final_metrics.json', 'r') as f:
    final_metrics = json.load(f)

print("\n=== Final Cross-Validation Results ===")

print(f"Overall Accuracy: {final_metrics['overall_accuracy']:.4f}")
print(f"Overall AUC-ROC: {final_metrics['overall_auc_roc']:.4f}")
print(f"Overall F1-Score: {final_metrics['overall_f1']:.4f}")
print(f"Overall Precision: {final_metrics['overall_precision']:.4f}")
print(f"Overall Recall: {final_metrics['overall_recall']:.4f}")
print(f"Overall Sensitivity: {final_metrics['overall_sensitivity']:.4f}")
print(f"Overall Specificity: {final_metrics['overall_specificity']:.4f}")

print("\nResults saved to output/cross_validation/")