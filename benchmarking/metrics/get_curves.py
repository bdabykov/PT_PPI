import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from sklearn.metrics import roc_curve, precision_recall_curve, auc
plt.style.use('seaborn-v0_8')

COLORS = {
    "PT-PPI": "blue",
    "D-SCRIPT": "red",
    "Struct2Graph": "green",
    "GAT": "purple",
    "GCN": "orange",
    "SpatialPPIv2": "brown" 
}

MODEL_PATHS = {    
    "PT-PPI": "/pt_ppi/benchmarking/metrics/pt_ppi",
    "D-SCRIPT": "/pt_ppi/benchmarking/metrics/dscript",
    "Struct2Graph": "/pt_ppi/benchmarking/metrics/struct2graph",
    "GAT": "/pt_ppi/benchmarking/metrics/gat",
    "GCN": "/pt_ppi/benchmarking/metrics/gcn",
    "SpatialPPIv2": "/pt_ppi/benchmarking/metrics/spatial_ppi"
}

plt.figure(figsize=(10, 6)) # 16, 6 

#Plot ROC Curves
plt.subplot(1, 2, 1)
for model_name, model_path in MODEL_PATHS.items():
    try:
        data = np.load(f"{model_path}/test_predictions.npy", allow_pickle=True).item()
        fpr, tpr, _ = roc_curve(data['labels'], data['probs'])
        roc_auc = auc(fpr, tpr)
        # plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
        plt.plot(fpr, tpr, lw=2, label=model_name, color=COLORS[model_name])
    except Exception as e:
        print(f"Error loading {model_name}: {e}")

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend(loc="lower right", fontsize=12, framealpha=0.5, frameon=False, borderpad=1, handletextpad=1, columnspacing=1, labelspacing=0.5, title="Models", title_fontsize=12)


# Plot Precision-Recall Curves
plt.subplot(1, 2, 2)
for model_name, model_path in MODEL_PATHS.items():
    try:
        data = np.load(f"{model_path}/test_predictions.npy", allow_pickle=True).item()
        precision, recall, _ = precision_recall_curve(data['labels'], data['probs'])
        pr_auc = auc(recall, precision)
        # plt.plot(recall, precision, lw=2, label=f'{model_name} (AP = {pr_auc:.3f})')
        plt.plot(recall, precision, lw=2, label=model_name, color=COLORS[model_name])
    except Exception as e:
        print(f"Error loading {model_name}: {e}")


plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curves')
plt.legend(loc="lower left", fontsize=12, framealpha=0.5, frameon=False, borderpad=1, handletextpad=1, columnspacing=1, labelspacing=0.5, title="Models", title_fontsize=12)

plt.tight_layout()
plt.savefig('benchmarking_curves.png', dpi=300, bbox_inches='tight')
plt.show()
