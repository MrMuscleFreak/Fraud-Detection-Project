"""
Metrics and plotting helpers for evaluation.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, precision_recall_curve, auc, roc_auc_score,
    classification_report
)
import os

# Create reports/figures directory if it doesn't exist
FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def evaluate_classifier(y_true, y_pred, y_proba=None, model_name="Model"):
    """Get accuracy, precision, recall, f1, confusion matrix, and optionally AUPRC/ROC."""
    results = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred)
    }
    
    # Add AUPRC if probabilities are available
    if y_proba is not None:
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
        results["auprc"] = auc(recall_curve, precision_curve)
        results["roc_auc"] = roc_auc_score(y_true, y_proba)
    
    return results


def print_evaluation_report(results):
    """Pretty print the metrics."""
    print(f"\n{'='*50}")
    print(f"Model: {results['model']}")
    print(f"{'='*50}")
    print(f"Accuracy:  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1 Score:  {results['f1_score']:.4f}")
    
    if 'auprc' in results:
        print(f"AUPRC:     {results['auprc']:.4f}")
        print(f"ROC AUC:   {results['roc_auc']:.4f}")
    
    print(f"\nConfusion Matrix:")
    cm = results['confusion_matrix']
    print(f"  TN: {cm[0,0]:,}  |  FP: {cm[0,1]:,}")
    print(f"  FN: {cm[1,0]:,}  |  TP: {cm[1,1]:,}")
    print(f"{'='*50}\n")


def plot_confusion_matrix(y_true, y_pred, model_name="Model", save_path=None, figsize=(8, 6)):
    """Make a confusion matrix heatmap and save it."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', ax=ax,
                xticklabels=['Not Fraud (0)', 'Fraud (1)'],
                yticklabels=['Not Fraud (0)', 'Fraud (1)'])
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(f'Confusion Matrix: {model_name}', fontsize=14)
    
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        filename = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        save_path = os.path.join(FIGURES_DIR, filename)
    
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")
    
    return fig


def plot_class_distribution(y, title="Class Distribution", save_path=None, figsize=(10, 5)):
    """Bar + pie chart showing class balance (or lack thereof)."""
    class_counts = pd.Series(y).value_counts().sort_index()
    class_labels = ['Not Fraud (0)', 'Fraud (1)']
    colors = ['#2ecc71', '#e74c3c']
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Bar chart
    bars = axes[0].bar(class_labels, class_counts.values, color=colors, edgecolor='black')
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title(f'{title} - Counts', fontsize=14)
    axes[0].set_yscale('log')  # Log scale to see both classes
    
    # Add count labels on bars
    for bar, count in zip(bars, class_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     f'{count:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Pie chart
    axes[1].pie(class_counts.values, labels=class_labels, colors=colors,
                autopct=lambda pct: f'{pct:.3f}%', startangle=90,
                explode=(0, 0.1), shadow=True)
    axes[1].set_title(f'{title} - Percentages', fontsize=14)
    
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        filename = f"class_distribution_{title.lower().replace(' ', '_')}.png"
        save_path = os.path.join(FIGURES_DIR, filename)
    
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")
    
    return fig


def plot_metrics_comparison(results_list, save_path=None, figsize=(12, 6)):
    """Compare metrics across models in a grouped bar chart."""
    models = [r['model'] for r in results_list]
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    
    for i, metric in enumerate(metrics):
        values = [r[metric] for r in results_list]
        bars = ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title(), color=colors[i])
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9, rotation=45)
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: Accuracy vs Precision vs Recall', fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "metrics_comparison.png")
    
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")
    
    return fig


def cost_weighted_score(y_true, y_pred, cost_fp=1, cost_fn=10):
    """Calculate total cost from confusion matrix. Missed frauds usually cost more."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    total_cost = (fp * cost_fp) + (fn * cost_fn)
    
    return {
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "cost_fp": cost_fp,
        "cost_fn": cost_fn,
        "total_fp_cost": fp * cost_fp,
        "total_fn_cost": fn * cost_fn,
        "total_cost": total_cost
    }


def create_metrics_summary_table(results_list):
    """Make a nice DataFrame from a list of model results.
    pd.DataFrame : Summary table
    """
    data = []
    for r in results_list:
        row = {
            'Model': r['model'],
            'Accuracy': f"{r['accuracy']:.4f}",
            'Precision': f"{r['precision']:.4f}",
            'Recall': f"{r['recall']:.4f}",
            'F1 Score': f"{r['f1_score']:.4f}",
        }
        if 'auprc' in r:
            row['AUPRC'] = f"{r['auprc']:.4f}"
        data.append(row)
    
    return pd.DataFrame(data)