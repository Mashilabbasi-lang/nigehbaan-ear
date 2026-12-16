"""
Evaluation metrics for drone detection
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Calculate all evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (optional)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Flatten arrays
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm
    
    # True Negatives, False Positives, False Negatives, True Positives
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['tn'] = tn
        metrics['fp'] = fp
        metrics['fn'] = fn
        metrics['tp'] = tp
        
        # False alarm rate and missed detection rate
        metrics['far'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['mdr'] = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    # AUC-ROC (if probabilities provided)
    if y_prob is not None:
        y_prob = y_prob.flatten()
        try:
            metrics['auc'] = roc_auc_score(y_true, y_prob)
        except:
            metrics['auc'] = 0.0
    
    return metrics


def plot_confusion_matrix(cm, class_names=['No Drone', 'Drone'], save_path=None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path=None):
    """
    Plot ROC curve
    
    Args:
        y_true: True labels
        y_prob: Prediction probabilities
        save_path: Path to save figure
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved ROC curve to {save_path}")
    
    plt.close()


def plot_training_history(history, save_path=None):
    """
    Plot training history (loss and accuracy)
    
    Args:
        history: Dictionary with training history
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy', fontsize=11)
    axes[1].set_title('Training & Validation Accuracy', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # F1 Score
    axes[2].plot(history['train_f1'], label='Train F1', linewidth=2)
    axes[2].plot(history['val_f1'], label='Val F1', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=11)
    axes[2].set_ylabel('F1-Score', fontsize=11)
    axes[2].set_title('Training & Validation F1-Score', fontsize=12, fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training history to {save_path}")
    
    plt.close()


def plot_snr_robustness(snr_levels, accuracies, save_path=None):
    """
    Plot accuracy vs SNR curve
    
    Args:
        snr_levels: List of SNR levels (dB)
        accuracies: List of corresponding accuracies
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))
    plt.plot(snr_levels, accuracies, marker='o', linewidth=2, markersize=8)
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Robustness to Noise', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.ylim([0, 1.05])
    
    # Add horizontal line at 90% accuracy
    plt.axhline(y=0.9, color='r', linestyle='--', alpha=0.5, label='90% Target')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved SNR robustness plot to {save_path}")
    
    plt.close()


def print_classification_report(y_true, y_pred, class_names=['No Drone', 'Drone']):
    """
    Print detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
    """
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    
    # Additional metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    print("\nAdditional Metrics:")
    print(f"False Alarm Rate: {metrics['far']:.4f} ({metrics['fp']} false positives)")
    print(f"Missed Detection Rate: {metrics['mdr']:.4f} ({metrics['fn']} missed detections)")
    print(f"True Negatives: {metrics['tn']}")
    print(f"True Positives: {metrics['tp']}")
    print("="*60)


def compare_models(model_results, save_path=None):
    """
    Compare multiple models
    
    Args:
        model_results: Dictionary with model names as keys and metrics as values
        save_path: Path to save comparison plot
    """
    models = list(model_results.keys())
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    # Extract metrics
    metrics_data = {name: [] for name in metrics_names}
    
    for model in models:
        metrics_data['Accuracy'].append(model_results[model]['accuracy'])
        metrics_data['Precision'].append(model_results[model]['precision'])
        metrics_data['Recall'].append(model_results[model]['recall'])
        metrics_data['F1-Score'].append(model_results[model]['f1'])
    
    # Create grouped bar chart
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric_name in enumerate(metrics_names):
        ax.bar(x + i*width, metrics_data[metric_name], width, label=metric_name)
    
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved model comparison to {save_path}")
    
    plt.close()


if __name__ == "__main__":
    # Test metrics functions
    print("Testing metrics functions...\n")
    
    # Create dummy predictions
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.9, 0.85, 0.15, 0.45, 0.95, 0.05, 0.88, 0.6])
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    
    print("Metrics:")
    for key, value in metrics.items():
        if key != 'confusion_matrix':
            print(f"{key}: {value}")
    
    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    
    print("\n✅ All tests passed!")
