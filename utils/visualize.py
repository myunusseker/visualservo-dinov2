"""
Visualization utilities for Visual Servoing Policy.

This module provides functions for visualizing training progress,
model predictions, and dataset characteristics.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Tuple, Optional, Any
import os
from pathlib import Path


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    plt.figure(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add minimum validation loss marker
    min_val_epoch = np.argmin(val_losses) + 1
    min_val_loss = min(val_losses)
    plt.axvline(x=min_val_epoch, color='red', linestyle='--', alpha=0.7)
    plt.annotate(f'Min Val Loss: {min_val_loss:.4f}\nEpoch: {min_val_epoch}',
                xy=(min_val_epoch, min_val_loss),
                xytext=(min_val_epoch + len(epochs) * 0.1, min_val_loss),
                arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_action_distribution(
    actions: np.ndarray,
    title: str = "Action Distribution",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot distribution of actions in the dataset.
    
    Args:
        actions: Array of actions [N, 2] (delta_x, delta_y)
        title: Title for the plot
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(title, fontsize=16)
    
    # X-axis action distribution
    axes[0, 0].hist(actions[:, 0], bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_xlabel('Delta X')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('X-axis Action Distribution')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Y-axis action distribution
    axes[0, 1].hist(actions[:, 1], bins=50, alpha=0.7, color='red', edgecolor='black')
    axes[0, 1].set_xlabel('Delta Y')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Y-axis Action Distribution')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 2D action distribution
    axes[1, 0].scatter(actions[:, 0], actions[:, 1], alpha=0.5, s=10)
    axes[1, 0].set_xlabel('Delta X')
    axes[1, 0].set_ylabel('Delta Y')
    axes[1, 0].set_title('2D Action Distribution')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axis('equal')
    
    # Action magnitude distribution
    action_magnitudes = np.linalg.norm(actions, axis=1)
    axes[1, 1].hist(action_magnitudes, bins=50, alpha=0.7, color='green', edgecolor='black')
    axes[1, 1].set_xlabel('Action Magnitude')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Action Magnitude Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Action distribution plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_prediction_scatter(
    predictions: np.ndarray,
    targets: np.ndarray,
    title: str = "Predictions vs Targets",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Create scatter plot of predictions vs targets.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        title: Title for the plot
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(title, fontsize=16)
    
    # X-axis predictions vs targets
    axes[0].scatter(targets[:, 0], predictions[:, 0], alpha=0.6, s=20)
    
    # Perfect prediction line
    min_x = min(targets[:, 0].min(), predictions[:, 0].min())
    max_x = max(targets[:, 0].max(), predictions[:, 0].max())
    axes[0].plot([min_x, max_x], [min_x, max_x], 'r--', alpha=0.8, label='Perfect Prediction')
    
    axes[0].set_xlabel('Target Delta X')
    axes[0].set_ylabel('Predicted Delta X')
    axes[0].set_title('X-axis Predictions')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Y-axis predictions vs targets
    axes[1].scatter(targets[:, 1], predictions[:, 1], alpha=0.6, s=20, color='red')
    
    min_y = min(targets[:, 1].min(), predictions[:, 1].min())
    max_y = max(targets[:, 1].max(), predictions[:, 1].max())
    axes[1].plot([min_y, max_y], [min_y, max_y], 'r--', alpha=0.8, label='Perfect Prediction')
    
    axes[1].set_xlabel('Target Delta Y')
    axes[1].set_ylabel('Predicted Delta Y')
    axes[1].set_title('Y-axis Predictions')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Combined scatter plot
    axes[2].scatter(targets[:, 0], predictions[:, 0], alpha=0.6, s=15, label='X-axis')
    axes[2].scatter(targets[:, 1], predictions[:, 1], alpha=0.6, s=15, label='Y-axis')
    
    # Perfect prediction line
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    axes[2].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='Perfect')
    
    axes[2].set_xlabel('Target Action')
    axes[2].set_ylabel('Predicted Action')
    axes[2].set_title('Combined Predictions')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Prediction scatter plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_error_analysis(
    predictions: np.ndarray,
    targets: np.ndarray,
    title: str = "Error Analysis",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Create comprehensive error analysis plots.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        title: Title for the plot
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    errors = predictions - targets
    error_magnitudes = np.linalg.norm(errors, axis=1)
    target_magnitudes = np.linalg.norm(targets, axis=1)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(title, fontsize=16)
    
    # Error distribution
    axes[0, 0].hist(error_magnitudes, bins=50, alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(np.mean(error_magnitudes), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(error_magnitudes):.3f}')
    axes[0, 0].axvline(np.median(error_magnitudes), color='orange', linestyle='--', 
                      label=f'Median: {np.median(error_magnitudes):.3f}')
    axes[0, 0].set_xlabel('Error Magnitude')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Error Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Per-axis error box plots
    error_data = [errors[:, 0], errors[:, 1]]
    box_plot = axes[0, 1].boxplot(error_data, labels=['X-axis', 'Y-axis'], patch_artist=True)
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    axes[0, 1].set_ylabel('Error')
    axes[0, 1].set_title('Per-axis Error Distribution')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Error vs target magnitude
    axes[0, 2].scatter(target_magnitudes, error_magnitudes, alpha=0.6, s=20)
    axes[0, 2].set_xlabel('Target Magnitude')
    axes[0, 2].set_ylabel('Error Magnitude')
    axes[0, 2].set_title('Error vs Target Magnitude')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(target_magnitudes, error_magnitudes, 1)
    p = np.poly1d(z)
    axes[0, 2].plot(sorted(target_magnitudes), p(sorted(target_magnitudes)), 
                   "r--", alpha=0.8, label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
    axes[0, 2].legend()
    
    # Error vectors visualization (sample)
    sample_indices = np.random.choice(len(predictions), size=min(500, len(predictions)), replace=False)
    sample_targets = targets[sample_indices]
    sample_predictions = predictions[sample_indices]
    sample_errors = errors[sample_indices]
    
    axes[1, 0].scatter(sample_targets[:, 0], sample_targets[:, 1], 
                      alpha=0.6, s=30, c='blue', label='Targets')
    axes[1, 0].scatter(sample_predictions[:, 0], sample_predictions[:, 1], 
                      alpha=0.6, s=30, c='red', label='Predictions')
    
    # Draw error vectors for subset
    for i in range(min(50, len(sample_targets))):
        axes[1, 0].arrow(sample_targets[i, 0], sample_targets[i, 1],
                        sample_errors[i, 0], sample_errors[i, 1],
                        head_width=0.01, head_length=0.01, fc='gray', ec='gray', alpha=0.5)
    
    axes[1, 0].set_xlabel('X Action')
    axes[1, 0].set_ylabel('Y Action')
    axes[1, 0].set_title('Error Vectors (Sample)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axis('equal')
    
    # Cumulative error distribution
    sorted_errors = np.sort(error_magnitudes)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    
    axes[1, 1].plot(sorted_errors, cumulative, linewidth=2)
    axes[1, 1].set_xlabel('Error Magnitude')
    axes[1, 1].set_ylabel('Cumulative Probability')
    axes[1, 1].set_title('Cumulative Error Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add percentile lines
    percentiles = [0.5, 0.9, 0.95, 0.99]
    for p in percentiles:
        error_at_p = np.percentile(error_magnitudes, p * 100)
        axes[1, 1].axvline(error_at_p, linestyle='--', alpha=0.7, 
                          label=f'P{int(p*100)}: {error_at_p:.3f}')
    axes[1, 1].legend()
    
    # Error correlation heatmap
    error_corr = np.corrcoef(errors.T)
    im = axes[1, 2].imshow(error_corr, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    axes[1, 2].set_xticks([0, 1])
    axes[1, 2].set_yticks([0, 1])
    axes[1, 2].set_xticklabels(['X Error', 'Y Error'])
    axes[1, 2].set_yticklabels(['X Error', 'Y Error'])
    axes[1, 2].set_title('Error Correlation')
    
    # Add correlation values as text
    for i in range(2):
        for j in range(2):
            axes[1, 2].text(j, i, f'{error_corr[i, j]:.2f}',
                           ha='center', va='center', fontsize=12, fontweight='bold')
    
    plt.colorbar(im, ax=axes[1, 2])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error analysis plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_sample_predictions(
    images: torch.Tensor,
    predictions: np.ndarray,
    targets: np.ndarray,
    num_samples: int = 8,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize sample images with their predictions and targets.
    
    Args:
        images: Batch of images [B, C, H, W]
        predictions: Predicted actions [B, 2]
        targets: Target actions [B, 2]
        num_samples: Number of samples to visualize
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    # Convert images to numpy and denormalize
    if isinstance(images, torch.Tensor):
        images = images.cpu().numpy()
    
    # Denormalize images (assuming ImageNet normalization)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    images = images * std + mean
    images = np.clip(images, 0, 1)
    
    # Select random samples
    indices = np.random.choice(len(images), size=min(num_samples, len(images)), replace=False)
    
    # Create subplot grid
    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    fig.suptitle('Sample Predictions', fontsize=16)
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(indices):
        row = i // cols
        col = i % cols
        
        # Display image
        image = np.transpose(images[idx], (1, 2, 0))
        axes[row, col].imshow(image)
        axes[row, col].axis('off')
        
        # Add prediction and target info
        pred_x, pred_y = predictions[idx]
        target_x, target_y = targets[idx]
        error = np.linalg.norm(predictions[idx] - targets[idx])
        
        title = f'Pred: ({pred_x:.3f}, {pred_y:.3f})\n'
        title += f'Target: ({target_x:.3f}, {target_y:.3f})\n'
        title += f'Error: {error:.3f}'
        
        axes[row, col].set_title(title, fontsize=10)
    
    # Hide unused subplots
    for i in range(num_samples, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample predictions visualization saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_evaluation_report(
    metrics: Dict[str, float],
    save_path: str,
    experiment_name: str = "Visual Servoing Policy"
):
    """
    Create a comprehensive evaluation report.
    
    Args:
        metrics: Dictionary of evaluation metrics
        save_path: Path to save the report
        experiment_name: Name of the experiment
    """
    report_lines = []
    report_lines.append(f"# {experiment_name} - Evaluation Report\n")
    report_lines.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_lines.append("## Overall Performance\n")
    
    # Key metrics
    key_metrics = ['rmse', 'mae', 'mean_error_magnitude', 'mean_angular_error']
    for metric in key_metrics:
        if metric in metrics:
            value = metrics[metric]
            if metric == 'mean_angular_error':
                report_lines.append(f"- {metric.replace('_', ' ').title()}: {value:.2f}°")
            else:
                report_lines.append(f"- {metric.replace('_', ' ').title()}: {value:.4f}")
    
    report_lines.append("\n## Per-axis Performance\n")
    
    # Per-axis metrics
    axis_metrics = ['rmse_x', 'rmse_y', 'mae_x', 'mae_y', 'correlation_x', 'correlation_y']
    for metric in axis_metrics:
        if metric in metrics:
            value = metrics[metric]
            report_lines.append(f"- {metric.replace('_', ' ').title()}: {value:.4f}")
    
    report_lines.append("\n## Accuracy Analysis\n")
    
    # Accuracy thresholds
    thresholds = [0.1, 0.2, 0.5, 1.0]
    for threshold in thresholds:
        accuracy_key = f'accuracy_{threshold}'
        if accuracy_key in metrics:
            accuracy = metrics[accuracy_key] * 100
            report_lines.append(f"- Accuracy within {threshold}: {accuracy:.1f}%")
    
    report_lines.append("\n## Error Statistics\n")
    
    # Error percentiles
    percentiles = [50, 90, 95, 99]
    for p in percentiles:
        error_key = f'error_p{p}'
        if error_key in metrics:
            error = metrics[error_key]
            report_lines.append(f"- {p}th percentile error: {error:.4f}")
    
    report_lines.append("\n## All Metrics\n")
    
    # All metrics in table format
    report_lines.append("| Metric | Value |")
    report_lines.append("|--------|-------|")
    for metric, value in sorted(metrics.items()):
        if isinstance(value, float):
            if 'angular' in metric:
                report_lines.append(f"| {metric} | {value:.3f}° |")
            elif 'accuracy' in metric:
                report_lines.append(f"| {metric} | {value:.3f} ({value*100:.1f}%) |")
            else:
                report_lines.append(f"| {metric} | {value:.4f} |")
        else:
            report_lines.append(f"| {metric} | {value} |")
    
    # Write report
    with open(save_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"Evaluation report saved to: {save_path}")


if __name__ == "__main__":
    # Test visualization functions with dummy data
    print("Testing visualization functions...")
    
    # Generate dummy data
    n_samples = 1000
    targets = np.random.randn(n_samples, 2) * 0.5
    predictions = targets + np.random.randn(n_samples, 2) * 0.1
    
    # Test plots
    output_dir = "test_visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    plot_action_distribution(targets, "Target Actions", 
                           save_path=os.path.join(output_dir, "target_distribution.png"), 
                           show=False)
    
    plot_prediction_scatter(predictions, targets, 
                          save_path=os.path.join(output_dir, "prediction_scatter.png"), 
                          show=False)
    
    plot_error_analysis(predictions, targets, 
                       save_path=os.path.join(output_dir, "error_analysis.png"), 
                       show=False)
    
    print(f"Test visualizations saved to: {output_dir}")
