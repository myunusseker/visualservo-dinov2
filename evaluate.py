#!/usr/bin/env python3
"""
Evaluation script for Visual Servoing Policy.

This script evaluates a trained visual servoing policy on test data,
computing various metrics and generating visualizations.

Usage:
    python evaluate.py --model_path checkpoints/best_model.pth --test_dir data/test
    python evaluate.py --config configs/default.yaml --model_path trained_models/model.pth
"""

import argparse
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Any

from src.config import load_config, create_experiment_config, config_to_dict
from src.models import create_model
from src.data import VisualServoingDataset
from torch.utils.data import DataLoader


class PolicyEvaluator:
    """Evaluator class for visual servoing policy."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        save_dir: str = "evaluation_results"
    ):
        self.model = model
        self.device = device
        self.save_dir = save_dir
        
        # Create output directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Storage for results
        self.predictions = []
        self.targets = []
        self.metrics = {}
    
    def evaluate_dataset(
        self,
        dataset: VisualServoingDataset,
        batch_size: int = 64,
        save_predictions: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Args:
            dataset: Dataset to evaluate on
            batch_size: Batch size for evaluation
            save_predictions: Whether to save individual predictions
            
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_losses = []
        
        criterion = torch.nn.MSELoss()
        
        print("Evaluating model...")
        with torch.no_grad():
            for images, actions in tqdm(dataloader, desc="Evaluation"):
                # Move to device
                images = images.to(self.device)
                actions = actions.to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                loss = criterion(predictions, actions)
                
                # Store results
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(actions.cpu().numpy())
                all_losses.append(loss.item())
        
        # Concatenate all results
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # Store for visualization
        self.predictions = predictions
        self.targets = targets
        
        # Compute metrics
        metrics = self._compute_metrics(predictions, targets, all_losses)
        self.metrics = metrics
        
        # Save predictions if requested
        if save_predictions:
            self._save_predictions(predictions, targets)
        
        return metrics
    
    def _compute_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        losses: List[float]
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        
        # Basic regression metrics
        mse = np.mean((predictions - targets) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - targets))
        
        # Per-axis metrics
        mse_x = np.mean((predictions[:, 0] - targets[:, 0]) ** 2)
        mse_y = np.mean((predictions[:, 1] - targets[:, 1]) ** 2)
        rmse_x = np.sqrt(mse_x)
        rmse_y = np.sqrt(mse_y)
        mae_x = np.mean(np.abs(predictions[:, 0] - targets[:, 0]))
        mae_y = np.mean(np.abs(predictions[:, 1] - targets[:, 1]))
        
        # Correlation metrics
        corr_x = np.corrcoef(predictions[:, 0], targets[:, 0])[0, 1]
        corr_y = np.corrcoef(predictions[:, 1], targets[:, 1])[0, 1]
        
        # Error statistics
        errors = predictions - targets
        error_magnitude = np.linalg.norm(errors, axis=1)
        
        # Percentile errors
        percentiles = [50, 90, 95, 99]
        error_percentiles = {f"error_p{p}": np.percentile(error_magnitude, p) for p in percentiles}
        
        # Direction accuracy (within certain angular threshold)
        def angular_error(pred, target):
            pred_norm = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
            target_norm = target / (np.linalg.norm(target, axis=1, keepdims=True) + 1e-8)
            dot_product = np.sum(pred_norm * target_norm, axis=1)
            dot_product = np.clip(dot_product, -1, 1)
            return np.arccos(dot_product) * 180 / np.pi
        
        angular_errors = angular_error(predictions, targets)
        mean_angular_error = np.mean(angular_errors)
        
        # Accuracy within thresholds
        accuracy_thresholds = [0.1, 0.2, 0.5, 1.0]
        accuracy_metrics = {}
        for threshold in accuracy_thresholds:
            within_threshold = error_magnitude <= threshold
            accuracy_metrics[f"accuracy_{threshold}"] = np.mean(within_threshold)
        
        metrics = {
            # Loss
            'avg_loss': np.mean(losses),
            
            # Basic metrics
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            
            # Per-axis metrics
            'mse_x': mse_x,
            'mse_y': mse_y,
            'rmse_x': rmse_x,
            'rmse_y': rmse_y,
            'mae_x': mae_x,
            'mae_y': mae_y,
            
            # Correlation
            'correlation_x': corr_x,
            'correlation_y': corr_y,
            
            # Error statistics
            'mean_error_magnitude': np.mean(error_magnitude),
            'std_error_magnitude': np.std(error_magnitude),
            'max_error_magnitude': np.max(error_magnitude),
            'min_error_magnitude': np.min(error_magnitude),
            
            # Angular error
            'mean_angular_error': mean_angular_error,
            'std_angular_error': np.std(angular_errors),
            
            **error_percentiles,
            **accuracy_metrics
        }
        
        return metrics
    
    def _save_predictions(self, predictions: np.ndarray, targets: np.ndarray):
        """Save predictions and targets to file."""
        results_df = pd.DataFrame({
            'pred_x': predictions[:, 0],
            'pred_y': predictions[:, 1],
            'target_x': targets[:, 0],
            'target_y': targets[:, 1],
            'error_x': predictions[:, 0] - targets[:, 0],
            'error_y': predictions[:, 1] - targets[:, 1],
            'error_magnitude': np.linalg.norm(predictions - targets, axis=1)
        })
        
        results_path = os.path.join(self.save_dir, "predictions.csv")
        results_df.to_csv(results_path, index=False)
        print(f"Predictions saved to: {results_path}")
    
    def generate_visualizations(self, show_plots: bool = False):
        """Generate evaluation visualizations."""
        if len(self.predictions) == 0:
            print("No predictions available for visualization")
            return
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Visual Servoing Policy Evaluation Results', fontsize=16, fontweight='bold')
        
        # 1. Prediction vs Target Scatter Plot
        ax = axes[0, 0]
        ax.scatter(self.targets[:, 0], self.predictions[:, 0], alpha=0.6, label='X-axis', s=20)
        ax.scatter(self.targets[:, 1], self.predictions[:, 1], alpha=0.6, label='Y-axis', s=20)
        
        # Perfect prediction line
        min_val = min(self.targets.min(), self.predictions.min())
        max_val = max(self.targets.max(), self.predictions.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='Perfect')
        
        ax.set_xlabel('Target Action')
        ax.set_ylabel('Predicted Action')
        ax.set_title('Prediction vs Target')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Error Distribution
        ax = axes[0, 1]
        errors = self.predictions - self.targets
        error_magnitude = np.linalg.norm(errors, axis=1)
        
        ax.hist(error_magnitude, bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(error_magnitude), color='red', linestyle='--', 
                  label=f'Mean: {np.mean(error_magnitude):.3f}')
        ax.axvline(np.median(error_magnitude), color='orange', linestyle='--', 
                  label=f'Median: {np.median(error_magnitude):.3f}')
        
        ax.set_xlabel('Error Magnitude')
        ax.set_ylabel('Frequency')
        ax.set_title('Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Per-axis Error Box Plot
        ax = axes[0, 2]
        error_data = [errors[:, 0], errors[:, 1]]
        box_plot = ax.boxplot(error_data, labels=['X-axis', 'Y-axis'], patch_artist=True)
        
        # Color the boxes
        colors = ['lightblue', 'lightcoral']
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_ylabel('Error')
        ax.set_title('Per-axis Error Distribution')
        ax.grid(True, alpha=0.3)
        
        # 4. Action Space Visualization
        ax = axes[1, 0]
        ax.scatter(self.targets[:, 0], self.targets[:, 1], 
                  alpha=0.6, label='Targets', s=20, c='blue')
        ax.scatter(self.predictions[:, 0], self.predictions[:, 1], 
                  alpha=0.6, label='Predictions', s=20, c='red')
        
        ax.set_xlabel('X Action')
        ax.set_ylabel('Y Action')
        ax.set_title('Action Space Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 5. Error vs Target Magnitude
        ax = axes[1, 1]
        target_magnitude = np.linalg.norm(self.targets, axis=1)
        
        ax.scatter(target_magnitude, error_magnitude, alpha=0.6, s=20)
        ax.set_xlabel('Target Action Magnitude')
        ax.set_ylabel('Prediction Error Magnitude')
        ax.set_title('Error vs Target Magnitude')
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(target_magnitude, error_magnitude, 1)
        p = np.poly1d(z)
        ax.plot(sorted(target_magnitude), p(sorted(target_magnitude)), 
               "r--", alpha=0.8, label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
        ax.legend()
        
        # 6. Cumulative Error Distribution
        ax = axes[1, 2]
        sorted_errors = np.sort(error_magnitude)
        cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        
        ax.plot(sorted_errors, cumulative, linewidth=2)
        ax.set_xlabel('Error Magnitude')
        ax.set_ylabel('Cumulative Probability')
        ax.set_title('Cumulative Error Distribution')
        ax.grid(True, alpha=0.3)
        
        # Add percentile lines
        percentiles = [0.5, 0.9, 0.95, 0.99]
        for p in percentiles:
            error_at_p = np.percentile(error_magnitude, p * 100)
            ax.axvline(error_at_p, linestyle='--', alpha=0.7, 
                      label=f'P{int(p*100)}: {error_at_p:.3f}')
        ax.legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.save_dir, "evaluation_plots.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Plots saved to: {plot_path}")
        
        if show_plots:
            plt.show()
        else:
            plt.close()
    
    def save_metrics(self):
        """Save metrics to JSON file."""
        metrics_path = os.path.join(self.save_dir, "metrics.json")
        
        # Convert numpy types to Python types for JSON serialization
        serializable_metrics = {}
        for key, value in self.metrics.items():
            if isinstance(value, (np.integer, np.floating)):
                serializable_metrics[key] = float(value)
            else:
                serializable_metrics[key] = value
        
        with open(metrics_path, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)
        
        print(f"Metrics saved to: {metrics_path}")
    
    def print_summary(self):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        print(f"Dataset Size: {len(self.predictions):,} samples")
        print(f"Overall RMSE: {self.metrics['rmse']:.4f}")
        print(f"Overall MAE: {self.metrics['mae']:.4f}")
        print(f"Mean Error Magnitude: {self.metrics['mean_error_magnitude']:.4f}")
        print(f"Mean Angular Error: {self.metrics['mean_angular_error']:.2f}°")
        
        print(f"\nPer-axis Performance:")
        print(f"  X-axis RMSE: {self.metrics['rmse_x']:.4f}")
        print(f"  Y-axis RMSE: {self.metrics['rmse_y']:.4f}")
        print(f"  X-axis Correlation: {self.metrics['correlation_x']:.3f}")
        print(f"  Y-axis Correlation: {self.metrics['correlation_y']:.3f}")
        
        print(f"\nAccuracy within thresholds:")
        for threshold in [0.1, 0.2, 0.5, 1.0]:
            accuracy = self.metrics[f'accuracy_{threshold}'] * 100
            print(f"  Within {threshold}: {accuracy:.1f}%")
        
        print(f"\nError percentiles:")
        for p in [50, 90, 95, 99]:
            error = self.metrics[f'error_p{p}']
            print(f"  P{p}: {error:.4f}")
        
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Visual Servoing Policy")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--test_data_dir",
        type=str,
        help="Directory containing test images"
    )
    parser.add_argument(
        "--test_labels_file",
        type=str,
        help="CSV file with test labels"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for evaluation"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, etc.)"
    )
    parser.add_argument(
        "--show_plots",
        action="store_true",
        help="Display plots interactively"
    )
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Load model checkpoint
    print(f"Loading model from: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # Create model from checkpoint config
    if 'config' in checkpoint:
        model_config = checkpoint['config']['model']
    elif args.config:
        config = create_experiment_config(args.config)
        model_config = config_to_dict(config)['model']
    else:
        raise ValueError("No model configuration found. Provide --config or use checkpoint with config.")
    
    model = create_model(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print("Model loaded successfully!")
    
    # Setup test dataset
    if args.test_data_dir and args.test_labels_file:
        test_data_dir = args.test_data_dir
        test_labels_file = args.test_labels_file
    elif args.config:
        config = create_experiment_config(args.config)
        test_data_dir = config.data.test_data_dir
        test_labels_file = config.data.test_labels_file
    else:
        raise ValueError("Provide test data directory and labels file")
    
    if not test_data_dir or not test_labels_file:
        raise ValueError("Test data directory and labels file must be specified")
    
    print(f"Loading test dataset from: {test_data_dir}")
    test_dataset = VisualServoingDataset(
        data_dir=test_data_dir,
        labels_file=test_labels_file,
        augment=False,  # No augmentation for evaluation
        normalize_actions=True
    )
    
    print(f"Test dataset size: {len(test_dataset):,} samples")
    
    # Create evaluator
    evaluator = PolicyEvaluator(model, device, args.output_dir)
    
    # Run evaluation
    metrics = evaluator.evaluate_dataset(
        test_dataset,
        batch_size=args.batch_size,
        save_predictions=True
    )
    
    # Generate visualizations
    evaluator.generate_visualizations(show_plots=args.show_plots)
    
    # Save results
    evaluator.save_metrics()
    evaluator.print_summary()
    
    print(f"\nEvaluation completed! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()