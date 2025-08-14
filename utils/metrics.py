"""
Evaluation metrics for Visual Servoing Policy.

This module provides various metrics for evaluating the performance
of the visual servoing policy.
"""

import numpy as np
from typing import Dict, Tuple, Any
from scipy import stats
import warnings


def mean_squared_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Squared Error."""
    return np.mean((predictions - targets) ** 2)


def root_mean_squared_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(predictions, targets))


def mean_absolute_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    return np.mean(np.abs(predictions - targets))


def mean_absolute_percentage_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Absolute Percentage Error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Avoid division by zero
        mask = targets != 0
        if not np.any(mask):
            return float('inf')
        return np.mean(np.abs((predictions[mask] - targets[mask]) / targets[mask])) * 100


def r2_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute R-squared score."""
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    
    return 1 - (ss_res / ss_tot)


def pearson_correlation(predictions: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    """Compute Pearson correlation coefficient and p-value."""
    if len(predictions) < 2:
        return 0.0, 1.0
    
    correlation, p_value = stats.pearsonr(predictions.flatten(), targets.flatten())
    return correlation, p_value


def angular_error(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Compute angular error between predicted and target action vectors.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        
    Returns:
        angular_errors: Angular errors in degrees [N]
    """
    # Normalize vectors
    pred_norm = predictions / (np.linalg.norm(predictions, axis=1, keepdims=True) + 1e-8)
    target_norm = targets / (np.linalg.norm(targets, axis=1, keepdims=True) + 1e-8)
    
    # Compute dot product
    dot_product = np.sum(pred_norm * target_norm, axis=1)
    
    # Clip to valid range for arccos
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    # Compute angular error in degrees
    angular_errors = np.arccos(dot_product) * 180.0 / np.pi
    
    return angular_errors


def accuracy_within_threshold(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float
) -> float:
    """
    Compute accuracy within a given error threshold.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        threshold: Error threshold
        
    Returns:
        accuracy: Fraction of predictions within threshold
    """
    errors = np.linalg.norm(predictions - targets, axis=1)
    return np.mean(errors <= threshold)


def directional_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    angle_threshold: float = 45.0
) -> float:
    """
    Compute directional accuracy (predictions pointing in roughly correct direction).
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        angle_threshold: Angular threshold in degrees
        
    Returns:
        accuracy: Fraction of predictions within angular threshold
    """
    angular_errors = angular_error(predictions, targets)
    return np.mean(angular_errors <= angle_threshold)


def magnitude_error_statistics(
    predictions: np.ndarray,
    targets: np.ndarray
) -> Dict[str, float]:
    """
    Compute statistics for magnitude errors.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        
    Returns:
        stats: Dictionary of magnitude error statistics
    """
    pred_magnitudes = np.linalg.norm(predictions, axis=1)
    target_magnitudes = np.linalg.norm(targets, axis=1)
    magnitude_errors = pred_magnitudes - target_magnitudes
    
    return {
        'magnitude_mae': np.mean(np.abs(magnitude_errors)),
        'magnitude_rmse': np.sqrt(np.mean(magnitude_errors ** 2)),
        'magnitude_bias': np.mean(magnitude_errors),
        'magnitude_correlation': stats.pearsonr(pred_magnitudes, target_magnitudes)[0],
        'relative_magnitude_error': np.mean(np.abs(magnitude_errors) / (target_magnitudes + 1e-8))
    }


def percentile_errors(
    predictions: np.ndarray,
    targets: np.ndarray,
    percentiles: list = [50, 90, 95, 99]
) -> Dict[str, float]:
    """
    Compute error percentiles.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        percentiles: List of percentiles to compute
        
    Returns:
        percentile_dict: Dictionary of percentile errors
    """
    errors = np.linalg.norm(predictions - targets, axis=1)
    
    percentile_dict = {}
    for p in percentiles:
        percentile_dict[f'error_p{p}'] = np.percentile(errors, p)
    
    return percentile_dict


def per_axis_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """
    Compute per-axis evaluation metrics.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        
    Returns:
        metrics: Dictionary of per-axis metrics
    """
    metrics = {}
    
    for axis, axis_name in enumerate(['x', 'y']):
        pred_axis = predictions[:, axis]
        target_axis = targets[:, axis]
        
        metrics[f'mse_{axis_name}'] = mean_squared_error(pred_axis, target_axis)
        metrics[f'rmse_{axis_name}'] = root_mean_squared_error(pred_axis, target_axis)
        metrics[f'mae_{axis_name}'] = mean_absolute_error(pred_axis, target_axis)
        metrics[f'r2_{axis_name}'] = r2_score(pred_axis, target_axis)
        
        correlation, p_value = pearson_correlation(pred_axis, target_axis)
        metrics[f'correlation_{axis_name}'] = correlation
        metrics[f'correlation_p_value_{axis_name}'] = p_value
    
    return metrics


def robotic_specific_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    physical_scale: float = 1.0
) -> Dict[str, float]:
    """
    Compute robotics-specific evaluation metrics.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        physical_scale: Scale factor to convert to physical units (e.g., meters)
        
    Returns:
        metrics: Dictionary of robotics-specific metrics
    """
    # Scale to physical units
    pred_physical = predictions * physical_scale
    target_physical = targets * physical_scale
    
    # Task success rate (assuming task succeeds if error < 1mm)
    task_success_threshold = 0.001  # 1mm in meters
    task_success_rate = accuracy_within_threshold(
        pred_physical, target_physical, task_success_threshold
    )
    
    # Precision requirements for different thresholds
    precision_thresholds = [0.0001, 0.0005, 0.001, 0.005, 0.01]  # In meters
    precision_metrics = {}
    for threshold in precision_thresholds:
        accuracy = accuracy_within_threshold(pred_physical, target_physical, threshold)
        precision_metrics[f'precision_{int(threshold*1000)}mm'] = accuracy
    
    # Movement efficiency (how much extra movement is predicted)
    pred_distances = np.linalg.norm(pred_physical, axis=1)
    target_distances = np.linalg.norm(target_physical, axis=1)
    movement_efficiency = np.mean(target_distances / (pred_distances + 1e-8))
    
    metrics = {
        'task_success_rate_1mm': task_success_rate,
        'movement_efficiency': movement_efficiency,
        **precision_metrics
    }
    
    return metrics


def convergence_analysis(
    predictions: np.ndarray,
    targets: np.ndarray,
    convergence_threshold: float = 0.01
) -> Dict[str, Any]:
    """
    Analyze convergence properties of the policy.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        convergence_threshold: Threshold to consider as "converged"
        
    Returns:
        analysis: Dictionary with convergence analysis
    """
    errors = np.linalg.norm(predictions - targets, axis=1)
    
    # Convergence rate
    converged_samples = errors <= convergence_threshold
    convergence_rate = np.mean(converged_samples)
    
    # Expected number of steps to convergence (geometric distribution assumption)
    if convergence_rate > 0:
        expected_steps_to_convergence = 1.0 / convergence_rate
    else:
        expected_steps_to_convergence = float('inf')
    
    # Stability analysis (how consistent are the predictions)
    prediction_magnitudes = np.linalg.norm(predictions, axis=1)
    stability_metric = np.std(prediction_magnitudes) / (np.mean(prediction_magnitudes) + 1e-8)
    
    return {
        'convergence_rate': convergence_rate,
        'expected_steps_to_convergence': expected_steps_to_convergence,
        'stability_metric': stability_metric,
        'convergence_threshold': convergence_threshold
    }


def comprehensive_evaluation(
    predictions: np.ndarray,
    targets: np.ndarray,
    physical_scale: float = 1.0
) -> Dict[str, Any]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        predictions: Predicted actions [N, 2]
        targets: Target actions [N, 2]
        physical_scale: Scale factor for physical units
        
    Returns:
        metrics: Dictionary of all evaluation metrics
    """
    metrics = {}
    
    # Basic regression metrics
    metrics['mse'] = mean_squared_error(predictions, targets)
    metrics['rmse'] = root_mean_squared_error(predictions, targets)
    metrics['mae'] = mean_absolute_error(predictions, targets)
    metrics['mape'] = mean_absolute_percentage_error(predictions, targets)
    metrics['r2'] = r2_score(predictions, targets)
    
    # Correlation
    correlation, p_value = pearson_correlation(predictions, targets)
    metrics['correlation'] = correlation
    metrics['correlation_p_value'] = p_value
    
    # Error magnitude statistics
    error_magnitudes = np.linalg.norm(predictions - targets, axis=1)
    metrics['mean_error_magnitude'] = np.mean(error_magnitudes)
    metrics['std_error_magnitude'] = np.std(error_magnitudes)
    metrics['max_error_magnitude'] = np.max(error_magnitudes)
    metrics['min_error_magnitude'] = np.min(error_magnitudes)
    
    # Angular error statistics
    angular_errors = angular_error(predictions, targets)
    metrics['mean_angular_error'] = np.mean(angular_errors)
    metrics['std_angular_error'] = np.std(angular_errors)
    metrics['median_angular_error'] = np.median(angular_errors)
    
    # Accuracy metrics
    accuracy_thresholds = [0.1, 0.2, 0.5, 1.0]
    for threshold in accuracy_thresholds:
        metrics[f'accuracy_{threshold}'] = accuracy_within_threshold(
            predictions, targets, threshold
        )
    
    # Directional accuracy
    directional_thresholds = [15, 30, 45, 90]
    for threshold in directional_thresholds:
        metrics[f'directional_accuracy_{threshold}deg'] = directional_accuracy(
            predictions, targets, threshold
        )
    
    # Percentile errors
    metrics.update(percentile_errors(predictions, targets))
    
    # Per-axis metrics
    metrics.update(per_axis_metrics(predictions, targets))
    
    # Magnitude error statistics
    metrics.update(magnitude_error_statistics(predictions, targets))
    
    # Robotics-specific metrics
    metrics.update(robotic_specific_metrics(predictions, targets, physical_scale))
    
    # Convergence analysis
    metrics.update(convergence_analysis(predictions, targets))
    
    return metrics


if __name__ == "__main__":
    # Test metrics with dummy data
    print("Testing evaluation metrics...")
    
    # Generate dummy data
    np.random.seed(42)
    n_samples = 1000
    targets = np.random.randn(n_samples, 2) * 0.5
    predictions = targets + np.random.randn(n_samples, 2) * 0.1
    
    # Compute metrics
    metrics = comprehensive_evaluation(predictions, targets)
    
    # Print some key metrics
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"Mean Angular Error: {metrics['mean_angular_error']:.2f}°")
    print(f"Accuracy within 0.2: {metrics['accuracy_0.2']:.3f}")
    print(f"Directional Accuracy (45°): {metrics['directional_accuracy_45deg']:.3f}")
    print(f"Task Success Rate (1mm): {metrics['task_success_rate_1mm']:.3f}")
    
    print("Metrics computation successful!")
