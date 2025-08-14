"""
Configuration management for Visual Servoing Policy.

This module provides utilities for loading and managing configuration
parameters for training and evaluation.
"""

import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for the model architecture."""
    dinov2_model: str = "facebook/dinov2-base"
    mlp_hidden_dims: list = field(default_factory=lambda: [512, 256])
    dropout: float = 0.1
    activation: str = "relu"


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    image_size: tuple = field(default_factory=lambda: (224, 224))
    normalize_actions: bool = True
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    
    # Dataset paths
    train_data_dir: str = ""
    train_labels_file: str = ""
    val_data_dir: str = ""
    val_labels_file: str = ""
    test_data_dir: str = ""
    test_labels_file: str = ""
    
    # Augmentation settings
    augment_train: bool = True
    color_jitter_strength: float = 0.2
    rotation_degrees: float = 5.0
    horizontal_flip_prob: float = 0.3
    gaussian_blur_prob: float = 0.5


@dataclass
class TrainingConfig:
    """Configuration for training parameters."""
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    
    # Optimizer settings
    optimizer: str = "adamw"  # adamw, adam, sgd
    
    # Scheduler settings
    scheduler: Dict[str, Any] = field(default_factory=lambda: {
        "name": "cosine",  # cosine, step, plateau, none
        "min_lr": 1e-6,
        "step_size": 30,
        "gamma": 0.1,
        "patience": 10,
        "factor": 0.5
    })
    
    # Loss function
    loss_function: str = "mse"  # mse, l1, huber
    huber_delta: float = 1.0


@dataclass
class LoggingConfig:
    """Configuration for logging and checkpointing."""
    log_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"
    save_freq: int = 10
    log_freq: int = 10
    
    # Experiment tracking
    use_wandb: bool = False
    project_name: str = "visual-servoing"
    experiment_name: Optional[str] = None
    wandb_tags: list = field(default_factory=list)


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    # Device and reproducibility
    device: str = "auto"  # auto, cpu, cuda
    seed: int = 42
    
    # Evaluation
    eval_batch_size: int = 64
    save_predictions: bool = True
    visualize_results: bool = True


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        config: Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config: Dict[str, Any], save_path: str):
    """
    Save configuration to a YAML file.
    
    Args:
        config: Configuration dictionary to save
        save_path: Path where to save the configuration
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries.
    
    Args:
        base_config: Base configuration
        override_config: Override configuration
        
    Returns:
        merged_config: Merged configuration dictionary
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def create_experiment_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None
) -> ExperimentConfig:
    """
    Create an experiment configuration.
    
    Args:
        config_path: Path to configuration file (optional)
        overrides: Configuration overrides (optional)
        
    Returns:
        config: Complete experiment configuration
    """
    # Start with default configuration
    config_dict = {}
    
    # Load from file if provided
    if config_path and os.path.exists(config_path):
        config_dict = load_config(config_path)
    
    # Apply overrides if provided
    if overrides:
        config_dict = merge_configs(config_dict, overrides)
    
    # Create structured configuration
    config = ExperimentConfig()
    
    # Update model config
    if 'model' in config_dict:
        model_dict = config_dict['model']
        config.model.dinov2_model = model_dict.get('dinov2_model', config.model.dinov2_model)
        config.model.mlp_hidden_dims = model_dict.get('mlp_hidden_dims', config.model.mlp_hidden_dims)
        config.model.dropout = model_dict.get('dropout', config.model.dropout)
        config.model.activation = model_dict.get('activation', config.model.activation)
    
    # Update data config
    if 'data' in config_dict:
        data_dict = config_dict['data']
        config.data.image_size = tuple(data_dict.get('image_size', config.data.image_size))
        config.data.normalize_actions = data_dict.get('normalize_actions', config.data.normalize_actions)
        config.data.batch_size = data_dict.get('batch_size', config.data.batch_size)
        config.data.num_workers = data_dict.get('num_workers', config.data.num_workers)
        config.data.pin_memory = data_dict.get('pin_memory', config.data.pin_memory)
        
        # Dataset paths
        config.data.train_data_dir = data_dict.get('train_data_dir', config.data.train_data_dir)
        config.data.train_labels_file = data_dict.get('train_labels_file', config.data.train_labels_file)
        config.data.val_data_dir = data_dict.get('val_data_dir', config.data.val_data_dir)
        config.data.val_labels_file = data_dict.get('val_labels_file', config.data.val_labels_file)
        config.data.test_data_dir = data_dict.get('test_data_dir', config.data.test_data_dir)
        config.data.test_labels_file = data_dict.get('test_labels_file', config.data.test_labels_file)
        
        # Augmentation
        config.data.augment_train = data_dict.get('augment_train', config.data.augment_train)
        config.data.color_jitter_strength = data_dict.get('color_jitter_strength', config.data.color_jitter_strength)
        config.data.rotation_degrees = data_dict.get('rotation_degrees', config.data.rotation_degrees)
        config.data.horizontal_flip_prob = data_dict.get('horizontal_flip_prob', config.data.horizontal_flip_prob)
        config.data.gaussian_blur_prob = data_dict.get('gaussian_blur_prob', config.data.gaussian_blur_prob)
    
    # Update training config
    if 'training' in config_dict:
        training_dict = config_dict['training']
        config.training.num_epochs = training_dict.get('num_epochs', config.training.num_epochs)
        config.training.learning_rate = training_dict.get('learning_rate', config.training.learning_rate)
        config.training.weight_decay = training_dict.get('weight_decay', config.training.weight_decay)
        config.training.grad_clip = training_dict.get('grad_clip', config.training.grad_clip)
        config.training.optimizer = training_dict.get('optimizer', config.training.optimizer)
        config.training.loss_function = training_dict.get('loss_function', config.training.loss_function)
        config.training.huber_delta = training_dict.get('huber_delta', config.training.huber_delta)
        
        if 'scheduler' in training_dict:
            config.training.scheduler.update(training_dict['scheduler'])
    
    # Update logging config
    if 'logging' in config_dict:
        logging_dict = config_dict['logging']
        config.logging.log_dir = logging_dict.get('log_dir', config.logging.log_dir)
        config.logging.checkpoint_dir = logging_dict.get('checkpoint_dir', config.logging.checkpoint_dir)
        config.logging.save_freq = logging_dict.get('save_freq', config.logging.save_freq)
        config.logging.log_freq = logging_dict.get('log_freq', config.logging.log_freq)
        config.logging.use_wandb = logging_dict.get('use_wandb', config.logging.use_wandb)
        config.logging.project_name = logging_dict.get('project_name', config.logging.project_name)
        config.logging.experiment_name = logging_dict.get('experiment_name', config.logging.experiment_name)
        config.logging.wandb_tags = logging_dict.get('wandb_tags', config.logging.wandb_tags)
    
    # Update general config
    config.device = config_dict.get('device', config.device)
    config.seed = config_dict.get('seed', config.seed)
    config.eval_batch_size = config_dict.get('eval_batch_size', config.eval_batch_size)
    config.save_predictions = config_dict.get('save_predictions', config.save_predictions)
    config.visualize_results = config_dict.get('visualize_results', config.visualize_results)
    
    return config


def config_to_dict(config: ExperimentConfig) -> Dict[str, Any]:
    """
    Convert ExperimentConfig to dictionary.
    
    Args:
        config: Experiment configuration
        
    Returns:
        config_dict: Configuration as dictionary
    """
    return {
        'model': {
            'dinov2_model': config.model.dinov2_model,
            'mlp_hidden_dims': config.model.mlp_hidden_dims,
            'dropout': config.model.dropout,
            'activation': config.model.activation
        },
        'data': {
            'image_size': list(config.data.image_size),
            'normalize_actions': config.data.normalize_actions,
            'batch_size': config.data.batch_size,
            'num_workers': config.data.num_workers,
            'pin_memory': config.data.pin_memory,
            'train_data_dir': config.data.train_data_dir,
            'train_labels_file': config.data.train_labels_file,
            'val_data_dir': config.data.val_data_dir,
            'val_labels_file': config.data.val_labels_file,
            'test_data_dir': config.data.test_data_dir,
            'test_labels_file': config.data.test_labels_file,
            'augment_train': config.data.augment_train,
            'color_jitter_strength': config.data.color_jitter_strength,
            'rotation_degrees': config.data.rotation_degrees,
            'horizontal_flip_prob': config.data.horizontal_flip_prob,
            'gaussian_blur_prob': config.data.gaussian_blur_prob
        },
        'training': {
            'num_epochs': config.training.num_epochs,
            'learning_rate': config.training.learning_rate,
            'weight_decay': config.training.weight_decay,
            'grad_clip': config.training.grad_clip,
            'optimizer': config.training.optimizer,
            'scheduler': config.training.scheduler,
            'loss_function': config.training.loss_function,
            'huber_delta': config.training.huber_delta
        },
        'logging': {
            'log_dir': config.logging.log_dir,
            'checkpoint_dir': config.logging.checkpoint_dir,
            'save_freq': config.logging.save_freq,
            'log_freq': config.logging.log_freq,
            'use_wandb': config.logging.use_wandb,
            'project_name': config.logging.project_name,
            'experiment_name': config.logging.experiment_name,
            'wandb_tags': config.logging.wandb_tags
        },
        'device': config.device,
        'seed': config.seed,
        'eval_batch_size': config.eval_batch_size,
        'save_predictions': config.save_predictions,
        'visualize_results': config.visualize_results
    }


if __name__ == "__main__":
    # Test configuration creation
    config = create_experiment_config()
    print("Default configuration created successfully!")
    
    # Convert to dict and save
    config_dict = config_to_dict(config)
    save_config(config_dict, 'test_config.yaml')
    print("Configuration saved to test_config.yaml")
    
    # Load back and verify
    loaded_config = load_config('test_config.yaml')
    print("Configuration loaded successfully!")
    
    # Clean up
    os.remove('test_config.yaml')