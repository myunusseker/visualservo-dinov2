#!/usr/bin/env python3
"""
Main training script for Visual Servoing Policy.

This script trains a visual servoing policy using DINOv2 backbone
and MLP regression head for predicting corrective actions.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/experiment1.yaml --device cuda:0
"""

import argparse
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from pathlib import Path

from src.config import load_config, create_experiment_config, config_to_dict, save_config
from src.models import create_model
from src.data import create_data_module
from src.trainer import create_trainer


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def setup_device(device_config: str) -> torch.device:
    """Setup computation device."""
    if device_config == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_config)
    
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")
    
    return device


def validate_config(config):
    """Validate configuration parameters."""
    # Check required data paths
    required_paths = [
        ('data.train_data_dir', config.data.train_data_dir),
        ('data.train_labels_file', config.data.train_labels_file),
        ('data.val_data_dir', config.data.val_data_dir),
        ('data.val_labels_file', config.data.val_labels_file)
    ]
    
    for path_name, path_value in required_paths:
        if not path_value:
            raise ValueError(f"Required configuration parameter '{path_name}' is empty")
        
        if not os.path.exists(path_value):
            raise FileNotFoundError(f"Path specified in '{path_name}' does not exist: {path_value}")
    
    # Validate model parameters
    if config.model.dinov2_model not in [
        "facebook/dinov2-small", "facebook/dinov2-base", "facebook/dinov2-large"
    ]:
        print(f"Warning: Unusual DINOv2 model specified: {config.model.dinov2_model}")
    
    # Validate training parameters
    if config.training.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    
    if config.training.num_epochs <= 0:
        raise ValueError("Number of epochs must be positive")
    
    print("Configuration validation passed ✓")


def main():
    parser = argparse.ArgumentParser(description="Train Visual Servoing Policy")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (auto, cpu, cuda, cuda:0, etc.)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Name for the experiment (for logging)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test configuration without training"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    
    # Create experiment configuration
    overrides = {}
    
    if args.device:
        overrides['device'] = args.device
    
    if args.experiment_name:
        overrides['logging'] = {'experiment_name': args.experiment_name}
    
    if args.seed is not None:
        overrides['seed'] = args.seed
    
    if args.wandb:
        if 'logging' not in overrides:
            overrides['logging'] = {}
        overrides['logging']['use_wandb'] = True
    
    config = create_experiment_config(args.config, overrides)
    
    # Validate configuration
    validate_config(config)
    
    # Set up reproducibility
    set_seed(config.seed)
    
    # Set up device
    device = setup_device(config.device)
    
    # Create output directories
    os.makedirs(config.logging.log_dir, exist_ok=True)
    os.makedirs(config.logging.checkpoint_dir, exist_ok=True)
    
    # Save configuration
    config_save_path = os.path.join(config.logging.log_dir, "config.yaml")
    save_config(config_to_dict(config), config_save_path)
    print(f"Configuration saved to: {config_save_path}")
    
    # Print configuration summary
    print("\n" + "="*50)
    print("EXPERIMENT CONFIGURATION")
    print("="*50)
    print(f"Model: {config.model.dinov2_model}")
    print(f"MLP Hidden Dims: {config.model.mlp_hidden_dims}")
    print(f"Image Size: {config.data.image_size}")
    print(f"Batch Size: {config.data.batch_size}")
    print(f"Learning Rate: {config.training.learning_rate}")
    print(f"Optimizer: {config.training.optimizer}")
    print(f"Epochs: {config.training.num_epochs}")
    print(f"Device: {device}")
    print(f"Seed: {config.seed}")
    if config.logging.use_wandb:
        print(f"W&B Project: {config.logging.project_name}")
        if config.logging.experiment_name:
            print(f"Experiment: {config.logging.experiment_name}")
    print("="*50 + "\n")
    
    if args.dry_run:
        print("Dry run completed successfully!")
        return
    
    # Create model
    print("Creating model...")
    model_config = config_to_dict(config)['model']
    model = create_model(model_config)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model created successfully!")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")
    
    # Create data module
    print("Setting up data...")
    data_config = config_to_dict(config)
    data_module = create_data_module(data_config)
    data_module.setup()
    
    # Print data info
    train_size = len(data_module.train_dataset) if data_module.train_dataset else 0
    val_size = len(data_module.val_dataset) if data_module.val_dataset else 0
    
    print(f"Data setup complete!")
    print(f"Training samples: {train_size:,}")
    print(f"Validation samples: {val_size:,}")
    
    # Create trainer
    print("Creating trainer...")
    trainer_config = config_to_dict(config)
    trainer = create_trainer(model, data_module, trainer_config)
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming training from: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    print("\nStarting training...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        # Save current state
        trainer.save_checkpoint(trainer.current_epoch, is_best=False)
        print("Checkpoint saved before exit")
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        # Save current state
        trainer.save_checkpoint(trainer.current_epoch, is_best=False)
        print("Emergency checkpoint saved")
        raise
    
    print("Training completed successfully!")
    print(f"Best model saved at: {os.path.join(config.logging.checkpoint_dir, 'best_model.pth')}")


if __name__ == "__main__":
    main()