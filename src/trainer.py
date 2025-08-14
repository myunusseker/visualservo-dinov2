"""
Training module for Visual Servoing Policy.

This module provides the training loop, validation, and model management
for the visual servoing policy.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from tqdm import tqdm

# Try to import wandb, but make it optional
try:
    import wandb
    WANDB_AVAILABLE = True
except (ImportError, AttributeError) as e:
    WANDB_AVAILABLE = False
    wandb = None
    print(f"Warning: wandb not available ({e}), continuing without wandb support")

from .models import VisualServoingPolicy
from .data import VisualServoingDataModule


class VisualServoingTrainer:
    """
    Trainer class for visual servoing policy.
    
    Handles training loop, validation, checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: VisualServoingPolicy,
        data_module: VisualServoingDataModule,
        config: Dict[str, Any],
        device: Optional[torch.device] = None
    ):
        self.model = model
        self.data_module = data_module
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move model to device
        self.model.to(self.device)
        
        # Training configuration
        self.training_config = config.get('training', {})
        self.num_epochs = self.training_config.get('num_epochs', 100)
        self.learning_rate = self.training_config.get('learning_rate', 1e-4)
        self.weight_decay = self.training_config.get('weight_decay', 1e-5)
        self.grad_clip = self.training_config.get('grad_clip', 1.0)
        
        # Set up optimizer
        self.optimizer = self._create_optimizer()
        
        # Set up scheduler
        self.scheduler = self._create_scheduler()
        
        # Set up loss function
        self.criterion = self._create_loss_function()
        
        # Logging and checkpointing
        self.log_dir = config.get('log_dir', 'logs')
        self.checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')
        self.save_freq = config.get('save_freq', 10)
        self.log_freq = config.get('log_freq', 10)
        
        # Create directories
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Set up logging
        self.writer = SummaryWriter(self.log_dir)
        self.use_wandb = config.get('use_wandb', False)
        if self.use_wandb:
            self._init_wandb()
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer for training."""
        optimizer_name = self.training_config.get('optimizer', 'adamw')
        
        if optimizer_name.lower() == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999)
            )
        elif optimizer_name.lower() == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif optimizer_name.lower() == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler."""
        scheduler_config = self.training_config.get('scheduler', {})
        scheduler_name = scheduler_config.get('name', 'none')
        
        if scheduler_name.lower() == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.num_epochs,
                eta_min=scheduler_config.get('min_lr', 1e-6)
            )
        elif scheduler_name.lower() == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        elif scheduler_name.lower() == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=scheduler_config.get('patience', 10),
                factor=scheduler_config.get('factor', 0.5)
            )
        else:
            return None
    
    def _create_loss_function(self) -> nn.Module:
        """Create loss function for training."""
        loss_name = self.training_config.get('loss_function', 'mse')
        
        if loss_name.lower() == 'mse':
            return nn.MSELoss()
        elif loss_name.lower() == 'l1':
            return nn.L1Loss()
        elif loss_name.lower() == 'huber':
            return nn.HuberLoss(delta=self.training_config.get('huber_delta', 1.0))
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        if WANDB_AVAILABLE and wandb is not None:
            wandb.init(
                project=self.config.get('project_name', 'visual-servoing'),
                config=self.config,
                name=self.config.get('experiment_name', None)
            )
            wandb.watch(self.model)
        else:
            print("Warning: wandb not available, skipping wandb initialization")
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        train_loader = self.data_module.train_dataloader()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        
        for batch_idx, (images, actions) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            actions = actions.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predicted_actions = self.model(images)
            loss = self.criterion(predicted_actions, actions)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            # Log batch metrics
            if batch_idx % self.log_freq == 0:
                self._log_batch_metrics(loss.item(), epoch, batch_idx)
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate_epoch(self, epoch: int) -> float:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_predictions = []
        all_targets = []
        
        val_loader = self.data_module.val_dataloader()
        
        with torch.no_grad():
            for images, actions in tqdm(val_loader, desc='Validation'):
                # Move to device
                images = images.to(self.device)
                actions = actions.to(self.device)
                
                # Forward pass
                predicted_actions = self.model(images)
                loss = self.criterion(predicted_actions, actions)
                
                # Update metrics
                total_loss += loss.item()
                num_batches += 1
                
                # Store predictions for analysis
                all_predictions.append(predicted_actions.cpu())
                all_targets.append(actions.cpu())
        
        avg_loss = total_loss / num_batches
        
        # Compute additional metrics
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        metrics = self._compute_metrics(all_predictions, all_targets)
        
        # Log validation metrics
        self._log_validation_metrics(avg_loss, metrics, epoch)
        
        return avg_loss
    
    def _compute_metrics(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Compute evaluation metrics."""
        # Mean Absolute Error
        mae = torch.mean(torch.abs(predictions - targets)).item()
        
        # Root Mean Square Error
        rmse = torch.sqrt(torch.mean((predictions - targets) ** 2)).item()
        
        # Per-axis metrics
        mae_x = torch.mean(torch.abs(predictions[:, 0] - targets[:, 0])).item()
        mae_y = torch.mean(torch.abs(predictions[:, 1] - targets[:, 1])).item()
        
        rmse_x = torch.sqrt(torch.mean((predictions[:, 0] - targets[:, 0]) ** 2)).item()
        rmse_y = torch.sqrt(torch.mean((predictions[:, 1] - targets[:, 1]) ** 2)).item()
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mae_x': mae_x,
            'mae_y': mae_y,
            'rmse_x': rmse_x,
            'rmse_y': rmse_y
        }
    
    def _log_batch_metrics(self, loss: float, epoch: int, batch_idx: int):
        """Log batch-level metrics."""
        self.writer.add_scalar('train/batch_loss', loss, self.global_step)
        
        if self.use_wandb and WANDB_AVAILABLE and wandb is not None:
            wandb.log({
                'train/batch_loss': loss,
                'epoch': epoch,
                'batch': batch_idx
            }, step=self.global_step)
    
    def _log_validation_metrics(self, val_loss: float, metrics: Dict[str, float], epoch: int):
        """Log validation metrics."""
        self.writer.add_scalar('val/loss', val_loss, epoch)
        
        for metric_name, metric_value in metrics.items():
            self.writer.add_scalar(f'val/{metric_name}', metric_value, epoch)
        
        if self.use_wandb and WANDB_AVAILABLE and wandb is not None:
            log_dict = {'val/loss': val_loss, 'epoch': epoch}
            log_dict.update({f'val/{k}': v for k, v in metrics.items()})
            wandb.log(log_dict)
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch:03d}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation loss: {self.best_val_loss:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Run full training loop."""
        print(f"Starting training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        for epoch in range(self.current_epoch, self.num_epochs):
            start_time = time.time()
            
            # Training
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss = self.validate_epoch(epoch)
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Check if best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            # Save checkpoint
            if (epoch + 1) % self.save_freq == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            
            # Log epoch metrics
            epoch_time = time.time() - start_time
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1}/{self.num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Time: {epoch_time:.1f}s")
            
            self.writer.add_scalar('train/epoch_loss', train_loss, epoch)
            self.writer.add_scalar('train/learning_rate', current_lr, epoch)
            
            if self.use_wandb and WANDB_AVAILABLE and wandb is not None:
                wandb.log({
                    'train/epoch_loss': train_loss,
                    'train/learning_rate': current_lr,
                    'epoch_time': epoch_time,
                    'epoch': epoch
                })
            
            self.current_epoch = epoch + 1
        
        # Final save
        self.save_checkpoint(self.num_epochs - 1)
        
        print("Training completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        
        if self.use_wandb and WANDB_AVAILABLE and wandb is not None:
            wandb.finish()


def create_trainer(
    model: VisualServoingPolicy,
    data_module: VisualServoingDataModule,
    config: Dict[str, Any]
) -> VisualServoingTrainer:
    """
    Factory function to create a trainer.
    
    Args:
        model: Visual servoing policy model
        data_module: Data module for loading data
        config: Training configuration
        
    Returns:
        trainer: Configured VisualServoingTrainer
    """
    return VisualServoingTrainer(model, data_module, config)