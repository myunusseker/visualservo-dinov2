"""
Data handling for Visual Servoing Policy training.

This module provides dataset classes and data loading utilities for training
the visual servoing policy with image-action pairs.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import cv2


class VisualServoingDataset(Dataset):
    """
    Dataset for visual servoing policy training.
    
    Loads camera images and corresponding corrective actions for training
    a visual servoing policy.
    """
    
    def __init__(
        self,
        data_dir: str,
        labels_file: str,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[transforms.Compose] = None,
        augment: bool = True,
        normalize_actions: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Directory containing images
            labels_file: CSV file with image paths and actions
            image_size: Target image size (H, W)
            transform: Custom transforms to apply
            augment: Whether to apply data augmentation
            normalize_actions: Whether to normalize actions to [-1, 1]
        """
        self.data_dir = data_dir
        self.image_size = image_size
        self.normalize_actions = normalize_actions
        
        # Load labels
        self.labels_df = pd.read_csv(labels_file)
        self._validate_labels()
        
        # Pre-validate all samples to filter out corrupted ones
        print(f"Validating {len(self.labels_df)} samples from {labels_file}...")
        self._validate_all_samples()
        
        print(f"Dataset initialized with {len(self.valid_indices)} valid samples (out of {len(self.labels_df)})")
        print(f"Data directory: {data_dir}")
        print(f"Sample image paths: {self.labels_df.iloc[self.valid_indices[:3]]['image_path'].tolist()}")
        
        # Compute action statistics for normalization using only valid samples
        if self.normalize_actions:
            valid_df = self.labels_df.iloc[self.valid_indices]
            self.action_mean = valid_df[['delta_x', 'delta_y']].mean().values.astype(np.float32)
            self.action_std = valid_df[['delta_x', 'delta_y']].std().values.astype(np.float32)
        
        # Set up transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transforms(augment)
    
    def _validate_all_samples(self):
        """Pre-validate all samples to ensure they can be loaded."""
        self.valid_indices = []
        
        for idx in range(len(self.labels_df)):
            try:
                row = self.labels_df.iloc[idx]
                image_path = os.path.join(self.data_dir, row['image_path'])
                
                # Check if file exists and can be opened
                if os.path.exists(image_path):
                    # Try to open the image to make sure it's not corrupted
                    with Image.open(image_path) as img:
                        img.verify()  # This will raise an exception if corrupted
                    
                    # Check if action values are valid
                    if not pd.isna(row['delta_x']) and not pd.isna(row['delta_y']):
                        self.valid_indices.append(idx)
                    else:
                        print(f"Skipping sample {idx}: Invalid action values")
                else:
                    print(f"Skipping sample {idx}: Image not found: {image_path}")
                    
            except Exception as e:
                print(f"Skipping sample {idx}: {e}")
        
        print(f"Validation complete: {len(self.valid_indices)}/{len(self.labels_df)} samples are valid")
    
    def _validate_labels(self):
        """Validate the labels DataFrame."""
        required_columns = ['image_path', 'delta_x', 'delta_y']
        for col in required_columns:
            if col not in self.labels_df.columns:
                raise ValueError(f"Labels file must contain column: {col}")
        
        # Check for missing values
        if self.labels_df.isnull().any().any():
            raise ValueError("Labels file contains missing values")
    
    def _get_default_transforms(self, augment: bool) -> transforms.Compose:
        """Get default image transforms."""
        transform_list = [
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
        ]
        
        if augment:
            # Add data augmentation
            augment_transforms = [
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomRotation(degrees=5),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ]
            # Insert augmentations before ToTensor
            transform_list = transform_list[:2] + augment_transforms + transform_list[2:]
        
        # Normalize for DINOv2 (ImageNet stats)
        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )
        
        return transforms.Compose(transform_list)
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single data sample.
        
        Args:
            idx: Sample index
            
        Returns:
            image: Preprocessed image tensor [C, H, W]
            action: Action tensor [2] (Δx, Δy)
        """
        # Map the requested idx to a valid sample index
        if idx >= len(self.valid_indices):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.valid_indices)}")
        
        actual_idx = self.valid_indices[idx]
        row = self.labels_df.iloc[actual_idx]
        
        # Load image
        image_path = os.path.join(self.data_dir, row['image_path'])
        image = Image.open(image_path).convert('RGB')
        
        # Apply transforms
        image = self.transform(image)
        
        # Load action
        action = np.array([row['delta_x'], row['delta_y']], dtype=np.float32)
        
        # Normalize action if requested
        if self.normalize_actions:
            action = (action - self.action_mean) / (self.action_std + 1e-8)
        
        action = torch.from_numpy(action)
        
        return image, action
    
    def denormalize_action(self, normalized_action: torch.Tensor) -> torch.Tensor:
        """Convert normalized action back to original scale."""
        if not self.normalize_actions:
            return normalized_action
        
        device = normalized_action.device
        mean = torch.from_numpy(self.action_mean).to(device)
        std = torch.from_numpy(self.action_std).to(device)
        
        return normalized_action * std + mean


class VisualServoingDataModule:
    """Data module for managing train/val/test dataloaders."""
    
    def __init__(
        self,
        data_config: Dict[str, Any],
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True
    ):
        self.data_config = data_config
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self):
        """Set up train/val/test datasets."""
        def get_config_value(key, default=None):
            """Helper to get config value from either dict or object."""
            if hasattr(self.data_config, key):
                return getattr(self.data_config, key)
            elif isinstance(self.data_config, dict) and key in self.data_config:
                return self.data_config[key]
            else:
                return default
        
        # Training dataset - handle both dict and object config
        train_data_dir = get_config_value('train_data_dir')
        train_labels_file = get_config_value('train_labels_file')
        
        if train_data_dir and train_labels_file:
            self.train_dataset = VisualServoingDataset(
                data_dir=train_data_dir,
                labels_file=train_labels_file,
                image_size=get_config_value('image_size', (224, 224)),
                augment=get_config_value('augment_train', True),
                normalize_actions=get_config_value('normalize_actions', True)
            )
        elif 'train' in self.data_config:
            # Handle nested structure (fallback)
            train_config = self.data_config['train']
            self.train_dataset = VisualServoingDataset(
                data_dir=train_config['data_dir'],
                labels_file=train_config['labels_file'],
                image_size=get_config_value('image_size', (224, 224)),
                augment=train_config.get('augment', True),
                normalize_actions=get_config_value('normalize_actions', True)
            )

        # Validation dataset
        val_data_dir = get_config_value('val_data_dir')
        val_labels_file = get_config_value('val_labels_file')
        
        if val_data_dir and val_labels_file:
            self.val_dataset = VisualServoingDataset(
                data_dir=val_data_dir,
                labels_file=val_labels_file,
                image_size=get_config_value('image_size', (224, 224)),
                augment=False,  # No augmentation for validation
                normalize_actions=get_config_value('normalize_actions', True)
            )
        elif 'val' in self.data_config:
            # Handle nested structure (fallback)
            val_config = self.data_config['val']
            self.val_dataset = VisualServoingDataset(
                data_dir=val_config['data_dir'],
                labels_file=val_config['labels_file'],
                image_size=get_config_value('image_size', (224, 224)),
                augment=False,  # No augmentation for validation
                normalize_actions=get_config_value('normalize_actions', True)
            )
        
        # Test dataset
        test_data_dir = get_config_value('test_data_dir')
        test_labels_file = get_config_value('test_labels_file')
        
        if test_data_dir and test_labels_file:
            self.test_dataset = VisualServoingDataset(
                data_dir=test_data_dir,
                labels_file=test_labels_file,
                image_size=get_config_value('image_size', (224, 224)),
                augment=False,  # No augmentation for testing
                normalize_actions=get_config_value('normalize_actions', True)
            )
        elif 'test' in self.data_config:
            # Handle nested structure (fallback)
            test_config = self.data_config['test']
            self.test_dataset = VisualServoingDataset(
                data_dir=test_config['data_dir'],
                labels_file=test_config['labels_file'],
                image_size=get_config_value('image_size', (224, 224)),
                augment=False,  # No augmentation for testing
                normalize_actions=get_config_value('normalize_actions', True)
            )
    
    def train_dataloader(self) -> DataLoader:
        """Get training dataloader."""
        if self.train_dataset is None:
            raise ValueError("Train dataset not set up. Call setup() first.")
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True  # Use drop_last for consistent batch sizes
        )
    
    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader."""
        if self.val_dataset is None:
            raise ValueError("Validation dataset not set up. Call setup() first.")
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )
    
    def test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        if self.test_dataset is None:
            raise ValueError("Test dataset not set up. Call setup() first.")
        
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )


def create_data_module(config: Dict[str, Any]) -> VisualServoingDataModule:
    """
    Factory function to create a data module.
    
    Args:
        config: Data configuration dictionary
        
    Returns:
        data_module: Configured VisualServoingDataModule
    """
    data_config = config['data']
    return VisualServoingDataModule(
        data_config=data_config,
        batch_size=data_config.get('batch_size', 32),
        num_workers=data_config.get('num_workers', 4),
        pin_memory=data_config.get('pin_memory', True)
    )


if __name__ == "__main__":
    # Test dataset creation
    import tempfile
    
    # Create dummy data for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create dummy CSV
        dummy_data = {
            'image_path': ['img1.jpg', 'img2.jpg', 'img3.jpg'],
            'delta_x': [0.1, -0.2, 0.3],
            'delta_y': [-0.1, 0.15, -0.25]
        }
        labels_file = os.path.join(temp_dir, 'labels.csv')
        pd.DataFrame(dummy_data).to_csv(labels_file, index=False)
        
        # Create dummy images
        for img_name in dummy_data['image_path']:
            img_path = os.path.join(temp_dir, img_name)
            dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            cv2.imwrite(img_path, dummy_img)
        
        # Test dataset
        dataset = VisualServoingDataset(
            data_dir=temp_dir,
            labels_file=labels_file
        )
        
        print(f"Dataset size: {len(dataset)}")
        
        # Test sample
        image, action = dataset[0]
        print(f"Image shape: {image.shape}")
        print(f"Action shape: {action.shape}")
        print(f"Action values: {action}")