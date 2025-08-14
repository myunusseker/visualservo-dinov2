"""
Utility script for creating dataset from raw data.

This script helps convert raw robot data into the format required
for training the visual servoing policy.

Expected CSV format:
- image_path: Relative path to image file
- delta_x: X-axis corrective action
- delta_y: Y-axis corrective action

Usage:
    python utils/create_dataset.py --input_dir /path/to/raw/data --output_dir /path/to/processed/data
"""

import argparse
import os
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, List, Dict, Any
import json
from tqdm import tqdm


def load_raw_data(input_dir: str) -> pd.DataFrame:
    """
    Load raw data from input directory.
    
    This function should be adapted based on your specific data format.
    
    Args:
        input_dir: Directory containing raw data files
        
    Returns:
        df: DataFrame with columns [image_path, delta_x, delta_y]
    """
    # Example implementation - adapt to your data format
    data_files = []
    
    # Look for CSV files in input directory
    for csv_file in Path(input_dir).glob("*.csv"):
        print(f"Found data file: {csv_file}")
        df = pd.read_csv(csv_file)
        data_files.append(df)
    
    if not data_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")
    
    # Combine all data files
    combined_df = pd.concat(data_files, ignore_index=True)
    
    # Validate required columns
    required_columns = ['image_path', 'delta_x', 'delta_y']
    missing_columns = [col for col in required_columns if col not in combined_df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    return combined_df


def validate_images(df: pd.DataFrame, base_dir: str) -> pd.DataFrame:
    """
    Validate that all images exist and are readable.
    
    Args:
        df: DataFrame with image paths
        base_dir: Base directory for image paths
        
    Returns:
        valid_df: DataFrame with only valid image entries
    """
    valid_indices = []
    
    print("Validating images...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        image_path = os.path.join(base_dir, row['image_path'])
        
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue
        
        # Try to load image
        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"Warning: Cannot read image: {image_path}")
                continue
            
            # Check image dimensions
            if len(image.shape) != 3 or image.shape[2] != 3:
                print(f"Warning: Invalid image format: {image_path}")
                continue
            
            valid_indices.append(idx)
            
        except Exception as e:
            print(f"Warning: Error loading image {image_path}: {e}")
            continue
    
    valid_df = df.iloc[valid_indices].reset_index(drop=True)
    
    print(f"Validated {len(valid_df)}/{len(df)} images")
    return valid_df


def analyze_data_distribution(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze the distribution of actions in the dataset.
    
    Args:
        df: DataFrame with action data
        
    Returns:
        analysis: Dictionary with distribution statistics
    """
    analysis = {
        'total_samples': len(df),
        'action_stats': {
            'delta_x': {
                'mean': df['delta_x'].mean(),
                'std': df['delta_x'].std(),
                'min': df['delta_x'].min(),
                'max': df['delta_x'].max(),
                'median': df['delta_x'].median()
            },
            'delta_y': {
                'mean': df['delta_y'].mean(),
                'std': df['delta_y'].std(),
                'min': df['delta_y'].min(),
                'max': df['delta_y'].max(),
                'median': df['delta_y'].median()
            }
        }
    }
    
    # Action magnitude statistics
    action_magnitude = np.sqrt(df['delta_x']**2 + df['delta_y']**2)
    analysis['action_magnitude'] = {
        'mean': action_magnitude.mean(),
        'std': action_magnitude.std(),
        'min': action_magnitude.min(),
        'max': action_magnitude.max(),
        'median': action_magnitude.median()
    }
    
    return analysis


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        df: Full dataset
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        random_seed: Random seed for reproducibility
        
    Returns:
        train_df, val_df, test_df: Split datasets
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"
    
    # Shuffle dataset
    df_shuffled = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    n_total = len(df_shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_df = df_shuffled[:n_train]
    val_df = df_shuffled[n_train:n_train + n_val]
    test_df = df_shuffled[n_train + n_val:]
    
    return train_df, val_df, test_df


def save_dataset_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str,
    analysis: Dict[str, Any]
):
    """
    Save dataset splits and analysis to output directory.
    
    Args:
        train_df: Training split
        val_df: Validation split
        test_df: Test split
        output_dir: Output directory
        analysis: Dataset analysis
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save splits
    train_df.to_csv(os.path.join(output_dir, 'train_labels.csv'), index=False)
    val_df.to_csv(os.path.join(output_dir, 'val_labels.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'test_labels.csv'), index=False)
    
    # Save analysis
    with open(os.path.join(output_dir, 'dataset_analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    
    # Create summary
    summary = {
        'total_samples': len(train_df) + len(val_df) + len(test_df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'train_ratio': len(train_df) / (len(train_df) + len(val_df) + len(test_df)),
        'val_ratio': len(val_df) / (len(train_df) + len(val_df) + len(test_df)),
        'test_ratio': len(test_df) / (len(train_df) + len(val_df) + len(test_df))
    }
    
    with open(os.path.join(output_dir, 'dataset_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Dataset splits saved to: {output_dir}")
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")


def create_config_template(output_dir: str, base_data_dir: str):
    """
    Create a configuration template for the processed dataset.
    
    Args:
        output_dir: Directory where dataset was saved
        base_data_dir: Base directory containing images
    """
    config_template = f"""# Configuration template for your dataset
# Copy this to configs/ directory and modify as needed

model:
  dinov2_model: "facebook/dinov2-base"
  mlp_hidden_dims: [512, 256]
  dropout: 0.1
  activation: "relu"

data:
  image_size: [224, 224]
  normalize_actions: true
  batch_size: 32
  num_workers: 4
  pin_memory: true
  
  # Update these paths to match your setup
  train_data_dir: "{base_data_dir}"
  train_labels_file: "{output_dir}/train_labels.csv"
  val_data_dir: "{base_data_dir}"
  val_labels_file: "{output_dir}/val_labels.csv"
  test_data_dir: "{base_data_dir}"
  test_labels_file: "{output_dir}/test_labels.csv"
  
  augment_train: true
  color_jitter_strength: 0.2
  rotation_degrees: 5.0
  horizontal_flip_prob: 0.3
  gaussian_blur_prob: 0.5

training:
  num_epochs: 100
  learning_rate: 1e-4
  weight_decay: 1e-5
  grad_clip: 1.0
  optimizer: "adamw"
  
  scheduler:
    name: "cosine"
    min_lr: 1e-6
  
  loss_function: "mse"

logging:
  log_dir: "logs"
  checkpoint_dir: "checkpoints"
  save_freq: 10
  log_freq: 10
  use_wandb: false
  project_name: "visual-servoing"

device: "auto"
seed: 42
eval_batch_size: 64
save_predictions: true
visualize_results: true
"""
    
    config_path = os.path.join(output_dir, 'config_template.yaml')
    with open(config_path, 'w') as f:
        f.write(config_template)
    
    print(f"Configuration template saved to: {config_path}")


def main():
    parser = argparse.ArgumentParser(description="Create dataset for visual servoing policy")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing raw data files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save processed dataset"
    )
    parser.add_argument(
        "--image_base_dir",
        type=str,
        default=None,
        help="Base directory for image paths (default: same as input_dir)"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Proportion of data for training"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Proportion of data for validation"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="Proportion of data for testing"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset splitting"
    )
    parser.add_argument(
        "--skip_validation",
        action="store_true",
        help="Skip image validation (faster but less safe)"
    )
    
    args = parser.parse_args()
    
    # Set default image base directory
    if args.image_base_dir is None:
        args.image_base_dir = args.input_dir
    
    print("Creating dataset for visual servoing policy...")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Image base directory: {args.image_base_dir}")
    
    # Load raw data
    print("\nLoading raw data...")
    df = load_raw_data(args.input_dir)
    print(f"Loaded {len(df)} samples")
    
    # Validate images
    if not args.skip_validation:
        df = validate_images(df, args.image_base_dir)
    
    if len(df) == 0:
        print("No valid samples found!")
        return
    
    # Analyze data distribution
    print("\nAnalyzing data distribution...")
    analysis = analyze_data_distribution(df)
    
    print(f"Total samples: {analysis['total_samples']}")
    print(f"Action X - Mean: {analysis['action_stats']['delta_x']['mean']:.4f}, "
          f"Std: {analysis['action_stats']['delta_x']['std']:.4f}")
    print(f"Action Y - Mean: {analysis['action_stats']['delta_y']['mean']:.4f}, "
          f"Std: {analysis['action_stats']['delta_y']['std']:.4f}")
    print(f"Action Magnitude - Mean: {analysis['action_magnitude']['mean']:.4f}, "
          f"Std: {analysis['action_magnitude']['std']:.4f}")
    
    # Split dataset
    print(f"\nSplitting dataset (train: {args.train_ratio}, val: {args.val_ratio}, test: {args.test_ratio})...")
    train_df, val_df, test_df = split_dataset(
        df, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )
    
    # Save dataset
    save_dataset_splits(train_df, val_df, test_df, args.output_dir, analysis)
    
    # Create configuration template
    create_config_template(args.output_dir, args.image_base_dir)
    
    print("\nDataset creation completed successfully!")
    print(f"Next steps:")
    print(f"1. Review the generated files in {args.output_dir}")
    print(f"2. Copy config_template.yaml to configs/ directory")
    print(f"3. Update the configuration file with your preferences")
    print(f"4. Start training with: python train.py --config configs/your_config.yaml")


if __name__ == "__main__":
    main()
