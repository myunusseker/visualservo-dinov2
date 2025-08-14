"""
Visual Servoing Policy Model with DINOv2 Backbone

This module implements a visual servoing policy that uses a frozen DINOv2 model
as a feature extractor and an MLP regression head to predict corrective actions.
"""

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel
from typing import Tuple, Optional, List


class DINOv2FeatureExtractor(nn.Module):
    """
    Frozen DINOv2 feature extractor for visual servoing.
    
    Uses a pre-trained DINOv2 model to extract robust visual features
    from wrist camera images without requiring supervised labels.
    """
    
    def __init__(self, model_name: str = "facebook/dinov2-base"):
        super().__init__()
        self.model_name = model_name
        
        # Load pre-trained DINOv2 model and processor
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Set to evaluation mode
        self.model.eval()
        
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input images.
        
        Args:
            images: Batch of images [B, C, H, W]
            
        Returns:
            features: Extracted features [B, feature_dim]
        """
        with torch.no_grad():
            # DINOv2 expects normalized images
            outputs = self.model(pixel_values=images)
            # Use CLS token representation
            features = outputs.last_hidden_state[:, 0]  # [B, feature_dim]
            
        return features
    
    @property
    def feature_dim(self) -> int:
        """Get the dimension of extracted features."""
        if "base" in self.model_name:
            return 768
        elif "small" in self.model_name:
            return 384
        elif "large" in self.model_name:
            return 1024
        else:
            # Default to base model
            return 768


class MLPRegressionHead(nn.Module):
    """
    Multi-Layer Perceptron for action regression.
    
    Takes DINOv2 features as input and predicts 2D corrective actions.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [512, 256],
        output_dim: int = 2,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(activation),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "leaky_relu": nn.LeakyReLU(0.1),
            "elu": nn.ELU()
        }
        return activations.get(activation, nn.ReLU())
    
    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Predict actions from features.
        
        Args:
            features: Input features [B, feature_dim]
            
        Returns:
            actions: Predicted actions [B, 2] (Δx, Δy)
        """
        return self.mlp(features)


class VisualServoingPolicy(nn.Module):
    """
    Complete Visual Servoing Policy with DINOv2 backbone and MLP head.
    
    This model combines a frozen DINOv2 feature extractor with a trainable
    MLP regression head to predict corrective actions from camera images.
    """
    
    def __init__(
        self,
        dinov2_model: str = "facebook/dinov2-base",
        mlp_hidden_dims: List[int] = [512, 256],
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        super().__init__()
        
        # Feature extractor (frozen)
        self.feature_extractor = DINOv2FeatureExtractor(dinov2_model)
        
        # Regression head (trainable)
        self.regression_head = MLPRegressionHead(
            input_dim=self.feature_extractor.feature_dim,
            hidden_dims=mlp_hidden_dims,
            output_dim=2,  # (Δx, Δy)
            dropout=dropout,
            activation=activation
        )
        
        self.dinov2_model = dinov2_model
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Predict corrective actions from input images.
        
        Args:
            images: Batch of camera images [B, C, H, W]
            
        Returns:
            actions: Predicted corrective actions [B, 2] (linear outputs)
        """
        # Extract features (frozen)
        features = self.feature_extractor(images)
        
        # Predict actions (trainable)
        actions = self.regression_head(features)
        
        # Return linear outputs (no activation function)
        return actions
    
    def get_feature_dim(self) -> int:
        """Get the dimension of extracted features."""
        return self.feature_extractor.feature_dim
    
    def freeze_feature_extractor(self):
        """Ensure feature extractor is frozen."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def unfreeze_feature_extractor(self):
        """Unfreeze feature extractor for fine-tuning."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = True


def create_model(config: dict) -> VisualServoingPolicy:
    """
    Factory function to create a visual servoing policy model.
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        model: Configured VisualServoingPolicy model
    """
    return VisualServoingPolicy(
        dinov2_model=config.get("dinov2_model", "facebook/dinov2-base"),
        mlp_hidden_dims=config.get("mlp_hidden_dims", [512, 256]),
        dropout=config.get("dropout", 0.1),
        activation=config.get("activation", "relu")
    )


if __name__ == "__main__":
    # Test model creation and forward pass
    model = VisualServoingPolicy()
    
    # Create dummy input (batch of 4 images, 3 channels, 224x224)
    dummy_input = torch.randn(4, 3, 224, 224)
    
    # Forward pass
    with torch.no_grad():
        actions = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {actions.shape}")
        print(f"Action range: [{actions.min().item():.3f}, {actions.max().item():.3f}]")
        print(f"Feature dimension: {model.get_feature_dim()}")