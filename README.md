# Visual Servoing Policy via DINOv2-based Regression

## Objective
Develop and benchmark a visual servoing policy for high-precision robotic alignment tasks (e.g., screw insertion). The policy learns to predict corrective actions directly from wrist-mounted camera images.

## Architecture Overview

### Task
Learn a policy π(a|s) that maps:
- Input state `s`: 640x480 wrist camera image
- Output action `a`: Continuous 2D vector (Δx, Δy) for corrective action in robot's end-effector frame

### Vision Backbone
- **DINOv2 (facebook/dinov2-base)**: Pre-trained, frozen feature extractor
- Leverages robust geometric and semantic features for object localization and alignment
- No supervised labels required

### Policy Architecture
- Simple regression head (Multi-Layer Perceptron) trained on DINOv2 features
- Direct image-to-action regression approach
- Establishes strong performance baseline for alignment tasks

## Project Structure

```
├── src/
│   ├── models.py          # DINOv2 + MLP regression model
│   ├── data.py            # Dataset loading and preprocessing
│   ├── trainer.py         # Training loop and validation
│   └── config.py          # Configuration management
├── configs/
│   ├── default.yaml       # Default hyperparameters
│   └── experiments/       # Experiment-specific configs
├── utils/
│   ├── create_dataset.py  # Dataset creation utilities
│   ├── visualize.py       # Visualization tools
│   └── metrics.py         # Evaluation metrics
├── train.py               # Main training script
├── evaluate.py            # Evaluation script
└── requirements.txt       # Python dependencies
```

## Getting Started

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare your dataset**:
   ```bash
   python utils/create_dataset.py --data_dir /path/to/images --labels_file /path/to/labels.csv
   ```

3. **Train the model**:
   ```bash
   python train.py --config configs/default.yaml
   ```

4. **Evaluate the model**:
   ```bash
   python evaluate.py --model_path checkpoints/best_model.pth --test_dir /path/to/test_data
   ```

## Configuration

The project uses YAML configuration files for easy experimentation. Key parameters:

- `model.dinov2_model`: DINOv2 variant (dinov2-base, dinov2-small, dinov2-large)
- `model.mlp_hidden_dims`: Hidden layer dimensions for regression head
- `training.learning_rate`: Learning rate for optimization
- `data.image_size`: Input image resolution
- `data.augmentation`: Data augmentation settings

## Action Space

The policy outputs a 2D continuous action vector representing:
- `Δx`: Corrective displacement along x-axis (end-effector frame)
- `Δy`: Corrective displacement along y-axis (end-effector frame)

Actions are normalized to [-1, 1] range and can be scaled to physical units during deployment.

## Features

- [x] DINOv2 feature extraction with frozen backbone
- [x] Configurable MLP regression head
- [x] Data augmentation for robustness
- [x] Comprehensive evaluation metrics
- [x] Visualization tools for debugging
- [x] Experiment tracking and checkpointing
- [ ] Real-time inference pipeline
- [ ] ROS integration for robot deployment
- [ ] Multi-task learning extensions

## Citation

```bibtex
@misc{visualservo-dinov2,
  title={Visual Servoing Policy via DINOv2-based Regression},
  author={Your Name},
  year={2025}
}
```
