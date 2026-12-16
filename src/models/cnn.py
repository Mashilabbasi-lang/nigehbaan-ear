"""
CNN Model for Drone Detection
Baseline convolutional neural network architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class DroneCNN(nn.Module):
    """
    Convolutional Neural Network for binary drone detection
    
    Architecture:
    - 4 Conv blocks with increasing filters (16->32->64->128)
    - Batch normalization and dropout for regularization
    - Global average pooling
    - Binary classification output
    """
    
    def __init__(self, 
                 input_channels=1,
                 filters=[16, 32, 64, 128],
                 kernel_size=(3, 3),
                 pool_size=(2, 2),
                 dropout=0.5,
                 activation='relu'):
        """
        Args:
            input_channels: Number of input channels (1 for mono audio)
            filters: List of filter sizes for each conv block
            kernel_size: Convolutional kernel size
            pool_size: Max pooling size
            dropout: Dropout probability
            activation: Activation function ('relu', 'leaky_relu', 'elu')
        """
        super(DroneCNN, self).__init__()
        
        self.input_channels = input_channels
        self.filters = filters
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2)
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            self.activation = nn.ReLU()
        
        # Convolutional blocks
        self.conv_blocks = nn.ModuleList()
        
        in_channels = input_channels
        for out_channels in filters:
            block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, padding=1),
                nn.BatchNorm2d(out_channels),
                self.activation,
                nn.MaxPool2d(pool_size),
                nn.Dropout2d(dropout * 0.5)  # Lighter dropout in conv layers
            )
            self.conv_blocks.append(block)
            in_channels = out_channels
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(filters[-1], 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
        
        Returns:
            output: Probability of drone presence (batch_size, 1)
        """
        # Apply convolutional blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Global average pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Fully connected layers
        output = self.fc(x)
        
        return output
    
    def predict(self, x, threshold=0.5):
        """
        Predict class labels
        
        Args:
            x: Input tensor
            threshold: Classification threshold
        
        Returns:
            predictions: Binary predictions (0 or 1)
            probabilities: Probability scores
        """
        self.eval()
        with torch.no_grad():
            probabilities = self.forward(x)
            predictions = (probabilities > threshold).float()
        
        return predictions, probabilities
    
    def count_parameters(self):
        """Count total and trainable parameters"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


class LightweightDroneCNN(nn.Module):
    """
    Lightweight CNN for edge deployment
    Fewer parameters, faster inference
    """
    
    def __init__(self, 
                 input_channels=1,
                 filters=[8, 16, 32, 64],
                 dropout=0.3):
        super(LightweightDroneCNN, self).__init__()
        
        # Smaller convolutional blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, filters[0], 3, padding=1),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(filters[0], filters[1], 3, padding=1),
            nn.BatchNorm2d(filters[1]),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(filters[1], filters[2], 3, padding=1),
            nn.BatchNorm2d(filters[2]),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(filters[2], filters[3], 3, padding=1),
            nn.BatchNorm2d(filters[3]),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(filters[3], 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        x = x.view(x.size(0), -1)
        output = self.classifier(x)
        
        return output


def create_model(model_type='standard', **kwargs):
    """
    Factory function to create CNN models
    
    Args:
        model_type: 'standard', 'lightweight'
        **kwargs: Additional model parameters
    
    Returns:
        model: Initialized model
    """
    if model_type == 'standard':
        model = DroneCNN(**kwargs)
    elif model_type == 'lightweight':
        model = LightweightDroneCNN(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


def load_model(checkpoint_path, model_type='standard', device='cpu'):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        model_type: Type of model
        device: Device to load model on
    
    Returns:
        model: Loaded model
        checkpoint: Full checkpoint dictionary
    """
    # Create model
    model = create_model(model_type)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model, checkpoint


def save_model(model, save_path, epoch=None, optimizer=None, metrics=None):
    """
    Save model checkpoint
    
    Args:
        model: Model to save
        save_path: Path to save checkpoint
        epoch: Current epoch number
        optimizer: Optimizer state (optional)
        metrics: Training metrics (optional)
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_channels': model.input_channels,
            'filters': model.filters
        }
    }
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    # Create directory if needed
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(checkpoint, save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    # Test model architecture
    print("Testing DroneCNN architecture...\n")
    
    # Create model
    model = DroneCNN()
    
    # Print model summary
    print(model)
    print("\n" + "="*60)
    
    # Count parameters
    total_params, trainable_params = model.count_parameters()
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("="*60)
    
    # Test forward pass
    batch_size = 4
    channels = 1
    height = 64  # mel bands
    width = 32   # time frames
    
    dummy_input = torch.randn(batch_size, channels, height, width)
    print(f"\nInput shape: {dummy_input.shape}")
    
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
    
    # Test lightweight model
    print("\n" + "="*60)
    print("Testing LightweightDroneCNN...\n")
    
    lightweight_model = LightweightDroneCNN()
    total_params_light = sum(p.numel() for p in lightweight_model.parameters())
    print(f"Lightweight model parameters: {total_params_light:,}")
    
    output_light = lightweight_model(dummy_input)
    print(f"Output shape: {output_light.shape}")
    
    print("\n✅ All tests passed!")
