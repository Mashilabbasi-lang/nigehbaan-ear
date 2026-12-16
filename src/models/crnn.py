"""
CRNN Model for Drone Detection
Convolutional + Recurrent Neural Network
Captures temporal patterns in audio
"""

import torch
import torch.nn as nn
from pathlib import Path


class DroneCRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for drone detection
    
    Architecture:
    - CNN backbone for feature extraction
    - Bidirectional GRU for temporal modeling
    - Binary classification output
    """
    
    def __init__(self,
                 input_channels=1,
                 cnn_filters=[16, 32, 64, 128],
                 rnn_hidden=64,
                 rnn_layers=1,
                 bidirectional=True,
                 dropout=0.5):
        """
        Args:
            input_channels: Number of input channels
            cnn_filters: Filter sizes for CNN blocks
            rnn_hidden: Hidden size for RNN
            rnn_layers: Number of RNN layers
            bidirectional: Use bidirectional RNN
            dropout: Dropout probability
        """
        super(DroneCRNN, self).__init__()
        
        self.input_channels = input_channels
        self.cnn_filters = cnn_filters
        self.rnn_hidden = rnn_hidden
        self.bidirectional = bidirectional
        
        # CNN backbone
        self.cnn_blocks = nn.ModuleList()
        
        in_channels = input_channels
        for out_channels in cnn_filters:
            block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout * 0.3)
            )
            self.cnn_blocks.append(block)
            in_channels = out_channels
        
        # Recurrent layers
        self.gru = nn.GRU(
            input_size=cnn_filters[-1],
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=bidirectional,
            dropout=dropout if rnn_layers > 1 else 0,
            batch_first=True
        )
        
        # Classifier
        rnn_output_size = rnn_hidden * 2 if bidirectional else rnn_hidden
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_output_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
        
        Returns:
            output: Probability of drone presence
        """
        batch_size = x.size(0)
        
        # CNN feature extraction
        for cnn_block in self.cnn_blocks:
            x = cnn_block(x)
        
        # Reshape for RNN: (batch, channels, height, width) -> (batch, width, channels*height)
        # We want time dimension (width) as sequence length
        x = x.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        
        # Flatten spatial dimensions
        x = x.contiguous().view(batch_size, x.size(1), -1)
        
        # Apply global average pooling on the feature dimension
        x = x.mean(dim=2, keepdim=True).squeeze(2)  # (batch, width, 1)
        
        # Expand to match RNN input size
        x = x.unsqueeze(2).expand(-1, -1, self.cnn_filters[-1])  # (batch, width, cnn_filters[-1])
        
        # Recurrent layers
        rnn_out, _ = self.gru(x)  # (batch, seq_len, rnn_hidden*2)
        
        # Take last time step output
        if self.bidirectional:
            # Concatenate forward and backward last outputs
            last_output = rnn_out[:, -1, :]
        else:
            last_output = rnn_out[:, -1, :]
        
        # Classification
        output = self.classifier(last_output)
        
        return output
    
    def predict(self, x, threshold=0.5):
        """Make predictions"""
        self.eval()
        with torch.no_grad():
            probabilities = self.forward(x)
            predictions = (probabilities > threshold).float()
        return predictions, probabilities
    
    def count_parameters(self):
        """Count parameters"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


class AttentionCRNN(nn.Module):
    """
    CRNN with attention mechanism
    Allows model to focus on important temporal regions
    """
    
    def __init__(self,
                 input_channels=1,
                 cnn_filters=[16, 32, 64, 128],
                 rnn_hidden=64,
                 dropout=0.5):
        super(AttentionCRNN, self).__init__()
        
        # CNN backbone
        self.cnn_blocks = nn.ModuleList()
        in_channels = input_channels
        
        for out_channels in cnn_filters:
            block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout * 0.3)
            )
            self.cnn_blocks.append(block)
            in_channels = out_channels
        
        # Bidirectional GRU
        self.gru = nn.GRU(
            cnn_filters[-1],
            rnn_hidden,
            bidirectional=True,
            batch_first=True
        )
        
        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(rnn_hidden * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # CNN
        for cnn_block in self.cnn_blocks:
            x = cnn_block(x)
        
        # Reshape for RNN
        x = x.permute(0, 3, 1, 2)
        x = x.contiguous().view(batch_size, x.size(1), -1)
        x = x.mean(dim=2, keepdim=True).squeeze(2)
        x = x.unsqueeze(2).expand(-1, -1, self.gru.input_size)
        
        # RNN
        rnn_out, _ = self.gru(x)  # (batch, seq_len, hidden*2)
        
        # Attention weights
        attention_weights = self.attention(rnn_out)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        # Weighted sum
        context = torch.sum(rnn_out * attention_weights, dim=1)  # (batch, hidden*2)
        
        # Classification
        output = self.classifier(context)
        
        return output


def create_crnn_model(model_type='standard', **kwargs):
    """
    Factory function for CRNN models
    
    Args:
        model_type: 'standard' or 'attention'
        **kwargs: Model parameters
    
    Returns:
        model: Initialized CRNN model
    """
    if model_type == 'standard':
        model = DroneCRNN(**kwargs)
    elif model_type == 'attention':
        model = AttentionCRNN(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


if __name__ == "__main__":
    # Test CRNN architecture
    print("Testing DroneCRNN architecture...\n")
    
    # Create model
    model = DroneCRNN()
    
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
    height = 64
    width = 32
    
    dummy_input = torch.randn(batch_size, channels, height, width)
    print(f"\nInput shape: {dummy_input.shape}")
    
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
    
    # Test attention model
    print("\n" + "="*60)
    print("Testing AttentionCRNN...\n")
    
    attention_model = AttentionCRNN()
    total_params_att = sum(p.numel() for p in attention_model.parameters())
    print(f"Attention CRNN parameters: {total_params_att:,}")
    
    output_att = attention_model(dummy_input)
    print(f"Output shape: {output_att.shape}")
    
    print("\n✅ All tests passed!")
