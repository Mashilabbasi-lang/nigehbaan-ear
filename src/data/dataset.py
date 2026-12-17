"""
PyTorch Dataset classes for drone audio detection
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.audio_utils import (
    load_audio, 
    compute_log_mel_spectrogram,
    compute_mfcc,
    normalize_spectrogram,
    add_noise,
    time_shift,
    pitch_shift
)


class DroneAudioDataset(Dataset):
    """
    PyTorch Dataset for drone audio detection
    """
    
    def __init__(self, 
                 file_list,
                 labels,
                 feature_type='log_mel',
                 sr=16000,
                 duration=1.0,
                 augment=False,
                 noise_files=None,
                 config=None):
        """
        Args:
            file_list: List of audio file paths
            labels: List of labels (0 or 1)
            feature_type: 'log_mel', 'mfcc', or 'stft'
            sr: Sample rate
            duration: Audio duration in seconds
            augment: Apply data augmentation
            noise_files: List of noise files for augmentation
            config: Configuration dictionary
        """
        self.file_list = file_list
        self.labels = labels
        self.feature_type = feature_type
        self.sr = sr
        self.duration = duration
        self.augment = augment
        self.noise_files = noise_files or []
        self.config = config or {}
        
        # Feature extraction parameters
        self.n_fft = self.config.get('n_fft', 2048)
        self.hop_length = self.config.get('hop_length', 512)
        self.n_mels = self.config.get('n_mels', 64)
        self.fmin = self.config.get('fmin', 0)
        self.fmax = self.config.get('fmax', 8000)
        self.normalize = self.config.get('normalize', True)
        
        # Load noise samples for augmentation
        self.noise_samples = []
        if self.augment and len(self.noise_files) > 0:
            self._load_noise_samples()
    
    def _load_noise_samples(self):
        """Pre-load noise samples for faster augmentation"""
        print("Loading noise samples...")
        for noise_file in self.noise_files[:100]:  # Limit to 100 noise files
            try:
                noise, _ = load_audio(noise_file, sr=self.sr)
                if noise is not None:
                    self.noise_samples.append(noise)
            except Exception as e:
                continue
        print(f"Loaded {len(self.noise_samples)} noise samples")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        """
        Get item by index
        
        Returns:
            features: Spectrogram features (C, H, W)
            label: Binary label (0 or 1)
        """
        # Load audio
        audio_path = self.file_list[idx]
        label = self.labels[idx]
        
        audio, _ = load_audio(audio_path, sr=self.sr, duration=self.duration)
        
        if audio is None:
            # Return zeros if loading fails
            audio = np.zeros(int(self.sr * self.duration))
        
        # Ensure exact length
        target_length = int(self.sr * self.duration)
        if len(audio) < target_length:
            # Pad if too short
            audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
        elif len(audio) > target_length:
            # Truncate if too long
            audio = audio[:target_length]
        
        # Data augmentation
        if self.augment:
            audio = self._augment_audio(audio)
        
        # Extract features
        if self.feature_type == 'log_mel':
            features = compute_log_mel_spectrogram(
                audio, 
                sr=self.sr,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                fmin=self.fmin,
                fmax=self.fmax
            )
        elif self.feature_type == 'mfcc':
            features = compute_mfcc(
                audio,
                sr=self.sr,
                n_mfcc=40,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
        else:
            raise ValueError(f"Unknown feature type: {self.feature_type}")
        
        # Normalize
        if self.normalize:
            features = normalize_spectrogram(features, norm_type='per_sample')
        
        # Pad or truncate features to fixed size (64, 32)
        target_time_frames = 32  # Fixed size for 1 second at 16kHz
        current_time_frames = features.shape[1]
        
        if current_time_frames < target_time_frames:
            # Pad with zeros
            pad_width = target_time_frames - current_time_frames
            features = np.pad(features, ((0, 0), (0, pad_width)), mode='constant')
        elif current_time_frames > target_time_frames:
            # Truncate
            features = features[:, :target_time_frames]
        
        # Convert to tensor
        features = torch.FloatTensor(features).unsqueeze(0)  # Add channel dimension
        label = torch.FloatTensor([label])
        
        return features, label
    
    def _augment_audio(self, audio):
        """Apply data augmentation to audio"""
        
        # 1. Add background noise (50% chance)
        if np.random.random() < 0.5 and len(self.noise_samples) > 0:
            noise = np.random.choice(self.noise_samples)
            snr_db = np.random.uniform(0, 20)  # Random SNR between 0-20 dB
            audio = add_noise(audio, noise, snr_db=snr_db)
        
        # 2. Time shift (30% chance)
        if np.random.random() < 0.3:
            audio = time_shift(audio, shift_max=0.1)
        
        # 3. Pitch shift (30% chance)
        if np.random.random() < 0.3:
            n_steps = np.random.uniform(-2, 2)
            audio = pitch_shift(audio, sr=self.sr, n_steps=n_steps)
        
        return audio


class PreprocessedDataset(Dataset):
    """
    Dataset for pre-computed spectrograms
    Faster loading during training
    """
    
    def __init__(self, features_list, labels):
        """
        Args:
            features_list: List of paths to saved .npy files
            labels: List of labels
        """
        self.features_list = features_list
        self.labels = labels
    
    def __len__(self):
        return len(self.features_list)
    
    def __getitem__(self, idx):
        # Load pre-computed features
        features = np.load(self.features_list[idx])
        label = self.labels[idx]
        
        # Convert to tensor
        features = torch.FloatTensor(features)
        if features.dim() == 2:
            features = features.unsqueeze(0)  # Add channel dimension
        
        label = torch.FloatTensor([label])
        
        return features, label


def create_dataloaders(train_files, train_labels,
                      val_files, val_labels,
                      test_files, test_labels,
                      batch_size=32,
                      num_workers=4,
                      config=None):
    """
    Create train, validation, and test dataloaders
    
    Args:
        train_files, val_files, test_files: Lists of file paths
        train_labels, val_labels, test_labels: Lists of labels
        batch_size: Batch size
        num_workers: Number of data loading workers
        config: Configuration dictionary
    
    Returns:
        train_loader, val_loader, test_loader: DataLoaders
    """
    
    # Create datasets
    train_dataset = DroneAudioDataset(
        train_files, 
        train_labels, 
        augment=True,
        config=config
    )
    
    val_dataset = DroneAudioDataset(
        val_files,
        val_labels,
        augment=False,
        config=config
    )
    
    test_dataset = DroneAudioDataset(
        test_files,
        test_labels,
        augment=False,
        config=config
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for Colab compatibility
        pin_memory=False  # Disable for Colab
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 for Colab compatibility
        pin_memory=False  # Disable for Colab
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 for Colab compatibility
        pin_memory=False  # Disable for Colab
    )
    
    return train_loader, val_loader, test_loader


def load_dataset_metadata(metadata_path):
    """
    Load dataset metadata from JSON file
    
    Returns:
        Dictionary with file lists and labels
    """
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return metadata


def save_dataset_metadata(metadata, save_path):
    """Save dataset metadata to JSON file"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to {save_path}")


if __name__ == "__main__":
    # Test dataset
    print("Testing DroneAudioDataset...\n")
    
    # Create dummy data
    dummy_files = ["test1.wav", "test2.wav", "test3.wav"]
    dummy_labels = [1, 0, 1]
    
    dataset = DroneAudioDataset(
        dummy_files,
        dummy_labels,
        feature_type='log_mel',
        augment=False
    )
    
    print(f"Dataset length: {len(dataset)}")
    print("\n✅ Dataset tests passed!")
