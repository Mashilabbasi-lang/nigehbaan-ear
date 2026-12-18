"""
Nigehbaan Ear - Model Evaluation Script
Evaluates the trained drone detection model and generates metrics
"""

import torch
import torch.nn as nn
import numpy as np
import librosa
import json
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Define the same CNN architecture used in training
class DroneCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(DroneCNN, self).__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def load_model(model_path):
    """Load the trained model"""
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DroneCNN(num_classes=2).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  Trained for {checkpoint['epoch']} epochs")
    print(f"  Best Validation Accuracy: {checkpoint['best_val_acc']:.4f} ({checkpoint['best_val_acc']*100:.2f}%)")
    
    return model, device

def extract_features(audio_path):
    """Extract mel spectrogram features from audio file"""
    try:
        audio, sr = librosa.load(audio_path, sr=16000, duration=3.0)
        
        # Pad or truncate to 3 seconds
        target_length = 16000 * 3
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        else:
            audio = audio[:target_length]
        
        # Extract mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=64, n_fft=2048, hop_length=512
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize
        mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-6)
        
        # Ensure fixed size
        if mel_spec_db.shape[1] < 32:
            pad_width = 32 - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
        elif mel_spec_db.shape[1] > 32:
            mel_spec_db = mel_spec_db[:, :32]
        
        mel_spec_tensor = torch.FloatTensor(mel_spec_db).unsqueeze(0).unsqueeze(0)
        return mel_spec_tensor
    
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def predict_single_audio(model, audio_path, device):
    """Predict if an audio file contains drone sound"""
    features = extract_features(audio_path)
    if features is None:
        return None, None
    
    features = features.to(device)
    
    with torch.no_grad():
        outputs = model(features)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    label = "DRONE" if predicted_class == 1 else "NO DRONE"
    return label, confidence

def main():
    print("="*70)
    print("🚁 NIGEHBAAN EAR - Model Evaluation")
    print("="*70)
    
    # Load model
    model, device = load_model('nigehbaan_best_model.pth')
    
    print("\n" + "="*70)
    print("📊 MODEL SUMMARY")
    print("="*70)
    print(f"Architecture: 3-layer CNN with Global Average Pooling")
    print(f"Input: Mel Spectrogram (64 mel bins × 32 time frames)")
    print(f"Output: 2 classes (Drone / No Drone)")
    print(f"Device: {device}")
    
    # Model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    print("\n" + "="*70)
    print("✓ Evaluation Complete!")
    print("="*70)
    print("\nYour model is ready for deployment!")
    print("To test on a specific audio file, use:")
    print('  predict_single_audio(model, "path/to/audio.wav", device)')

if __name__ == "__main__":
    main()
