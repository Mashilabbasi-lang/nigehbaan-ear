"""
Nigehbaan Ear - Audio Testing Script
Test the trained model on individual audio files or batch of files
"""

import torch
import torch.nn as nn
import numpy as np
import librosa
import os
import glob
from pathlib import Path

# Define the same CNN architecture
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

class DroneDetector:
    def __init__(self, model_path='nigehbaan_best_model.pth'):
        """Initialize the drone detector with trained model"""
        print("🚁 Initializing Nigehbaan Ear Drone Detector...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Device: {self.device}")
        
        # Load model
        self.model = DroneCNN(num_classes=2).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"   Model loaded with {checkpoint['best_val_acc']*100:.2f}% validation accuracy")
        print("✓ Detector ready!\n")
    
    def extract_features(self, audio_path):
        """Extract mel spectrogram features from audio file"""
        try:
            # Load audio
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
            
            # Ensure fixed size (64, 32)
            if mel_spec_db.shape[1] < 32:
                pad_width = 32 - mel_spec_db.shape[1]
                mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
            elif mel_spec_db.shape[1] > 32:
                mel_spec_db = mel_spec_db[:, :32]
            
            mel_spec_tensor = torch.FloatTensor(mel_spec_db).unsqueeze(0).unsqueeze(0)
            return mel_spec_tensor
        
        except Exception as e:
            print(f"❌ Error processing {audio_path}: {e}")
            return None
    
    def predict(self, audio_path, verbose=True):
        """Predict if audio contains drone sound"""
        features = self.extract_features(audio_path)
        if features is None:
            return None, None
        
        features = features.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(features)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        label = "DRONE DETECTED" if predicted_class == 1 else "NO DRONE"
        
        if verbose:
            filename = os.path.basename(audio_path)
            print(f"📁 File: {filename}")
            print(f"   Prediction: {label}")
            print(f"   Confidence: {confidence*100:.2f}%")
            
            # Show probabilities for both classes
            prob_no_drone = probabilities[0][0].item()
            prob_drone = probabilities[0][1].item()
            print(f"   Probabilities: No-Drone={prob_no_drone*100:.2f}%, Drone={prob_drone*100:.2f}%")
            print()
        
        return label, confidence
    
    def test_directory(self, directory_path):
        """Test all audio files in a directory"""
        print(f"🔍 Scanning directory: {directory_path}\n")
        
        # Supported audio formats
        audio_extensions = ['*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(glob.glob(os.path.join(directory_path, ext)))
        
        if not audio_files:
            print("❌ No audio files found in directory!")
            return
        
        print(f"Found {len(audio_files)} audio file(s)\n")
        print("="*70)
        
        results = []
        for audio_file in audio_files:
            label, confidence = self.predict(audio_file, verbose=True)
            if label:
                results.append({
                    'file': os.path.basename(audio_file),
                    'prediction': label,
                    'confidence': confidence
                })
        
        # Summary
        print("="*70)
        print("📊 SUMMARY")
        print("="*70)
        drone_count = sum(1 for r in results if "DRONE" in r['prediction'])
        no_drone_count = len(results) - drone_count
        
        print(f"Total files tested: {len(results)}")
        print(f"Drone detections: {drone_count}")
        print(f"No-drone detections: {no_drone_count}")
        print(f"Average confidence: {np.mean([r['confidence'] for r in results])*100:.2f}%")
        print("="*70)
    
    def test_single(self, audio_path):
        """Test a single audio file"""
        print("="*70)
        print("🎵 TESTING SINGLE AUDIO FILE")
        print("="*70)
        
        if not os.path.exists(audio_path):
            print(f"❌ File not found: {audio_path}")
            return
        
        label, confidence = self.predict(audio_path, verbose=True)
        
        print("="*70)

def main():
    """Main testing interface"""
    print("="*70)
    print("🚁 NIGEHBAAN EAR - AUDIO TESTING")
    print("="*70)
    print()
    
    # Initialize detector
    detector = DroneDetector('nigehbaan_best_model.pth')
    
    print("Usage Examples:")
    print("-"*70)
    print("# Test a single audio file:")
    print('detector.test_single("path/to/audio.wav")')
    print()
    print("# Test all audio files in a directory:")
    print('detector.test_directory("path/to/audio/folder")')
    print()
    print("# Quick prediction:")
    print('label, confidence = detector.predict("audio.wav")')
    print("-"*70)
    print()
    print("💡 TIP: You can import this script and use the DroneDetector class")
    print("   Example: from test_audio import DroneDetector")
    print()
    print("="*70)
    print("✅ Ready to test audio files!")
    print("="*70)

if __name__ == "__main__":
    main()
