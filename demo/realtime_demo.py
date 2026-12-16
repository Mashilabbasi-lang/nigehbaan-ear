"""
Real-time drone detection demo
Listens to microphone and detects drone sounds
"""

import torch
import numpy as np
import sounddevice as sd
from pathlib import Path
import sys
import yaml
from collections import deque
import time

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.cnn import load_model
from src.utils.audio_utils import compute_log_mel_spectrogram, normalize_spectrogram


class RealtimeDetector:
    """
    Real-time drone detector using microphone input
    """
    
    def __init__(self, 
                 model_path='weights/best_cnn_model.pth',
                 config_path='configs/config.yaml',
                 device='cpu'):
        """
        Args:
            model_path: Path to trained model
            config_path: Path to configuration file
            device: 'cpu' or 'cuda'
        """
        print("="*60)
        print("NIGEHBAAN EAR - Real-time Drone Detection")
        print("="*60)
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Audio parameters
        self.sr = self.config['data']['sample_rate']
        self.duration = self.config['data']['duration']
        self.buffer_size = int(self.sr * self.duration)
        
        # Feature parameters
        self.n_fft = self.config['features']['n_fft']
        self.hop_length = self.config['features']['hop_length']
        self.n_mels = self.config['features']['n_mels']
        self.fmin = self.config['features']['fmin']
        self.fmax = self.config['features']['fmax']
        
        # Detection parameters
        self.threshold = self.config['evaluation']['threshold']
        self.temporal_window = self.config['evaluation']['temporal_smoothing']['window_size']
        self.min_detections = self.config['evaluation']['temporal_smoothing']['min_detections']
        
        # Device
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"\nDevice: {self.device}")
        
        # Load model
        print(f"Loading model from: {model_path}")
        self.model, checkpoint = load_model(model_path, device=self.device)
        self.model.eval()
        print("✅ Model loaded successfully")
        
        # Print model info
        if 'val_f1' in checkpoint:
            print(f"Model F1-Score: {checkpoint['val_f1']:.4f}")
        
        # Audio buffer
        self.audio_buffer = np.zeros(self.buffer_size)
        
        # Detection history for temporal smoothing
        self.detection_history = deque(maxlen=self.temporal_window)
        
        # Alert state
        self.alert_active = False
        self.last_alert_time = 0
        self.alert_cooldown = 2.0  # seconds
        
        print("\n" + "="*60)
        print("✅ Detector initialized")
        print("="*60)
    
    def process_audio(self, audio):
        """
        Process audio and detect drone
        
        Args:
            audio: Audio array
        
        Returns:
            is_drone: Boolean detection result
            confidence: Confidence score
        """
        # Extract features
        log_mel = compute_log_mel_spectrogram(
            audio,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax
        )
        
        # Normalize
        log_mel = normalize_spectrogram(log_mel, norm_type='per_sample')
        
        # Convert to tensor
        features = torch.FloatTensor(log_mel).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        features = features.to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(features)
            confidence = output.item()
            is_drone = confidence > self.threshold
        
        return is_drone, confidence
    
    def should_alert(self, detection):
        """
        Apply temporal smoothing to decide if alert should be raised
        
        Args:
            detection: Current detection (True/False)
        
        Returns:
            should_alert: Whether to raise alert
        """
        # Add to history
        self.detection_history.append(detection)
        
        # Check if enough detections in window
        if len(self.detection_history) >= self.min_detections:
            recent_detections = sum(self.detection_history)
            return recent_detections >= self.min_detections
        
        return False
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio stream"""
        if status:
            print(f"Audio status: {status}")
        
        # Update buffer (rolling window)
        audio_chunk = indata[:, 0] if indata.ndim > 1 else indata
        self.audio_buffer = np.roll(self.audio_buffer, -len(audio_chunk))
        self.audio_buffer[-len(audio_chunk):] = audio_chunk
    
    def start(self):
        """Start real-time detection"""
        print("\n🎤 Starting microphone...")
        print(f"Sample rate: {self.sr} Hz")
        print(f"Buffer duration: {self.duration}s")
        print(f"Detection threshold: {self.threshold}")
        print("\n" + "="*60)
        print("🚁 LISTENING FOR DRONES...")
        print("Press Ctrl+C to stop")
        print("="*60 + "\n")
        
        try:
            # Open audio stream
            with sd.InputStream(
                samplerate=self.sr,
                channels=1,
                callback=self.audio_callback,
                blocksize=1024
            ):
                while True:
                    # Process current buffer
                    is_drone, confidence = self.process_audio(self.audio_buffer)
                    
                    # Temporal smoothing
                    alert = self.should_alert(is_drone)
                    
                    # Print status
                    current_time = time.time()
                    status_symbol = "🚁" if is_drone else "✓"
                    confidence_bar = "█" * int(confidence * 20)
                    
                    print(f"\r{status_symbol} Confidence: {confidence:.2%} [{confidence_bar:<20}]", end="")
                    
                    # Raise alert if needed
                    if alert and not self.alert_active:
                        # Check cooldown
                        if current_time - self.last_alert_time > self.alert_cooldown:
                            print("\n" + "="*60)
                            print("🚨 ALERT: DRONE DETECTED! 🚨")
                            print("="*60)
                            self.alert_active = True
                            self.last_alert_time = current_time
                    
                    elif not alert and self.alert_active:
                        print("\n✅ Clear - No drone detected")
                        self.alert_active = False
                    
                    # Small delay
                    time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n\n" + "="*60)
            print("🛑 Detector stopped")
            print("="*60)
        
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time drone detection demo')
    parser.add_argument('--model', type=str, default='weights/best_cnn_model.pth',
                       help='Path to trained model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device: cpu or cuda')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"\n❌ Model not found at {args.model}")
        print("Please train a model first:")
        print("   python src/training/train_cnn.py")
        return
    
    # Create detector
    detector = RealtimeDetector(
        model_path=args.model,
        config_path=args.config,
        device=args.device
    )
    
    # Start detection
    detector.start()


if __name__ == "__main__":
    main()
