"""
Modal GPU Training Script for Nigehbaan Ear Project
Trains CNN on drone audio detection with GPU acceleration

SETUP:
1. Install Modal: pip install modal
2. Set up Modal account: modal setup
3. Upload your code: This script will clone from GitHub
4. Run training: modal run modal_train.py

GPU Options:
- "T4" - $0.60/hr (similar to Colab, good baseline)
- "A10G" - $1.10/hr (2-3x faster, recommended)
- "A100" - $4.00/hr (5-7x faster, overkill for this)
"""

import modal

# Create Modal app
app = modal.App("nigehbaan-ear-training")

# Define the Modal image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")  # Use Python 3.11 for better compatibility
    .apt_install("git", "ffmpeg")  # ffmpeg needed for audio processing
    .pip_install(
        "torch",
        "torchvision",
        "torchaudio",
        "torchcodec",  # Required by datasets library for audio
        "librosa",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "tqdm",
        "pyyaml",
        "soundfile",
        "datasets",  # For HuggingFace datasets
    )
)

# Create a volume to store data and models persistently
volume = modal.Volume.from_name("nigehbaan-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",  # Options: "T4", "A10G" (recommended), "A100"
    timeout=10800,  # 3 hours max (increased for large dataset processing)
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],  # For faster downloads
)
def train_on_modal():
    """Main training function that runs on Modal GPU"""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import librosa
    import numpy as np
    import json
    import os
    from pathlib import Path
    from tqdm import tqdm
    import subprocess
    from datasets import load_dataset
    
    print("=" * 70)
    print("NIGEHBAAN EAR - Modal GPU Training")
    print("=" * 70)
    
    # Check GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠ No GPU found, using CPU")
    print("=" * 70)
    
    # Clone repository if not exists
    repo_path = "/data/nigehbaan-ear"
    if not os.path.exists(repo_path):
        print("Cloning repository from GitHub...")
        subprocess.run([
            "git", "clone",
            "https://github.com/Mashilabbasi-lang/nigehbaan-ear.git",
            repo_path
        ], check=True)
        print("✓ Repository cloned")
    else:
        print("✓ Repository already exists, pulling latest...")
        subprocess.run(["git", "-C", repo_path, "pull"], check=True)
    
    print("-" * 70)
    
    # Download and prepare dataset if not exists
    dataset_path = "/data/nigehbaan-ear/data/processed"
    metadata_path = "/data/nigehbaan-ear/data/metadata/dataset_splits.json"
    
    if not os.path.exists(metadata_path):
        print("Downloading drone dataset from HuggingFace...")
        print("Using batch loading for more reliable audio processing...")
        
        from datasets import load_dataset
        import soundfile as sf
        from tqdm import tqdm
        
        # Load full dataset (not streaming) - more reliable
        try:
            dataset = load_dataset(
                "geronimobasso/drone-audio-detection-samples",
                split="train",
                trust_remote_code=True
            )
            print(f"✓ Downloaded {len(dataset)} samples")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Trying alternative loading method...")
            # Fallback: load with explicit caching
            dataset = load_dataset(
                "geronimobasso/drone-audio-detection-samples",
                split="train",
                cache_dir="/data/huggingface_cache"
            )
            print(f"✓ Downloaded {len(dataset)} samples")
        
        # Create directories
        os.makedirs(dataset_path, exist_ok=True)
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        
        train_data = []
        val_data = []
        test_data = []
        
        print(f"Processing {len(dataset)} audio samples...")
        successful = 0
        failed = 0
        
        # Process in batches for better error handling
        for idx in tqdm(range(len(dataset)), desc="Processing audio"):
            try:
                item = dataset[idx]
                
                # Get audio array - handle different possible formats
                audio_array = None
                sr = 16000
                
                if 'audio' in item:
                    audio_data = item['audio']
                    
                    # Case 1: Audio is a dict with 'array' key
                    if isinstance(audio_data, dict):
                        if 'array' in audio_data:
                            audio_array = np.array(audio_data['array'], dtype=np.float32)
                            sr = audio_data.get('sampling_rate', 16000)
                        elif 'bytes' in audio_data and audio_data['bytes']:
                            # Case 2: Audio is bytes - decode with librosa
                            import io
                            audio_array, sr = librosa.load(
                                io.BytesIO(audio_data['bytes']), 
                                sr=16000, 
                                mono=True
                            )
                        elif 'path' in audio_data and audio_data['path']:
                            # Case 3: Audio is a file path
                            audio_array, sr = librosa.load(
                                audio_data['path'], 
                                sr=16000, 
                                mono=True
                            )
                    # Case 4: Audio is directly an array
                    elif isinstance(audio_data, (list, np.ndarray)):
                        audio_array = np.array(audio_data, dtype=np.float32)
                
                # Skip if we couldn't extract audio
                if audio_array is None or len(audio_array) == 0:
                    failed += 1
                    if failed % 100 == 0:
                        print(f"\nWarning: {failed} samples failed so far")
                    continue
                
                # Resample if needed
                if sr != 16000:
                    audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
                    sr = 16000
                
                # Get label
                label = 1 if item.get('drone', False) else 0
                
                # Determine split (70/15/15)
                if idx % 100 < 70:
                    split = 'train'
                    split_data = train_data
                elif idx % 100 < 85:
                    split = 'val'
                    split_data = val_data
                else:
                    split = 'test'
                    split_data = test_data
                
                # Save audio file
                filename = f"{split}_{idx:06d}.wav"
                filepath = os.path.join(dataset_path, filename)
                sf.write(filepath, audio_array, sr)
                
                split_data.append({
                    'path': filepath,
                    'label': label,
                    'duration': len(audio_array) / sr
                })
                
                successful += 1
                
                # Progress update
                if (idx + 1) % 10000 == 0:
                    print(f"\n✓ Processed {idx + 1}/{len(dataset)} samples")
                    print(f"  Successful: {successful}, Failed: {failed}")
                    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
                    
            except Exception as e:
                failed += 1
                if failed <= 10:  # Only print first 10 errors
                    print(f"\nError processing sample {idx}: {str(e)[:100]}")
                continue
        
        # Save metadata
        metadata = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n{'='*70}")
        print(f"✓ Processing complete!")
        print(f"  Successful: {successful}/{len(dataset)} ({successful/len(dataset)*100:.1f}%)")
        print(f"  Failed: {failed}/{len(dataset)} ({failed/len(dataset)*100:.1f}%)")
        print(f"  Train: {len(train_data)} samples")
        print(f"  Val: {len(val_data)} samples")
        print(f"  Test: {len(test_data)} samples")
        print(f"{'='*70}")
    else:
        print("✓ Dataset already exists")
        # Load existing metadata to show stats
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"  Train: {len(metadata['train'])} samples")
        print(f"  Val: {len(metadata['val'])} samples")
        print(f"  Test: {len(metadata['test'])} samples")
    
    print("-" * 70)
    
    # Define CNN Model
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
    
    # Define Dataset
    class DroneAudioDataset(Dataset):
        def __init__(self, metadata_path, split='train'):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)[split]
            self.split = split
            
        def __len__(self):
            return len(self.metadata)
        
        def __getitem__(self, idx):
            item = self.metadata[idx]
            audio_path = item['path']
            label = item['label']
            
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
                
                # Convert to tensor
                mel_spec_tensor = torch.FloatTensor(mel_spec_db).unsqueeze(0)
                
                return mel_spec_tensor, label
                
            except Exception as e:
                print(f"Error loading {audio_path}: {e}")
                return torch.zeros(1, 64, 32), 0
    
    # Training configuration
    batch_size = 128  # Larger batch for faster GPU
    num_epochs = 10
    learning_rate = 0.001
    
    print("\nLoading datasets...")
    
    # Load datasets
    train_dataset = DroneAudioDataset(metadata_path, split='train')
    val_dataset = DroneAudioDataset(metadata_path, split='val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=8,  # More workers for faster loading
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )
    
    print(f"✓ Train samples: {len(train_dataset)}")
    print(f"✓ Validation samples: {len(val_dataset)}")
    print(f"✓ Batch size: {batch_size}")
    print("-" * 70)
    
    # Initialize model
    model = DroneCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 70)
    
    # Training loop
    best_val_f1 = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_tp = train_fp = train_fn = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Calculate F1 metrics
            for pred, label in zip(predicted, labels):
                if pred == 1 and label == 1:
                    train_tp += 1
                elif pred == 1 and label == 0:
                    train_fp += 1
                elif pred == 0 and label == 1:
                    train_fn += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        train_precision = train_tp / (train_tp + train_fp) if (train_tp + train_fp) > 0 else 0
        train_recall = train_tp / (train_tp + train_fn) if (train_tp + train_fn) > 0 else 0
        train_f1 = 2 * (train_precision * train_recall) / (train_precision + train_recall) if (train_precision + train_recall) > 0 else 0
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_tp = val_fp = val_fn = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for inputs, labels in pbar:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                for pred, label in zip(predicted, labels):
                    if pred == 1 and label == 1:
                        val_tp += 1
                    elif pred == 1 and label == 0:
                        val_fp += 1
                    elif pred == 0 and label == 1:
                        val_fn += 1
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        val_precision = val_tp / (val_tp + val_fp) if (val_tp + val_fp) > 0 else 0
        val_recall = val_tp / (val_tp + val_fn) if (val_tp + val_fn) > 0 else 0
        val_f1 = 2 * (val_precision * val_recall) / (val_precision + val_recall) if (val_precision + val_recall) > 0 else 0
        
        # Update learning rate
        scheduler.step(val_f1)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_f1': best_val_f1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
            }
            checkpoint_path = "/data/nigehbaan-ear/checkpoints/best_model_modal.pth"
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(checkpoint, checkpoint_path)
            print(f"✓ Saved best model (F1: {best_val_f1:.4f})")
        
        print("-" * 70)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETED!")
    print(f"Best Validation F1: {best_val_f1:.4f}")
    print(f"Model saved to: /data/nigehbaan-ear/checkpoints/best_model_modal.pth")
    print("=" * 70)
    
    return {
        'best_val_f1': best_val_f1,
        'final_train_acc': train_acc,
        'final_val_acc': val_acc,
    }


@app.local_entrypoint()
def main():
    """Main entry point - runs training on Modal"""
    print("=" * 70)
    print("NIGEHBAAN EAR - Starting Modal Training")
    print("=" * 70)
    print("GPU: A10G (2-3x faster than Colab)")
    print("Estimated time: 20-40 minutes for 10 epochs")
    print("Cost: ~$0.50-$1.00 total")
    print("=" * 70)
    print("\nStarting training on Modal's cloud infrastructure...")
    print("You can close this terminal - training continues on Modal")
    print("-" * 70)
    
    result = train_on_modal.remote()
    
    print("\n" + "=" * 70)
    print("MODAL TRAINING COMPLETED!")
    print("=" * 70)
    print(f"Best Validation F1: {result['best_val_f1']:.4f}")
    print(f"Final Train Accuracy: {result['final_train_acc']:.4f}")
    print(f"Final Val Accuracy: {result['final_val_acc']:.4f}")
    print("=" * 70)
    print("\nTo download the trained model:")
    print("  modal volume get nigehbaan-data nigehbaan-ear/checkpoints/best_model_modal.pth")
    print("\nModel is also saved in Modal volume and can be used for inference")
    print("=" * 70)


# Optional: Function to download model after training
@app.function(
    image=image,
    volumes={"/data": volume},
)
def download_model():
    """Download trained model from Modal volume"""
    import os
    
    model_path = "/data/nigehbaan-ear/checkpoints/best_model_modal.pth"
    
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model_bytes = f.read()
        
        print(f"Model size: {len(model_bytes) / 1e6:.2f} MB")
        return model_bytes
    else:
        print("Model not found. Run training first.")
        return None


if __name__ == "__main__":
    # For local testing
    print("Run with: modal run modal_train.py")
