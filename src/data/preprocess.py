"""
Preprocessing script for drone audio dataset
Prepares data for training
"""

import sys
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm
import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.utils.audio_utils import (
    load_audio,
    compute_log_mel_spectrogram,
    is_silent,
    get_audio_duration
)


def collect_audio_files(data_dir, extensions=['.wav', '.mp3', '.flac']):
    """
    Collect all audio files from directory
    
    Args:
        data_dir: Root directory to search
        extensions: List of audio file extensions
    
    Returns:
        List of audio file paths
    """
    audio_files = []
    
    for ext in extensions:
        audio_files.extend(list(Path(data_dir).rglob(f'*{ext}')))
    
    return audio_files


def label_huggingface_dataset(data_dir):
    """
    Label HuggingFace drone dataset
    Assumes structure with drone/no-drone folders or labels in filename
    
    Returns:
        file_list, label_list
    """
    print("\n📁 Processing HuggingFace Drone Dataset...")
    
    data_path = Path(data_dir)
    
    file_list = []
    label_list = []
    
    # Collect all audio files
    audio_files = collect_audio_files(data_path)
    
    print(f"Found {len(audio_files)} audio files")
    
    for audio_file in tqdm(audio_files, desc="Labeling files"):
        # Try to infer label from path or filename
        path_str = str(audio_file).lower()
        
        # Check if file contains drone label
        if 'drone' in path_str and 'no' not in path_str:
            label = 1
        elif 'no_drone' in path_str or 'nondrone' in path_str:
            label = 0
        elif 'background' in path_str or 'noise' in path_str:
            label = 0
        else:
            # Try to read from parent folder name
            parent_name = audio_file.parent.name.lower()
            if 'drone' in parent_name and 'no' not in parent_name:
                label = 1
            else:
                label = 0
        
        file_list.append(str(audio_file))
        label_list.append(label)
    
    print(f"✅ Labeled {len(file_list)} files")
    print(f"   Drone samples: {sum(label_list)}")
    print(f"   No-drone samples: {len(label_list) - sum(label_list)}")
    
    return file_list, label_list


def label_esc50_dataset(data_dir):
    """
    Label ESC-50 dataset
    All files are non-drone (background sounds)
    
    Returns:
        file_list, label_list
    """
    print("\n📁 Processing ESC-50 Dataset...")
    
    data_path = Path(data_dir)
    audio_files = collect_audio_files(data_path)
    
    print(f"Found {len(audio_files)} audio files")
    
    # All ESC-50 files are non-drone
    file_list = [str(f) for f in audio_files]
    label_list = [0] * len(file_list)
    
    print(f"✅ Added {len(file_list)} non-drone samples")
    
    return file_list, label_list


def filter_valid_files(file_list, label_list, sr=16000, duration=1.0):
    """
    Filter out corrupted or silent audio files
    
    Returns:
        filtered_file_list, filtered_label_list
    """
    print("\n🔍 Filtering valid audio files...")
    
    valid_files = []
    valid_labels = []
    
    for file_path, label in tqdm(zip(file_list, label_list), total=len(file_list), desc="Validating"):
        try:
            # Try to load audio
            audio, _ = load_audio(file_path, sr=sr, duration=duration)
            
            if audio is None:
                continue
            
            # Check if silent
            if is_silent(audio, threshold=0.001):
                continue
            
            # Check duration
            if len(audio) < sr * duration * 0.5:  # At least 50% of target duration
                continue
            
            valid_files.append(file_path)
            valid_labels.append(label)
            
        except Exception as e:
            # Skip corrupted files
            continue
    
    print(f"✅ Valid files: {len(valid_files)} / {len(file_list)}")
    print(f"   Removed: {len(file_list) - len(valid_files)} corrupted/silent files")
    
    return valid_files, valid_labels


def balance_dataset(file_list, label_list, balance_ratio=1.0):
    """
    Balance dataset by undersampling majority class
    
    Args:
        file_list: List of file paths
        label_list: List of labels
        balance_ratio: Ratio of majority to minority (1.0 = fully balanced)
    
    Returns:
        balanced_file_list, balanced_label_list
    """
    print("\n⚖️  Balancing dataset...")
    
    files = np.array(file_list)
    labels = np.array(label_list)
    
    # Count classes
    drone_mask = labels == 1
    nondrone_mask = labels == 0
    
    n_drone = drone_mask.sum()
    n_nondrone = nondrone_mask.sum()
    
    print(f"Original distribution:")
    print(f"   Drone: {n_drone}")
    print(f"   No-drone: {n_nondrone}")
    
    # Determine which class to undersample
    if n_drone > n_nondrone:
        # Undersample drone
        target_size = int(n_nondrone * balance_ratio)
        drone_indices = np.where(drone_mask)[0]
        selected_drone = np.random.choice(drone_indices, size=target_size, replace=False)
        
        balanced_indices = np.concatenate([selected_drone, np.where(nondrone_mask)[0]])
    else:
        # Undersample non-drone
        target_size = int(n_drone * balance_ratio)
        nondrone_indices = np.where(nondrone_mask)[0]
        selected_nondrone = np.random.choice(nondrone_indices, size=target_size, replace=False)
        
        balanced_indices = np.concatenate([np.where(drone_mask)[0], selected_nondrone])
    
    # Shuffle
    np.random.shuffle(balanced_indices)
    
    balanced_files = files[balanced_indices].tolist()
    balanced_labels = labels[balanced_indices].tolist()
    
    print(f"Balanced distribution:")
    print(f"   Drone: {sum(balanced_labels)}")
    print(f"   No-drone: {len(balanced_labels) - sum(balanced_labels)}")
    
    return balanced_files, balanced_labels


def split_dataset(file_list, label_list, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Split dataset into train/val/test sets
    
    Returns:
        Dictionary with train/val/test splits
    """
    print("\n✂️  Splitting dataset...")
    
    np.random.seed(seed)
    
    files = np.array(file_list)
    labels = np.array(label_list)
    
    # Shuffle
    indices = np.arange(len(files))
    np.random.shuffle(indices)
    
    files = files[indices]
    labels = labels[indices]
    
    # Calculate split points
    n_total = len(files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # Split
    train_files = files[:n_train].tolist()
    train_labels = labels[:n_train].tolist()
    
    val_files = files[n_train:n_train+n_val].tolist()
    val_labels = labels[n_train:n_train+n_val].tolist()
    
    test_files = files[n_train+n_val:].tolist()
    test_labels = labels[n_train+n_val:].tolist()
    
    print(f"Split sizes:")
    print(f"   Train: {len(train_files)} ({len(train_files)/n_total*100:.1f}%)")
    print(f"   Val: {len(val_files)} ({len(val_files)/n_total*100:.1f}%)")
    print(f"   Test: {len(test_files)} ({len(test_files)/n_total*100:.1f}%)")
    
    splits = {
        'train_files': train_files,
        'train_labels': train_labels,
        'val_files': val_files,
        'val_labels': val_labels,
        'test_files': test_files,
        'test_labels': test_labels
    }
    
    return splits


def main():
    """Main preprocessing function"""
    
    print("="*60)
    print("NIGEHBAAN EAR - DATA PREPROCESSING")
    print("="*60)
    
    # Load config
    config_path = PROJECT_ROOT / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seed
    np.random.seed(config['project']['seed'])
    
    # Paths
    hf_drone_path = PROJECT_ROOT / config['paths']['datasets']['huggingface_drone']
    esc50_path = PROJECT_ROOT / config['paths']['datasets']['esc50']
    metadata_dir = PROJECT_ROOT / config['data']['metadata_dir']
    metadata_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect and label datasets
    all_files = []
    all_labels = []
    
    # 1. HuggingFace Drone Dataset
    if hf_drone_path.exists():
        hf_files, hf_labels = label_huggingface_dataset(hf_drone_path)
        all_files.extend(hf_files)
        all_labels.extend(hf_labels)
    else:
        print(f"⚠️  HuggingFace dataset not found at {hf_drone_path}")
    
    # 2. ESC-50 Dataset
    if esc50_path.exists():
        esc_files, esc_labels = label_esc50_dataset(esc50_path)
        all_files.extend(esc_files)
        all_labels.extend(esc_labels)
    else:
        print(f"⚠️  ESC-50 dataset not found at {esc50_path}")
    
    if len(all_files) == 0:
        print("\n❌ No datasets found! Please download datasets first.")
        print("Run: python src/data/download_datasets.py")
        return
    
    print(f"\n📊 Total collected: {len(all_files)} files")
    
    # Filter valid files
    valid_files, valid_labels = filter_valid_files(
        all_files,
        all_labels,
        sr=config['data']['sample_rate'],
        duration=config['data']['duration']
    )
    
    # Balance dataset (optional)
    if config['data']['balance_classes']:
        valid_files, valid_labels = balance_dataset(
            valid_files,
            valid_labels,
            balance_ratio=config['data']['drone_to_nondrone_ratio']
        )
    
    # Split dataset
    splits = split_dataset(
        valid_files,
        valid_labels,
        train_ratio=config['data']['train_ratio'],
        val_ratio=config['data']['val_ratio'],
        test_ratio=config['data']['test_ratio'],
        seed=config['project']['seed']
    )
    
    # Save metadata
    metadata_path = metadata_dir / 'dataset_splits.json'
    with open(metadata_path, 'w') as f:
        json.dump(splits, f, indent=2)
    
    print(f"\n✅ Saved dataset splits to {metadata_path}")
    
    # Save summary
    summary = {
        'total_files': len(valid_files),
        'train_size': len(splits['train_files']),
        'val_size': len(splits['val_files']),
        'test_size': len(splits['test_files']),
        'drone_samples': sum(valid_labels),
        'nondrone_samples': len(valid_labels) - sum(valid_labels),
        'sample_rate': config['data']['sample_rate'],
        'duration': config['data']['duration']
    }
    
    summary_path = metadata_dir / 'dataset_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✅ Saved dataset summary to {summary_path}")
    
    print("\n" + "="*60)
    print("✅ Preprocessing completed!")
    print("="*60)
    print("\nNext steps:")
    print("1. Train CNN: python src/training/train_cnn.py")
    print("2. Train CRNN: python src/training/train_crnn.py")
    print("="*60)


if __name__ == "__main__":
    main()
