"""
Download datasets for Nigehbaan Ear project
"""

import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
import urllib.request
import zipfile
import tarfile
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))


class DownloadProgressBar(tqdm):
    """Progress bar for downloads"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file from URL with progress bar"""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def download_huggingface_drone_dataset(output_dir="data/raw/huggingface_drone"):
    """
    Download drone audio dataset from HuggingFace
    Dataset: geronimobasso/drone-audio-detection-samples
    Size: ~6.81 GB
    Contains: 180,320 clips (163,591 drone / 16,729 no-drone)
    """
    print("\n" + "="*60)
    print("📥 Downloading HuggingFace Drone Dataset")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        print(f"Downloading to: {output_path}")
        print("This may take 15-30 minutes depending on your connection...")
        
        snapshot_download(
            repo_id="geronimobasso/drone-audio-detection-samples",
            repo_type="dataset",
            local_dir=str(output_path),
            local_dir_use_symlinks=False
        )
        
        print("✅ HuggingFace Drone Dataset downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading HuggingFace dataset: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples")
        print("2. Click 'Files and versions'")
        print("3. Download the dataset files")
        print(f"4. Extract to: {output_path}")
        return False


def download_esc50(output_dir="data/raw/esc50"):
    """
    Download ESC-50 dataset for environmental sounds
    Size: ~600 MB
    Contains: 2,000 environmental audio clips (50 classes)
    """
    print("\n" + "="*60)
    print("📥 Downloading ESC-50 Dataset")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    zip_path = output_path / "ESC-50-master.zip"
    
    try:
        if not zip_path.exists():
            url = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
            print(f"Downloading from: {url}")
            download_url(url, str(zip_path))
        
        print("Extracting files...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_path)
        
        # Clean up
        zip_path.unlink()
        
        print("✅ ESC-50 Dataset downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading ESC-50: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://github.com/karolpiczak/ESC-50")
        print("2. Download the dataset")
        print(f"3. Extract to: {output_path}")
        return False


def download_urbansound8k(output_dir="data/raw/urbansound8k"):
    """
    Download UrbanSound8K dataset (optional)
    Size: ~6 GB
    Note: Requires manual download due to license agreement
    """
    print("\n" + "="*60)
    print("📥 UrbanSound8K Dataset (Manual Download Required)")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("\n⚠️  UrbanSound8K requires manual download:")
    print("1. Visit: https://urbansounddataset.weebly.com/urbansound8k.html")
    print("2. Fill out the form to agree to the license")
    print("3. Download UrbanSound8K.tar.gz")
    print(f"4. Extract to: {output_path}")
    print("\n✨ Optional: This dataset is not required but can improve robustness")
    
    return False


def verify_downloads():
    """Verify downloaded datasets"""
    print("\n" + "="*60)
    print("🔍 Verifying Downloads")
    print("="*60)
    
    datasets = {
        "HuggingFace Drone": "data/raw/huggingface_drone",
        "ESC-50": "data/raw/esc50",
        "UrbanSound8K (optional)": "data/raw/urbansound8k"
    }
    
    for name, path in datasets.items():
        path_obj = Path(path)
        if path_obj.exists():
            # Count audio files
            audio_files = list(path_obj.rglob("*.wav")) + list(path_obj.rglob("*.mp3"))
            print(f"✅ {name}: {len(audio_files)} audio files found")
        else:
            print(f"❌ {name}: Not found at {path}")


def create_directory_structure():
    """Create necessary directories"""
    print("\n" + "="*60)
    print("📁 Creating Directory Structure")
    print("="*60)
    
    directories = [
        "data/raw",
        "data/processed",
        "data/metadata",
        "weights",
        "experiments/results",
        "experiments/logs",
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        # Create .gitkeep to track empty directories
        (Path(dir_path) / ".gitkeep").touch()
    
    print("✅ Directory structure created")


def main():
    """Main download function"""
    print("\n" + "="*60)
    print("🚀 NIGEHBAAN EAR - Dataset Download")
    print("="*60)
    
    # Create directory structure
    create_directory_structure()
    
    # Download datasets
    datasets_to_download = {
        "1": ("HuggingFace Drone Dataset (Required - 6.81 GB)", download_huggingface_drone_dataset),
        "2": ("ESC-50 (Recommended - 600 MB)", download_esc50),
        "3": ("UrbanSound8K (Optional - 6 GB, Manual)", download_urbansound8k),
    }
    
    print("\nAvailable datasets:")
    for key, (name, _) in datasets_to_download.items():
        print(f"  {key}. {name}")
    print("  4. Download all (1 + 2)")
    print("  5. Skip downloads")
    
    choice = input("\nSelect option (1-5) [default: 4]: ").strip() or "4"
    
    if choice == "1":
        download_huggingface_drone_dataset()
    elif choice == "2":
        download_esc50()
    elif choice == "3":
        download_urbansound8k()
    elif choice == "4":
        download_huggingface_drone_dataset()
        download_esc50()
    elif choice == "5":
        print("Skipping downloads...")
    else:
        print("Invalid choice. Exiting.")
        return
    
    # Verify downloads
    verify_downloads()
    
    print("\n" + "="*60)
    print("✅ Download process completed!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run: python src/data/preprocess.py")
    print("2. Run: python src/training/train_cnn.py")
    print("="*60)


if __name__ == "__main__":
    main()
