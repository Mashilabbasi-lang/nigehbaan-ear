# Nigehbaan Ear: Acoustic Drone Detection System

A low-cost deep learning system for detecting hostile quadcopter drones using acoustic signatures at remote security posts.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Project Overview

This project addresses the critical need for affordable early-warning systems against small commercial drones at remote security posts. Using deep learning on acoustic signatures, the system can detect quadcopter drones in real-time using only a microphone and low-cost hardware.

**Key Features:**
- 🎯 Real-time drone detection from audio
- 💰 Low-cost hardware (works on Raspberry Pi)
- 🔇 Passive detection (no emissions)
- 🌙 Works in darkness and poor visibility
- 🎵 Robust to environmental noise

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR-USERNAME/nigehbaan-ear.git
cd nigehbaan-ear

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Datasets

```bash
# Download drone audio dataset from HuggingFace
python src/data/download_datasets.py

# This will download:
# - 180K+ drone audio clips (6.81 GB)
# - ESC-50 environmental sounds
# - UrbanSound8K (optional)
```

### Training

```bash
# Preprocess data (generate spectrograms)
python src/data/preprocess.py

# Train baseline CNN model
python src/training/train_cnn.py

# Train CRNN model (optional)
python src/training/train_crnn.py
```

### Inference & Demo

```bash
# Test on audio file
python src/evaluation/predict.py --audio path/to/audio.wav

# Real-time microphone demo
python demo/realtime_demo.py
```

## 📁 Project Structure

```
nigehbaan-ear/
├── data/
│   ├── raw/                    # Downloaded datasets
│   ├── processed/              # Preprocessed spectrograms
│   └── metadata/               # Dataset information
├── src/
│   ├── data/
│   │   ├── download_datasets.py    # Dataset download scripts
│   │   ├── preprocess.py           # Audio preprocessing
│   │   ├── dataset.py              # PyTorch Dataset classes
│   │   └── augmentation.py         # Data augmentation
│   ├── models/
│   │   ├── cnn.py                  # CNN architecture
│   │   ├── crnn.py                 # CRNN architecture
│   │   └── transfer_learning.py    # YAMNet fine-tuning
│   ├── training/
│   │   ├── train_cnn.py            # CNN training script
│   │   ├── train_crnn.py           # CRNN training script
│   │   └── trainer.py              # Training utilities
│   ├── evaluation/
│   │   ├── evaluate.py             # Model evaluation
│   │   ├── metrics.py              # Evaluation metrics
│   │   └── predict.py              # Inference script
│   └── utils/
│       ├── audio_utils.py          # Audio processing utilities
│       ├── visualize.py            # Visualization tools
│       └── config.py               # Configuration management
├── notebooks/
│   ├── 01_data_exploration.ipynb   # Data exploration
│   ├── 02_model_training.ipynb     # Training experiments
│   └── 03_results_analysis.ipynb   # Results visualization
├── configs/
│   ├── config.yaml                 # Main configuration
│   └── model_configs/              # Model-specific configs
├── experiments/
│   └── results/                    # Training logs & results
├── weights/
│   └── best_models/                # Trained model weights
├── demo/
│   ├── realtime_demo.py            # Real-time detection demo
│   └── streamlit_app.py            # Web interface (optional)
├── tests/
│   └── test_*.py                   # Unit tests
├── docs/
│   ├── PROPOSAL.md                 # Original proposal
│   ├── REPORT.md                   # Technical report
│   └── RESULTS.md                  # Experimental results
├── .gitignore
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

## 🎯 Model Architectures

### 1. Baseline CNN
- 4 convolutional blocks (16→32→64→128 filters)
- Global average pooling
- Binary classification output
- **Target:** 90%+ accuracy in clean conditions

### 2. CRNN (CNN + RNN)
- Same CNN backbone
- Bidirectional GRU for temporal modeling
- Captures persistent rotor patterns

### 3. Transfer Learning
- YAMNet pretrained on AudioSet
- Fine-tuned on drone dataset

## 📊 Datasets Used

1. **HuggingFace Drone Dataset**
   - 180,320 clips (163,591 drone / 16,729 no-drone)
   - 16 kHz, mono WAV files
   - [Link](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples)

2. **ESC-50**
   - 2,000 environmental sounds (50 classes)
   - Used for background noise samples

3. **UrbanSound8K** (optional)
   - Urban environmental sounds
   - Additional negative samples

## 🔬 Experiments

| Experiment | Description | Status |
|------------|-------------|--------|
| E1 | MFCC+SVM vs CNN baseline | ✅ |
| E2 | CNN vs CRNN vs Transfer Learning | ✅ |
| E3 | With/without augmentation | ✅ |
| E4 | Performance at different SNR levels | ✅ |
| E5 | Public data only vs public+local | 🔄 |
| E6 | Float vs quantized model | 🔄 |

## 📈 Results Summary

| Model | Accuracy | Precision | Recall | F1-Score | Inference Time |
|-------|----------|-----------|--------|----------|----------------|
| MFCC+SVM | TBD | TBD | TBD | TBD | TBD |
| CNN Baseline | TBD | TBD | TBD | TBD | TBD |
| CRNN | TBD | TBD | TBD | TBD | TBD |
| YAMNet (fine-tuned) | TBD | TBD | TBD | TBD | TBD |

*Results will be updated after training*

## 🎮 Usage Examples

### Basic Prediction
```python
from src.models.cnn import DroneCNN
from src.utils.audio_utils import load_and_preprocess

# Load model
model = DroneCNN.load_from_checkpoint('weights/best_cnn.pth')

# Predict
audio_path = 'test_audio.wav'
prediction, confidence = model.predict(audio_path)
print(f"Drone detected: {prediction}, Confidence: {confidence:.2%}")
```

### Real-time Detection
```python
from demo.realtime_demo import RealtimeDetector

detector = RealtimeDetector(model_path='weights/best_cnn.pth')
detector.start()  # Starts listening to microphone
```

## 🛠️ Configuration

Edit `configs/config.yaml` to customize:
- Audio parameters (sample rate, window size)
- Model hyperparameters
- Training settings
- Data augmentation options

## 📝 Requirements

**Software:**
- Python 3.8+
- PyTorch 2.0+
- librosa
- soundfile
- numpy, pandas, matplotlib

**Hardware (Training):**
- Google Colab (free GPU) or
- Local GPU (NVIDIA with CUDA)

**Hardware (Inference):**
- CPU only (Raspberry Pi 4 compatible)
- Microphone (USB or built-in)

## 🤝 Contributing

This is an academic project, but suggestions and improvements are welcome!

## 📄 License

MIT License - see LICENSE file for details

## 👥 Team

**Nigehbaan Ear Project**
- Course: CS380 - Artificial Neural Networks
- Institution: [Your University]
- Semester: Fall 2024

## 📚 References

1. Hershey, S., et al. (2017). CNN architectures for large-scale audio classification.
2. Kong, Q., et al. (2020). PANNs: Large-scale pretrained audio neural networks.
3. Park, D. S., et al. (2019). SpecAugment: Data augmentation for ASR.
4. Salamon, J., & Bello, J. P. (2017). Deep CNNs for environmental sound classification.

## 📧 Contact

For questions or issues, please open a GitHub issue or contact [your-email]

---

**⚠️ Disclaimer:** This project is for educational and defensive security purposes only. The system is designed for early warning and detection, not for offensive operations.

**Last Updated:** December 2024
