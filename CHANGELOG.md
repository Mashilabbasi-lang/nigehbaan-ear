# Changelog

All notable changes to the Nigehbaan Ear project will be documented in this file.

## [1.0.0] - 2024-12-19

### Added
- Initial project setup with complete structure
- CNN baseline model for drone detection
- CRNN model with temporal modeling
- Data preprocessing pipeline
- Training scripts for CNN and CRNN
- Evaluation metrics and visualization tools
- Real-time detection demo with microphone input
- Google Colab training notebook
- Dataset download scripts for HuggingFace and ESC-50
- Comprehensive documentation and README
- Configuration management with YAML
- Audio processing utilities (spectrograms, MFCC, augmentation)
- PyTorch dataset classes with augmentation support

### Project Structure
- `src/` - Source code (models, data, training, evaluation, utils)
- `configs/` - Configuration files
- `notebooks/` - Jupyter notebooks for experimentation
- `demo/` - Real-time detection demo
- `data/` - Dataset storage (gitignored)
- `weights/` - Trained model weights (gitignored)
- `experiments/` - Training results and logs

### Features
- Binary classification (drone vs no-drone)
- Log-mel spectrogram features
- Data augmentation (noise, time shift, pitch shift, SpecAugment)
- Temporal smoothing for real-time detection
- Support for edge deployment (quantization ready)
- Comprehensive evaluation metrics (accuracy, precision, recall, F1, AUC, FAR, MDR)

### Models
- **CNN**: 4-layer convolutional network with batch normalization
- **CRNN**: CNN + Bidirectional GRU for temporal modeling
- **LightweightCNN**: Smaller model for edge devices

### Datasets Supported
- HuggingFace Drone Audio Dataset (180K+ clips)
- ESC-50 Environmental Sounds
- UrbanSound8K (optional)

## [Unreleased]

### Planned
- Transfer learning with YAMNet
- Model quantization for Raspberry Pi
- SNR robustness experiments
- Multi-class drone classification (by type)
- Direction estimation with microphone array
- Web-based demo with Streamlit
- Docker containerization
- Continuous integration/deployment
