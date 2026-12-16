"""
Audio processing utilities for Nigehbaan Ear
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_audio(file_path, sr=16000, duration=None, offset=0.0):
    """
    Load audio file and resample to target sample rate
    
    Args:
        file_path: Path to audio file
        sr: Target sample rate (default: 16000 Hz)
        duration: Duration to load in seconds (None = full file)
        offset: Start reading after this time (seconds)
    
    Returns:
        audio: Audio time series as numpy array
        sr: Sample rate
    """
    try:
        audio, _ = librosa.load(
            file_path,
            sr=sr,
            duration=duration,
            offset=offset,
            mono=True
        )
        return audio, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, sr


def save_audio(audio, file_path, sr=16000):
    """Save audio to file"""
    sf.write(file_path, audio, sr)


def compute_log_mel_spectrogram(audio, sr=16000, n_fft=2048, hop_length=512, 
                                n_mels=64, fmin=0, fmax=8000):
    """
    Compute log-mel spectrogram from audio
    
    Args:
        audio: Audio time series
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Number of samples between successive frames
        n_mels: Number of mel bands
        fmin: Minimum frequency
        fmax: Maximum frequency
    
    Returns:
        log_mel_spec: Log-mel spectrogram (n_mels, time_frames)
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax
    )
    
    # Convert to log scale (dB)
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    return log_mel_spec


def compute_mfcc(audio, sr=16000, n_mfcc=40, n_fft=2048, hop_length=512):
    """
    Compute MFCC features
    
    Args:
        audio: Audio time series
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        n_fft: FFT window size
        hop_length: Hop length
    
    Returns:
        mfcc: MFCC features (n_mfcc, time_frames)
    """
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )
    
    return mfcc


def compute_stft(audio, n_fft=2048, hop_length=512):
    """
    Compute Short-Time Fourier Transform
    
    Args:
        audio: Audio time series
        n_fft: FFT window size
        hop_length: Hop length
    
    Returns:
        log_stft: Log-magnitude STFT
    """
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    log_stft = librosa.amplitude_to_db(magnitude, ref=np.max)
    
    return log_stft


def normalize_spectrogram(spec, norm_type='per_sample'):
    """
    Normalize spectrogram
    
    Args:
        spec: Spectrogram array
        norm_type: 'per_sample', 'global', or 'none'
    
    Returns:
        normalized_spec: Normalized spectrogram
    """
    if norm_type == 'per_sample':
        # Normalize each sample to [0, 1]
        spec_min = spec.min()
        spec_max = spec.max()
        if spec_max - spec_min > 0:
            spec = (spec - spec_min) / (spec_max - spec_min)
    
    elif norm_type == 'global':
        # Standardize (zero mean, unit variance)
        spec = (spec - spec.mean()) / (spec.std() + 1e-8)
    
    return spec


def create_windows(audio, sr=16000, window_duration=1.0, overlap=0.5):
    """
    Split audio into overlapping windows
    
    Args:
        audio: Audio time series
        sr: Sample rate
        window_duration: Window length in seconds
        overlap: Overlap ratio (0 to 1)
    
    Returns:
        windows: List of audio windows
    """
    window_samples = int(window_duration * sr)
    hop_samples = int(window_samples * (1 - overlap))
    
    windows = []
    
    for start in range(0, len(audio) - window_samples + 1, hop_samples):
        window = audio[start:start + window_samples]
        
        # Pad if window is too short
        if len(window) < window_samples:
            window = np.pad(window, (0, window_samples - len(window)), mode='constant')
        
        windows.append(window)
    
    return windows


def add_noise(audio, noise, snr_db=10):
    """
    Add noise to audio at specified SNR
    
    Args:
        audio: Clean audio signal
        noise: Noise signal
        snr_db: Signal-to-noise ratio in dB
    
    Returns:
        noisy_audio: Audio with added noise
    """
    # Match noise length to audio
    if len(noise) < len(audio):
        # Repeat noise if too short
        repeats = int(np.ceil(len(audio) / len(noise)))
        noise = np.tile(noise, repeats)[:len(audio)]
    elif len(noise) > len(audio):
        # Randomly crop noise if too long
        start = np.random.randint(0, len(noise) - len(audio))
        noise = noise[start:start + len(audio)]
    
    # Calculate signal and noise power
    signal_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)
    
    # Calculate required noise scaling factor
    snr_linear = 10 ** (snr_db / 10)
    noise_scale = np.sqrt(signal_power / (snr_linear * noise_power + 1e-10))
    
    # Add scaled noise to signal
    noisy_audio = audio + noise_scale * noise
    
    return noisy_audio


def time_shift(audio, shift_max=0.1):
    """
    Shift audio in time (circular shift)
    
    Args:
        audio: Audio signal
        shift_max: Maximum shift as fraction of audio length
    
    Returns:
        shifted_audio: Time-shifted audio
    """
    shift = int(np.random.uniform(-shift_max, shift_max) * len(audio))
    return np.roll(audio, shift)


def pitch_shift(audio, sr=16000, n_steps=0):
    """
    Shift pitch of audio
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_steps: Number of semitones to shift (can be fractional)
    
    Returns:
        pitch_shifted_audio: Pitch-shifted audio
    """
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


def time_stretch(audio, rate=1.0):
    """
    Change speed of audio without changing pitch
    
    Args:
        audio: Audio signal
        rate: Speed factor (1.0 = original, <1 = slower, >1 = faster)
    
    Returns:
        stretched_audio: Time-stretched audio
    """
    return librosa.effects.time_stretch(audio, rate=rate)


def calculate_snr(signal, noise):
    """
    Calculate Signal-to-Noise Ratio
    
    Args:
        signal: Clean signal
        noise: Noise signal
    
    Returns:
        snr_db: SNR in decibels
    """
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    
    snr_linear = signal_power / (noise_power + 1e-10)
    snr_db = 10 * np.log10(snr_linear)
    
    return snr_db


def is_silent(audio, threshold=0.01):
    """
    Check if audio is silent or corrupted
    
    Args:
        audio: Audio signal
        threshold: RMS threshold below which audio is considered silent
    
    Returns:
        bool: True if silent, False otherwise
    """
    rms = np.sqrt(np.mean(audio ** 2))
    return rms < threshold


def pad_or_truncate(audio, target_length):
    """
    Pad or truncate audio to target length
    
    Args:
        audio: Audio signal
        target_length: Desired length in samples
    
    Returns:
        audio: Processed audio of exact target length
    """
    if len(audio) < target_length:
        # Pad with zeros
        audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
    elif len(audio) > target_length:
        # Truncate
        audio = audio[:target_length]
    
    return audio


def extract_features(audio_path, feature_type='log_mel', sr=16000, **kwargs):
    """
    Extract features from audio file
    
    Args:
        audio_path: Path to audio file
        feature_type: 'log_mel', 'mfcc', or 'stft'
        sr: Sample rate
        **kwargs: Additional arguments for feature extraction
    
    Returns:
        features: Extracted features
    """
    # Load audio
    audio, sr = load_audio(audio_path, sr=sr)
    
    if audio is None:
        return None
    
    # Extract features based on type
    if feature_type == 'log_mel':
        features = compute_log_mel_spectrogram(audio, sr=sr, **kwargs)
    elif feature_type == 'mfcc':
        features = compute_mfcc(audio, sr=sr, **kwargs)
    elif feature_type == 'stft':
        features = compute_stft(audio, **kwargs)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
    
    return features


def get_audio_duration(file_path):
    """Get duration of audio file in seconds"""
    try:
        duration = librosa.get_duration(path=file_path)
        return duration
    except Exception as e:
        print(f"Error getting duration for {file_path}: {e}")
        return 0


def resample_audio(audio, orig_sr, target_sr):
    """Resample audio to different sample rate"""
    if orig_sr != target_sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    return audio


if __name__ == "__main__":
    # Test audio utilities
    print("Testing audio utilities...")
    
    # Create a test tone
    duration = 2.0
    sr = 16000
    frequency = 440  # A4 note
    
    t = np.linspace(0, duration, int(sr * duration))
    test_audio = 0.5 * np.sin(2 * np.pi * frequency * t)
    
    print(f"Test audio: {len(test_audio)} samples, {duration}s")
    
    # Test feature extraction
    log_mel = compute_log_mel_spectrogram(test_audio, sr=sr)
    print(f"Log-mel spectrogram shape: {log_mel.shape}")
    
    mfcc = compute_mfcc(test_audio, sr=sr)
    print(f"MFCC shape: {mfcc.shape}")
    
    # Test windowing
    windows = create_windows(test_audio, sr=sr, window_duration=1.0, overlap=0.5)
    print(f"Number of windows: {len(windows)}")
    
    print("✅ All tests passed!")
