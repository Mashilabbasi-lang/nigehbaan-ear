"""
Training script for CNN model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import sys
import yaml
import argparse
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.cnn import DroneCNN, create_model
from src.data.dataset import create_dataloaders, load_dataset_metadata
from src.evaluation.metrics import calculate_metrics, plot_training_history


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    
    for batch_idx, (features, labels) in enumerate(pbar):
        features = features.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        
        preds = (outputs > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Calculate metrics
    epoch_loss = running_loss / len(train_loader)
    metrics = calculate_metrics(np.array(all_labels), np.array(all_preds))
    
    return epoch_loss, metrics


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        
        for features, labels in pbar:
            features = features.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(outputs.cpu().numpy())
    
    val_loss = running_loss / len(val_loader)
    metrics = calculate_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
    
    return val_loss, metrics


def train_model(config_path='configs/config.yaml'):
    """Main training function"""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("NIGEHBAAN EAR - CNN TRAINING")
    print("="*60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Set random seed
    torch.manual_seed(config['project']['seed'])
    np.random.seed(config['project']['seed'])
    
    # Load dataset metadata
    print("\nLoading dataset metadata...")
    metadata_path = Path(config['data']['metadata_dir']) / 'dataset_splits.json'
    
    if not metadata_path.exists():
        print(f"❌ Metadata not found at {metadata_path}")
        print("Please run preprocessing first: python src/data/preprocess.py")
        return
    
    metadata = load_dataset_metadata(metadata_path)
    
    print(f"Train samples: {len(metadata['train_files'])}")
    print(f"Val samples: {len(metadata['val_files'])}")
    print(f"Test samples: {len(metadata['test_files'])}")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        metadata['train_files'],
        metadata['train_labels'],
        metadata['val_files'],
        metadata['val_labels'],
        metadata['test_files'],
        metadata['test_labels'],
        batch_size=config['training']['batch_size'],
        num_workers=config['hardware']['num_workers'],
        config=config['features']
    )
    
    # Create model
    print("\nCreating model...")
    model = DroneCNN(
        input_channels=1,
        filters=config['model']['cnn']['filters'],
        dropout=config['model']['cnn']['dropout']
    )
    model = model.to(device)
    
    total_params, trainable_params = model.count_parameters()
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=config['training']['lr_scheduler']['patience'],
        factor=config['training']['lr_scheduler']['factor']
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'train_f1': [],
        'val_f1': []
    }
    
    # Training loop
    num_epochs = config['training']['num_epochs']
    best_val_loss = float('inf')
    best_val_f1 = 0
    patience_counter = 0
    
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    for epoch in range(num_epochs):
        # Train
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])
        
        # Print epoch results
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | Train F1: {train_metrics['f1']:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1']:.4f}")
        
        # Get current F1 score
        val_f1 = val_metrics['f1']
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save checkpoint
            save_path = Path(config['paths']['weights']) / 'best_cnn_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_f1': val_f1,
                'config': config
            }, save_path)
            
            print(f"✅ Saved best model (F1: {val_f1:.4f})")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['training']['early_stopping']['patience']:
            print(f"\n⚠️  Early stopping triggered after {epoch+1} epochs")
            break
        
        print("-"*60)
    
    # Save final model
    final_path = Path(config['paths']['weights']) / 'final_cnn_model.pth'
    torch.save(model.state_dict(), final_path)
    print(f"\n✅ Saved final model to {final_path}")
    
    # Plot training history
    print("\nPlotting training history...")
    plot_path = Path(config['paths']['results']) / 'training_history_cnn.png'
    plot_training_history(history, save_path=plot_path)
    
    # Test on test set
    print("\n" + "="*60)
    print("Evaluating on test set...")
    print("="*60)
    
    # Load best model
    checkpoint = torch.load(Path(config['paths']['weights']) / 'best_cnn_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_metrics = validate(model, test_loader, criterion, device)
    
    print(f"\nTest Results:")
    print(f"Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1-Score: {test_metrics['f1']:.4f}")
    if 'auc' in test_metrics:
        print(f"AUC: {test_metrics['auc']:.4f}")
    
    print("\n" + "="*60)
    print("✅ Training completed!")
    print("="*60)
    
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train CNN model for drone detection')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    train_model(args.config)
