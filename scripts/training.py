import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

#########################################################
# CONFIGURATION
#########################################################

METADATA_CSV = r"D:\bioacoustic-species-monitoring\data\Preprocessed\preprocessed_metadata.csv"
BATCH_SIZE = 8
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class names (will be extracted from data)
CLASS_NAMES = ['Parus', 'Turdus', 'Sturnus', 'Corvus', 'Fringilla']

#########################################################
# DATASET CLASS
#########################################################

class BioacousticDataset(Dataset):
    def __init__(self, dataframe, label_to_idx):
        self.df = dataframe.reset_index(drop=True)
        self.label_to_idx = label_to_idx
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        npy_path = row['npy_path']
        label = row['species_label']
        
        # Load mel-spectrogram
        mel = np.load(npy_path)
        mel = torch.tensor(mel, dtype=torch.float32)
        
        # Ensure shape is (1, n_mels, time_frames)
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        
        # Convert label to index
        label_idx = self.label_to_idx[label]
        
        return mel, label_idx

#########################################################
# MODEL DEFINITION
#########################################################

class BioacousticCNN(nn.Module):
    def __init__(self, n_classes=5, in_channels=1):
        super().__init__()
        
        # Convolutional blocks
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc1 = nn.Linear(256, 128)
        self.dropout1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(64, n_classes)
    
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x

#########################################################
# TRAINING UTILITIES
#########################################################

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training', leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Validation', leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / total
    val_acc = correct / total
    return val_loss, val_acc

def evaluate_model(model, loader, device, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Testing'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Classification report
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=3)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    return cm, all_preds, all_labels

def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss plot
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, val_accs, 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("✅ Training history saved: training_history.png")
    plt.show()

def plot_confusion_matrix(cm, class_names):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - Bird Genus Classification', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✅ Confusion matrix saved: confusion_matrix.png")
    plt.show()

#########################################################
# MAIN TRAINING SCRIPT
#########################################################

def main():
    print("="*70)
    print("🦜 BIOACOUSTIC SPECIES CLASSIFIER - TRAINING")
    print("="*70)
    print(f"Device: {DEVICE}")
    
    # Load metadata
    df = pd.read_csv(METADATA_CSV)
    print(f"\n📊 Dataset Statistics:")
    print(f"Total samples: {len(df)}")
    print(f"Classes: {df['species_label'].nunique()}")
    print(f"\nClass distribution:")
    print(df['species_label'].value_counts())
    
    # Create label mapping
    unique_labels = sorted(df['species_label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    n_classes = len(unique_labels)
    
    print(f"\nLabel mapping: {label_to_idx}")
    
    # Split dataset
    train_df, temp_df = train_test_split(df, test_size=(TEST_SIZE + VAL_SIZE), 
                                          random_state=RANDOM_STATE, 
                                          stratify=df['species_label'])
    val_df, test_df = train_test_split(temp_df, test_size=TEST_SIZE/(TEST_SIZE + VAL_SIZE),
                                        random_state=RANDOM_STATE,
                                        stratify=temp_df['species_label'])
    
    print(f"\n📂 Data Split:")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    
    # Create datasets and dataloaders
    train_dataset = BioacousticDataset(train_df, label_to_idx)
    val_dataset = BioacousticDataset(val_df, label_to_idx)
    test_dataset = BioacousticDataset(test_df, label_to_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    model = BioacousticCNN(n_classes=n_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    print(f"\n🎯 Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")
    
    # Training loop
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0.0
    
    print(f"\n🚀 Starting training for {NUM_EPOCHS} epochs...")
    print("="*70)
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        
        scheduler.step(val_loss)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"✅ Best model saved! Val Acc: {val_acc:.4f}")
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    
    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs)
    
    # Load best model and evaluate on test set
    print("\n📊 Evaluating on test set...")
    model.load_state_dict(torch.load('best_model.pth'))
    cm, preds, labels = evaluate_model(model, test_loader, DEVICE, unique_labels)
    
    # Plot confusion matrix
    plot_confusion_matrix(cm, unique_labels)
    
    print("\n" + "="*70)
    print("🎉 ALL DONE!")
    print("="*70)
    print("Saved files:")
    print("  - best_model.pth (trained model weights)")
    print("  - training_history.png (loss/accuracy curves)")
    print("  - confusion_matrix.png (classification results)")
    print("="*70)

if __name__ == "__main__":
    torch.manual_seed(RANDOM_STATE)
    main()
