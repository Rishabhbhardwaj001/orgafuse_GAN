import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import timm
import matplotlib.pyplot as plt
import os
import json
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# 1. SETTINGS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "classifier_data"
EPOCHS = 10 
BATCH_SIZE = 8

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 2. UPDATED TRAINING ENGINE WITH VALIDATION & LOGGING
def train_research_model(model_name, mode):
    print(f"\n🚀 Starting Final Training for {model_name} on {mode} data...")
    
    # --- Data Splitting (80% Train, 20% Val) ---
    full_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/{mode}", transform=transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_db, val_db = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_db, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_db, batch_size=BATCH_SIZE, shuffle=False)

    # Architecture Selection
    if "swin" in model_name.lower():
        model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=2).to(DEVICE)
    else:
        model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=2).to(DEVICE)
        
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    history = {
        'train_loss': [], 'train_acc': [], 
        'val_loss': [], 'val_acc': [],
        'f1_score': []
    }
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            
            t_loss += loss.item()
            _, pred = torch.max(out, 1)
            t_correct += (pred == labels).sum().item()
            t_total += labels.size(0)

        # --- VALIDATION PHASE ---
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                loss = criterion(out, labels)
                v_loss += loss.item()
                _, pred = torch.max(out, 1)
                v_correct += (pred == labels).sum().item()
                v_total += labels.size(0)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Metrics Tracking
        train_acc = 100 * t_correct / t_total
        val_acc = 100 * v_correct / v_total
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary')
        
        history['train_loss'].append(t_loss/len(train_loader))
        history['train_acc'].append(train_acc)
        history['val_loss'].append(v_loss/len(val_loader))
        history['val_acc'].append(val_acc)
        history['f1_score'].append(f1)

        print(f"Epoch {epoch+1}/{EPOCHS} | T_Acc: {train_acc:.2f}% | V_Acc: {val_acc:.2f}% | F1: {f1:.4f}")

        # Best Model Checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{model_name}_{mode}_best.pth")
            print(f"⭐ New Best Model Saved: {val_acc:.2f}% accuracy")

    # Save numeric history for the Dashboard
    with open(f"{model_name}_{mode}_history.json", "w") as f:
        json.dump(history, f)
        
    return history

# 3. GENERATE ADVANCED IEEE GRAPHS
def save_ieee_research_graphs(results):
    plt.figure(figsize=(15, 10))
    
    # Chart 1: Accuracy (Train vs Val)
    plt.subplot(2, 1, 1)
    for name, h in results.items():
        plt.plot(h['train_acc'], label=f"{name} (Train)", linestyle='--')
        plt.plot(h['val_acc'], label=f"{name} (Val)", linewidth=2)
    plt.title('Performance Comparison: Training vs Validation Accuracy')
    plt.ylabel('Accuracy (%)'); plt.legend(); plt.grid(True)

    # Chart 2: Loss Curves
    plt.subplot(2, 1, 2)
    for name, h in results.items():
        plt.plot(h['train_loss'], label=f"{name} (Train Loss)", linestyle='--')
        plt.plot(h['val_loss'], label=f"{name} (Val Loss)", linewidth=2)
    plt.title('Loss Minimization Trends')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('IEEE_Performance_Graphs.png')
    print("\n📊 Research Graphs generated as 'IEEE_Performance_Graphs.png'")

if __name__ == "__main__":
    final_results = {}
    # Run the full Quad-Stream Pipeline
    final_results['Swin_RGB'] = train_research_model('Swin', 'rgb')
    final_results['Swin_Thermal'] = train_research_model('Swin', 'thermal')
    final_results['ViT_RGB'] = train_research_model('ViT', 'rgb')
    final_results['ViT_Thermal'] = train_research_model('ViT', 'thermal')
    
    save_ieee_research_graphs(final_results)