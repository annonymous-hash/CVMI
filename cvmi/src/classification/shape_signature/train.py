import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report

from .dataset import ShapeSignatureDataset
from src.utils.metrics import compute_classification_metrics
from src.utils.results_manager import ResultsManager

# --- 1D MODEL DEFINITION ---
class Shape1DNet(nn.Module):
    def __init__(self, num_classes=6):
        super(Shape1DNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 45, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# --- HELPER: SAVE METRICS ---
def save_metrics(y_true, y_pred, y_proba, config, fold_num, csv_path):
    metrics = compute_classification_metrics(y_true, y_pred, y_proba, config.CLASS_NUM_CLASSES)
    # Add per-class precision/recall/f1 if needed (omitted for brevity, same as your train.py)
    ResultsManager(csv_path).save_fold_metrics(fold_num, metrics)
    return metrics

# --- TRAINING LOOP ---
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0
    all_preds, all_targets, all_probas = [], [], []
    
    for inputs, targets in tqdm(loader, desc="Train 1D", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        
        loss_sum += loss.item()
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
        all_probas.extend(probs.detach().cpu().numpy())
        
    return loss_sum / len(loader), np.array(all_targets), np.array(all_preds), np.array(all_probas)

def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets, all_probas = [], [], []
    
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Eval 1D", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probas.extend(probs.cpu().numpy())
            
    return np.array(all_targets), np.array(all_preds), np.array(all_probas)

# --- MAIN ENTRY POINT ---
def main_train_shape_signature(config, train_df, val_df, test_df):
    print(f"\n----- Shape Signature Approach: Fold {config.CURRENT_FOLD} -----")
    
    # 1. Output Directory for this fold
    fold_out_dir = os.path.join(config.PATH_FOLD_OUTPUT, "classification_shape_sig")
    os.makedirs(fold_out_dir, exist_ok=True)
    model_save_path = os.path.join(fold_out_dir, "shape_model_best.pth")

    # 2. Datasets & Loaders
    train_ds = ShapeSignatureDataset(train_df, config)
    val_ds = ShapeSignatureDataset(val_df, config)
    test_ds = ShapeSignatureDataset(test_df, config)
    
    train_loader = DataLoader(train_ds, batch_size=config.SHAPE_BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=config.SHAPE_BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.SHAPE_BATCH_SIZE, shuffle=False)

    # 3. Model & Setup
    model = Shape1DNet(num_classes=config.CLASS_NUM_CLASSES).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.SHAPE_LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    best_acc = 0.0
    patience_counter = 0
    best_val_metrics = None

    # 4. Training Loop
    for epoch in range(config.SHAPE_EPOCHS):
        t_loss, t_true, t_pred, t_proba = train_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
        v_true, v_pred, v_proba = evaluate(model, val_loader, config.DEVICE)
        
        # Simple accuracy for scheduler
        val_acc = (v_pred == v_true).mean()
        
        print(f"Epoch {epoch+1} | Loss: {t_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        scheduler.step(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            best_val_metrics = (v_true, v_pred, v_proba)
            # Save Train metrics at this peak
            save_metrics(t_true, t_pred, t_proba, config, config.CURRENT_FOLD, config.PATH_SHAPE_TRAIN_CSV)
            print(f"  >>> Best Model Saved! ({best_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.SHAPE_PATIENCE:
                print("Early Stopping.")
                break

    # 5. Save Val Metrics (Best)
    if best_val_metrics:
        save_metrics(*best_val_metrics, config, config.CURRENT_FOLD, config.PATH_SHAPE_VAL_CSV)

    # 6. Final Test Evaluation
    print("[INFO] Final Test Eval...")
    model.load_state_dict(torch.load(model_save_path))
    test_true, test_pred, test_proba = evaluate(model, test_loader, config.DEVICE)
    save_metrics(test_true, test_pred, test_proba, config, config.CURRENT_FOLD, config.PATH_SHAPE_TEST_CSV)