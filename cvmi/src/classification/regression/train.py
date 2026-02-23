import os
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, confusion_matrix

from .dataset import CvmMultiInputDataset
from .model import CVMRegressor  # <--- UPDATED IMPORT
from .data_prep import run_data_prep
from src.utils.results_manager import ResultsManager
from src.utils.metrics import compute_classification_metrics

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def create_one_hot_probs(preds, num_classes):
    """
    Creates a one-hot probability vector based on the rounded prediction.
    This ensures compatibility with the ResultsManager and Metrics calculations
    which expect a probability distribution.
    """
    preds = np.array(preds)
    B = len(preds)
    probs = np.zeros((B, num_classes))
    probs[np.arange(B), preds] = 1.0
    return probs

def train_one_epoch(model, loader, optimizer, criterion_fn, device, config):
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    
    all_preds, all_labels = [], []

    for batch in tqdm(loader, leave=False, desc="Training"):
        # REGRESSION: Labels must be float for MSE
        labels = batch["label"].float().to(device).view(-1, 1)
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k != "label"}
        
        optimizer.zero_grad()
        outputs = model(batch_gpu)  # Shape: (B, 1)
        
        # === MSE LOSS ===
        loss = criterion_fn(outputs, labels)
        
        # Track MAE for interpretability
        with torch.no_grad():
            mae = torch.abs(outputs - labels).mean()
            total_mae += mae.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLASS_GRAD_CLIP)
        optimizer.step()
        
        total_loss += loss.item()
        
        # REGRESSION → CLASSIFICATION
        preds = torch.round(outputs).long().clamp(
            0, config.CLASS_NUM_CLASSES - 1
        ).view(-1)
        
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.long().view(-1).detach().cpu().numpy())

    all_probs = create_one_hot_probs(all_preds, config.CLASS_NUM_CLASSES)
    avg_mae = total_mae / len(loader)
    
    return (
        total_loss / len(loader),
        np.array(all_labels),
        np.array(all_preds),
        all_probs,
        avg_mae
    )

@torch.no_grad()
def evaluate_model(model, loader, device, config):
    model.eval()
    all_preds, all_labels = [], []
    
    for batch in loader:
        labels = batch["label"].float().to(device).view(-1, 1)
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k != "label"}
        
        outputs = model(batch_gpu)
        
        preds = torch.round(outputs).long().clamp(
            0, config.CLASS_NUM_CLASSES - 1
        ).view(-1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.long().view(-1).cpu().numpy())
        
    all_probs = create_one_hot_probs(all_preds, config.CLASS_NUM_CLASSES)
    return np.array(all_labels), np.array(all_preds), all_probs

def save_metrics_to_csv(y_true, y_pred, y_proba, config, fold_num, csv_path):
    metrics = compute_classification_metrics(
        y_true, y_pred, y_proba, config.CLASS_NUM_CLASSES
    )
    
    cls_report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    
    for cls_idx in range(config.CLASS_NUM_CLASSES):
        str_idx = str(cls_idx)
        if str_idx in cls_report:
            stage_num = cls_idx + 1
            metrics[f'Stage_{stage_num}_Prec'] = cls_report[str_idx]['precision']
            metrics[f'Stage_{stage_num}_Rec'] = cls_report[str_idx]['recall']
            metrics[f'Stage_{stage_num}_F1'] = cls_report[str_idx]['f1-score']
    
    ResultsManager(csv_path).save_fold_metrics(fold_num, metrics)

def clean_previous_results(config):
    if config.CURRENT_FOLD == 1:
        print("[INFO] Cleaning previous CSV results for Individual Regression...")
        files_to_clean = [
            config.PATH_INDIV_REG_TRAIN_CSV,
            config.PATH_INDIV_REG_VAL_CSV,
            config.PATH_INDIV_REG_TEST_CSV
        ]
        for f in files_to_clean:
            if os.path.exists(f):
                os.remove(f)
                print(f" -> Removed {f}")

def main_train_regression(config):
    # =========================================================================
    # >>> BACKBONE SELECTION <
    BACKBONE_NAME = 'convnext_base'
    # =========================================================================

    print(f"\n----- Individual Regression ({BACKBONE_NAME}): Fold {config.CURRENT_FOLD} -----")
    set_seed(config.RANDOM_SEED)
    
    clean_previous_results(config)

    output_dir = config.PATH_CLASS_INDIVIDUAL_REG_OUTPUT
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Run Data Preparation
    feature_csv_path = run_data_prep(config)
    
    # 2. Load Data
    df = pd.read_csv(feature_csv_path)
    df['stage_label'] = df['stage_label'].astype(int)
    df['label'] = df['stage_label'] - 1  # 0–5 regression targets

    fold_str = f"Fold_{config.CURRENT_FOLD}"
    train_df = df[df['input_image_path'].str.contains(f"{fold_str}/Train", regex=False)].reset_index(drop=True)
    val_df   = df[df['input_image_path'].str.contains(f"{fold_str}/Val", regex=False)].reset_index(drop=True)
    test_df  = df[df['input_image_path'].str.contains(f"{fold_str}/Test", regex=False)].reset_index(drop=True)
    
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 3. Loaders
    dl_train = DataLoader(
        CvmMultiInputDataset(train_df, config, is_train=True),
        batch_size=config.CLASS_BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    dl_val = DataLoader(
        CvmMultiInputDataset(val_df, config, is_train=False),
        batch_size=config.CLASS_BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )
    
    dl_test = DataLoader(
        CvmMultiInputDataset(test_df, config, is_train=False),
        batch_size=config.CLASS_BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    # 4. Model
    model = CVMRegressor(
        config.CLASS_NUM_CLASSES,
        backbone_type=BACKBONE_NAME
    ).to(config.DEVICE)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.CLASS_LR,
        weight_decay=config.CLASS_WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=15, T_mult=2
    )
    
    # === MSE LOSS FOR REGRESSION ===
    criterion = nn.MSELoss()
    
    best_acc = 0.0
    patience = 0
    
    model_save_path = os.path.join(
        output_dir,
        f"best_individual_model_regression_{BACKBONE_NAME}.pth"
    )

    # 6. Training Loop
    for epoch in range(1, config.CLASS_EPOCHS + 1):
        train_loss, t_true, t_pred, t_proba, train_mae = train_one_epoch(
            model, dl_train, optimizer, criterion, config.DEVICE, config
        )
        
        y_true, y_pred, y_proba = evaluate_model(
            model, dl_val, config.DEVICE, config
        )
        
        val_acc = accuracy_score(y_true, y_pred)
        
        print(
            f"Epoch {epoch} | "
            f"Loss (MSE): {train_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )
        
        scheduler.step()
        
        if val_acc > best_acc:
            best_acc = val_acc
            patience = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"    >>> New Best Saved: {best_acc:.4f}")
            
            save_metrics_to_csv(
                y_true, y_pred, y_proba,
                config, config.CURRENT_FOLD,
                config.PATH_INDIV_REG_VAL_CSV
            )
            
            save_metrics_to_csv(
                t_true, t_pred, t_proba,
                config, config.CURRENT_FOLD,
                config.PATH_INDIV_REG_TRAIN_CSV
            )
        else:
            patience += 1
            if patience >= config.CLASS_PATIENCE_ES:
                print("Early Stopping")
                break

    # 7. Final Test
    print("Running Final Test Evaluation...")
    model.load_state_dict(torch.load(model_save_path))
    
    y_true, y_pred, y_proba = evaluate_model(
        model, dl_test, config.DEVICE, config
    )
    
    save_metrics_to_csv(
        y_true, y_pred, y_proba,
        config, config.CURRENT_FOLD,
        config.PATH_INDIV_REG_TEST_CSV
    )
    
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)],
        yticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)]
    )
    
    plt.title(
        f"Individual Model ({BACKBONE_NAME}) - "
        f"Fold {config.CURRENT_FOLD} Confusion Matrix"
    )
    
    plt.savefig(
        os.path.join(
            output_dir,
            f"confusion_matrix_regression_{BACKBONE_NAME}.png"
        )
    )
    plt.close()