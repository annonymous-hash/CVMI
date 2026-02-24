import os
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, confusion_matrix

from .dataset import CvmMultiInputDataset
from .model import CVMGlobalClassifier 
from .data_prep import run_data_prep
from src.utils.results_manager import ResultsManager
from src.utils.metrics import compute_classification_metrics

# from .mc_dropout_confidence import run_mc_dropout_confidence

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def emd_loss(logits, targets, device):
    """
    Computes the Earth Mover's Distance (EMD) Loss (squared L2 distance between CDFs).
    Forces the model to learn the ordinal relationship between stages.
    """
    num_classes = logits.shape[1]
    
    # 1. Convert Logits to Probabilities using Softmax
    probs = F.softmax(logits, dim=1)
    
    # 2. Compute Cumulative Distribution Function (CDF) for Predictions
    pred_cdf = torch.cumsum(probs, dim=1)
    
    # 3. Create One-Hot Encoding for Targets
    target_one_hot = F.one_hot(targets, num_classes).float()
    
    # 4. Compute Cumulative Distribution Function (CDF) for Targets
    target_cdf = torch.cumsum(target_one_hot, dim=1)
    
    # 5. Calculate Squared Error between CDFs
    loss = torch.mean(torch.square(pred_cdf - target_cdf))
    
    return loss

def logits_to_probs(logits):
    """ 
    Converts logits to class probabilities. 
    For EMD, we use standard Softmax as the output layer is standard.
    """
    return F.softmax(logits, dim=1)

def train_one_epoch(model, loader, optimizer, criterion_fn, device, config):
    model.train()
    total_loss = 0.0
    
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(loader, leave=False, desc="Training"):
        labels = batch["label"].to(device)
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k != "label"}
        
        optimizer.zero_grad()
        outputs = model(batch_gpu)
        loss = criterion_fn(outputs, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLASS_GRAD_CLIP)
        optimizer.step()
        
        total_loss += loss.item()
        
        class_probs = logits_to_probs(outputs)
        preds = class_probs.argmax(dim=1)
        
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())
        all_probs.extend(class_probs.detach().cpu().numpy())

    return total_loss / len(loader), np.array(all_labels), np.array(all_preds), np.array(all_probs)

@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for batch in loader:
        labels = batch["label"].cpu().numpy()
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k != "label"}
        
        outputs = model(batch_gpu)
        
        class_probs = logits_to_probs(outputs)
        preds = class_probs.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels)
        all_probs.extend(class_probs.cpu().numpy())
        
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def save_metrics_to_csv(y_true, y_pred, y_proba, config, fold_num, csv_path):
    metrics = compute_classification_metrics(y_true, y_pred, y_proba, config.CLASS_NUM_CLASSES)
    cls_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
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
        print("[INFO] Cleaning previous CSV results for Individual EMD Classification...")
        files_to_clean = [
            config.PATH_INDIV_EMD_TRAIN_CSV,
            config.PATH_INDIV_EMD_VAL_CSV,
            config.PATH_INDIV_EMD_TEST_CSV
        ]
        for f in files_to_clean:
            if os.path.exists(f):
                os.remove(f)
                print(f" -> Removed {f}")

def main_train_emd(config):
    # =========================================================================
    # >>> HERE IS THE VARIABLE TO SELECT THE BACKBONE <<<
    # Options: 'resnet152', 'resnet50', 'resnext50', 'densenet121', 'efficientnet_b5', 'convnext_base', 'densenet201'
    BACKBONE_NAME = 'convnext_base'
    # =========================================================================

    print(f"\n----- Individual Classification ({BACKBONE_NAME} - EMD): Fold {config.CURRENT_FOLD} -----")
    set_seed(config.RANDOM_SEED)

    clean_previous_results(config)

    output_dir = config.PATH_CLASS_INDIVIDUAL_EMD_OUTPUT
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Run Data Preparation
    feature_csv_path = run_data_prep(config)
    
    # 2. Load Data
    df = pd.read_csv(feature_csv_path)
    df['stage_label'] = df['stage_label'].astype(int)
    df['label'] = df['stage_label'] - 1 

    fold_str = f"Fold_{config.CURRENT_FOLD}"
    train_df = df[df['input_image_path'].str.contains(f"{fold_str}/Train", regex=False)].reset_index(drop=True)
    val_df = df[df['input_image_path'].str.contains(f"{fold_str}/Val", regex=False)].reset_index(drop=True)
    test_df = df[df['input_image_path'].str.contains(f"{fold_str}/Test", regex=False)].reset_index(drop=True)
    
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 3. Loaders
    dl_train = DataLoader(CvmMultiInputDataset(train_df, config, is_train=True), batch_size=config.CLASS_BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dl_val = DataLoader(CvmMultiInputDataset(val_df, config, is_train=False), batch_size=config.CLASS_BATCH_SIZE, shuffle=False, num_workers=2)
    dl_test = DataLoader(CvmMultiInputDataset(test_df, config, is_train=False), batch_size=config.CLASS_BATCH_SIZE, shuffle=False, num_workers=2)

    # 4. Model 
    model = CVMGlobalClassifier(config.CLASS_NUM_CLASSES, backbone_type=BACKBONE_NAME).to(config.DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.CLASS_LR, weight_decay=config.CLASS_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
    
    criterion = lambda logits, targets: emd_loss(logits, targets, config.DEVICE)
    
    best_acc = 0.0
    patience = 0
    
    model_save_path = os.path.join(output_dir, f"best_individual_model_{BACKBONE_NAME}_EMD.pth")

    # 5. Training Loop
    for epoch in range(1, config.CLASS_EPOCHS + 1):
        train_loss, t_true, t_pred, t_proba = train_one_epoch(model, dl_train, optimizer, criterion, config.DEVICE, config)
        
        y_true, y_pred, y_proba = evaluate_model(model, dl_val, config.DEVICE)
        val_acc = accuracy_score(y_true, y_pred)
        
        print(f"Epoch {epoch} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")
        scheduler.step()
        
        if val_acc > best_acc:
            best_acc = val_acc
            patience = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"    >>> New Best Saved: {best_acc:.4f} to {model_save_path}")
            
            save_metrics_to_csv(y_true, y_pred, y_proba, config, config.CURRENT_FOLD, config.PATH_INDIV_EMD_VAL_CSV)
            save_metrics_to_csv(t_true, t_pred, t_proba, config, config.CURRENT_FOLD, config.PATH_INDIV_EMD_TRAIN_CSV)
        else:
            patience += 1
            if patience >= config.CLASS_PATIENCE_ES:
                print("Early Stopping")
                break

    # 6. Final Test
    print("Running Final Test Evaluation...")
    model.load_state_dict(torch.load(model_save_path))
    y_true, y_pred, y_proba = evaluate_model(model, dl_test, config.DEVICE)
    
    save_metrics_to_csv(y_true, y_pred, y_proba, config, config.CURRENT_FOLD, config.PATH_INDIV_EMD_TEST_CSV)
    
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)],
                yticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)])
    plt.title(f"Individual Model ({BACKBONE_NAME}) - Fold {config.CURRENT_FOLD} EMD Confusion Matrix")
    plt.savefig(os.path.join(output_dir, f"confusion_matrix_{BACKBONE_NAME}_EMD.png"))
    plt.close()