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

from .mc_dropout_confidence import run_mc_dropout_confidence


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def coral_loss(logits, levels, device):
    """ Computes the Ordinal CORAL Loss. """
    num_classes = logits.shape[1] + 1
    batch_size = logits.shape[0]

    levels = levels.unsqueeze(1)
    thresholds = torch.arange(num_classes - 1, device=device).expand(batch_size, -1)
    target = (levels > thresholds).float()

    log_sig = F.logsigmoid(logits)
    log_one_minus_sig = F.logsigmoid(logits * -1)

    loss = -torch.sum(target * log_sig + (1 - target) * log_one_minus_sig, dim=1)
    return loss.mean()

def logits_to_probs(logits):
    """ Converts CORAL threshold logits (B, K-1) into standard class probabilities (B, K). """
    probas = torch.sigmoid(logits)
    B, num_thresholds = probas.shape
    
    ones = torch.ones((B, 1), device=logits.device)
    zeros = torch.zeros((B, 1), device=logits.device)
    
    extended = torch.cat([ones, probas, zeros], dim=1)
    class_probs = extended[:, :-1] - extended[:, 1:]
    
    class_probs = torch.clamp(class_probs, min=0.0)
    row_sums = class_probs.sum(dim=1, keepdim=True)
    class_probs = class_probs / (row_sums + 1e-8)
    
    return class_probs

# --- NEW FUNCTION FOR CHANGE 1 ---
def initialize_coral_biases(model, train_loader, device):
    """
    Initializes the CORAL layer biases to reflect the training set distribution.
    This prevents the 'disordered thresholds' problem and speeds up convergence.
    """
    print(">>> Initializing CORAL biases based on class distribution...")
    
    all_labels = []
    # Iterate through loader to get label distribution
    for batch in tqdm(train_loader, desc="Calculating Prior Probabilities"):
        all_labels.extend(batch["label"].tolist())
    
    labels = torch.tensor(all_labels)
    # Get num_classes from the model output features (output is K-1, so K = out + 1)
    num_classes = model.classifier.out_features + 1 
    
    # Calculate P(y > k) for each threshold k
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    total = class_counts.sum()
    pdf = class_counts / total
    cdf = torch.cumsum(pdf, dim=0)
    
    # The CORAL output 'k' represents the probability P(y > k)
    # P(y > k) = 1 - P(y <= k) = 1 - CDF[k]
    # We need prob(y > 0), prob(y > 1), ... prob(y > K-2)
    probs_gt_k = 1.0 - cdf[:-1] 
    
    # Clip probabilities to prevent log(0)
    probs_gt_k = torch.clamp(probs_gt_k, 0.01, 0.99)
    
    # Calculate the inverse sigmoid (logit) to set the bias
    # bias = - log( (1/p) - 1 )
    initial_biases = -torch.log((1.0 / probs_gt_k) - 1.0)
    
    # Set the biases in the model
    # Note: We access .bias directly because we removed nn.Sequential
    with torch.no_grad():
        model.classifier.bias.data = initial_biases.to(device)
    
    print(f"    Computed Threshold Biases: {initial_biases}")
# -------------------------------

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
        print("[INFO] Cleaning previous CSV results for Individual Classification...")
        files_to_clean = [
            config.PATH_INDIV_TRAIN_CSV,
            config.PATH_INDIV_VAL_CSV,
            config.PATH_INDIV_TEST_CSV
        ]
        for f in files_to_clean:
            if os.path.exists(f):
                os.remove(f)
                print(f" -> Removed {f}")

def main_train_individual(config):
    # =========================================================================
    # >>> HERE IS THE VARIABLE TO SELECT THE BACKBONE <<<
    # Options: 'resnet152', 'resnet50', 'resnext50', 'densenet121', 'efficientnet_b5', 'convnext_base', 'densenet201'
    BACKBONE_NAME = 'densenet201'
    # =========================================================================

    print(f"\n----- Individual Classification ({BACKBONE_NAME} - CORAL): Fold {config.CURRENT_FOLD} -----")
    set_seed(config.RANDOM_SEED)

    clean_previous_results(config)

    output_dir = config.PATH_CLASS_INDIVIDUAL_OUTPUT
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

    # >>> CHANGE 1 Applied Here: Call the initialization function <<<
    initialize_coral_biases(model, dl_train, config.DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.CLASS_LR, weight_decay=config.CLASS_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
    
    criterion = lambda logits, targets: coral_loss(logits, targets, config.DEVICE)
    
    best_acc = 0.0
    patience = 0
    
    model_save_path = os.path.join(output_dir, f"best_individual_model_{BACKBONE_NAME}.pth")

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
            
            save_metrics_to_csv(y_true, y_pred, y_proba, config, config.CURRENT_FOLD, config.PATH_INDIV_VAL_CSV)
            save_metrics_to_csv(t_true, t_pred, t_proba, config, config.CURRENT_FOLD, config.PATH_INDIV_TRAIN_CSV)
        else:
            patience += 1
            if patience >= config.CLASS_PATIENCE_ES:
                print("Early Stopping")
                break

    # 6. Final Test
    print("Running Final Test Evaluation...")
    model.load_state_dict(torch.load(model_save_path))
    y_true, y_pred, y_proba = evaluate_model(model, dl_test, config.DEVICE)
    
    save_metrics_to_csv(y_true, y_pred, y_proba, config, config.CURRENT_FOLD, config.PATH_INDIV_TEST_CSV)
    
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)],
                yticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)])
    plt.title(f"Individual Model ({BACKBONE_NAME}) - Fold {config.CURRENT_FOLD} Confusion Matrix")
    plt.savefig(os.path.join(output_dir, f"confusion_matrix_{BACKBONE_NAME}.png"))
    plt.close()