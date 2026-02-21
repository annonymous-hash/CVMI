import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import cv2
import gc
from typing import List, Dict
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, mean_absolute_error

from .dataset import CvmMultiInputDataset
from .model import OrdinalNet, ClassificationNet
from .data_prep import run_data_prep

from src.utils.results_manager import ResultsManager
from src.utils.metrics import compute_classification_metrics


# =====================================================================================
# 1. Utility Functions & Custom Losses
# =====================================================================================

def set_seed(seed: int = 42):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_metrics_to_csv(y_true, y_pred, y_proba, config, fold_num, csv_path):
    """Saves classification metrics using pipeline utilities."""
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

class WeightedCoralLoss(nn.Module):
    """
    Weighted CORAL loss to handle Ordinal Regression AND Class Imbalance.
    """
    def __init__(self, class_weights=None):
        super().__init__()
        self.class_weights = class_weights

    def forward(self, logits, levels, true_labels):
        """
        logits: [batch, num_classes-1]
        levels: [batch] (1-indexed labels)
        true_labels: [batch] (0-indexed labels for weight lookup)
        """
        if logits.size(0) == 0: return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        levels = levels.view(-1, 1)
        levels_expanded = torch.arange(logits.size(1), device=logits.device).expand(logits.size(0), -1)
        labels_binary = (levels_expanded < levels).float()
        
        # Calculate Base BCE
        bce = F.binary_cross_entropy_with_logits(logits, labels_binary, reduction='none')
        
        # Apply Weights if provided
        if self.class_weights is not None:
            weights = self.class_weights[true_labels].view(-1, 1) # [batch, 1]
            bce = bce * weights
            
        return bce.mean()

def logits_to_ordinal_prediction(logits: torch.Tensor) -> torch.Tensor:
    """Converts ordinal logits to a single class prediction (0-indexed)."""
    probas = torch.sigmoid(logits)
    return torch.sum(probas > 0.5, dim=1).long()


# =====================================================================================
# 2. Training & Evaluation Engine
# =====================================================================================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler, model_type, config):
    model.train()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    progress_bar = tqdm(loader, leave=False, desc=f"Training {model_type}")
    for batch in progress_bar:
        # For WeightedCoralLoss, we need:
        # levels (1-indexed) for Ordinal Logic
        # true_labels (0-indexed) for Weight Lookup
        levels = batch["label_ord"].to(device)
        true_labels = batch["label_cls"].to(device)
        
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label_cls", "label_ord"]}
        
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            outputs = model(batch_gpu)
            # Pass all required args to WeightedCoralLoss
            loss = criterion(outputs, levels, true_labels)
            
        scaler.scale(loss).backward()
        
        if config.CLASS_GRAD_CLIP > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLASS_GRAD_CLIP)
            
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

        # Predictions for Metrics
        preds = logits_to_ordinal_prediction(outputs.detach().cpu())
        # Placeholder probas for ordinal (since we only get ranks)
        probs = np.zeros((preds.shape[0], config.CLASS_NUM_CLASSES)) 

        all_preds.extend(preds.numpy())
        all_labels.extend(true_labels.cpu().numpy())
        all_probs.extend(probs)
        
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")
        
    return total_loss / len(loader), np.array(all_labels), np.array(all_preds), np.array(all_probs)

@torch.no_grad()
def get_predictions(model, loader, device, model_type, config):
    """Gets rich model outputs (logits/probabilities) for meta-learning."""
    model.eval()
    all_preds_rich, all_labels_cls = [], []
    progress_bar = tqdm(loader, leave=False, desc="Predicting")
    for batch in progress_bar:
        all_labels_cls.append(batch["label_cls"].cpu()) 
        
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label_cls", "label_ord"]}
        outputs = model(batch_gpu)
        all_preds_rich.append(outputs.cpu())
            
    return torch.cat(all_preds_rich), torch.cat(all_labels_cls)

def evaluate_and_print_report(model_name, y_true, y_pred, class_names, out_dir, fold_num, save_cm=True):
    """Calculates, prints, and saves a comprehensive evaluation report."""
    print("\n" + "="*25 + f" Evaluation Report for {model_name} (Fold {fold_num}) " + "="*25)
    mae = mean_absolute_error(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    print(f"Final MAE: {mae:.4f}")
    print(f"Final Accuracy: {acc:.4f}\n")
    
    report_dict = classification_report(y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    print(report_df.round(3).to_string())
    
    if save_cm:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-6)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="viridis", xticklabels=class_names, yticklabels=class_names)
        plt.title(f"{model_name} Confusion Matrix (Fold {fold_num})")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        cm_path = os.path.join(out_dir, f"{model_name}_Fold{fold_num}_confusion_matrix.png")
        plt.savefig(cm_path)
        print(f"\n[INFO] Saved {model_name} confusion matrix to {cm_path}")
        plt.close()
    print("=" * (52 + len(model_name)))


# =====================================================================================
# 3. Main Pipeline Function (main_train_ensemble)
# =====================================================================================

def main_train_ensemble(config):
    """
    Main function for training the Ordinal EfficientNet Pyramid (B0, B2, B4).
    """
    print(f"\n----- Stacking Ensemble (EffNet Pyramid B0/B2/B4): Fold {config.CURRENT_FOLD} -----")
    set_seed(config.RANDOM_SEED)
    
    # 1. Setup paths and device
    output_dir = config.PATH_FOLD_ENSEMBLE_OUTPUT 
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(config.DEVICE)
    print(f"[INFO] Using device: {device}")

    # 2. Data Preparation
    feature_csv_path = run_data_prep(config) 

    df = pd.read_csv(feature_csv_path)
    df['stage_label'] = df['stage_label'].astype(int) 
    
    # Split data
    fold_str = f"Fold_{config.CURRENT_FOLD}"
    train_df = df[df['input_image_path'].str.contains(f"{fold_str}/Train", regex=False)].reset_index(drop=True)
    val_df = df[df['input_image_path'].str.contains(f"{fold_str}/Val", regex=False)].reset_index(drop=True)
    test_df = df[df['input_image_path'].str.contains(f"{fold_str}/Test", regex=False)].reset_index(drop=True)
    
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 3. Vocabs & Class Setup
    cat_cols = ["c2_morphology","c2_inferior_border","c3_morphology","c3_inferior_border","c4_morphology","c4_inferior_border"]
    vocabs = {k: sorted(list(train_df[k].astype(str).fillna("Unknown").unique())) for k in cat_cols}
    tab_in_dim = sum(len(v) for v in vocabs.values())
    
    num_classes = config.CLASS_NUM_CLASSES
    class_names = [f"S{i+1}" for i in range(num_classes)]
    
    # --- WEIGHT CALCULATIONS ---
    y_train_cls = train_df["stage_label"].values - 1 
    class_counts = np.bincount(y_train_cls, minlength=num_classes)
    
    # Loss Weights (Inverse Frequency)
    class_weights_tensor = torch.tensor(1.0 / np.maximum(class_counts, 1), dtype=torch.float32).to(device)
    class_weights_tensor = class_weights_tensor / class_weights_tensor.sum() * num_classes # Normalize to mean 1

    # Sampler Weights (For WeightedRandomSampler)
    sample_weights = [1.0 / class_counts[label] for label in y_train_cls]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # 4. Loaders
    # Note: When using sampler, shuffle must be False
    dl_train = DataLoader(CvmMultiInputDataset(train_df, vocabs, config, is_train=True), 
                          batch_size=config.CLASS_BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    
    dl_val = DataLoader(CvmMultiInputDataset(val_df, vocabs, config, is_train=False), 
                        batch_size=config.CLASS_BATCH_SIZE, shuffle=False, num_workers=2)
    dl_test = DataLoader(CvmMultiInputDataset(test_df, vocabs, config, is_train=False), 
                         batch_size=config.CLASS_BATCH_SIZE, shuffle=False, num_workers=2)

    # 5. Model Initialization (The EfficientNet Pyramid)
    models_to_train = {
        # Model 1: EfficientNet-B0 (Small, Shape Focused)
        "EffNet_B0": {
            "model": OrdinalNet(tab_in_dim, num_classes, backbone_type='efficientnet_b0').to(device), 
            "criterion": WeightedCoralLoss(class_weights=class_weights_tensor), 
            "type": "ordinal" 
        },
        
        # Model 2: EfficientNet-B2 (Medium, Balanced)
        "EffNet_B2": {
            "model": OrdinalNet(tab_in_dim, num_classes, backbone_type='efficientnet_b2').to(device), 
            "criterion": WeightedCoralLoss(class_weights=class_weights_tensor), 
            "type": "ordinal"
        },
        
        # Model 3: EfficientNet-B4 (Large, Texture Focused)
        "EffNet_B4": {
            "model": OrdinalNet(tab_in_dim, num_classes, backbone_type='efficientnet_b4').to(device),
            "criterion": WeightedCoralLoss(class_weights=class_weights_tensor),
            "type": "ordinal"
        }
    }

    # --- 6. Train Base Models (Level 0) ---
    print("\n" + "="*30 + " TRAINING BASE MODELS (LEVEL 0) " + "="*30)
    for name, m_info in models_to_train.items():
        print(f"\n--- Training {name} ---")
        optimizer = torch.optim.AdamW(m_info["model"].parameters(), lr=config.CLASS_LR, weight_decay=config.CLASS_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=config.CLASS_PATIENCE_LR, T_mult=2)
        scaler = torch.cuda.amp.GradScaler()
        best_mae, epochs_no_improve = float('inf'), 0
        model_save_path = os.path.join(output_dir, f"best_{name}_fold{config.CURRENT_FOLD}.pt")
        
        for epoch in range(1, config.CLASS_EPOCHS + 1):
            train_loss, t_true, t_pred, t_proba = train_one_epoch(
                m_info["model"], dl_train, optimizer, m_info["criterion"], device, scaler, m_info["type"], config
            )
            
            # Validation Step
            preds_rich, labels_cls = get_predictions(m_info["model"], dl_val, device, m_info["type"], config)
            val_preds_class = logits_to_ordinal_prediction(preds_rich)
            
            labels_np, preds_np = labels_cls.numpy(), val_preds_class.numpy()
            current_mae = mean_absolute_error(labels_np, preds_np)
            current_acc = accuracy_score(labels_np, preds_np)
            
            print(f"Epoch {epoch}/{config.CLASS_EPOCHS} | Train Loss: {train_loss:.4f} | Val MAE: {current_mae:.4f} | Val Acc: {current_acc:.4f}")

            scheduler.step()
            if current_mae < best_mae:
                best_mae, epochs_no_improve = current_mae, 0
                torch.save(m_info["model"].state_dict(), model_save_path)
                print(f"[INFO] New Best Saved (MAE={best_mae:.4f})")
                
                # Save Train and Val CSVs 
                save_metrics_to_csv(t_true, t_pred, t_proba, config, config.CURRENT_FOLD, config.PATH_ENSEMBLE_TRAIN_CSV)
                
                # For ordinal, we save logits as "probas" just for storage, or zeros
                val_probas_for_save = np.zeros((len(preds_np), num_classes)) 
                save_metrics_to_csv(labels_np, preds_np, val_probas_for_save, config, config.CURRENT_FOLD, config.PATH_ENSEMBLE_VAL_CSV)

            else:
                epochs_no_improve += 1
            if epochs_no_improve >= config.CLASS_PATIENCE_ES:
                print(f"[INFO] Early stopping triggered for {name}.")
                break
        
        m_info["model"].load_state_dict(torch.load(model_save_path, map_location=device))
        gc.collect()
        torch.cuda.empty_cache()

    # --- 7. Generate OOF (Validation) Predictions for Meta-Model ---
    print("\n" + "="*30 + " GENERATING OOF PREDICTIONS FOR META-MODEL " + "="*30)
    # Get predictions from all 3 pyramid models
    m1_val_preds, m1_val_labels = get_predictions(models_to_train["EffNet_B0"]["model"], dl_val, device, "ordinal", config)
    m2_val_preds, _ = get_predictions(models_to_train["EffNet_B2"]["model"], dl_val, device, "ordinal", config)
    m3_val_preds, _ = get_predictions(models_to_train["EffNet_B4"]["model"], dl_val, device, "ordinal", config)
    
    # Concatenate Ordinal Logits (3 models * 5 logits each = 15 features)
    X_meta_train = torch.cat([m1_val_preds, m2_val_preds, m3_val_preds], dim=1) 
    
    # --- 8. Train Meta-Model (Level 1) ---
    print("\n" + "="*30 + " TRAINING META-MODEL (LEVEL 1) " + "="*30)
    X_meta_np, y_meta_np = X_meta_train.numpy(), m1_val_labels.numpy() 
    
    lr_meta_model = LogisticRegression(solver='lbfgs', random_state=config.RANDOM_SEED, max_iter=1000, C=1.0) 
    print(f"[INFO] Fitting Logistic Regression meta-model on {len(X_meta_np)} validation samples...")
    lr_meta_model.fit(X_meta_np, y_meta_np)
    print("[INFO] Meta-model training complete.")

    # --- 9. Final Ensemble Evaluation on TEST Set ---
    print("\n" + "="*30 + " FINAL ENSEMBLE EVALUATION ON TEST SET " + "="*30)
    
    m1_test_preds, m1_test_labels = get_predictions(models_to_train["EffNet_B0"]["model"], dl_test, device, "ordinal", config)
    m2_test_preds, _ = get_predictions(models_to_train["EffNet_B2"]["model"], dl_test, device, "ordinal", config)
    m3_test_preds, _ = get_predictions(models_to_train["EffNet_B4"]["model"], dl_test, device, "ordinal", config)
    
    X_meta_test = torch.cat([m1_test_preds, m2_test_preds, m3_test_preds], dim=1)
    
    X_meta_test_np, y_meta_test_np = X_meta_test.numpy(), m1_test_labels.numpy() 
    final_test_preds = lr_meta_model.predict(X_meta_test_np)
    final_test_probas = lr_meta_model.predict_proba(X_meta_test_np)
    
    save_metrics_to_csv(y_meta_test_np, final_test_preds, final_test_probas, config, config.CURRENT_FOLD, config.PATH_ENSEMBLE_TEST_CSV)
    
    evaluate_and_print_report("Final_Ensemble_TEST", y_meta_test_np, final_test_preds, class_names, output_dir, config.CURRENT_FOLD, save_cm=True)
    
    print("\n[SUCCESS] Stacking ensemble training and evaluation complete.")