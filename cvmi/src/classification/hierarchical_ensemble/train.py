import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import gc
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, mean_absolute_error

# -------------------------------------------------------------------------------------
# IMPORTS FROM LOCAL ENSEMBLE MODULES
# -------------------------------------------------------------------------------------
from .dataset import CvmMultiInputDataset
from .model import Gater_ConvNeXt, Gater_EfficientNet, Gater_DenseNet, Specialist_Bin1, Specialist_Bin2, Specialist_Bin3, Global_Fallback_Model
from .data_prep import run_data_prep

# -------------------------------------------------------------------------------------
# IMPORTS FROM SHARED PIPELINE UTILITIES
# -------------------------------------------------------------------------------------
from src.utils.results_manager import ResultsManager
from src.utils.metrics import compute_classification_metrics


# =====================================================================================
# 1. Configuration
# =====================================================================================
class Config: 
    
    OUT_DIR = "./hierarchical_ensemble_output" 
    SEED = 42 
    
    # Training Hyperparameters
    EPOCHS = 150 
    BATCH_SIZE = 8 
    LR = 1e-4 
    WEIGHT_DECAY = 1e-4 
    PATIENCE = 50 
    GRAD_CLIP = 1.0 
    
    # Dynamic weighting parameters for inference 
    # Note: With UQ, we want the global model to take over when committee disagrees
    UQ_ENTROPY_WEIGHT = 0.5
    UQ_DISAGREEMENT_WEIGHT = 0.5
    
    # Data Augmentation Parameters
    CLASS_ROTATION_DEGREES = 15
    CLASS_TRANSLATE = (0.1, 0.1)
    CLASS_SCALE = (0.8, 1.2)
    CLASS_BRIGHTNESS = 0.2
    CLASS_CONTRAST = 0.2
    
    # Placeholder for metric CSV paths
    PATH_HIERARCHICAL_TRAIN_CSV = os.path.join("outputs", "classification_results", "hierarchical", "class_train_results.csv")
    PATH_HIERARCHICAL_VAL_CSV   = os.path.join("outputs", "classification_results", "hierarchical", "class_val_results.csv")
    PATH_HIERARCHICAL_TEST_CSV  = os.path.join("outputs", "classification_results", "hierarchical", "class_test_results.csv")


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ===================================================================================== 
# 2. Coral Loss & Ordinal Utilities
# ===================================================================================== 

def label_to_levels(label, num_classes, device):
    """Converts integer labels to cumulative binary levels (K-1)."""
    if num_classes <= 1: return label.float().unsqueeze(1)
    batch_size = label.size(0)
    num_levels = num_classes - 1
    levels = torch.zeros(batch_size, num_levels, device=device)
    for i in range(num_levels):
        levels[:, i] = (label > i).float()
    return levels

def coral_logits_to_label(logits):
    """Converts Coral logits to class prediction (Sum of Prob > 0.5)."""
    probas = torch.sigmoid(logits)
    predict_levels = probas > 0.5
    predicted_label = torch.sum(predict_levels, dim=1)
    return predicted_label

def coral_logits_to_proba(logits):
    """Converts Coral logits (K-1) to Class Probabilities (K) [PDF]."""
    sigmoid_probs = torch.sigmoid(logits) 
    batch_size, num_levels = sigmoid_probs.shape
    num_classes = num_levels + 1
    pdf_probs = torch.zeros(batch_size, num_classes, device=logits.device)
    pdf_probs[:, 0] = 1.0 - sigmoid_probs[:, 0]
    for i in range(1, num_levels):
        pdf_probs[:, i] = sigmoid_probs[:, i-1] - sigmoid_probs[:, i]
    pdf_probs[:, -1] = sigmoid_probs[:, -1]
    pdf_probs = F.relu(pdf_probs) # Ensure non-negative
    pdf_probs = pdf_probs / (pdf_probs.sum(dim=1, keepdim=True) + 1e-8)
    return pdf_probs

def coral_loss(logits, levels, importance_weights=None):
    """Coral Loss (Consistent Rank Logits)."""
    val = F.binary_cross_entropy_with_logits(logits, levels, reduction='none')
    loss = torch.sum(val, dim=1)
    if importance_weights is not None: loss = loss * importance_weights
    return torch.mean(loss)

# ===================================================================================== 
# 3. Training & Evaluation Engine
# ===================================================================================== 

def save_metrics_to_csv(y_true, y_pred, y_proba, config, fold_num, csv_path, model_name="Hierarchical"):
    metrics = compute_classification_metrics(y_true, y_pred, y_proba, config.CLASS_NUM_CLASSES)
    cls_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    for cls_idx in range(config.CLASS_NUM_CLASSES):
        str_idx = str(cls_idx)
        if str_idx in cls_report:
            stage_num = cls_idx + 1
            metrics[f'Stage_{stage_num}_Prec'] = cls_report[str_idx]['precision']
            metrics[f'Stage_{stage_num}_Rec'] = cls_report[str_idx]['recall']
            metrics[f'Stage_{stage_num}_F1'] = cls_report[str_idx]['f1-score']
    prefixed_metrics = {f'{model_name}_{k}': v for k, v in metrics.items()}
    ResultsManager(csv_path).save_fold_metrics(fold_num, prefixed_metrics)


def train_one_epoch(model, loader, optimizer, criterion, device, config, model_name, num_classes_for_loss): 
    model.train() 
    total_loss = 0.0 
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(loader, leave=False, desc=f"Training {model_name}"): 
        label_key = "bin_label" if "Gater" in model_name else "label" 
        labels_int = batch[label_key].to(device)
        labels_levels = label_to_levels(labels_int, num_classes_for_loss, device)
        metric_labels = batch["label"].cpu().numpy()
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label", "bin_label"]} 
        
        optimizer.zero_grad()
        logits = model(batch_gpu)
        loss = criterion(logits, labels_levels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLASS_GRAD_CLIP)
        optimizer.step()
        
        total_loss += loss.item()
        preds = coral_logits_to_label(logits)
        probs_pdf = coral_logits_to_proba(logits)
        
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(metric_labels)
        all_probs.extend(probs_pdf.detach().cpu().numpy())

    return total_loss / len(loader), np.array(all_labels), np.array(all_preds), np.array(all_probs)

@torch.no_grad() 
def get_predictions_for_report(model, loader, device, model_name): 
    model.eval() 
    all_preds, all_labels = [], [] 
    for batch in loader: 
        label_key = "bin_label" if "Gater" in model_name else "label" 
        labels = batch[label_key].cpu().numpy() 
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label", "bin_label"]} 
        logits = model(batch_gpu) 
        preds = coral_logits_to_label(logits)
        all_preds.extend(preds.cpu().numpy()) 
        all_labels.extend(labels) 
    return all_labels, all_preds 

def print_model_report(name, y_true, y_pred, class_names, out_dir, fold_num, config): 
    print(f"\n{'='*25} Evaluation Report for: {name} (Fold {fold_num}) {'='*25}") 
    y_true_for_mae, y_pred_for_mae = y_true, y_pred 
    
    if "Specialist" in name: 
        offset = 0
        if "Bin2" in name: offset = 2
        elif "Bin3" in name: offset = 4
        y_true_for_mae = [y + 1 + offset for y in y_true]
        y_pred_for_mae = [y + 1 + offset for y in y_pred] 
    elif "Global" in name or "Dynamic" in name:
        y_true_for_mae = [y + 1 for y in y_true]
        y_pred_for_mae = [y + 1 for y in y_pred]
        
    acc = accuracy_score(y_true, y_pred) 
    mae = mean_absolute_error(y_true_for_mae, y_pred_for_mae) if "Gater" not in name else -1.0 

    print(f"Overall Accuracy: {acc:.4f}") 
    if "Gater" not in name: print(f"Mean Absolute Error: {mae:.4f}\n") 
    
    if "Dynamic" in name:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(config.CLASS_NUM_CLASSES))) 
        cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-6)
        plt.figure(figsize=(12, 10)) 
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap="viridis", 
                    xticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)], 
                    yticklabels=[f"S{i+1}" for i in range(config.CLASS_NUM_CLASSES)]) 
        plt.title(f"{name} - Fold {fold_num} Confusion Matrix (Normalized)", fontsize=14) 
        plt.tight_layout() 
        cm_path = os.path.join(out_dir, f"{name}_Fold{fold_num}_confusion_matrix.png") 
        plt.savefig(cm_path, dpi=300) 
        plt.close() 

    print(classification_report(y_true, y_pred, target_names=[str(c) for c in class_names], zero_division=0)) 
    print(f"{'=' * (54 + len(name))}") 


# ===================================================================================== 
# 4. UQ-First Dynamic Hybrid Predict (The 5-Phase Logic)
# ===================================================================================== 
@torch.no_grad() 
def dynamic_hybrid_predict(batch_gpu, models, config): 
    # --- PHASE 1: The Committee Vote (Evidence Gathering) ---
    # Get probs from all 3 Gaters
    g1_p = coral_logits_to_proba(models['gater1'](batch_gpu))
    g2_p = coral_logits_to_proba(models['gater2'](batch_gpu))
    g3_p = coral_logits_to_proba(models['gater3'](batch_gpu))
    
    # Average Gater Probability (Consensus)
    g_avg = (g1_p + g2_p + g3_p) / 3.0
    
    # --- PHASE 2: Quantifying Uncertainty ---
    
    # A. Confusion (Entropy of Consensus)
    # H(p) = -sum(p * log(p))
    entropy = -torch.sum(g_avg * torch.log(g_avg + 1e-8), dim=1)
    # Normalize entropy (Max entropy for 3 classes is ln(3) ~ 1.098)
    entropy_norm = entropy / np.log(3.0)
    
    # B. Disagreement (Jensen-Shannon Divergence - Approximation)
    # JSD = H(mean) - mean(H)
    h_g1 = -torch.sum(g1_p * torch.log(g1_p + 1e-8), dim=1)
    h_g2 = -torch.sum(g2_p * torch.log(g2_p + 1e-8), dim=1)
    h_g3 = -torch.sum(g3_p * torch.log(g3_p + 1e-8), dim=1)
    
    mean_entropy = (h_g1 + h_g2 + h_g3) / 3.0
    jsd = entropy - mean_entropy
    # Normalize JSD (Empirically usually < 0.69)
    jsd_norm = torch.clamp(jsd / 0.69, 0, 1)

    # --- PHASE 3: The Trust Gate (Dynamic Weighting) ---
    
    # Calculate global model weight based on uncertainty metrics
    # If High Entropy OR High Disagreement -> High Global Weight
    
    # We use a soft combination
    uncertainty_score = (config.UQ_ENTROPY_WEIGHT * entropy_norm) + (config.UQ_DISAGREEMENT_WEIGHT * jsd_norm)
    
    # Sigmoid-like scaling to push values towards 0 or 1
    # If uncertainty > 0.5, weight approaches 1. If < 0.2, weight approaches 0.
    global_weight = torch.clamp(uncertainty_score * 1.5, 0.0, 1.0).unsqueeze(1)
    
    # --- PHASE 4: Soft Specialist Integration ---
    # Run ALL specialists
    spec1_p = coral_logits_to_proba(models['spec1'](batch_gpu)) # Bin 1 [P(S1), P(S2)]
    spec2_p = coral_logits_to_proba(models['spec2'](batch_gpu)) # Bin 2 [P(S3), P(S4)]
    spec3_p = coral_logits_to_proba(models['spec3'](batch_gpu)) # Bin 3 [P(S5), P(S6)]
    
    # Pad to full 6 classes
    p_s1 = F.pad(spec1_p, (0, 4), "constant", 0)
    p_s2 = F.pad(spec2_p, (2, 2), "constant", 0)
    p_s3 = F.pad(spec3_p, (4, 0), "constant", 0)
    
    # Weighted Sum of Specialists based on Gater Consensus
    # P_hierarchical = P(Bin1)*Spec1 + P(Bin2)*Spec2 + P(Bin3)*Spec3
    w_b1 = g_avg[:, 0].unsqueeze(1)
    w_b2 = g_avg[:, 1].unsqueeze(1)
    w_b3 = g_avg[:, 2].unsqueeze(1)
    
    hierarchical_ensemble_p = (w_b1 * p_s1) + (w_b2 * p_s2) + (w_b3 * p_s3)
    
    # --- PHASE 5: Final Fusion ---
    global_p = coral_logits_to_proba(models['global'](batch_gpu))
    
    final_probs = ((1 - global_weight) * hierarchical_ensemble_p) + (global_weight * global_p)
    
    final_preds = final_probs.argmax(dim=1)
    
    # Return preds, probs, and the trust score (global_weight) for analysis
    return final_preds, final_probs, global_weight.squeeze()


# ===================================================================================== 
# 5. Main Pipeline Function
# ===================================================================================== 
def main_train_hierarchical(config):
    """
    Main function for training the Hierarchical Ensemble model.
    """
    print(f"\n----- Hierarchical UQ Ensemble: Fold {config.CURRENT_FOLD} -----")
    set_seed(config.RANDOM_SEED)
    
    output_dir = config.PATH_FOLD_HIERARCHICAL_OUTPUT 
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(config.DEVICE)
    print(f"[INFO] Using device: {device}")

    feature_csv_path = run_data_prep(config) 

    df = pd.read_csv(feature_csv_path)
    df['stage_label'] = df['stage_label'].astype(int) 
    
    df['label'] = df['stage_label'] - 1 
    bins = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}; 
    df['bin_label'] = df['stage_label'].map(bins) 

    fold_str = f"Fold_{config.CURRENT_FOLD}"
    train_df = df[df['input_image_path'].str.contains(f"{fold_str}/Train", regex=False)].reset_index(drop=True)
    val_df = df[df['input_image_path'].str.contains(f"{fold_str}/Val", regex=False)].reset_index(drop=True)
    test_df = df[df['input_image_path'].str.contains(f"{fold_str}/Test", regex=False)].reset_index(drop=True)
    
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    cat_cols = ["c2_morphology", "c2_inferior_border", "c3_morphology",
                "c3_inferior_border", "c4_morphology", "c4_inferior_border"] 
    vocabs = {k: sorted(list(train_df[k].astype(str).fillna("Unknown").unique())) for k in cat_cols} 
    tab_in_dim = sum(len(v) for v in vocabs.values()) 
    
    # Bin Datasets
    train_df_b1 = train_df[train_df['stage_label'].isin([1, 2])].copy() 
    train_df_b1['label'] = train_df_b1['stage_label'].map({1: 0, 2: 1}) 
    val_df_b1 = val_df[val_df['stage_label'].isin([1, 2])].copy() 
    val_df_b1['label'] = val_df_b1['stage_label'].map({1: 0, 2: 1}) 

    train_df_b2 = train_df[train_df['stage_label'].isin([3, 4])].copy() 
    train_df_b2['label'] = train_df_b2['stage_label'].map({3: 0, 4: 1}) 
    val_df_b2 = val_df[val_df['stage_label'].isin([3, 4])].copy() 
    val_df_b2['label'] = val_df_b2['stage_label'].map({3: 0, 4: 1}) 

    train_df_b3 = train_df[train_df['stage_label'].isin([5, 6])].copy() 
    train_df_b3['label'] = train_df_b3['stage_label'].map({5: 0, 6: 1}) 
    val_df_b3 = val_df[val_df['stage_label'].isin([5, 6])].copy() 
    val_df_b3['label'] = val_df_b3['stage_label'].map({5: 0, 6: 1}) 

    # 3. Define All Models - Added DenseNet Gater
    models_to_train = { 
        "Gater_ConvNeXt": {
            "model": Gater_ConvNeXt(tab_in_dim, num_bins=2).to(device),
            "train_df": train_df, "val_df": val_df, "num_classes": 3
        }, 
        "Gater_EfficientNet": {
            "model": Gater_EfficientNet(tab_in_dim, num_bins=2).to(device),
            "train_df": train_df, "val_df": val_df, "num_classes": 3
        }, 
        "Gater_DenseNet": { # NEW GATER
            "model": Gater_DenseNet(tab_in_dim, num_bins=2).to(device),
            "train_df": train_df, "val_df": val_df, "num_classes": 3
        },
        "Specialist_Bin1": {
            "model": Specialist_Bin1(tab_in_dim, num_classes=1).to(device),
            "train_df": train_df_b1, "val_df": val_df_b1, "num_classes": 2
        }, 
        "Specialist_Bin2": {
            "model": Specialist_Bin2(tab_in_dim, num_classes=1).to(device),
            "train_df": train_df_b2, "val_df": val_df_b2, "num_classes": 2
        }, 
        "Specialist_Bin3": {
            "model": Specialist_Bin3(tab_in_dim, num_classes=1).to(device),
            "train_df": train_df_b3, "val_df": val_df_b3, "num_classes": 2
        }, 
        "Global_Fallback_Model": {
            "model": Global_Fallback_Model(tab_in_dim, num_classes=5).to(device),
            "train_df": train_df, "val_df": val_df, "num_classes": 6
        }, 
    } 
     
    # 4. Training Loop 
    print("\n" + "="*30 + " 4. TRAINING MODELS (CORAL UQ) " + "="*30) 
    for name, info in models_to_train.items(): 
        print(f"\n--- Training {name} ---") 
        model_path = os.path.join(output_dir, f"best_{name}_fold{config.CURRENT_FOLD}.pt") 
        
        criterion = coral_loss 
        
        dl_train = DataLoader(CvmMultiInputDataset(info["train_df"], vocabs, config, is_train=True), 
                              batch_size=config.CLASS_BATCH_SIZE, shuffle=True, 
                              num_workers=4, pin_memory=True, drop_last=True) 

        dl_val = DataLoader(CvmMultiInputDataset(info["val_df"], vocabs, config, is_train=False), 
                            batch_size=config.CLASS_BATCH_SIZE, shuffle=False, num_workers=2) 
        
        optimizer = torch.optim.AdamW(info["model"].parameters(), lr=config.CLASS_LR, weight_decay=config.CLASS_WEIGHT_DECAY) 
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=config.CLASS_PATIENCE_LR, T_mult=2) 
        scaler = torch.cuda.amp.GradScaler()
        best_acc, patience_counter = 0.0, 0 
        
        for epoch in range(1, config.CLASS_EPOCHS + 1): 
            train_loss, t_true, t_pred_raw, t_proba = train_one_epoch(
                info["model"], dl_train, optimizer, criterion, device, config, 
                model_name=name, num_classes_for_loss=info["num_classes"]
            ) 
             
            y_true_raw, preds_raw = get_predictions_for_report(info["model"], dl_val, device, model_name=name) 
            val_acc = accuracy_score(y_true_raw, preds_raw) 
             
            print(f"Epoch {epoch}/{config.CLASS_EPOCHS} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}") 
            scheduler.step() 
            
            if val_acc > best_acc: 
                best_acc, patience_counter = val_acc, 0 
                torch.save(info["model"].state_dict(), model_path) 
                print(f"[✓] New best saved: {best_acc:.4f}") 
            else: 
                patience_counter += 1 
            
            if patience_counter >= config.CLASS_PATIENCE_ES: 
                print("[INFO] Early stopping") 
                break 
        
        info["model"].load_state_dict(torch.load(model_path, map_location=device)) 
        gc.collect(); torch.cuda.empty_cache() 

    # --- 5. Dynamic Ensemble Evaluation --- 
    print("\n" + "="*30 + " 5. UQ ENSEMBLE EVALUATION " + "="*30) 
    
    models = {  
        'gater1': models_to_train["Gater_ConvNeXt"]["model"], 
        'gater2': models_to_train["Gater_EfficientNet"]["model"], 
        'gater3': models_to_train["Gater_DenseNet"]["model"], # Added to inference dict
        'spec1': models_to_train["Specialist_Bin1"]["model"],  
        'spec2': models_to_train["Specialist_Bin2"]["model"],  
        'spec3': models_to_train["Specialist_Bin3"]["model"],  
        'global': models_to_train["Global_Fallback_Model"]["model"]  
    } 
    for model in models.values(): model.eval() 
     
    dl_test_full = DataLoader(CvmMultiInputDataset(test_df, vocabs, config, is_train=False), 
                              batch_size=config.CLASS_BATCH_SIZE, shuffle=False, num_workers=2) 
                              
    y_true_final, y_pred_final, y_proba_final = [], [], [] 
    with torch.no_grad(): 
        for batch in tqdm(dl_test_full, desc="Running UQ Inference"): 
            labels = batch["label"].numpy()
            batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label", "bin_label"]} 
            
            preds, probs, trust_scores = dynamic_hybrid_predict(batch_gpu, models, config) 
            
            y_true_final.extend(labels) 
            y_pred_final.extend(preds.cpu().numpy()) 
            y_proba_final.extend(probs.cpu().numpy())
             
    y_true_final_np = np.array(y_true_final)
    y_pred_final_np = np.array(y_pred_final)
    y_proba_final_np = np.array(y_proba_final)
    
    print_model_report("UQ_Hybrid_Ensemble", y_true_final_np, y_pred_final_np, 
                       class_names=[0, 1, 2, 3, 4, 5], out_dir=output_dir, fold_num=config.CURRENT_FOLD, config=config) 
    
    save_metrics_to_csv(y_true_final_np, y_pred_final_np, y_proba_final_np, 
                        config, config.CURRENT_FOLD, config.PATH_HIERARCHICAL_TEST_CSV, model_name="Hierarchical_UQ")
    
    print("\n[SUCCESS] Hierarchical UQ ensemble training and evaluation complete.")