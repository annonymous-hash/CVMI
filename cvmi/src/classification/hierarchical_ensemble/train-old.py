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
from .model import Gater_ConvNeXt, Gater_EfficientNet, Specialist_Bin1, Specialist_Bin2, Specialist_Bin3, Global_Fallback_Model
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
    MIN_GLOBAL_WEIGHT = 0.10 # Min weight of global model (at max gating confidence) 
    MAX_GLOBAL_WEIGHT = 0.75 # Max weight of global model (at min gating confidence) 
    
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
# 2. Loss Functions
# ===================================================================================== 
def focal_loss(logits, targets, alpha=0.25, gamma=2.0): 
    if logits.size(0) == 0: return torch.tensor(0.0, device=logits.device, requires_grad=True) 
    ce_loss = F.cross_entropy(logits, targets, reduction='none') 
    pt = torch.exp(-ce_loss) 
    focal_loss = alpha * (1 - pt) ** gamma * ce_loss 
    return focal_loss.mean() 


# ===================================================================================== 
# 3. Training & Evaluation Engine
# ===================================================================================== 

def save_metrics_to_csv(y_true, y_pred, y_proba, config, fold_num, csv_path, model_name="Hierarchical"):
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
    
    prefixed_metrics = {f'{model_name}_{k}': v for k, v in metrics.items()}
    
    ResultsManager(csv_path).save_fold_metrics(fold_num, prefixed_metrics)


def train_one_epoch(model, loader, optimizer, criterion, device, config, model_name): 
    model.train() 
    total_loss = 0.0 
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(loader, leave=False, desc=f"Training {model_name}"): 
        label_key = "bin_label" if "Gater" in model_name else "label" 
        labels = batch[label_key].to(device) 
        
        metric_labels = batch["label"].cpu().numpy()
        
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label", "bin_label"]} 
        
        optimizer.zero_grad()
        outputs = model(batch_gpu)
        loss = criterion(outputs, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLASS_GRAD_CLIP)
        optimizer.step()
        
        total_loss += loss.item()
        
        probs = F.softmax(outputs, dim=1)
        preds = probs.argmax(dim=1)
        
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(metric_labels)
        all_probs.extend(probs.detach().cpu().numpy())

    return total_loss / len(loader), np.array(all_labels), np.array(all_preds), np.array(all_probs)

@torch.no_grad() 
def get_predictions_for_report(model, loader, device, model_name): 
    model.eval() 
    all_preds, all_labels = [], [] 
    for batch in loader: 
        label_key = "bin_label" if "Gater" in model_name else "label" 
        labels = batch[label_key].cpu().numpy() 
        batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label", "bin_label"]} 
        outputs = model(batch_gpu) 
        preds = F.softmax(outputs, dim=1).argmax(dim=1) 
        all_preds.extend(preds.cpu().numpy()) 
        all_labels.extend(labels) 
    return all_labels, all_preds 

def print_model_report(name, y_true, y_pred, class_names, out_dir, fold_num, config): 
    print(f"\n{'='*25} Evaluation Report for: {name} (Fold {fold_num}) {'='*25}") 
    
    y_true_for_mae, y_pred_for_mae = y_true, y_pred 
    
    # Map specialist 0/1 predictions back to full stage numbers for MAE calculation
    if "Specialist" in name: 
        offset = 0
        if "Bin2" in name: offset = 2
        elif "Bin3" in name: offset = 4
            
        y_true_for_mae = [y + 1 + offset for y in y_true] # Remap 0/1 to 1/2, 3/4, or 5/6
        y_pred_for_mae = [y + 1 + offset for y in y_pred] 
    elif "Global" in name or "Dynamic" in name:
        # Full labels are 0-5, so we add 1 for 1-6 stage MAE calculation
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
        plt.ylabel("True Stage") 
        plt.xlabel("Predicted Stage") 
        plt.tight_layout() 
        cm_path = os.path.join(out_dir, f"{name}_Fold{fold_num}_confusion_matrix.png") 
        plt.savefig(cm_path, dpi=300) 
        plt.close() 
        print(f"Saved confusion matrix to {cm_path}") 

    print(classification_report(y_true, y_pred, target_names=[str(c) for c in class_names], zero_division=0)) 
    print(f"{'=' * (54 + len(name))}") 


@torch.no_grad() 
def dynamic_hybrid_predict(batch_gpu, models, config): 
    # 1. Get ensembled gating probabilities 
    gater1_probs = F.softmax(models['gater1'](batch_gpu), dim=1) 
    gater2_probs = F.softmax(models['gater2'](batch_gpu), dim=1) 
    ensembled_gater_probs = (gater1_probs + gater2_probs) / 2 
    gater_confidence, gater_preds = ensembled_gater_probs.max(dim=1) 

    # 2. Get specialist and global model probabilities 
    spec1_probs = F.softmax(models['spec1'](batch_gpu), dim=1) 
    spec2_probs = F.softmax(models['spec2'](batch_gpu), dim=1) 
    spec3_probs = F.softmax(models['spec3'](batch_gpu), dim=1) 
    global_probs = F.softmax(models['global'](batch_gpu), dim=1) 

    # 3. Pad specialist predictions to the full 6-class space 
    # Bin 1 (Stages 1, 2) -> padded to 6 classes: [p0, p1, 0, 0, 0, 0] 
    padded_spec1 = F.pad(spec1_probs, (0, 4), "constant", 0) 
    # Bin 2 (Stages 3, 4) -> padded to 6 classes: [0, 0, p0, p1, 0, 0] 
    padded_spec2 = F.pad(spec2_probs, (2, 2), "constant", 0) 
    # Bin 3 (Stages 5, 6) -> padded to 6 classes: [0, 0, 0, 0, p0, p1] 
    padded_spec3 = F.pad(spec3_probs, (4, 0), "constant", 0) 
     
    # 4. Combine specialist predictions based on gater's choice 
    specialist_blend = torch.zeros_like(global_probs) 
    specialist_blend[gater_preds == 0] = padded_spec1[gater_preds == 0] 
    specialist_blend[gater_preds == 1] = padded_spec2[gater_preds == 1] 
    specialist_blend[gater_preds == 2] = padded_spec3[gater_preds == 2] 
     
    # 5. Dynamically calculate the global model's weight based on confidence 
    min_conf = 1.0 / 3 # Lowest possible confidence for a 3-class classifier 
    max_conf = 1.0 
     
    global_weight_min = config.MIN_GLOBAL_WEIGHT 
    global_weight_max = config.MAX_GLOBAL_WEIGHT

    # Linearly scale weight: low confidence -> high weight, high confidence -> low weight 
    global_weight = (
        global_weight_max - (gater_confidence - min_conf) *
        (global_weight_max - global_weight_min) / (max_conf - min_conf)
    )

    global_weight = torch.clamp(global_weight, global_weight_min, global_weight_max).unsqueeze(1)
     
    # 6. Blend specialist component with the global fallback model 
    final_probs = ((1 - global_weight) * specialist_blend + global_weight * global_probs) 
     
    final_preds = final_probs.argmax(dim=1) 
    return final_preds, final_probs, gater_confidence 


# ===================================================================================== 
# 4. Main Pipeline Function
# ===================================================================================== 
def main_train_hierarchical(config):
    """
    Main function for training the Hierarchical Ensemble model.
    """
    print(f"\n----- Hierarchical Ensemble: Fold {config.CURRENT_FOLD} -----")
    set_seed(config.RANDOM_SEED)
    
    # 1. Setup paths and device
    output_dir = config.PATH_FOLD_HIERARCHICAL_OUTPUT 
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(config.DEVICE)
    print(f"[INFO] Using device: {device}")

    # 2. Data Preparation
    feature_csv_path = run_data_prep(config) 

    df = pd.read_csv(feature_csv_path)
    df['stage_label'] = df['stage_label'].astype(int) 
    
    # Map 1-indexed stage labels to 0-indexed class labels (0-5) and 0-indexed bins (0, 1, 2)
    df['label'] = df['stage_label'] - 1 
    bins = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}; 
    df['bin_label'] = df['stage_label'].map(bins) 

    fold_str = f"Fold_{config.CURRENT_FOLD}"
    train_df = df[df['input_image_path'].str.contains(f"{fold_str}/Train", regex=False)].reset_index(drop=True)
    val_df = df[df['input_image_path'].str.contains(f"{fold_str}/Val", regex=False)].reset_index(drop=True)
    test_df = df[df['input_image_path'].str.contains(f"{fold_str}/Test", regex=False)].reset_index(drop=True)
    
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 2. Prepare NON-Overlapping Specialist Datasets 
    cat_cols = ["c2_morphology", "c2_inferior_border", "c3_morphology",
                "c3_inferior_border", "c4_morphology", "c4_inferior_border"] 
    vocabs = {k: sorted(list(train_df[k].astype(str).fillna("Unknown").unique())) for k in cat_cols} 
    tab_in_dim = sum(len(v) for v in vocabs.values()) 
    
    # Bin 1: Stages 1, 2 are mapped to labels 0, 1 
    train_df_b1 = train_df[train_df['stage_label'].isin([1, 2])].copy() 
    train_df_b1['label'] = train_df_b1['stage_label'].map({1: 0, 2: 1}) 
    val_df_b1 = val_df[val_df['stage_label'].isin([1, 2])].copy() 
    val_df_b1['label'] = val_df_b1['stage_label'].map({1: 0, 2: 1}) 

    # Bin 2: Stages 3, 4 are mapped to labels 0, 1 
    train_df_b2 = train_df[train_df['stage_label'].isin([3, 4])].copy() 
    train_df_b2['label'] = train_df_b2['stage_label'].map({3: 0, 4: 1}) 
    val_df_b2 = val_df[val_df['stage_label'].isin([3, 4])].copy() 
    val_df_b2['label'] = val_df_b2['stage_label'].map({3: 0, 4: 1}) 

    # Bin 3: Stages 5, 6 are mapped to labels 0, 1 
    train_df_b3 = train_df[train_df['stage_label'].isin([5, 6])].copy() 
    train_df_b3['label'] = train_df_b3['stage_label'].map({5: 0, 6: 1}) 
    val_df_b3 = val_df[val_df['stage_label'].isin([5, 6])].copy() 
    val_df_b3['label'] = val_df_b3['stage_label'].map({5: 0, 6: 1}) 

    # 3. Define All Models 
    models_to_train = { 
        "Gater_ConvNeXt": {"model": Gater_ConvNeXt(tab_in_dim, 3).to(device), "train_df": train_df, "val_df": val_df}, 
        "Gater_EfficientNet": {"model": Gater_EfficientNet(tab_in_dim, 3).to(device), "train_df": train_df, "val_df": val_df}, 
        "Specialist_Bin1": {"model": Specialist_Bin1(tab_in_dim, 2).to(device), "train_df": train_df_b1, "val_df": val_df_b1}, 
        "Specialist_Bin2": {"model": Specialist_Bin2(tab_in_dim, 2).to(device), "train_df": train_df_b2, "val_df": val_df_b2}, 
        "Specialist_Bin3": {"model": Specialist_Bin3(tab_in_dim, 2).to(device), "train_df": train_df_b3, "val_df": val_df_b3}, 
        "Global_Fallback_Model": {"model": Global_Fallback_Model(tab_in_dim, 6).to(device), "train_df": train_df, "val_df": val_df}, 
    } 
     
    # 4. Training Loop 
    print("\n" + "="*30 + " 4. TRAINING MODELS " + "="*30) 
    for name, info in models_to_train.items(): 
        print(f"\n--- Training {name} ---") 
        model_path = os.path.join(output_dir, f"best_{name}_fold{config.CURRENT_FOLD}.pt") 
        
        criterion = focal_loss 
        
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
            train_loss, t_true, t_pred_raw, t_proba = train_one_epoch(info["model"], dl_train, optimizer, criterion, device, config, model_name=name) 
             
            # Validation accuracy calculation 
            label_key = "bin_label" if "Gater" in name else "label" 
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
    print("\n" + "="*30 + " 5. DYNAMIC ENSEMBLE EVALUATION (TEST SET) " + "="*30) 
    
    models = {  
        'gater1': models_to_train["Gater_ConvNeXt"]["model"], 
        'gater2': models_to_train["Gater_EfficientNet"]["model"], 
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
        for batch in tqdm(dl_test_full, desc="Dynamic Ensemble Inference"): 
            labels = batch["label"].numpy() # 0-indexed true labels
            batch_gpu = {k: v.to(device) for k, v in batch.items() if k not in ["label", "bin_label"]} 
            
            preds, probs, confs = dynamic_hybrid_predict(batch_gpu, models, config) 
            
            y_true_final.extend(labels) 
            y_pred_final.extend(preds.cpu().numpy()) 
            y_proba_final.extend(probs.cpu().numpy())
             
    y_true_final_np = np.array(y_true_final)
    y_pred_final_np = np.array(y_pred_final)
    y_proba_final_np = np.array(y_proba_final)
    
    # 6. Final Report and Metrics Saving
    
    # Print detailed report for the combined ensemble on the test set
    print_model_report("Dynamic_Hybrid_Ensemble", y_true_final_np, y_pred_final_np, 
                       class_names=[0, 1, 2, 3, 4, 5], out_dir=output_dir, fold_num=config.CURRENT_FOLD, config=config) 
    
    save_metrics_to_csv(y_true_final_np, y_pred_final_np, y_proba_final_np, 
                        config, config.CURRENT_FOLD, config.PATH_HIERARCHICAL_TEST_CSV, model_name="Hierarchical")
    
    print("\n[SUCCESS] Hierarchical ensemble training and evaluation complete.")