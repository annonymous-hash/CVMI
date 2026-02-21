import os
import random
import numpy as np
from tqdm import tqdm
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import cv2
import math
from scipy.stats import spearmanr
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    mean_absolute_error, cohen_kappa_score, f1_score,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns

# --- Imports from your project structure ---
from .model import CombinedModel
from .dataset import CVMWeakDataset, get_infinite_dataloader

# Re-using components from other modules
from src.segmentation.dataset import CVMDataset
from src.segmentation.losses import CombinedLoss
from src.segmentation.train import get_train_transform, get_valid_transform
from src.utils.results_manager import ResultsManager
from src.utils.metrics import compute_classification_metrics, compute_segmentation_metrics

# =====================================================================================
# 1. Helper Functions
# =====================================================================================

def set_seed(seed: int):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def print_dataset_stats(dataset, name, label_index):
    """
    Scans a dataset and prints the count of images per Stage (1-6).
    """
    print(f"\n--- [DIAGNOSTIC] Scanning {name} ({len(dataset)} images) ---")
    
    labels = []
    
    if hasattr(dataset, 'labels') and isinstance(dataset.labels, list):
        labels = dataset.labels
    else:
        try:
            for i in range(len(dataset)):
                item = dataset[i]
                labels.append(item[label_index].item())
        except Exception as e:
            print(f"[ERROR] Could not scan {name}: {e}")
            return

    counts = Counter(labels)
    total = sum(counts.values())
    
    print(f"{'Stage':<10} | {'Count':<10} | {'Percentage':<10}")
    print("-" * 35)
    for stage in range(6): 
        count = counts.get(stage, 0)
        pct = (count / total * 100) if total > 0 else 0.0
        print(f"Stage {stage+1:<4} | {count:<10} | {pct:.1f}%")
    print("-" * 35)
    print(f"TOTAL: {total}\n")

def get_formatted_classification_metrics(y_true, y_pred, y_probs, num_classes):
    # 1. Get standard metrics
    metrics = compute_classification_metrics(y_true, y_pred, y_probs, num_classes)
    
    # 2. Add the Per-Stage Precision/Recall/F1 columns
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(num_classes), zero_division=0, average=None
    )
    
    for i in range(num_classes):
        stage_idx = i + 1
        metrics[f'Stage_{stage_idx}_Prec'] = prec[i]
        metrics[f'Stage_{stage_idx}_Rec'] = rec[i]
        metrics[f'Stage_{stage_idx}_F1'] = f1[i]
        
    return metrics

def get_formatted_segmentation_metrics(all_preds, all_masks, config):
    # 1. Get Surface metrics
    raw_seg = compute_segmentation_metrics(all_preds, all_masks, config.SEG_NUM_CLASSES)
    
    # 2. Calculate Dice/IoU per class
    preds_np = all_preds.cpu().numpy().astype(np.uint8)
    masks_np = all_masks.cpu().numpy().astype(np.uint8)
    
    metrics = {}
    iou_fg_list = []
    dice_fg_list = []
    pixel_acc_list = []
    
    # Pixel Accuracy
    for i in range(preds_np.shape[0]):
        pixel_acc_list.append((preds_np[i] == masks_np[i]).mean())
    metrics['Pixel_Acc'] = np.mean(pixel_acc_list)

    # Per Class (Skipping C1/Background 0, starting from 1)
    for c in range(1, config.SEG_NUM_CLASSES):
        p_c = (preds_np == c)
        t_c = (masks_np == c)
        intersection = np.logical_and(p_c, t_c).sum()
        union = np.logical_or(p_c, t_c).sum()
        pred_sum = p_c.sum()
        target_sum = t_c.sum()
        
        dice = (2. * intersection) / (pred_sum + target_sum) if (pred_sum + target_sum) > 0 else 1.0
        iou = intersection / union if union > 0 else 1.0
        
        metrics[f'Dice_C{c+1}'] = dice
        metrics[f'IoU_C{c+1}'] = iou
        
        iou_fg_list.append(iou)
        dice_fg_list.append(dice)
        
    metrics['Mean_IoU_FG'] = np.mean(iou_fg_list)
    metrics['Mean_Dice_FG'] = np.mean(dice_fg_list)
    
    metrics['Mean_HD95'] = np.mean(raw_seg['HD95'])
    metrics['Mean_ASD'] = np.mean(raw_seg['ASD'])
    metrics['Vol_Sim'] = np.mean(raw_seg['VolumetricSimilarity'])
    
    return metrics

# =====================================================================================
# 2. Loss & Helper Functions (CORAL)
# =====================================================================================

def coral_loss(logits, levels, device):
    """
    Computes the Ordinal CORAL Loss.
    logits: (Batch, Num_Classes - 1)
    levels: (Batch) - Integer ground truth labels [0, Num_Classes-1]
    """
    num_classes = logits.shape[1] + 1
    batch_size = logits.shape[0]

    if batch_size == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Create target ordinal vectors
    # If label is k, rank-targets for thresholds < k are 1, else 0
    levels = levels.unsqueeze(1)
    thresholds = torch.arange(num_classes - 1, device=device).expand(batch_size, -1)
    target = (levels > thresholds).float()

    # Log sigmoid of logits
    log_sig = F.logsigmoid(logits)
    log_one_minus_sig = F.logsigmoid(logits * -1) # equivalent to log(1 - sigmoid(x))

    # Binary Cross Entropy parts
    loss = -torch.sum(target * log_sig + (1 - target) * log_one_minus_sig, dim=1)
    return loss.mean()

def logits_to_probs(logits):
    """
    Converts CORAL threshold logits (B, K-1) into standard class probabilities (B, K).
    Ensures compatibility with standard metrics (AUC, Cross Entropy, etc.).
    """
    probas = torch.sigmoid(logits)
    B, num_thresholds = probas.shape
    
    # Create padded tensor: [1, P(y>0), P(y>1)..., 0]
    ones = torch.ones((B, 1), device=logits.device)
    zeros = torch.zeros((B, 1), device=logits.device)
    
    # Extended: [1, p_0, p_1, ..., p_K-2, 0]
    extended = torch.cat([ones, probas, zeros], dim=1)
    
    # Calculate differences to get class masses: P(y=k) = P(y>k-1) - P(y>k)
    class_probs = extended[:, :-1] - extended[:, 1:]
    
    # Clamp to avoid numerical negatives and normalize for stability
    class_probs = torch.clamp(class_probs, min=0.0)
    row_sums = class_probs.sum(dim=1, keepdim=True)
    class_probs = class_probs / (row_sums + 1e-8)
    
    return class_probs

# =====================================================================================
# 3. Main Training Function
# =====================================================================================

def main_train_combined(config):
    fold = config.CURRENT_FOLD
    print(f"\n{'='*30} STARTING E2E TRAINING (FOLD {fold}) {'='*30}")
    print(f"Strategy: 2-Stage (Warmup {config.E2E_WARMUP_EPOCHS}) | Semi-Supervised: {config.E2E_USE_SEMI_SUPERVISED}")
    
    set_seed(config.RANDOM_SEED)
    os.makedirs(config.PATH_COMBINED_OUTPUT, exist_ok=True)

    # --- 1. Datasets & Loaders ---
    train_transform = get_train_transform(config.SEG_IMG_SIZE)
    valid_transform = get_valid_transform(config.SEG_IMG_SIZE)

    # A. LABELED DATASETS (Manual)
    ds_train_L = CVMDataset(config, subset="train", transforms=train_transform)
    ds_valid_L = CVMDataset(config, subset="valid", transforms=valid_transform)
    ds_test_L  = CVMDataset(config, subset="test", transforms=valid_transform)

    # B. WEAK DATASETS (Whole Dataset minus Manual)
    ds_train_U = CVMWeakDataset(config, subset="train", transforms=train_transform)
    ds_valid_U = CVMWeakDataset(config, subset="valid", transforms=valid_transform)
    ds_test_U  = CVMWeakDataset(config, subset="test", transforms=valid_transform)

    # --- DIAGNOSTIC BLOCK ---
    print("\n" + "#"*50)
    print("### DATASET HEALTH CHECK (LABELED + WEAK) ###")
    print("#"*50)
    print_dataset_stats(ds_train_L, "Labeled TRAIN", 4)
    print_dataset_stats(ds_valid_L, "Labeled VALID", 4)
    print_dataset_stats(ds_test_L, "Labeled TEST", 4)
    
    print_dataset_stats(ds_train_U, "Weak TRAIN", 1)
    print_dataset_stats(ds_valid_U, "Weak VALID", 1)
    print_dataset_stats(ds_test_U, "Weak TEST", 1)
    # -----------------------

    # Setup Loaders
    # 1. Train Loaders
    loader_train_L = DataLoader(ds_train_L, batch_size=config.E2E_BATCH_SIZE_L, shuffle=True, 
                                num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    
    loader_train_U_inf = None
    if len(ds_train_U) > 0 and config.E2E_USE_SEMI_SUPERVISED:
        loader_U = DataLoader(ds_train_U, batch_size=config.E2E_BATCH_SIZE_U, shuffle=True, 
                              num_workers=4, drop_last=True, pin_memory=True, persistent_workers=True)
        loader_train_U_inf = get_infinite_dataloader(loader_U)
    else:
        print("[Setup] No weak images found or Semi-Supervised OFF.")

    # 2. Validation Loaders (Separate)
    loader_valid_L = DataLoader(ds_valid_L, batch_size=config.E2E_BATCH_SIZE_L * 2, shuffle=False, num_workers=2, pin_memory=True)
    loader_valid_U = DataLoader(ds_valid_U, batch_size=config.E2E_BATCH_SIZE_U * 2, shuffle=False, num_workers=2, pin_memory=True)

    # 3. Test Loaders (Separate)
    loader_test_L = DataLoader(ds_test_L, batch_size=config.E2E_BATCH_SIZE_L * 2, shuffle=False, num_workers=2, pin_memory=True)
    loader_test_U = DataLoader(ds_test_U, batch_size=config.E2E_BATCH_SIZE_U * 2, shuffle=False, num_workers=2, pin_memory=True)


    # --- 2. Model & Loss ---
    model = CombinedModel(
        config, 
        seg_ckpt=config.PATH_PRETRAINED_SEG_WEIGHTS, 
        cls_ckpt=config.PATH_PRETRAINED_CLASS_WEIGHTS
    ).to(config.DEVICE)

    seg_criterion = CombinedLoss(num_classes=config.SEG_NUM_CLASSES).to(config.DEVICE)
    
    # CORAL CHANGE: Use functional wrapper instead of Class/Focal Loss class
    class_criterion = lambda logits, targets: coral_loss(logits, targets, config.DEVICE)

    optimizer = None
    scheduler = None
    scaler = torch.cuda.amp.GradScaler() if config.DEVICE == "cuda" else None

    best_class_acc = 0.0
    best_seg_miou = 0.0
    patience_counter = 0

    model_path_acc = config.PATH_COMBINED_MODEL_BEST
    model_path_miou = config.PATH_COMBINED_MODEL_BEST.replace(".pth", "_seg_best.pth")

    # --- 3. Training Loop ---
    for epoch in range(1, config.E2E_TOTAL_EPOCHS + 1):
        
        # --- Warmup / Finetune Logic ---
        if epoch == 1:
            print(f"\n--- [STAGE 1: WARMUP] (Epochs 1-{config.E2E_WARMUP_EPOCHS}) ---")
            print(f"Freezing Encoder. Training Decoder/Heads with LR: {config.E2E_LR_WARMUP}")
            model.freeze_encoder(freeze=True)
            optimizer = optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], 
                lr=config.E2E_LR_WARMUP, 
                weight_decay=1e-4
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.E2E_WARMUP_EPOCHS, eta_min=1e-6)

        if epoch == config.E2E_WARMUP_EPOCHS + 1:
            print(f"\n--- [STAGE 2: FINE-TUNE] (Epochs {config.E2E_WARMUP_EPOCHS + 1}-*) ---")
            print(f"Unfreezing Encoder. Training ALL layers with LR: {config.E2E_LR_FINETUNE}")
            model.freeze_encoder(freeze=False)
            optimizer = optim.AdamW(
                model.parameters(), 
                lr=config.E2E_LR_FINETUNE, 
                weight_decay=1e-5
            )
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=25, T_mult=1, eta_min=1e-7
            )
            print("Optimizer and Scheduler have been reset.")

        # --- TRAIN ---
        model.train()
        train_loss = 0.0
        pbar_train = tqdm(loader_train_L, desc=f"Fold {fold} Train Ep {epoch}", leave=False)

        # Init containers for Training CSV Metrics
        train_preds_all = []
        train_labels_all = []
        train_probs_all = []
        train_seg_preds_all = []
        train_seg_masks_all = []

        optimizer.zero_grad()

        for i, (imgs_L, masks, dist, bound, lbl_L) in enumerate(pbar_train):
            imgs_L, masks, lbl_L = imgs_L.to(config.DEVICE), masks.to(config.DEVICE), lbl_L.to(config.DEVICE)
            dist, bound = dist.to(config.DEVICE), bound.to(config.DEVICE)
            
            # Get Weak Batch
            imgs_U, lbl_U = None, None
            if loader_train_U_inf:
                imgs_U, lbl_U = next(loader_train_U_inf)
                imgs_U, lbl_U = imgs_U.to(config.DEVICE), lbl_U.to(config.DEVICE)

            with torch.amp.autocast('cuda', enabled=(scaler is not None)):
                # Labeled Pass (Seg + Class)
                seg_log, cls_log_L = model(imgs_L)
                l_seg, _ = seg_criterion(seg_log, masks, dist, bound)
                l_cls_L = class_criterion(cls_log_L, lbl_L)
                
                # Weak Pass (Class Only)
                l_cls_U = torch.tensor(0.0, device=config.DEVICE)
                cls_log_U = None
                if imgs_U is not None:
                    _, cls_log_U = model(imgs_U)
                    l_cls_U = class_criterion(cls_log_U, lbl_U)
                
                # Total Loss
                loss_sum = (config.E2E_SEG_WEIGHT * l_seg) + \
                           (config.E2E_CLASS_WEIGHT * l_cls_L) + \
                           (config.E2E_CLASS_WEIGHT * l_cls_U)
                           
                total_loss = loss_sum / config.E2E_ACCUMULATION_STEPS

            # Backward Pass
            if scaler: 
                scaler.scale(total_loss).backward()
            else: 
                total_loss.backward()
            
            train_loss += total_loss.item()

            # Metrics Accumulation (For CSV)
            with torch.no_grad():
                # Labeled Data - CORAL CONVERSION
                train_probs = logits_to_probs(cls_log_L) # Logits to Class Probs
                train_preds_all.extend(torch.argmax(train_probs, dim=1).detach().cpu().numpy())
                train_labels_all.extend(lbl_L.detach().cpu().numpy())
                train_probs_all.extend(train_probs.detach().cpu().numpy())
                
                train_seg_preds_all.append(torch.argmax(seg_log, dim=1).detach().cpu())
                train_seg_masks_all.append(masks.detach().cpu())

                # Weak Data - CORAL CONVERSION
                if cls_log_U is not None:
                    train_probs_U = logits_to_probs(cls_log_U)
                    train_preds_all.extend(torch.argmax(train_probs_U, dim=1).detach().cpu().numpy())
                    train_labels_all.extend(lbl_U.detach().cpu().numpy())
                    train_probs_all.extend(train_probs_U.detach().cpu().numpy())
            
            # Gradient Accumulation Step
            if (i+1) % config.E2E_ACCUMULATION_STEPS == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.E2E_GRAD_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.E2E_GRAD_CLIP)
                    optimizer.step()
                
                optimizer.zero_grad()
        
        if scheduler: 
            scheduler.step()

        # Compute Train Metrics
        train_class_metrics = get_formatted_classification_metrics(
            np.array(train_labels_all), np.array(train_preds_all), np.array(train_probs_all), config.E2E_NUM_CLASSES
        )
        
        train_seg_metrics = {}
        if len(train_seg_preds_all) > 0:
            all_train_seg_p = torch.cat(train_seg_preds_all, dim=0)
            all_train_seg_m = torch.cat(train_seg_masks_all, dim=0)
            train_seg_metrics = get_formatted_segmentation_metrics(all_train_seg_p, all_train_seg_m, config)

        # --- VALIDATION (COMBINED LABELED + WEAK) ---
        model.eval()
        val_preds_all = []
        val_labels_all = []
        val_probs_all = [] 
        iou_list = []
        
        with torch.no_grad():
            # 1. Labeled Validation
            for (imgs, masks, _, _, labels) in loader_valid_L:
                imgs, masks, labels = imgs.to(config.DEVICE), masks.to(config.DEVICE), labels.to(config.DEVICE)
                seg_log, cls_log = model(imgs)
                
                # Class Preds - CORAL CONVERSION
                probs = logits_to_probs(cls_log)
                preds = torch.argmax(probs, dim=1)
                
                val_preds_all.extend(preds.cpu().numpy())
                val_labels_all.extend(labels.cpu().numpy())
                val_probs_all.extend(probs.cpu().numpy())
                
                # Seg Metrics
                seg_p = torch.argmax(seg_log, dim=1).cpu().numpy().astype(np.uint8)
                mask_g = masks.cpu().numpy().astype(np.uint8)
                for b in range(seg_p.shape[0]):
                    p, g = (seg_p[b] > 0), (mask_g[b] > 0)
                    inter = np.logical_and(p, g).sum()
                    union = np.logical_or(p, g).sum()
                    iou_list.append(inter / (union + 1e-6))
            
            # 2. Weak Validation
            for (imgs, labels) in loader_valid_U:
                imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE)
                _, cls_log = model(imgs)
                
                # Class Preds - CORAL CONVERSION
                probs = logits_to_probs(cls_log)
                preds = torch.argmax(probs, dim=1)
                
                val_preds_all.extend(preds.cpu().numpy())
                val_labels_all.extend(labels.cpu().numpy())
                val_probs_all.extend(probs.cpu().numpy())

        avg_iou = np.mean(iou_list) if iou_list else 0.0
        
        # Calculate Validation Metrics
        val_metrics_dict = get_formatted_classification_metrics(
            np.array(val_labels_all), np.array(val_preds_all), np.array(val_probs_all), config.E2E_NUM_CLASSES
        )

        print(f"\n{'='*20} REPORT: Valid (Ep {epoch}) {'='*20}")
        print(f"Accuracy: {val_metrics_dict['Accuracy']:.4f}")
        print(f"Macro F1: {val_metrics_dict['F1_Macro']:.4f}")
        print(f"Seg mIoU: {avg_iou:.4f}")
        print(f"{'='*60}\n")

        # --- Saving & Early Stopping ---
        improved = False
        
        # Save Best Accuracy
        if val_metrics_dict['Accuracy'] > best_class_acc:
            best_class_acc = val_metrics_dict['Accuracy']
            print(f"--- [NEW BEST ACC] -> {best_class_acc:.4f} ---")
            torch.save(model.state_dict(), model_path_acc)
            
            ResultsManager(config.PATH_E2E_CLASS_VAL_CSV).save_fold_metrics(fold, val_metrics_dict)
            ResultsManager(config.PATH_E2E_CLASS_TRAIN_CSV).save_fold_metrics(fold, train_class_metrics)
            print("[INFO] Saved Best-Accuracy Train Metrics.")
            
            improved = True
        
        # Save Best Seg (Auxiliary)
        if avg_iou > best_seg_miou:
            best_seg_miou = avg_iou
            print(f"--- [NEW BEST SEG] -> {best_seg_miou:.4f} ---")
            torch.save(model.state_dict(), model_path_miou)
            
            if train_seg_metrics:
                ResultsManager(config.PATH_E2E_SEG_TRAIN_CSV).save_fold_metrics(fold, train_seg_metrics)
                print("[INFO] Saved Best-Seg Train Metrics.")
            
            improved = True
        
        if improved: 
            patience_counter = 0
        else: 
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{config.E2E_PATIENCE}")

        if patience_counter >= config.E2E_PATIENCE:
            print("Early Stopping Triggered.")
            break

    # --- TEST EVALUATION (COMBINED LABELED + WEAK) ---
    print(f"\n{'='*30} TEST EVALUATION (Labeled+Weak) {'='*30}")
    
    if os.path.exists(model_path_acc): 
        print(f"Loading Best Accuracy Model: {model_path_acc}")
        model.load_state_dict(torch.load(model_path_acc))
    else:
        print("[WARNING] Best model not found, using last epoch weights.")

    model.eval()
    test_preds_all = []
    test_labels_all = []
    test_probs_all = []
    
    seg_preds_all = []
    seg_masks_all = []
    
    with torch.no_grad():
        # 1. Labeled Test
        for (imgs, masks, _, _, labels) in tqdm(loader_test_L, desc="Test Labeled"):
            imgs = imgs.to(config.DEVICE)
            masks = masks.to(config.DEVICE)
            
            seg_log, cls_log = model(imgs)
            
            # Class Preds - CORAL CONVERSION
            probs = logits_to_probs(cls_log)
            preds = torch.argmax(probs, dim=1)
            
            test_preds_all.extend(preds.cpu().numpy())
            test_labels_all.extend(labels.cpu().numpy())
            test_probs_all.extend(probs.cpu().numpy())
            
            seg_preds_all.append(torch.argmax(seg_log, dim=1).cpu())
            seg_masks_all.append(masks.cpu())
        
        # 2. Weak Test
        for (imgs, labels) in tqdm(loader_test_U, desc="Test Weak"):
            imgs = imgs.to(config.DEVICE)
            _, cls_log = model(imgs)
            
            # Class Preds - CORAL CONVERSION
            probs = logits_to_probs(cls_log)
            preds = torch.argmax(probs, dim=1)
            
            test_preds_all.extend(preds.cpu().numpy())
            test_labels_all.extend(labels.cpu().numpy())
            test_probs_all.extend(probs.cpu().numpy())

    # Final Report & Saving
    test_metrics = get_formatted_classification_metrics(
        np.array(test_labels_all), np.array(test_preds_all), np.array(test_probs_all), config.E2E_NUM_CLASSES
    )
    ResultsManager(config.PATH_E2E_CLASS_TEST_CSV).save_fold_metrics(fold, test_metrics)
    
    if len(seg_preds_all) > 0:
        all_seg_p = torch.cat(seg_preds_all)
        all_seg_m = torch.cat(seg_masks_all)
        seg_metrics = get_formatted_segmentation_metrics(all_seg_p, all_seg_m, config)
        
        ResultsManager(config.PATH_E2E_SEG_TEST_CSV).save_fold_metrics(fold, seg_metrics)
        print("Segmentation Test Metrics saved.")
    
    # Save Confusion Matrix
    cm = confusion_matrix(test_labels_all, test_preds_all, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap="Blues", 
                xticklabels=range(1,config.E2E_NUM_CLASSES+1), yticklabels=range(1,config.E2E_NUM_CLASSES+1))
    plt.title(f"Fold {fold} E2E Test Confusion Matrix")
    plt.savefig(os.path.join(config.PATH_COMBINED_OUTPUT, f"cm_fold{fold}.png"))
    plt.close()
    
    print(f"Fold {fold} Finished. Best Combined Acc: {best_class_acc:.4f}")
    print("="*60)
