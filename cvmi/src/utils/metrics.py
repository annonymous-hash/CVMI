import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, matthews_corrcoef, 
    cohen_kappa_score, balanced_accuracy_score, accuracy_score,
    precision_score, recall_score, f1_score
)
import cv2

# =========================================================
# SEGMENTATION METRICS
# =========================================================

def compute_surface_distances(mask_gt, mask_pred, spacing_mm=(1.0, 1.0)):
    """
    Computes distances between surface voxels for ASD and HD95.
    Returns: distances_gt_to_pred, distances_pred_to_gt
    """
    # Ensure binary and uint8
    mask_gt = (mask_gt > 0).astype(np.uint8)
    mask_pred = (mask_pred > 0).astype(np.uint8)

    contours_gt, _ = cv2.findContours(mask_gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours_pred, _ = cv2.findContours(mask_pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if not contours_gt or not contours_pred:
        return np.array([]), np.array([])

    pts_gt = np.vstack(contours_gt).squeeze()
    pts_pred = np.vstack(contours_pred).squeeze()

    if pts_gt.ndim == 1: pts_gt = pts_gt[np.newaxis, :]
    if pts_pred.ndim == 1: pts_pred = pts_pred[np.newaxis, :]

    dists = cdist(pts_gt, pts_pred, metric='euclidean')
    
    return np.min(dists, axis=1), np.min(dists, axis=0)

def compute_segmentation_metrics(preds, targets, num_classes):
    """
    Computes extended segmentation metrics including Volumetric Similarity, ASD, HD95.
    preds, targets: Torch tensors (Batch, H, W)
    """
    preds_np = preds.cpu().numpy().astype(np.uint8)
    targets_np = targets.cpu().numpy().astype(np.uint8)
    
    metrics = {
        'ASD': [], 'HD95': [], 'VolumetricSimilarity': []
    }
    
    # Iterate over classes (skipping background 0)
    for c in range(1, num_classes):
        asd_list, hd95_list, vs_list = [], [], []
        
        for i in range(preds_np.shape[0]):
            p = (preds_np[i] == c).astype(np.uint8)
            t = (targets_np[i] == c).astype(np.uint8)
            
            # Cast to float to avoid uint overflow/underflow
            vol_p = float(np.sum(p))
            vol_t = float(np.sum(t))
            
            if vol_p + vol_t > 0:
                vs = 1.0 - (abs(vol_p - vol_t) / (vol_p + vol_t))
            else:
                vs = 1.0 if vol_p == vol_t else 0.0
            vs_list.append(vs)
            
            # Surface Distances (ASD, HD95)
            if vol_p > 0 and vol_t > 0:
                d_gt_pred, d_pred_gt = compute_surface_distances(t, p)
                if len(d_gt_pred) > 0 and len(d_pred_gt) > 0:
                    asd = (np.mean(d_gt_pred) + np.mean(d_pred_gt)) / 2.0
                    hd95 = max(np.percentile(d_gt_pred, 95), np.percentile(d_pred_gt, 95))
                    asd_list.append(asd)
                    hd95_list.append(hd95)
            
        metrics['ASD'].append(np.mean(asd_list) if asd_list else 0.0)
        metrics['HD95'].append(np.mean(hd95_list) if hd95_list else 0.0)
        metrics['VolumetricSimilarity'].append(np.mean(vs_list))
        
    return metrics

# =========================================================
# CLASSIFICATION METRICS
# =========================================================

def compute_expected_calibration_error(preds_proba, targets, n_bins=10):
    preds_conf = np.max(preds_proba, axis=1)
    preds_class = np.argmax(preds_proba, axis=1)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (preds_conf > bin_lower) & (preds_conf <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(preds_class[in_bin] == targets[in_bin])
            avg_conf_in_bin = np.mean(preds_conf[in_bin])
            ece += np.abs(avg_conf_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece

def compute_tolerance_accuracy(preds, targets, tolerance=1):
    diff = np.abs(preds - targets)
    return np.mean(diff <= tolerance)

def compute_classification_metrics(y_true, y_pred, y_proba, num_classes):
    """
    Computes all requested classification metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    
    tol_1 = compute_tolerance_accuracy(y_true, y_pred, tolerance=1)
    tol_2 = compute_tolerance_accuracy(y_true, y_pred, tolerance=2)
    
    # --- FIX: Handle Constant Input Warning ---
    if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        spearman = 0.0
    else:
        # Check standard deviation to be safe
        if np.std(y_true) == 0 or np.std(y_pred) == 0:
            spearman = 0.0
        else:
            spearman, _ = spearmanr(y_true, y_pred)
    
    roc_auc = 0.0
    try:
        if num_classes > 2:
            roc_auc = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
        else:
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])
    except:
        pass
        
    ece = compute_expected_calibration_error(y_proba, y_true)
    
    top_2_acc = 1.0
    if y_proba.shape[1] > 2:
        top_2_correct = 0
        top_2_idx = np.argsort(y_proba, axis=1)[:, -2:]
        for i in range(len(y_true)):
            if y_true[i] in top_2_idx[i]:
                top_2_correct += 1
        top_2_acc = top_2_correct / len(y_true)
        
    return {
        'Accuracy': acc,
        'Precision_Macro': prec_macro,
        'Recall_Macro': rec_macro,
        'F1_Macro': f1_macro,
        'MCC': mcc,
        'Kappa': kappa,
        'Balanced_Acc': bal_acc,
        'Tol_1_Acc': tol_1,
        'Tol_2_Acc': tol_2,
        'Spearman': spearman,
        'ROC_AUC': roc_auc,
        'ECE': ece,
        'Top2_Acc': top_2_acc
    }