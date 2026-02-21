import os
import cv2
import numpy as np
from tqdm import tqdm
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassJaccardIndex, MulticlassF1Score, MulticlassAccuracy,
    MulticlassPrecision, MulticlassRecall, MulticlassSpecificity
)

from .dataset import CVMDataset
from .losses import CombinedLoss
from .model import get_model_for_training
from src.utils.metrics import compute_segmentation_metrics
from src.utils.results_manager import ResultsManager

# --------- AUGMENTATIONS -----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_train_transform(img_size):
    # [FIX] Changed from simple Resize (Squash) to LongestMaxSize + Pad (Preserve Aspect)
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
        A.CLAHE(clip_limit=2.0, p=0.7),
        A.Rotate(limit=20, p=0.6, border_mode=cv2.BORDER_CONSTANT),
        A.Affine(translate_percent={"x": 0.1, "y": 0.1}, scale=(0.9, 1.1), p=0.6),
        A.ElasticTransform(alpha=1, sigma=30, p=0.4, border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
        A.GaussNoise(p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.CoarseDropout(p=0.3),
        A.ToRGB(p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

def get_valid_transform(img_size):
    # [FIX] Changed from simple Resize (Squash) to LongestMaxSize + Pad (Preserve Aspect)
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
        A.CLAHE(clip_limit=2.0, p=1.0),
        A.ToRGB(p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

def extract_metrics_dict(torch_results, adv_results):
    d = {
        "Mean_IoU_FG": torch_results['IoU'][1:].mean().item(),
        "Mean_Dice_FG": torch_results['Dice'][1:].mean().item(),
        "Pixel_Acc": torch_results['Pixel_Acc'].item(),
        "Mean_HD95": np.mean(adv_results['HD95']) if adv_results['HD95'] else 0.0,
        "Mean_ASD": np.mean(adv_results['ASD']) if adv_results['ASD'] else 0.0,
        "Vol_Sim": np.mean(adv_results['VolumetricSimilarity']) if adv_results['VolumetricSimilarity'] else 0.0,
    }
    # Per class
    for i in range(1, len(torch_results['Dice'])): # Skip BG
        d[f"Dice_C{i+1}"] = torch_results['Dice'][i].item()
        d[f"IoU_C{i+1}"] = torch_results['IoU'][i].item()
    return d

def evaluate_seg_loader(model, loader, config, metrics_engine):
    model.eval()
    metrics_engine.reset()
    adv_metrics_accum = {'ASD': [], 'HD95': [], 'VolumetricSimilarity': []}

    with torch.no_grad():
        for imgs, masks, _, _, _ in tqdm(loader, desc="Eval", leave=False):
            imgs, masks = imgs.to(config.DEVICE), masks.to(config.DEVICE)
            logits = model(imgs)
            preds = torch.argmax(logits, dim=1)
            metrics_engine.update(preds, masks)
            batch_adv = compute_segmentation_metrics(preds, masks, config.SEG_NUM_CLASSES)
            for k in adv_metrics_accum: adv_metrics_accum[k].extend(batch_adv[k])
            
    return metrics_engine.compute(), adv_metrics_accum

def main_train_segmentation(config):
    torch.manual_seed(config.RANDOM_SEED)
    print(f"----- Seg Training Fold {config.CURRENT_FOLD} -----")
    
    train_dataset = CVMDataset(config, subset="train", transforms=get_train_transform(config.SEG_IMG_SIZE))
    valid_dataset = CVMDataset(config, subset="valid", transforms=get_valid_transform(config.SEG_IMG_SIZE))
    test_dataset  = CVMDataset(config, subset="test", transforms=get_valid_transform(config.SEG_IMG_SIZE))
    
    train_loader = DataLoader(train_dataset, batch_size=config.SEG_BATCH_SIZE, shuffle=True, 
                              num_workers=4, pin_memory=True, drop_last=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config.SEG_BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_dataset, batch_size=config.SEG_BATCH_SIZE, shuffle=False, num_workers=2)

    model = get_model_for_training(num_classes=config.SEG_NUM_CLASSES).to(config.DEVICE)
    criterion = CombinedLoss(num_classes=config.SEG_NUM_CLASSES).to(config.DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=config.SEG_LR, weight_decay=1e-5)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=25)
    scaler = torch.cuda.amp.GradScaler() if config.DEVICE == "cuda" else None

    metrics = MetricCollection({
        'IoU': MulticlassJaccardIndex(num_classes=config.SEG_NUM_CLASSES, average='none'),
        'Dice': MulticlassF1Score(num_classes=config.SEG_NUM_CLASSES, average='none'),
        'Pixel_Acc': MulticlassAccuracy(num_classes=config.SEG_NUM_CLASSES, average='micro'),
        'Precision': MulticlassPrecision(num_classes=config.SEG_NUM_CLASSES, average='none'),
        'Recall': MulticlassRecall(num_classes=config.SEG_NUM_CLASSES, average='none'),
        'Specificity': MulticlassSpecificity(num_classes=config.SEG_NUM_CLASSES, average='none'),
    }).to(config.DEVICE)

    best_mIoU = 0.0
    
    best_val_dict = None
    best_train_dict = None

    for epoch in range(config.SEG_EPOCHS):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Train Ep {epoch+1}", leave=False)
        for imgs, masks, dist_maps, boundary_masks, _ in pbar:
            imgs, masks = imgs.to(config.DEVICE), masks.to(config.DEVICE)
            dist_maps, boundary_masks = dist_maps.to(config.DEVICE), boundary_masks.to(config.DEVICE)
            
            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast('cuda'):
                    outputs = model(imgs)
                    loss, _ = criterion(outputs, masks, dist_maps, boundary_masks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(imgs)
                loss, _ = criterion(outputs, masks, dist_maps, boundary_masks)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        scheduler.step()
        
        # Validate
        val_res, val_adv = evaluate_seg_loader(model, valid_loader, config, metrics)
        
        mean_iou_fg = val_res['IoU'][1:].mean().item()
        mean_dice_fg = val_res['Dice'][1:].mean().item()
        mean_hd95 = np.mean(val_adv['HD95']) if val_adv['HD95'] else 0.0
        mean_asd = np.mean(val_adv['ASD']) if val_adv['ASD'] else 0.0
        pixel_acc = val_res['Pixel_Acc'].item()
        
        print(f"\nEpoch [{epoch+1}/{config.SEG_EPOCHS}] Summary:")
        print(f"  > Train Loss: {train_loss/len(train_loader):.4f}")
        print(f"  > Mean Foreground IoU: {mean_iou_fg:.4f} | Dice: {mean_dice_fg:.4f}")
        print(f"  > Pixel Acc: {pixel_acc:.4f} | Mean HD95: {mean_hd95:.4f} | Mean ASD: {mean_asd:.4f}")
        print("-" * 100)
        print(f"{'Class':<12} | {'Dice':<8} | {'IoU':<8} | {'Prec':<8} | {'Rec':<8} | {'Spec':<8}")
        print("-" * 100)
        class_names = ["Background", "C2", "C3", "C4"]
        for i in range(config.SEG_NUM_CLASSES):
            print(f"{class_names[i]:<12} | "
                  f"{val_res['Dice'][i].item():.4f}   | "
                  f"{val_res['IoU'][i].item():.4f}   | "
                  f"{val_res['Precision'][i].item():.4f}   | "
                  f"{val_res['Recall'][i].item():.4f}   | "
                  f"{val_res['Specificity'][i].item():.4f}")
        print("-" * 100)

        if mean_iou_fg > best_mIoU:
            best_mIoU = mean_iou_fg
            # Force dir creation before save
            os.makedirs(os.path.dirname(config.PATH_SEG_MODEL_BEST), exist_ok=True)
            torch.save({'model_state_dict': model.state_dict()}, config.PATH_SEG_MODEL_BEST)
            print(f"  >>> Saved New Best Model (IoU: {best_mIoU:.4f})")
            
            best_val_dict = extract_metrics_dict(val_res, val_adv)
            train_res, train_adv = evaluate_seg_loader(model, train_loader, config, metrics)
            best_train_dict = extract_metrics_dict(train_res, train_adv)

    # --- SAVE METRICS ---
    print("Saving Best Metrics to CSVs...")
    if best_train_dict: ResultsManager(config.PATH_SEG_TRAIN_CSV).save_fold_metrics(config.CURRENT_FOLD, best_train_dict)
    if best_val_dict: ResultsManager(config.PATH_SEG_VAL_CSV).save_fold_metrics(config.CURRENT_FOLD, best_val_dict)
    
    # --- TEST EVALUATION ---
    print("Running Test Set Evaluation...")
    checkpoint = torch.load(config.PATH_SEG_MODEL_BEST)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_res, test_adv = evaluate_seg_loader(model, test_loader, config, metrics)
    test_dict = extract_metrics_dict(test_res, test_adv)
    ResultsManager(config.PATH_SEG_TEST_CSV).save_fold_metrics(config.CURRENT_FOLD, test_dict)