import os
import glob
import csv
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
import numpy as np
import cv2

import torchvision.transforms.functional as T

from .model import get_model_for_prediction

# --------- PREPROCESSING CONSTANTS -----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def apply_clahe_cv2(image_np, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies CLAHE using OpenCV.
    Args:
        image_np: Grayscale numpy array (H, W), uint8.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image_np)

def preprocess_image_cv2(image_np, config, device):
    """
    Pipeline: CLAHE -> RGB -> Normalize -> Tensor.
    Args:
        image_np: Grayscale numpy array (H, W), uint8.
    """
    # 1. Apply CLAHE (CV2)
    clahe_tensor = apply_clahe_cv2(image_np, clip_limit=config.SEG_INFER_CLAHE_CLIP_LIMIT)
    
    # 2. Convert to RGB (3 channels) for model input
    # Duplicating channels since model likely expects 3-channel input
    rgb_img = cv2.cvtColor(clahe_tensor, cv2.COLOR_GRAY2RGB)
    
    # 3. Normalize & To Tensor
    # T.to_tensor converts [0, 255] -> [0.0, 1.0]
    img_tensor = T.to_tensor(rgb_img).to(device)
    
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    normalized = (img_tensor - mean) / std
    
    return normalized

def pad_to_square_cv2(image_np):
    """
    Pads a numpy image to be square using OpenCV/Numpy logic.
    """
    h, w = image_np.shape
    if h == w: return image_np
    
    diff = abs(h - w)
    # Calculate padding to match original logic
    if h > w:
        # Pad width
        pad_left = diff // 2
        pad_right = diff - pad_left
        pad_width = ((0, 0), (pad_left, pad_right))
    else:
        # Pad height
        pad_top = diff // 2
        pad_bottom = diff - pad_top
        pad_width = ((pad_top, pad_bottom), (0, 0))
        
    return np.pad(image_np, pad_width, mode='constant', constant_values=0)

def advanced_post_processing_cv2(raw_mask_tensor, config):
    """
    Refines masks using OpenCV Connected Components and Morphology.
    Returns: Numpy array (H, W)
    """
    # Move to CPU and convert to Numpy for CV2 processing
    raw_mask = raw_mask_tensor.cpu().numpy().astype(np.uint8)
    final_clean_mask = np.zeros_like(raw_mask, dtype=np.uint8)

    for class_id in range(1, config.SEG_NUM_CLASSES):
        class_mask = (raw_mask == class_id).astype(np.uint8)
        if not np.any(class_mask): continue

        # 1. Connected Components (OpenCV)
        # connectivity=8 checks all surrounding pixels
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(class_mask, connectivity=8)
        
        # num_labels includes background (0). We need at least 2 labels (background + 1 object)
        if num_labels < 2: continue

        # stats columns: [left, top, width, height, area]
        # Find largest component index (excluding background at index 0)
        # We slice stats[1:] so index 0 in the result corresponds to label 1 in the original
        largest_idx_relative = np.argmax(stats[1:, cv2.CC_STAT_AREA])
        largest_label = largest_idx_relative + 1
        largest_area = stats[largest_label, cv2.CC_STAT_AREA]
        
        if largest_area < config.SEG_INFER_MIN_INSTANCE_AREA: continue

        largest_comp_mask = (labels == largest_label).astype(np.uint8)
        
        # 2. Morphological Closing (OpenCV)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.SEG_INFER_MORPH_KERNEL_SIZE)
        
        closed_mask = cv2.morphologyEx(
            largest_comp_mask, 
            cv2.MORPH_CLOSE, 
            kernel, 
            iterations=config.SEG_INFER_MORPH_ITERATIONS
        )
        
        final_clean_mask[closed_mask > 0] = class_id

    return final_clean_mask

# --------- MAIN INFERENCE FUNCTION -----------
def main_run_inference(config):
    print(f"\n[INFERENCE] Starting High-Quality Inference on {config.DEVICE} (Using OpenCV)...")

    os.makedirs(config.PATH_SEG_INFERENCE_DIR, exist_ok=True)
    
    model = get_model_for_prediction(num_classes=config.SEG_NUM_CLASSES).to(config.DEVICE)

    try:
        checkpoint = torch.load(config.PATH_SEG_MODEL_BEST, map_location=config.DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"[INFO] Loaded weights: {config.PATH_SEG_MODEL_BEST}")
    except Exception as e:
        print(f"[ERROR] Could not load Seg model: {e}")
        return

    model.eval()

    # 1. FIND IMAGES
    all_image_paths = glob.glob(os.path.join(config.PATH_RAW_INFERENCE, '**', '*.jpg'), recursive=True)
    all_image_paths += glob.glob(os.path.join(config.PATH_RAW_INFERENCE, '**', '*.png'), recursive=True)
    
    # 2. FILTER: Whole_Dataset ONLY
    image_paths = []
    for p in all_image_paths:
        if "Whole_Dataset" in p:
            if "_mask" not in p and "_annotations" not in p:
                image_paths.append(p)

    print(f"[INFO] Processing {len(image_paths)} images (Whole_Dataset Only)")

    masks_generated = 0

    with open(config.PATH_SEG_INFERENCE_CSV, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['input_image_path', 'mask_image_path', 'stage_label', 'has_predictions'])

        for img_path in tqdm(image_paths, desc="HQ Inference"):
            try:
                # --- A. Load & Pad (Using CV2 pipeline for Preprocessing) ---
                original_img_pil = Image.open(img_path).convert('RGB')
                original_w, original_h = original_img_pil.size
                
                # Convert to Numpy & Grayscale immediately for CV2 processing
                img_np = np.array(original_img_pil)
                img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                
                # Calculate padding (needed for later cropping)
                max_dim = max(original_h, original_w)
                diff = abs(original_h - original_w)
                pad_left, pad_top = 0, 0
                if original_h > original_w: pad_left = diff // 2
                else: pad_top = diff // 2

                # Pad (CV2/Numpy)
                img_padded = pad_to_square_cv2(img_gray)
                
                # Resize (CV2) - Standard High-Quality Resize
                img_resized = cv2.resize(
                    img_padded, 
                    (config.SEG_IMG_SIZE, config.SEG_IMG_SIZE), 
                    interpolation=cv2.INTER_LINEAR
                )
                
                # Preprocess (CLAHE -> RGB -> Normalize -> Tensor)
                input_tensor = preprocess_image_cv2(img_resized, config, config.DEVICE).unsqueeze(0)

                # --- B. Infer ---
                with torch.no_grad():
                    logits = model(input_tensor)

                # --- C. HQ Upsample ---
                # Using PyTorch interpolation for GPU efficiency on logits
                logits_upsampled = F.interpolate(
                    logits,
                    size=(max_dim, max_dim),
                    mode='bilinear', align_corners=False
                )

                # --- D. Crop Padding ---
                logits_cropped = logits_upsampled[
                    ..., 
                    pad_top : pad_top + original_h, 
                    pad_left : pad_left + original_w
                ]

                preds = torch.argmax(logits_cropped, dim=1).squeeze(0)

                # --- E. Post-process (CV2) ---
                # Now uses OpenCV for cleanup
                final_mask_np = advanced_post_processing_cv2(preds, config)

                # --- F. Save ---
                has_pred = (np.max(final_mask_np) > 0)
                if has_pred: masks_generated += 1

                rel_path = os.path.relpath(img_path, config.PATH_RAW_INFERENCE)
                save_path = os.path.join(config.PATH_SEG_INFERENCE_DIR, rel_path)
                save_path = os.path.splitext(save_path)[0] + "_mask.png"
                
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                
                final_mask_save = final_mask_np.astype(np.uint8)
                final_mask_save[final_mask_save > 0] = 255
                
                Image.fromarray(final_mask_save).save(save_path)

                stage_label = os.path.basename(os.path.dirname(img_path))
                writer.writerow([img_path, save_path, stage_label, has_pred])

            except Exception as e:
                print(f"[ERROR] {img_path}: {e}")

    print(f"\n[DONE] Masks Generated: {masks_generated}/{len(image_paths)}")