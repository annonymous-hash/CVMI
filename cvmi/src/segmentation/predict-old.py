import os
import glob
import csv
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
import numpy as np

import kornia
import torchvision.transforms.functional as T

from .model import get_model_for_prediction

# --------- PREPROCESSING CONSTANTS -----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def apply_clahe_torch(image_tensor, clip_limit=2.0, tile_grid_size=(8, 8)):
    device = image_tensor.device
    img_uint8 = (image_tensor * 255).byte()
    result = torch.zeros_like(image_tensor)
    
    for c in range(img_uint8.shape[0]):
        channel = img_uint8[c]
        hist = torch.histc(channel.float(), bins=256, min=0, max=255)
        clip_limit_val = clip_limit * channel.numel() / 256
        hist = torch.clamp(hist, max=clip_limit_val)
        cdf = torch.cumsum(hist, dim=0)
        cdf = cdf / (cdf[-1] + 1e-6)
        result[c] = cdf[channel.long()]
    
    return result

def preprocess_image_torch(image_tensor, config):
    device = image_tensor.device
    clahe_tensor = apply_clahe_torch(image_tensor, clip_limit=config.SEG_INFER_CLAHE_CLIP_LIMIT)
    rgb_tensor = clahe_tensor.repeat(3, 1, 1)
    
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    normalized = (rgb_tensor - mean) / std
    return normalized

def pad_to_square(image_tensor):
    _, h, w = image_tensor.shape
    if h == w: return image_tensor
    diff = abs(h - w)
    if h > w:
        pad = (diff // 2, diff - diff // 2, 0, 0) 
    else:
        pad = (0, 0, diff // 2, diff - diff // 2)
    return F.pad(image_tensor, pad, value=0)

def connected_components_torch(binary_mask):
    device = binary_mask.device
    if binary_mask.sum() == 0:
         return 0, torch.zeros_like(binary_mask).long(), torch.tensor([], device=device)

    mask_batch = binary_mask.float().unsqueeze(0).unsqueeze(0)
    labels_batch = kornia.contrib.connected_components(mask_batch, num_iterations=150)
    labels = labels_batch.squeeze(0).squeeze(0)
    
    num_labels_tensor = labels.max()
    if num_labels_tensor == 0:
        return 0, labels.long(), torch.tensor([], device=device)
        
    num_labels = num_labels_tensor.int().item()
    areas = torch.bincount(labels.long().view(-1), minlength=num_labels + 1)
    return num_labels, labels.long(), areas[1:]

def morphological_close_torch(binary_mask, kernel_size=(5, 5), iterations=1):
    ky, kx = kernel_size
    y, x = torch.meshgrid(
        torch.arange(ky, device=binary_mask.device, dtype=torch.float32),
        torch.arange(kx, device=binary_mask.device, dtype=torch.float32),
        indexing='ij'
    )
    center_y, center_x = ky // 2, kx // 2
    kernel = ((x - center_x) ** 2 / ((kx / 2)**2 + 1e-6) + 
              (y - center_y) ** 2 / ((ky / 2)**2 + 1e-6)) <= 1
    kernel = kernel.float().unsqueeze(0).unsqueeze(0)
    mask = binary_mask.float().unsqueeze(0).unsqueeze(0)
    
    for _ in range(iterations):
        padded = F.pad(mask, (kx//2, kx//2, ky//2, ky//2), mode='replicate')
        dilated = F.conv2d(padded, kernel, padding=0)
        dilated = (dilated > 0).float()
        
        padded = F.pad(dilated, (kx//2, kx//2, ky//2, ky//2), mode='replicate')
        eroded = F.conv2d(padded, kernel, padding=0)
        eroded = (eroded >= (kernel.sum() - 0.1)).float()
        mask = eroded
    
    return mask.squeeze(0).squeeze(0) > 0

def advanced_post_processing(raw_mask, config):
    final_clean_mask = torch.zeros_like(raw_mask, dtype=torch.uint8)

    for class_id in range(1, config.SEG_NUM_CLASSES):
        class_mask = (raw_mask == class_id)
        if not class_mask.any(): continue

        num_labels, labels, areas = connected_components_torch(class_mask)
        if num_labels < 1: continue

        largest_idx = torch.argmax(areas)
        largest_area = areas[largest_idx]
        
        if largest_area < config.SEG_INFER_MIN_INSTANCE_AREA: continue

        largest_comp_mask = (labels == (largest_idx + 1))
        
        closed_mask = morphological_close_torch(
            largest_comp_mask,
            kernel_size=config.SEG_INFER_MORPH_KERNEL_SIZE,
            iterations=config.SEG_INFER_MORPH_ITERATIONS
        )
        
        final_clean_mask[closed_mask] = class_id

    return final_clean_mask

# --------- MAIN INFERENCE FUNCTION -----------
def main_run_inference(config):
    print(f"\n[INFERENCE] Starting High-Quality Inference on {config.DEVICE}...")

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
                # --- A. Load & Pad ---
                original_img_pil = Image.open(img_path).convert('RGB')
                original_w, original_h = original_img_pil.size
                
                img_tensor = T.to_tensor(original_img_pil).to(config.DEVICE)
                img_tensor_gray = T.rgb_to_grayscale(img_tensor)
                
                max_dim = max(original_h, original_w)
                diff = abs(original_h - original_w)
                pad_left, pad_top = 0, 0
                if original_h > original_w: pad_left = diff // 2
                else: pad_top = diff // 2

                img_tensor_padded = pad_to_square(img_tensor_gray)
                
                img_resized = F.interpolate(
                    img_tensor_padded.unsqueeze(0),
                    size=(config.SEG_IMG_SIZE, config.SEG_IMG_SIZE),
                    mode='bilinear', align_corners=False
                ).squeeze(0)
                
                input_tensor = preprocess_image_torch(img_resized, config).unsqueeze(0)

                # --- B. Infer ---
                with torch.no_grad():
                    logits = model(input_tensor)

                # --- C. HQ Upsample ---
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

                # --- E. Post-process (Kornia) ---
                final_mask = advanced_post_processing(preds, config)

                # --- F. Save ---
                has_pred = (final_mask.max() > 0).item()
                if has_pred: masks_generated += 1

                rel_path = os.path.relpath(img_path, config.PATH_RAW_INFERENCE)
                save_path = os.path.join(config.PATH_SEG_INFERENCE_DIR, rel_path)
                save_path = os.path.splitext(save_path)[0] + "_mask.png"
                
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                
                final_mask_cpu = final_mask.cpu().numpy().astype(np.uint8)
                final_mask_cpu[final_mask_cpu > 0] = 255
                
                Image.fromarray(final_mask_cpu).save(save_path)

                stage_label = os.path.basename(os.path.dirname(img_path))
                writer.writerow([img_path, save_path, stage_label, has_pred])

            except Exception as e:
                print(f"[ERROR] {img_path}: {e}")

    print(f"\n[DONE] Masks Generated: {masks_generated}/{len(image_paths)}")