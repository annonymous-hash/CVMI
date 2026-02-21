import os
import glob
import csv
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as T

# === IMPORTS FROM YOUR PROJECT ===
# Ensure this script can see your 'model.py'. 
# If this script is in the root, 'from src.model' might be needed depending on your structure.
# Adjust this import to match your file structure:
try:
    from .model import get_model_for_prediction
except ImportError:
    try:
        from src.segmentation.model import get_model_for_prediction 
    except ImportError:
        print("Error: Could not import 'get_model_for_prediction'. Make sure this script is in the correct directory.")

# ================= CONFIGURATION =================
class Config:
    # PATHS
    PATH_RAW_INFERENCE = "selected_images"

    # === MULTI-FOLD SETTINGS ===
    FOLD_BASE_PATH = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/outputs"
    NUM_FOLDS = 5

    # MODEL SETTINGS
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEG_NUM_CLASSES = 4
    SEG_IMG_SIZE = 512

    # INFERENCE HYPERPARAMETERS
    SEG_INFER_CLAHE_CLIP_LIMIT = 2.0
    SEG_INFER_MIN_INSTANCE_AREA = 100
    SEG_INFER_MORPH_KERNEL_SIZE = (5, 5)
    SEG_INFER_MORPH_ITERATIONS = 2

    # OUTPUT ROOT
    PATH_INFERENCE_OUTPUTS = "inference_outputs"

# ================= HELPER FUNCTIONS =================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def apply_clahe_cv2(image_np, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image_np)

def preprocess_image_cv2(image_np, config, device):
    clahe_tensor = apply_clahe_cv2(image_np, clip_limit=config.SEG_INFER_CLAHE_CLIP_LIMIT)
    rgb_img = cv2.cvtColor(clahe_tensor, cv2.COLOR_GRAY2RGB)
    img_tensor = T.to_tensor(rgb_img).to(device)

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    normalized = (img_tensor - mean) / std
    return normalized

def pad_to_square_cv2(image_np):
    h, w = image_np.shape
    if h == w:
        return image_np

    diff = abs(h - w)
    if h > w:
        pad_left = diff // 2
        pad_right = diff - pad_left
        pad_width = ((0, 0), (pad_left, pad_right))
    else:
        pad_top = diff // 2
        pad_bottom = diff - pad_top
        pad_width = ((pad_top, pad_bottom), (0, 0))

    return np.pad(image_np, pad_width, mode='constant', constant_values=0)

def advanced_post_processing_cv2(raw_mask_tensor, config):
    raw_mask = raw_mask_tensor.cpu().numpy().astype(np.uint8)
    final_clean_mask = np.zeros_like(raw_mask, dtype=np.uint8)

    for class_id in range(1, config.SEG_NUM_CLASSES):
        class_mask = (raw_mask == class_id).astype(np.uint8)
        if not np.any(class_mask):
            continue

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(class_mask, connectivity=8)
        if num_labels < 2:
            continue

        largest_idx_relative = np.argmax(stats[1:, cv2.CC_STAT_AREA])
        largest_label = largest_idx_relative + 1
        largest_area = stats[largest_label, cv2.CC_STAT_AREA]

        if largest_area < config.SEG_INFER_MIN_INSTANCE_AREA:
            continue

        largest_comp_mask = (labels == largest_label).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.SEG_INFER_MORPH_KERNEL_SIZE)
        closed_mask = cv2.morphologyEx(
            largest_comp_mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=config.SEG_INFER_MORPH_ITERATIONS
        )

        final_clean_mask[closed_mask > 0] = class_id

    return final_clean_mask

# ================= MAIN EXECUTION =================

def run_custom_inference():
    config = Config()

    exts = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
    image_paths = []
    for ext in exts:
        image_paths.extend(glob.glob(os.path.join(config.PATH_RAW_INFERENCE, '**', ext), recursive=True))

    image_paths = sorted(list(set(image_paths)))
    print(f"Found {len(image_paths)} images.")

    os.makedirs(config.PATH_INFERENCE_OUTPUTS, exist_ok=True)

    PATH_GLOBAL_CSV = os.path.join(
        config.PATH_INFERENCE_OUTPUTS,
        "mapping_sheet_all_folds.csv"
    )

    with open(PATH_GLOBAL_CSV, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        header = ['Raw_Image_Name', 'Raw_Image_Path'] + \
                 [f'Output_mask_path_fold{f}' for f in range(1, config.NUM_FOLDS + 1)]
        writer.writerow(header)

    results_dict = {
        img_path: {
            'name': os.path.basename(img_path),
            'paths': ["" for _ in range(config.NUM_FOLDS)]
        }
        for img_path in image_paths
    }

    for fold in range(1, config.NUM_FOLDS + 1):
        print(f"\n--- Running Inference for Fold {fold} ---")

        PATH_SEG_MODEL_BEST = os.path.join(
            config.FOLD_BASE_PATH,
            f"Fold_{fold}",
            "seg_model_best.pth"
        )

        PATH_SEG_INFERENCE_DIR = os.path.join(
            config.PATH_INFERENCE_OUTPUTS,
            f"Fold_{fold}"
        )

        os.makedirs(PATH_SEG_INFERENCE_DIR, exist_ok=True)

        print(f"Loading Model from: {PATH_SEG_MODEL_BEST}")
        model = get_model_for_prediction(num_classes=config.SEG_NUM_CLASSES).to(config.DEVICE)

        if os.path.exists(PATH_SEG_MODEL_BEST):
            checkpoint = torch.load(PATH_SEG_MODEL_BEST, map_location=config.DEVICE)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print("Model loaded successfully.")
        else:
            print(f"ERROR: Model file not found at {PATH_SEG_MODEL_BEST}")
            continue

        model.eval()
        processed_count = 0

        for img_path in tqdm(image_paths, desc=f"Generating Masks Fold {fold}"):
            try:
                original_img_pil = Image.open(img_path).convert('RGB')
                original_w, original_h = original_img_pil.size

                img_np = np.array(original_img_pil)
                img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

                max_dim = max(original_h, original_w)
                diff = abs(original_h - original_w)
                pad_left, pad_top = 0, 0
                if original_h > original_w:
                    pad_left = diff // 2
                else:
                    pad_top = diff // 2

                img_padded = pad_to_square_cv2(img_gray)
                img_resized = cv2.resize(
                    img_padded,
                    (config.SEG_IMG_SIZE, config.SEG_IMG_SIZE),
                    interpolation=cv2.INTER_LINEAR
                )

                input_tensor = preprocess_image_cv2(img_resized, config, config.DEVICE).unsqueeze(0)

                with torch.no_grad():
                    logits = model(input_tensor)

                logits_upsampled = F.interpolate(
                    logits,
                    size=(max_dim, max_dim),
                    mode='bilinear',
                    align_corners=False
                )

                logits_cropped = logits_upsampled[
                    ...,
                    pad_top: pad_top + original_h,
                    pad_left: pad_left + original_w
                ]

                preds = torch.argmax(logits_cropped, dim=1).squeeze(0)
                final_mask_np = advanced_post_processing_cv2(preds, config)

                filename = os.path.basename(img_path)
                filename_no_ext = os.path.splitext(filename)[0]
                save_name = f"{filename_no_ext}_mask.png"
                save_path = os.path.join(PATH_SEG_INFERENCE_DIR, save_name)

                final_mask_save = final_mask_np.astype(np.uint8)
                final_mask_save[final_mask_save > 0] = 255

                Image.fromarray(final_mask_save).save(save_path)

                results_dict[img_path]['paths'][fold - 1] = save_path
                processed_count += 1

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

        print(f"Done Fold {fold}! Processed {processed_count} images.")

    with open(PATH_GLOBAL_CSV, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for img_path, data in results_dict.items():
            writer.writerow(
                [data['name'], img_path] + data['paths']
            )

    print(f"\nFinal mapping sheet saved to: {PATH_GLOBAL_CSV}")

if __name__ == "__main__":
    run_custom_inference()