import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from torch.utils.data import DataLoader

# Project Imports
from src.combined_e2e.model import CombinedModel
from src.segmentation.dataset import CVMDataset
from src.segmentation.train import get_valid_transform

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
class DebugConfig:
    # --- Paths (Adjust as needed) ---
    PATH_RAW_INFERENCE = "/home/aryan/cvmi_latest/CVMI_Split_Folds/Fold_1" 
    
    PATH_SEG_DATASET_VALID = os.path.join(PATH_RAW_INFERENCE, "Val", "Manual_Annotated")
    PATH_SEG_VALID_JSON = os.path.join(PATH_SEG_DATASET_VALID, "_annotations.coco.json")
    
    # WEIGHTS
    PATH_TRAINED_E2E_WEIGHTS = "outputs/Fold_1/combined_e2e/best_e2e_model.pth"
    
    # Settings
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEG_IMG_SIZE = 512
    SEG_NUM_CLASSES = 4 
    E2E_NUM_CLASSES = 6
    
    # Toggles for Model Loading (Must match training config)
    E2E_USE_PRETRAINED_SEG_WEIGHTS = False 
    E2E_USE_PRETRAINED_CLASS_WEIGHTS = False

    OUTPUT_DEBUG_DIR = "outputs/debug_e2e_visuals"

debug_cfg = DebugConfig()
os.makedirs(debug_cfg.OUTPUT_DEBUG_DIR, exist_ok=True)

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================

def logits_to_probs(logits):
    """Decodes CORAL logits to Class Probabilities."""
    probas = torch.sigmoid(logits)
    B, num_thresholds = probas.shape
    ones = torch.ones((B, 1), device=logits.device)
    zeros = torch.zeros((B, 1), device=logits.device)
    extended = torch.cat([ones, probas, zeros], dim=1)
    class_probs = extended[:, :-1] - extended[:, 1:]
    class_probs = torch.clamp(class_probs, min=0.0)
    return class_probs / (class_probs.sum(dim=1, keepdim=True) + 1e-8)

def draw_contours_on_image(image_rgb, mask, color, thickness=2):
    """Draws outlines (contours) of a mask on an image."""
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = image_rgb.copy()
    cv2.drawContours(out, contours, -1, color, thickness)
    return out

def apply_mask_overlay(image_rgb, mask, color, alpha=0.4):
    """Applies a filled transparent overlay."""
    mask_bool = mask > 0
    out = image_rgb.copy()
    layer = out.copy()
    layer[mask_bool] = color
    out = cv2.addWeighted(layer, alpha, out, 1 - alpha, 0)
    return out

def visualize_sample(sample_idx, img_tensor, mask_true, mask_pred, 
                    gt_stage, pred_stage, seg_probs_rgb):
    """
    Creates a High-Quality Medical Visualization.
    """
    # 1. Prepare Base Image (Robust Handling for Gray vs RGB)
    # Tensor is (C, H, W) -> Permute to (H, W, C)
    img = img_tensor.cpu().float().permute(1, 2, 0).numpy()
    
    # Min-Max Normalize for display (0.0 to 1.0)
    img_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
    
    # Fix Dimensions:
    # If input was (512, 512, 1) -> Squeeze to (512, 512) -> Stack to (512, 512, 3)
    # If input was (512, 512, 3) -> Keep as is
    if img_norm.shape[2] == 1:
        img_norm = img_norm.squeeze(2)
        img_rgb = np.stack([img_norm]*3, axis=-1)
    else:
        img_rgb = img_norm # Already RGB

    img_rgb_uint8 = (img_rgb * 255).astype(np.uint8)

    # 2. Prepare Masks (Remove Background)
    mask_t = mask_true.cpu().numpy().astype(np.uint8)
    mask_p = mask_pred.cpu().numpy().astype(np.uint8)

    # Colors (B G R format for OpenCV)
    colors = {
        1: (255, 255, 0),   # C2: Cyan/Yellowish
        2: (0, 255, 255),   # C3: Yellow
        3: (255, 0, 255)    # C4: Magenta
    }

    # --- VIEW A: Ground Truth (Contours Only) ---
    # CHANGE: thickness=1 for thinner lines
    view_gt = img_rgb_uint8.copy()
    for c_idx, color in colors.items():
        view_gt = draw_contours_on_image(view_gt, (mask_t == c_idx), color, thickness=1)

    # --- VIEW B: Prediction (Filled Overlay) ---
    # CHANGE: alpha=0.6 for increased opacity (more solid)
    view_pred = img_rgb_uint8.copy()
    for c_idx, color in colors.items():
        view_pred = apply_mask_overlay(view_pred, (mask_p == c_idx), color, alpha=0.6)

    # --- VIEW C: Comparison (White GT Contours on Colored Pred Fill) ---
    view_comp = view_pred.copy() # Start with filled predictions
    for c_idx in colors.keys():
        # Draw GT as WHITE lines on top
        # CHANGE: thickness=1 for thinner lines
        view_comp = draw_contours_on_image(view_comp, (mask_t == c_idx), (255, 255, 255), thickness=1)

    # --- VIEW D: Classifier Input Hint (The Prob Map) ---
    # Convert the (3, H, W) prob map to (H, W, 3) for display
    classifier_hint = seg_probs_rgb.cpu().numpy().transpose(1, 2, 0)
    classifier_hint = np.clip(classifier_hint, 0, 1)

    # --- PLOTTING ---
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    
    # Titles with Prediction Info
    is_correct = (gt_stage == pred_stage)
    status_color = "green" if is_correct else "red"
    fig.suptitle(f"Sample {sample_idx} | Actual: Stage {gt_stage+1} | Predicted: Stage {pred_stage+1}", 
                 fontsize=20, color=status_color, weight='bold', y=0.98)

    axes[0].imshow(view_gt)
    axes[0].set_title("Ground Truth (Contours)", fontsize=14)
    axes[0].axis('off')

    axes[1].imshow(view_pred)
    axes[1].set_title("Prediction (Filled)", fontsize=14)
    axes[1].axis('off')

    axes[2].imshow(view_comp)
    axes[2].set_title("Overlap Check\n(White Line = GT, Color = Pred)", fontsize=14)
    axes[2].axis('off')
    
    axes[3].imshow(classifier_hint)
    axes[3].set_title("Classifier Input 'Hint'\n(Segmentation Probabilities)", fontsize=14)
    axes[3].axis('off')

    plt.tight_layout()
    save_path = os.path.join(debug_cfg.OUTPUT_DEBUG_DIR, f"E2E_Debug_{sample_idx}.png")
    plt.savefig(save_path, dpi=100)
    plt.close()
    print(f"[Saved] {save_path} | GT: {gt_stage+1} vs Pred: {pred_stage+1}")
# ==============================================================================
# 3. MAIN LOOP
# ==============================================================================
def main():
    print("--- Starting E2E Diagnostic (Fusion Mode) ---")
    
    # 1. Load Model
    model = CombinedModel(debug_cfg).to(debug_cfg.DEVICE)
    
    if os.path.exists(debug_cfg.PATH_TRAINED_E2E_WEIGHTS):
        print(f"Loading Weights: {debug_cfg.PATH_TRAINED_E2E_WEIGHTS}")
        state = torch.load(debug_cfg.PATH_TRAINED_E2E_WEIGHTS, map_location=debug_cfg.DEVICE)
        model.load_state_dict(state)
    else:
        print("[ERROR] No trained E2E weights found. Cannot debug predictions.")
        return

    model.eval()

    # 2. Data Loader
    valid_transform = get_valid_transform(debug_cfg.SEG_IMG_SIZE)
    ds_valid = CVMDataset(debug_cfg, subset="valid", transforms=valid_transform)
    loader = DataLoader(ds_valid, batch_size=4, shuffle=True) # Batch 4 for variety

    # 3. Iterate
    NUM_SAMPLES = 50
    count = 0
    
    with torch.no_grad():
        for batch_idx, (imgs, masks, _, _, labels) in enumerate(loader):
            if count >= NUM_SAMPLES: break
            
            imgs = imgs.to(debug_cfg.DEVICE)
            # labels in dataset are 0-5 (Stage 1-6)
            
            # --- CRITICAL: RUN FULL FORWARD PASS ---
            # This runs the Seg Model -> Fusion -> Classification Head
            seg_logits, class_logits = model(imgs)
            
            # 1. Process Classification Prediction
            probs = logits_to_probs(class_logits) # Handle CORAL
            pred_labels = torch.argmax(probs, dim=1)
            
            # 2. Process Segmentation Maps
            seg_probs = F.softmax(seg_logits, dim=1) # [B, 4, 512, 512]
            pred_masks = torch.argmax(seg_probs, dim=1) # [B, 512, 512]
            
            # 3. Visualize Batch
            for i in range(len(imgs)):
                if count >= NUM_SAMPLES: break
                
                # Extract RGB Prob Map for visualization (C2, C3, C4)
                # seg_probs is [B, 4, H, W]. 0=Bg, 1=C2, 2=C3, 3=C4
                # We stack channels 1, 2, 3 to make an RGB image
                c2 = seg_probs[i, 1]
                c3 = seg_probs[i, 2]
                c4 = seg_probs[i, 3]
                rgb_map = torch.stack([c2, c3, c4], dim=0) # [3, H, W]

                visualize_sample(
                    sample_idx=count,
                    img_tensor=imgs[i],
                    mask_true=masks[i],
                    mask_pred=pred_masks[i],
                    gt_stage=labels[i].item(),
                    pred_stage=pred_labels[i].item(),
                    seg_probs_rgb=rgb_map
                )
                count += 1

    print("\n[DONE] Visualization Complete.")

if __name__ == "__main__":
    main()