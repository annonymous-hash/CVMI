import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm
from scipy.stats import entropy

# ================= CONFIGURATION =================
class Config:
    PATH_MAPPING_CSV = "inference_outputs/mapping_sheet_all_folds.csv"
    PATH_OUTPUT_ROOT = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/outputs" 
    MODEL_FILENAME = "best_individual_model_convnext_base.pth" 
    PATH_OUTPUT_CSV = "inference_outputs/final_ensemble_results_5folds.csv"
    PATH_DEBUG_DIR = "debug_crops_inference"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    FOLDS_TO_USE = [1, 2, 3, 4, 5]
    CLASS_NUM_CLASSES = 6
    CLASS_CROP_SIZE = (224, 224)
    BACKBONE_NAME = 'convnext_base'

# ================= 1. PREPROCESSING (UNCHANGED) =================

class InferencePreprocessor:
    def __init__(self, config):
        self.crop_size = config.CLASS_CROP_SIZE
        self.debug_dir = config.PATH_DEBUG_DIR
        os.makedirs(self.debug_dir, exist_ok=True)

    def load_mask(self, mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None: return None
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return mask

    def separate_components(self, mask):
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        components = []
        for i in range(1, num_labels):
            comp_mask = np.uint8(labels == i) * 255
            area = stats[i, cv2.CC_STAT_AREA]
            components.append((comp_mask, centroids[i], area))
        components.sort(key=lambda x: x[2], reverse=True)
        components = components[:3]
        while len(components) < 3:
            h, w = mask.shape
            blank = np.zeros((h, w), dtype=np.uint8)
            components.append((blank, (w//2, h//2), 0))
        components = sorted(components, key=lambda x: x[1][1])
        return [c[0] for c in components]

    def crop_and_center(self, mask, padding=0.25):
        h, w = mask.shape
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return np.zeros(self.crop_size, dtype=np.uint8)
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = int(bw * padding), int(bh * padding)
        x1, x2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
        y1, y2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
        cropped = mask[y1:y2+1, x1:x2+1]
        target_h, target_w = self.crop_size
        scale = min(target_w / (cropped.shape[1] + 1e-6), target_h / (cropped.shape[0] + 1e-6))
        new_w, new_h = int(cropped.shape[1] * scale), int(cropped.shape[0] * scale)
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros(self.crop_size, dtype=np.uint8)
        canvas[(target_h - new_h) // 2 : (target_h - new_h) // 2 + new_h, (target_w - new_w) // 2 : (target_w - new_w) // 2 + new_w] = resized
        return canvas

# ================= 2. DATASET LOGIC =================

def pil_load_grayscale(image_np):
    return Image.fromarray(image_np).convert("L")

def process_single_image(pil_img):
    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.size(0) == 1 else x),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return t(pil_img)

# ================= 3. MODEL DEFINITION =================

class ImageBackbone(nn.Module):
    def __init__(self, backbone_type='convnext_base'):
        super().__init__()
        if 'convnext' in backbone_type:
            m = models.convnext_base(weights=None)
            self.num_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Identity()
        else:
             m = models.resnet152(weights=None)
             self.num_features = m.fc.in_features
             m.fc = nn.Identity()
        self.net = m
    def forward(self, x): return self.net(x)

class CVMFeatureExtractor(nn.Module):
    def __init__(self, backbone_type):
        super().__init__()
        self.backbone = ImageBackbone(backbone_type)
        self.img_proj = nn.Sequential(nn.Linear(self.backbone.num_features, 256), nn.ReLU(True))
        self.fusion = nn.Sequential(
            nn.Linear(4 * 256, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.15),
        )
    def forward(self, d):
        img_feats = [self.img_proj(self.backbone(d[k])) for k in ["mask_img", "c2_img", "c3_img", "c4_img"]]
        return self.fusion(torch.cat(img_feats, dim=1))

class CVMGlobalClassifier(nn.Module):
    def __init__(self, num_classes, backbone_type='convnext_base'):
        super().__init__()
        self.features = CVMFeatureExtractor(backbone_type)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_classes - 1))
    def forward(self, d): return self.classifier(self.features(d))

# ================= 5. ENSEMBLE MANAGER =================

class EnsembleManager:
    def __init__(self, config):
        self.config = config
        self.models = {} 
        self.loaded_folds = []
        print("\n--- Initializing 5-Fold Ensemble ---")
        for fold in config.FOLDS_TO_USE:
            model_path = os.path.join(config.PATH_OUTPUT_ROOT, f"Fold_{fold}", "classification_individual", config.MODEL_FILENAME)
            if not os.path.exists(model_path): continue
            print(f"Loading Fold {fold} from: {model_path}")
            model = CVMGlobalClassifier(config.CLASS_NUM_CLASSES, config.BACKBONE_NAME).to(config.DEVICE)
            try:
                state_dict = torch.load(model_path, map_location=config.DEVICE)
                if 'model_state_dict' in state_dict: state_dict = state_dict['model_state_dict']
                
                # --- KEY FIX FOR THE ERROR ---
                # Check if the weight keys are from a Sequential block (classifier.1) or Linear block (classifier)
                new_state_dict = {}
                for k, v in state_dict.items():
                    key = k.replace('module.', '')
                    # If saved model used Linear but code uses Sequential
                    if "classifier.weight" == key: key = "classifier.1.weight"
                    if "classifier.bias" == key: key = "classifier.1.bias"
                    new_state_dict[key] = v
                
                model.load_state_dict(new_state_dict)
                model.eval()
                self.models[fold] = model 
                self.loaded_folds.append(fold)
            except Exception as e:
                print(f"[ERROR] Failed to load Fold {fold}: {e}")
        if not self.models: raise RuntimeError("No models loaded!")

    def predict_fold_specific(self, fold_batches):
        fold_probs_list = []
        with torch.no_grad():
            for fold_num in self.loaded_folds:
                if fold_num in fold_batches:
                    logits = self.models[fold_num](fold_batches[fold_num])
                    # Manual conversion for CORAL probs
                    probas = torch.sigmoid(logits)
                    ones = torch.ones((probas.shape[0], 1), device=logits.device)
                    zeros = torch.zeros((probas.shape[0], 1), device=logits.device)
                    ext = torch.cat([ones, probas, zeros], dim=1)
                    cp = (ext[:, :-1] - ext[:, 1:]).clamp(min=0.0)
                    fold_probs_list.append((cp / (cp.sum(dim=1, keepdim=True) + 1e-8)).cpu().numpy())
        
        fold_probs = np.vstack(fold_probs_list) 
        mean_probs = np.mean(fold_probs, axis=0)
        ens_pred = np.argmax(mean_probs) + 1
        return {
            "ensemble_pred": ens_pred,
            "ensemble_conf": np.max(mean_probs),
            "mean_probs": mean_probs,
            "total_entropy": entropy(mean_probs, base=np.e),
            "mutual_info": entropy(mean_probs, base=np.e) - np.mean([entropy(p, base=np.e) for p in fold_probs]),
            "individual_preds": np.argmax(fold_probs, axis=1) + 1,
            "individual_confs": np.max(fold_probs, axis=1),
            "agreement_ratio": np.sum((np.argmax(fold_probs, axis=1) + 1) == ens_pred) / len(self.models)
        }

# ================= 6. MAIN EXECUTION =================

def main():
    config = Config()
    if not os.path.exists(config.PATH_MAPPING_CSV): return
    df = pd.read_csv(config.PATH_MAPPING_CSV)
    preprocessor = InferencePreprocessor(config)
    ensemble_manager = EnsembleManager(config)
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            fold_batches = {}
            for fold_num in ensemble_manager.loaded_folds:
                mask_path = row[f'Output_mask_path_fold{fold_num}']
                if pd.isna(mask_path) or not os.path.exists(str(mask_path)): continue
                mask = preprocessor.load_mask(mask_path)
                if mask is None: continue
                v_masks = preprocessor.separate_components(mask)
                fold_batches[fold_num] = {
                    "mask_img": process_single_image(pil_load_grayscale(preprocessor.crop_and_center(mask))).unsqueeze(0).to(config.DEVICE),
                    "c2_img": process_single_image(pil_load_grayscale(preprocessor.crop_and_center(v_masks[0]))).unsqueeze(0).to(config.DEVICE),
                    "c3_img": process_single_image(pil_load_grayscale(preprocessor.crop_and_center(v_masks[1]))).unsqueeze(0).to(config.DEVICE),
                    "c4_img": process_single_image(pil_load_grayscale(preprocessor.crop_and_center(v_masks[2]))).unsqueeze(0).to(config.DEVICE),
                }
            if not fold_batches: continue
            ens_res = ensemble_manager.predict_fold_specific(fold_batches)
            row_res = {
                "Image_Name": row['Raw_Image_Name'], "Ensemble_Stage": ens_res["ensemble_pred"],
                "Ensemble_Confidence": round(ens_res["ensemble_conf"], 4), "Agreement_Ratio": round(ens_res["agreement_ratio"], 2),
                "Total_Entropy": round(ens_res["total_entropy"], 4), "Mutual_Info": round(ens_res["mutual_info"], 4),
            }
            for i in range(6): row_res[f"Prob_Stage_{i+1}"] = round(ens_res["mean_probs"][i], 4)
            for i, fold_num in enumerate(ensemble_manager.loaded_folds):
                row_res[f"Fold_{fold_num}_Pred"] = ens_res["individual_preds"][i]
                row_res[f"Fold_{fold_num}_Conf"] = round(ens_res["individual_confs"][i], 4)
            results.append(row_res)
        except Exception as e: print(f"Error on {row['Raw_Image_Name']}: {e}")

    pd.DataFrame(results).to_csv(config.PATH_OUTPUT_CSV, index=False)
    print(f"Results saved to: {config.PATH_OUTPUT_CSV}")

if __name__ == "__main__":
    main()