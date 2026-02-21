import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List

class VertebraeMaskProcessor:
    def __init__(self, config):
        self.csv_path = config.PATH_SEG_INFERENCE_CSV
        
        self.output_dir = Path(config.PATH_CLASS_INDIVIDUAL_DATA)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.df = pd.read_csv(self.csv_path)
        self.df = self.df[self.df['has_predictions'] == True].reset_index(drop=True)
        
        self.crop_size = config.CLASS_CROP_SIZE
        self.output_records = []
        
        self.output_csv_path = Path(config.PATH_CLASS_PROCESSED_CSV)

    def load_mask(self, mask_path: str) -> np.ndarray:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None: raise FileNotFoundError(f"Could not load mask: {mask_path}")
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return mask

    def separate_components(self, mask: np.ndarray) -> List[np.ndarray]:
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
        vertebrae_masks = [c[0] for c in components]
        return vertebrae_masks

    def crop_and_center(self, mask: np.ndarray, padding: float = 0.25) -> np.ndarray:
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
        cropped_h, cropped_w = cropped.shape
        scale = min(target_w / (cropped_w + 1e-6), target_h / (cropped_h + 1e-6))
        new_w, new_h = int(cropped_w * scale), int(cropped_h * scale)

        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        canvas = np.zeros(self.crop_size, dtype=np.uint8)
        start_x = (target_w - new_w) // 2
        start_y = (target_h - new_h) // 2
        canvas[start_y:start_y+new_h, start_x:start_x+new_w] = resized
        return canvas

    def save_masks(self, base_name: str, raw_path: str, mask_path: str, stage: str, orig_mask: np.ndarray, vertebrae_masks: List[np.ndarray]):
        case_dir = self.output_dir / base_name
        case_dir.mkdir(parents=True, exist_ok=True)
        
        orig_mask_path = case_dir / f"{base_name}_mask.png"
        cv2.imwrite(str(orig_mask_path), orig_mask)

        vertebrae_names = ["c2", "c3", "c4"]
        vertebrae_paths = []
        for name, mask in zip(vertebrae_names, vertebrae_masks):
            cropped = self.crop_and_center(mask)
            save_path = case_dir / f"{base_name}_{name}.png"
            cv2.imwrite(str(save_path), cropped)
            vertebrae_paths.append(str(save_path))

        self.output_records.append({
            "input_image_path": raw_path, "mask_image_path": mask_path,
            "c2_image_path": vertebrae_paths[0], "c3_image_path": vertebrae_paths[1],
            "c4_image_path": vertebrae_paths[2], "stage_label": stage
        })

    def process_all(self):
        print("Processing masks and separating vertebrae (C2, C3, C4)...")
        for idx, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Separating Vertebrae"):
            raw_path, mask_path, stage = row["input_image_path"], row["mask_image_path"], row["stage_label"]
            try:
                mask = self.load_mask(mask_path)
                vertebrae_masks = self.separate_components(mask)
                base_name = Path(mask_path).stem
                self.save_masks(base_name, raw_path, mask_path, stage, mask, vertebrae_masks)
            except Exception as e:
                pass

        pd.DataFrame(self.output_records).to_csv(self.output_csv_path, index=False)
        return str(self.output_csv_path)

def run_data_prep(config):
    processor = VertebraeMaskProcessor(config)
    processed_csv = processor.process_all()
    # Feature extraction step removed as requested
    return processed_csv