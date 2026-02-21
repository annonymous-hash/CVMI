import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import imagehash

# Use Segmentation Transforms
from src.segmentation.train import get_train_transform, get_valid_transform

def get_image_hash(image_path):
    """Calculates the perceptual hash of an image file."""
    try:
        with Image.open(image_path).convert('L') as img:
            return imagehash.phash(img)
    except Exception as e:
        return None

class CVMWeakDataset(Dataset):
    """
    Loads 'Weakly-Labeled' images for the CURRENT FOLD.
    Weak = Images in 'Fold_X/{SUBSET}/Whole_Dataset' MINUS Images in 'Fold_X/{SUBSET}/Manual_Annotated'.
    """
    def __init__(self, config, subset="train", transforms=None):
        self.config = config
        self.transforms = transforms
        self.image_paths = []
        self.labels = []
        
        # --- DYNAMIC FOLDER SELECTION ---
        # Map subset names to folder names in your directory structure
        # (Assuming structure: Fold_X/Train, Fold_X/Val, Fold_X/Test)
        folder_map = {
            "train": "Train",
            "valid": "Val",   # Note: Your folder is named 'Val', dataset arg is 'valid'
            "test":  "Test"
        }
        
        target_folder = folder_map.get(subset.lower(), "Train")

        # Paths for current fold (set dynamically in config)
        path_manual_root = os.path.join(config.PATH_RAW_INFERENCE, target_folder, "Manual_Annotated")
        path_whole_root = os.path.join(config.PATH_RAW_INFERENCE, target_folder, "Whole_Dataset")

        # 1. Hash Labeled Images (to exclude them)
        labeled_hashes = set()
        
        manual_files = glob.glob(os.path.join(path_manual_root, "**", "*.*"), recursive=True)
        for img_path in manual_files:
            if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                h = get_image_hash(img_path)
                if h: labeled_hashes.add(h)
        
        # 2. Scan Whole Dataset (Superset)
        whole_files = glob.glob(os.path.join(path_whole_root, "**", "*.*"), recursive=True)
        
        weak_candidates = 0
        duplicates = 0
        
        for img_path in whole_files:
            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            
            # Extract Label from parent folder name (e.g., "Stage_1" -> 0)
            try:
                folder_name = os.path.basename(os.path.dirname(img_path))
                label_str = ''.join(filter(str.isdigit, folder_name))
                if not label_str: continue
                label = int(label_str) - 1 # 0-indexed
                
                if not (0 <= label < config.E2E_NUM_CLASSES): continue
            except:
                continue

            weak_candidates += 1
            h = get_image_hash(img_path)
            
            if h and h not in labeled_hashes:
                self.image_paths.append(img_path)
                self.labels.append(label)
            elif h in labeled_hashes:
                duplicates += 1

        print(f"[{subset.upper()} WeakDataset] Loaded: {len(self.image_paths)} | Duplicates Excluded: {duplicates}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # Load as grayscale to match pipeline standard
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if image is None: raise IOError
        except:
            image = np.zeros((self.config.SEG_IMG_SIZE, self.config.SEG_IMG_SIZE), dtype=np.uint8)
            label = 0

        if self.transforms:
            augmented = self.transforms(image=image)
            image_tensor = augmented["image"]
        else:
            image_tensor = torch.from_numpy(image).float().unsqueeze(0)

        label_tensor = torch.tensor(label, dtype=torch.long)
        return image_tensor, label_tensor

def get_infinite_dataloader(loader):
    while True:
        for data in loader:
            yield data