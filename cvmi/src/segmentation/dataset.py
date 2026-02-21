import os
import json
import cv2
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import distance_transform_edt

class CVMDataset(Dataset):
    def __init__(self, config, subset="train", transforms=None):
        self.subset = subset
        self.transforms = transforms
        self.images = []
        self.img_id_to_annos = {}
        self.img_id_map = []
        self.num_classes = config.SEG_NUM_CLASSES
        
        if subset == "train":
            ann_file = config.PATH_SEG_TRAIN_JSON
            self.img_dir = config.PATH_SEG_DATASET_TRAIN
        elif subset == "test":
            ann_file = config.PATH_SEG_TEST_JSON
            self.img_dir = config.PATH_SEG_DATASET_TEST
        else:
            ann_file = config.PATH_SEG_VALID_JSON
            self.img_dir = config.PATH_SEG_DATASET_VALID

        if not os.path.exists(ann_file):
            raise FileNotFoundError(f"Annotation file not found for subset '{subset}': {ann_file}")

        with open(ann_file, 'r') as f:
            data = json.load(f)

        for ann in data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.img_id_to_annos:
                self.img_id_to_annos[img_id] = []
            self.img_id_to_annos[img_id].append(ann)

        for img_info in data["images"]:
            img_path = os.path.join(self.img_dir, img_info["file_name"])
            if os.path.exists(img_path):
                self.images.append(img_path)
                self.img_id_map.append(img_info["id"])
            else:
                flat_name = os.path.basename(img_info["file_name"])
                img_path_flat = os.path.join(self.img_dir, flat_name)
                if os.path.exists(img_path_flat):
                    self.images.append(img_path_flat)
                    self.img_id_map.append(img_info["id"])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            image = np.zeros((512, 512), dtype=np.uint8)

        img_id = self.img_id_map[idx]
        mask = self.generate_mask(img_id, (image.shape[0], image.shape[1]))

        # Path structure: .../Manual_Annotated/1/image.jpg
        try:
            parent_folder = os.path.basename(os.path.dirname(img_path))
            digits = re.findall(r'\d+', parent_folder)
            if digits:
                # Convert 1-6 to 0-5 for CrossEntropy
                label = int(digits[0]) - 1 
                # Safety clip
                label = max(0, min(label, 5)) 
            else:
                label = 0
        except:
            label = 0

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image_tensor = augmented["image"]
            mask_tensor = augmented["mask"]
        else:
            image_tensor = torch.from_numpy(image).float()
            mask_tensor = torch.from_numpy(mask).long()
        
        # Compute SIGNED distance map
        mask_numpy = mask_tensor.cpu().numpy().astype(np.uint8)
        dist_map = self.compute_signed_distance_map(mask_numpy)
        dist_map_tensor = torch.from_numpy(dist_map)
        
        # Compute boundary mask
        boundary_mask = self.compute_boundary_mask(mask_numpy)
        boundary_mask_tensor = torch.from_numpy(boundary_mask)
        
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image_tensor, mask_tensor.long(), dist_map_tensor, boundary_mask_tensor, label_tensor

    def compute_signed_distance_map(self, mask):
        dist_map = np.zeros((self.num_classes, mask.shape[0], mask.shape[1]), dtype=np.float32)
        for i in range(1, self.num_classes): 
            class_mask = (mask == i).astype(np.uint8)
            if np.sum(class_mask) == 0: continue
            
            dist_outside = distance_transform_edt(1 - class_mask)
            dist_inside = distance_transform_edt(class_mask)
            signed_dist = dist_outside - dist_inside
            
            max_dist = max(np.abs(signed_dist.min()), np.abs(signed_dist.max()))
            if max_dist > 0:
                signed_dist = signed_dist / max_dist
            dist_map[i, :, :] = signed_dist
        return dist_map
    
    def compute_boundary_mask(self, mask, thickness=3):
        boundary = np.zeros_like(mask, dtype=np.float32)
        for i in range(1, self.num_classes):
            class_mask = (mask == i).astype(np.uint8)
            if np.sum(class_mask) == 0: continue
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
            eroded = cv2.erode(class_mask, kernel, iterations=1)
            dilated = cv2.dilate(class_mask, kernel, iterations=1)
            edge = dilated - eroded
            boundary = np.maximum(boundary, edge)
        return boundary

    def generate_mask(self, img_id, shape):
        mask = np.zeros(shape, dtype=np.uint8)
        if img_id not in self.img_id_to_annos:
            return mask
        for ann in self.img_id_to_annos[img_id]:
            cat_id = ann["category_id"]
            for seg in ann["segmentation"]:
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], int(cat_id))
        return mask