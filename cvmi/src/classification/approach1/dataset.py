import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

def pil_load_grayscale(path: str) -> Image.Image:
    try: 
        return Image.open(path).convert("L")
    except (IOError, FileNotFoundError):
        return Image.new("L", (224, 224)) 

class CvmMultiInputDataset(Dataset):
    def __init__(self, df, config, is_train=True):
        self.df = df.reset_index(drop=True)
        self.config = config
        img_size_tuple = (config.CLASS_CROP_SIZE[0], config.CLASS_CROP_SIZE[1])
        
        self.normalize_3ch = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        if is_train:
            self.tf = transforms.Compose([
                transforms.RandomAffine(
                    config.CLASS_ROTATION_DEGREES, 
                    config.CLASS_TRANSLATE, 
                    config.CLASS_SCALE, 
                    fill=0
                ),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ColorJitter(config.CLASS_BRIGHTNESS, config.CLASS_CONTRAST),
                transforms.Resize(img_size_tuple), 
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(img_size_tuple), 
                transforms.ToTensor()
            ])
            
    def __len__(self): 
        return len(self.df)
    
    def _process_image(self, path):
        img_tensor = self.tf(pil_load_grayscale(path))
        if img_tensor.size(0) == 1: 
            img_tensor = img_tensor.repeat(3, 1, 1) 
        return self.normalize_3ch(img_tensor)
    
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        return {
            "mask_img": self._process_image(r["mask_image_path"]),
            "c2_img": self._process_image(r["c2_image_path"]),
            "c3_img": self._process_image(r["c3_image_path"]),
            "c4_img": self._process_image(r["c4_image_path"]),
            # Tabular features removed
            "label": torch.tensor(r["label"], dtype=torch.long),
        }