import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

def pil_load_grayscale(path: str) -> Image.Image:
    """Safely loads a grayscale image."""
    try: 
        return Image.open(path).convert("L")
    except (IOError, FileNotFoundError):
        return Image.new("L", (320, 320)) 

class CvmMultiInputDataset(Dataset):
    """
    Custom Dataset for the Stacking Ensemble.
    Outputs two labels:
    - 'label_cls': 0-indexed (for ClassificationNet/CrossEntropy)
    - 'label_ord': 1-indexed (for OrdinalNet/CORAL Loss)
    """
    def __init__(self, df, cat_vocabs, config, is_train=True):
        self.df = df.reset_index(drop=True)
        self.cat_vocabs = cat_vocabs
        self.config = config
        img_size_tuple = (config.CLASS_CROP_SIZE[0], config.CLASS_CROP_SIZE[1])
        
        self.normalize_3ch = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # Data Augmentation based on config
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
    
    def _one_hot(self, val, vocab):
        vec = np.zeros(len(vocab), dtype=np.float32)
        if val in vocab: 
            vec[vocab.index(val)] = 1.0
        return vec
    
    def _tabular_features(self, row):
        parts = [self._one_hot(str(row[k]), self.cat_vocabs[k]) for k in self.cat_vocabs]
        return np.concatenate(parts, axis=0).astype(np.float32)
    
    def _process_image(self, path):
        img_tensor = self.tf(pil_load_grayscale(path))
        if img_tensor.size(0) == 1: 
            img_tensor = img_tensor.repeat(3, 1, 1) # Ensure 3 channels
        return self.normalize_3ch(img_tensor)
    
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        
        # stage_label is 1-indexed (1 to 6)
        stage_label = r["stage_label"]
        
        return {
            "mask_img": self._process_image(r["mask_image_path"]),
            "c2_img": self._process_image(r["c2_image_path"]),
            "c3_img": self._process_image(r["c3_image_path"]),
            "c4_img": self._process_image(r["c4_image_path"]),
            "x_tab": torch.from_numpy(self._tabular_features(r)),
            # 0-indexed label (for ClassificationNet/CrossEntropy)
            "label_cls": torch.tensor(stage_label - 1, dtype=torch.long), 
            # 1-indexed label (for OrdinalNet/CORAL Loss)
            "label_ord": torch.tensor(stage_label, dtype=torch.long), 
        }