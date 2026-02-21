import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from scipy.interpolate import interp1d

class ShapeSignatureDataset(Dataset):
    def __init__(self, df, config, is_train=True):
        self.df = df.reset_index(drop=True)
        self.config = config
        self.points = config.SHAPE_INPUT_POINTS
        self.is_train = is_train
        
        # --- 1. COLUMN DETECTION ---
        self.mask_col = 'mask_image_path'
        if self.mask_col not in self.df.columns:
            if 'output_mask_path' in self.df.columns: self.mask_col = 'output_mask_path'
            elif 'predicted_mask_path' in self.df.columns: self.mask_col = 'predicted_mask_path'
            elif 'mask_path' in self.df.columns: self.mask_col = 'mask_path'
            else:
                raise KeyError(f"Missing mask column. Available: {list(self.df.columns)}")

        # --- 2. LABEL DETECTION ---
        if 'stage_label' in self.df.columns:
            self.labels = self.df['stage_label'].values.astype(int) - 1
        elif 'label_class' in self.df.columns:
            self.labels = self.df['label_class'].values.astype(int)
            # Check if 0-based or 1-based
            if np.min(self.labels) > 0: self.labels -= 1
        else:
            # Fallback dummy labels for pure inference
            self.labels = np.zeros(len(self.df), dtype=int)

    def get_1d_signature(self, image_path):
        """
        Extracts the 1D centroid distance signature from the binary mask.
        """
        # Read mask (0=bg, 255=fg)
        mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        # Handling missing or empty images
        if mask is None: return np.zeros(self.points, dtype=np.float32)

        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if not contours: return np.zeros(self.points, dtype=np.float32)
        
        # Get largest contour (The Vertebra)
        cnt = max(contours, key=cv2.contourArea).squeeze()
        
        # Safety check for tiny contours
        if cnt.ndim < 2 or len(cnt) < 5: return np.zeros(self.points, dtype=np.float32)

        # Centroid Calculation
        M = cv2.moments(cnt)
        if M["m00"] == 0: return np.zeros(self.points, dtype=np.float32)
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])

        # Convert Cartesian (x,y) to Polar (r, theta)
        x_rel = cnt[:, 0] - cX
        y_rel = cnt[:, 1] - cY
        r = np.sqrt(x_rel**2 + y_rel**2)
        theta = np.degrees(np.arctan2(y_rel, x_rel))
        
        # Normalize angles to [0, 360]
        theta = (theta + 360) % 360

        # Sort by Angle (Required for interpolation)
        sorted_indices = np.argsort(theta)
        theta_sorted = theta[sorted_indices]
        r_sorted = r[sorted_indices]

        # Wrap-around for smooth 360-0 transition
        theta_sorted = np.concatenate(([theta_sorted[-1]-360], theta_sorted, [theta_sorted[0]+360]))
        r_sorted = np.concatenate(([r_sorted[-1]], r_sorted, [r_sorted[0]]))

        # Interpolate to fixed size (e.g., 360 points)
        f = interp1d(theta_sorted, r_sorted, kind='linear', fill_value="extrapolate")
        new_angles = np.linspace(0, 360, self.points, endpoint=False)
        signature = f(new_angles)

        # Normalize Amplitude (Scale Invariance)
        # This ensures a zoomed-in X-ray looks the same as a zoomed-out one
        if np.max(signature) > 0:
            signature /= np.max(signature)
            
        return signature.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Get Mask Path
        row = self.df.iloc[idx]
        mask_path = row[self.mask_col]
        
        # 2. Generate Signature
        sig = self.get_1d_signature(mask_path)
        
        # PyTorch Conv1d needs shape (Channels, Length) -> (1, 360)
        sig_tensor = torch.tensor(sig).unsqueeze(0) 
        
        # 3. Get Label
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        
        return sig_tensor, label