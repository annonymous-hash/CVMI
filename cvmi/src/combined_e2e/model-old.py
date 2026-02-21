import torch
import torch.nn as nn
import torch.nn.functional as F
from src.segmentation.model import get_model_for_training
import torchvision.models as models
import os

class ClassificationHead(nn.Module):
    def __init__(self, in_channels, num_classes, dropout=0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        # CORAL CHANGE: Output layer has (Num_Classes - 1) thresholds
        self.fc2 = nn.Linear(in_channels // 2, num_classes - 1)

    def forward(self, x):
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class CombinedModel(nn.Module):
    def __init__(self, config, seg_ckpt=None, cls_ckpt=None):
        super().__init__()
        self.config = config

        # --- 1. SEGMENTATION MODEL ---
        print(f"\n[E2E Model] Initializing U-Net++ Segmentation Backbone...")
        self.seg_model = get_model_for_training(num_classes=config.SEG_NUM_CLASSES)

        if seg_ckpt is not None and os.path.exists(seg_ckpt):
            print(f"    >>> Loading Pretrained Segmentation Weights: {seg_ckpt}")
            try:
                checkpoint = torch.load(seg_ckpt, map_location="cpu")
                state_dict = checkpoint.get("model_state_dict", checkpoint)
                self.seg_model.load_state_dict(state_dict, strict=False)
                print("    >>> [SUCCESS] Segmentation weights loaded.")
            except Exception as e:
                print(f"    >>> [ERROR] Failed to load segmentation weights: {e}")
        else:
            print("    >>> [INFO] Using ImageNet Default Weights (No custom pretraining found).")

        # --- 2. CLASSIFICATION ENCODER ---
        print(f"[E2E Model] Initializing ConvNeXt Base Classification Backbone...")
        self.cls_backbone = models.convnext_base(weights="IMAGENET1K_V1")

        # Adapt first layer
        old_conv = self.cls_backbone.features[0][0]
        new_in_channels = config.SEG_NUM_CLASSES
        new_conv = nn.Conv2d(
            in_channels=new_in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )

        with torch.no_grad():
            if old_conv.weight.shape[1] == 3:
                # [CORE LOGIC] Average and repeat weights (Original Logic)
                avg_weight = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight = nn.Parameter(avg_weight.repeat(1, new_in_channels, 1, 1))
                if old_conv.bias is not None: new_conv.bias = old_conv.bias
            else:
                new_conv.weight = old_conv.weight.clone()

        self.cls_backbone.features[0][0] = new_conv

        # Load Pretrained Classification Weights
        if cls_ckpt is not None and os.path.exists(cls_ckpt):
            print(f"    >>> Loading Pretrained Classification Weights: {cls_ckpt}")
            try:
                cls_state = torch.load(cls_ckpt, map_location="cpu")
                if "state_dict" in cls_state: cls_state = cls_state["state_dict"]
                
                filtered_state = {}
                for k, v in cls_state.items():
                    if "features.backbone.net" in k:
                        new_k = k.replace("features.backbone.net.", "")
                        filtered_state[new_k] = v
                
                # [CORE LOGIC] Expand weights if mismatch (Original Logic)
                if "features.0.0.weight" in filtered_state:
                    pt_w = filtered_state["features.0.0.weight"]
                    if pt_w.shape[1] != new_in_channels:
                        print(f"    >>> [Adapt] Expanding weights {pt_w.shape} -> {new_in_channels} channels")
                        avg_weight = pt_w.mean(dim=1, keepdim=True)
                        new_weight = avg_weight.repeat(1, new_in_channels, 1, 1)
                        filtered_state["features.0.0.weight"] = new_weight
                
                self.cls_backbone.load_state_dict(filtered_state, strict=False)
                print(f"    >>> [SUCCESS] Classification weights loaded.")
            except Exception as e:
                print(f"    >>> [ERROR] Failed to load classification weights: {e}")
        else:
            print("    >>> [INFO] Using ImageNet Default Weights.")

        self.class_encoder = self.cls_backbone.features
        # CORAL CHANGE: Output size is Num_Classes - 1
        self.main_class_head = ClassificationHead(1024, config.E2E_NUM_CLASSES)

    def freeze_encoder(self, freeze=True):
        status = "FROZEN" if freeze else "UNFROZEN"
        print(f"[E2E Model] Encoders are now {status}.")
        for param in self.seg_model.encoder.parameters(): param.requires_grad = not freeze
        for param in self.class_encoder.parameters(): param.requires_grad = not freeze

    def forward(self, image_batch):
        if image_batch.shape[1] == 1:
            image_batch = image_batch.repeat(1, 3, 1, 1)

        seg_features = self.seg_model.encoder(image_batch)
        decoder_output = self.seg_model.decoder(seg_features)
        
        # 1. Get RAW Logits
        seg_logits = self.seg_model.segmentation_head(decoder_output)

        # [OPTION B: SOFTMAX WITH BACKGROUND SINK]
        
        # Step A: Interpolate Raw Logits first (Safe Resizing)
        seg_logits_resized = F.interpolate(seg_logits, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Step B: Create a "Background Sink" channel (Zero Logits)
        batch_size, _, h, w = seg_logits_resized.shape
        background_logit = torch.zeros(batch_size, 1, h, w, 
                                        device=seg_logits_resized.device, 
                                        dtype=seg_logits_resized.dtype)
        
        # Concatenate: [Background, Class1, Class2, ...]
        seg_logits_with_bg = torch.cat([background_logit, seg_logits_resized], dim=1)
        
        # Step C: Apply Softmax
        seg_probs_full = torch.softmax(seg_logits_with_bg, dim=1)
        
        # Step D: Drop the Background Channel
        seg_probs_resized = seg_probs_full[:, 1:, :, :]

        class_features_map = self.class_encoder(seg_probs_resized)
        main_class_logits = self.main_class_head(class_features_map)

        return seg_logits, main_class_logits
