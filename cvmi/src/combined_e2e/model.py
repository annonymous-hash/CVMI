import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from src.segmentation.model import get_model_for_training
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

        # --- 1. SEGMENTATION MODEL (U-Net) ---
        print(f"\n[E2E Model] Initializing U-Net++ Segmentation Backbone...")
        self.seg_model = get_model_for_training(num_classes=config.SEG_NUM_CLASSES)

        if config.E2E_USE_PRETRAINED_SEG_WEIGHTS and seg_ckpt and os.path.exists(seg_ckpt):
            print(f"    >>> Loading Pretrained Segmentation Weights: {seg_ckpt}")
            try:
                checkpoint = torch.load(seg_ckpt, map_location="cpu")
                state_dict = checkpoint.get("model_state_dict", checkpoint)
                self.seg_model.load_state_dict(state_dict, strict=False)
                print("    >>> [SUCCESS] Segmentation weights loaded.")
            except Exception as e:
                print(f"    >>> [ERROR] Failed to load segmentation weights: {e}")
        else:
            print("    >>> [INFO] Using ImageNet Default Weights for Segmentation.")

        # --- 2. THE BRIDGE (Feature Adapter) ---
        # FIX: Robustly get decoder output channels by checking the segmentation head's input.
        # The segmentation head is always a Sequential/Module, and its first layer 
        # (Conv2d) expects 'in_channels' equal to the decoder's output.
        try:
            # Try accessing the first layer of the head directly
            decoder_channels = self.seg_model.segmentation_head[0].in_channels
        except:
            # Fallback for some SMP versions: inspect the last decoder block safely
            decoder_channels = self.seg_model.decoder.blocks.values()[-1].conv2[0].out_channels

        print(f"    >>> [Bridge] Detected Decoder Output Channels: {decoder_channels}")
        
        self.feature_adapter = nn.Sequential(
            nn.Conv2d(decoder_channels, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )

        # --- 3. CLASSIFICATION MODEL (ConvNeXt) ---
        print(f"[E2E Model] Initializing ConvNeXt Base Classification Backbone...")
        self.cls_backbone = models.convnext_base(weights="IMAGENET1K_V1")
        
        # Load Pretrained Classification Weights
        if config.E2E_USE_PRETRAINED_CLASS_WEIGHTS and cls_ckpt and os.path.exists(cls_ckpt):
            print(f"    >>> Loading Pretrained Classification Weights: {cls_ckpt}")
            try:
                state = torch.load(cls_ckpt, map_location="cpu")
                if "state_dict" in state: state = state["state_dict"]
                # We filter out the 'head' because we build our own
                state = {k: v for k, v in state.items() if "classifier" not in k and "head" not in k}
                self.cls_backbone.load_state_dict(state, strict=False)
                print(f"    >>> [SUCCESS] Classification weights loaded.")
            except Exception as e:
                print(f"    >>> [ERROR] Failed to load classification weights: {e}")
        else:
            print("    >>> [INFO] Using ImageNet Default Weights for Classification.")

        self.class_encoder = self.cls_backbone.features
        # CORAL Output
        self.main_class_head = ClassificationHead(1024, config.E2E_NUM_CLASSES)

    def freeze_encoder(self, freeze=True):
        status = "FROZEN" if freeze else "UNFROZEN"
        print(f"[E2E Model] Encoders are now {status}.")
        for param in self.seg_model.encoder.parameters(): param.requires_grad = not freeze
        for param in self.class_encoder.parameters(): param.requires_grad = not freeze

    def forward(self, image_batch):
        # image_batch: [B, C, H, W]
        
        # 1. CHANNEL HANDLING
        # Ensure RGB for Segmentation
        if image_batch.shape[1] == 1:
            img_rgb = image_batch.repeat(1, 3, 1, 1)
        else:
            img_rgb = image_batch

        # 2. SEGMENTATION PASS
        # We need the FEATURES from the decoder, not just the logits.
        seg_features_enc = self.seg_model.encoder(img_rgb)
        seg_features_dec = self.seg_model.decoder(seg_features_enc)
        
        # Output 1: The Segmentation Map (For Loss Calculation)
        seg_logits = self.seg_model.segmentation_head(seg_features_dec)

        # 3. BRIDGE: DEEP FEATURE PROPAGATION
        # Instead of passing the Map, we pass the Decoder Features
        # Resize features to 224x224 (Classifier Size)
        feats_resized = F.interpolate(seg_features_dec, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Project to 3 channels (The "Pseudo-Image")
        bridge_features = self.feature_adapter(feats_resized)

        # 4. CLASSIFICATION PASS
        # The classifier sees "Rich Bone Features" instead of a "Sparse Map"
        class_features_map = self.class_encoder(bridge_features)
        main_class_logits = self.main_class_head(class_features_map)

        return seg_logits, main_class_logits