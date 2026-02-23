# Regression Model for Continuous Score Prediction

import torch
import torch.nn as nn
from torchvision import models

class ImageBackbone(nn.Module):
    def __init__(self, backbone_type='resnet152', pretrained=True):
        super().__init__()
        
        # Enhanced Model Map for Dynamic Switching
        model_map = {
            'efficientnet_b5': (models.efficientnet_b5, models.EfficientNet_B5_Weights.IMAGENET1K_V1),
            'densenet121': (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
            'resnet50': (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
            'resnet152': (models.resnet152, models.ResNet152_Weights.IMAGENET1K_V2),
            'resnext50': (models.resnext50_32x4d, models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2),
            'convnext_small': (models.convnext_small, models.ConvNeXt_Small_Weights.IMAGENET1K_V1),
            'convnext_base': (models.convnext_base, models.ConvNeXt_Base_Weights.IMAGENET1K_V1),
        }
        
        if backbone_type not in model_map:
            raise ValueError(f"Backbone {backbone_type} not supported. Choose from {list(model_map.keys())}")

        model_fn, weights = model_map[backbone_type]
        m = model_fn(weights=weights if pretrained else None)
        
        # Dynamic Feature Extraction Logic
        if 'resnet' in backbone_type or 'resnext' in backbone_type:
            self.num_features = m.fc.in_features
            m.fc = nn.Identity()
        elif 'densenet' in backbone_type:
            self.num_features = m.classifier.in_features
            m.classifier = nn.Identity()
        elif 'efficientnet' in backbone_type:
            self.num_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Identity()
        elif 'convnext' in backbone_type:
            self.num_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Identity()
            
        self.net = m

    def forward(self, x): 
        return self.net(x)

class CVMFeatureExtractor(nn.Module):
    def __init__(self, backbone_type, dropout=0.3):
        super().__init__()
        self.backbone = ImageBackbone(backbone_type=backbone_type, pretrained=True)
        self.img_proj = nn.Sequential(nn.Linear(self.backbone.num_features, 256), nn.ReLU(True))
        
        # Fusion of 4 Images (4 * 256 = 1024 features)
        self.fusion = nn.Sequential(
            nn.Linear(4 * 256, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(dropout * 0.5),
        )

    def forward(self, d):
        # 4 images (Mask + C2 + C3 + C4)
        img_feats = [self.img_proj(self.backbone(d[k])) for k in ["mask_img", "c2_img", "c3_img", "c4_img"]]
        fused = torch.cat(img_feats, dim=1)
        return self.fusion(fused)

class CVMRegressor(nn.Module):
    def __init__(self, num_classes, backbone_type='resnet152'):
        super().__init__()
        # Pass the backbone type dynamically
        self.features = CVMFeatureExtractor(backbone_type, dropout=0.3)
        self.num_classes = num_classes
        
        # REGRESSION CHANGE: Output size is 1 (Continuous Score)
        # We ignore num_classes here as we strictly output a scalar
        self.regressor = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))

    def forward(self, d): 
        out = self.regressor(self.features(d))
        # Constrain to [0, num_classes-1] range using sigmoid scaling
        return torch.sigmoid(out) * (self.num_classes - 1)