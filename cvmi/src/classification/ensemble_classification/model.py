import torch
import torch.nn as nn
from torchvision import models

class ImageBackbone(nn.Module):
    """Flexible backbone loader for DenseNet, ResNeXt, EfficientNet, and ConvNeXt."""
    def __init__(self, backbone_type='efficientnet_b5', pretrained=True):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        
        if backbone_type == 'densenet121':
            # DenseNet-121
            m = models.densenet121(weights=weights)
            self.num_features = m.classifier.in_features 
            m.classifier = nn.Identity()
            self.net = m
            
        elif backbone_type == 'resnext50':
            # ResNeXt-50
            m = models.resnext50_32x4d(weights=weights)
            self.num_features = m.fc.in_features 
            m.fc = nn.Identity()
            self.net = m
            
        elif backbone_type == 'efficientnet_b5':
            # EfficientNet-B5 (Upgraded from B2)
            m = models.efficientnet_b5(weights=models.EfficientNet_B5_Weights.IMAGENET1K_V1 if pretrained else None)
            self.num_features = m.classifier[-1].in_features 
            m.classifier[-1] = nn.Identity()
            self.net = m

        elif backbone_type == 'convnext_base':
            # ConvNeXt Base (Added)
            m = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None)
            self.num_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Identity()
            self.net = m
            
        else:
            raise NotImplementedError(f"Backbone {backbone_type} not implemented")
        
    def forward(self, x): 
        return self.net(x)

class CVMFeatureExtractor(nn.Module):
    """A shared feature extractor combining 4 image inputs and tabular features."""
    def __init__(self, tab_in_dim, backbone_type, dropout=0.3):
        super().__init__()
        self.backbone = ImageBackbone(backbone_type=backbone_type, pretrained=True)
        img_features_dim = self.backbone.num_features
        
        # Image Projection/Dimensionality Reduction
        self.img_proj = nn.Sequential(nn.Linear(img_features_dim, 256), nn.ReLU(True))
        
        # Tabular MLP
        self.tab_mlp = nn.Sequential(nn.Linear(tab_in_dim, 128), nn.ReLU(True))
        
        # Feature Fusion MLP (4*256 + 128 = 1152)
        self.fusion = nn.Sequential(
            nn.Linear(4 * 256 + 128, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(dropout * 0.5), # Output 256 for classification head
        )

    def forward(self, d):
        # 4 images (Mask + C2 + C3 + C4)
        img_feats = [self.img_proj(self.backbone(d[k])) for k in ["mask_img", "c2_img", "c3_img", "c4_img"]]
        fused = torch.cat(img_feats + [self.tab_mlp(d["x_tab"])], dim=1)
        return self.fusion(fused)

class OrdinalNet(nn.Module):
    """
    Model specialized for Ordinal Regression (CORAL).
    Outputs N-1 logits.
    """
    def __init__(self, tab_in_dim, num_classes, backbone_type='efficientnet_b5'):
        super().__init__()
        # Updated to accept backbone_type
        self.features = CVMFeatureExtractor(tab_in_dim, backbone_type, dropout=0.3)
        # N-1 output units for CORAL (e.g., 6 classes -> 5 outputs)
        self.classifier = nn.Linear(256, num_classes - 1) 

    def forward(self, d): 
        return self.classifier(self.features(d))