import torch
import torch.nn as nn
from torchvision import models

class ImageBackbone(nn.Module):
    """Flexible backbone loader based on model names."""
    def __init__(self, backbone_type='convnext_base', pretrained=True):
        super().__init__()
        model_map = {
            'efficientnet_v2_s': (models.efficientnet_v2_s, models.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
            'resnet50': (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
            'convnext_small': (models.convnext_small, models.ConvNeXt_Small_Weights.IMAGENET1K_V1),
            'convnext_base': (models.convnext_base, models.ConvNeXt_Base_Weights.IMAGENET1K_V1),
            'densenet121': (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1), # Added DenseNet
        }
        model_fn, weights = model_map[backbone_type]
        m = model_fn(weights=weights if pretrained else None)
        
        if 'resnet' in backbone_type or 'densenet' in backbone_type:
            # ResNet and DenseNet use .classifier or .fc depending on implementation
            # DenseNet uses .classifier, ResNet uses .fc
            if hasattr(m, 'fc'):
                self.num_features = m.fc.in_features
                m.fc = nn.Identity()
            elif hasattr(m, 'classifier'):
                self.num_features = m.classifier.in_features
                m.classifier = nn.Identity()
        else:
            # ConvNeXt and EfficientNet use .classifier[-1]
            self.num_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Identity()
        self.net = m

    def forward(self, x): 
        return self.net(x)

class CVMFeatureExtractor(nn.Module):
    """A shared feature extractor combining 4 image inputs and tabular features."""
    def __init__(self, tab_in_dim, backbone_type, dropout=0.3):
        super().__init__()
        self.backbone = ImageBackbone(backbone_type=backbone_type, pretrained=True)
        img_features_dim = self.backbone.num_features
        
        self.img_proj = nn.Sequential(nn.Linear(img_features_dim, 256), nn.ReLU(True))
        self.tab_mlp = nn.Sequential(nn.Linear(tab_in_dim, 128), nn.ReLU(True))
        
        # Fusion MLP (4*256 + 128 = 1152 input features)
        self.fusion = nn.Sequential(
            nn.Linear(4 * 256 + 128, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(dropout * 0.5), # Output 512 features
        )

    def forward(self, d):
        # 4 images (Mask + C2 + C3 + C4)
        img_feats = [self.img_proj(self.backbone(d[k])) for k in ["mask_img", "c2_img", "c3_img", "c4_img"]]
        fused = torch.cat(img_feats + [self.tab_mlp(d["x_tab"])], dim=1)
        return self.fusion(fused)

# ===================================================================================== 
# GATING MODELS (Coarse Bin Prediction, 3 classes)
# ===================================================================================== 

class Gater_ConvNeXt(nn.Module): 
    def __init__(self, tab_in_dim, num_bins=3): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'convnext_small', dropout=0.3) 
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_bins)) 
    def forward(self, d): return self.classifier(self.features(d)) 

class Gater_EfficientNet(nn.Module): 
    def __init__(self, tab_in_dim, num_bins=3): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'efficientnet_v2_s', dropout=0.3) 
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_bins)) 
    def forward(self, d): return self.classifier(self.features(d)) 
    
class Gater_DenseNet(nn.Module): 
    def __init__(self, tab_in_dim, num_bins=3): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'densenet121', dropout=0.3) 
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_bins)) 
    def forward(self, d): return self.classifier(self.features(d))

# ===================================================================================== 
# SPECIALIST MODELS (Binary Prediction within a bin, 2 classes)
# ===================================================================================== 

class Specialist_Bin1(nn.Module): # Stages {1, 2} -> 2 classes
    def __init__(self, tab_in_dim, num_classes=2): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'resnet50', dropout=0.25) 
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(512, num_classes)) 
    def forward(self, d): return self.classifier(self.features(d)) 

class Specialist_Bin2(nn.Module): # Stages {3, 4} -> 2 classes
    def __init__(self, tab_in_dim, num_classes=2): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'resnet50', dropout=0.25) 
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(512, num_classes)) 
    def forward(self, d): return self.classifier(self.features(d)) 

class Specialist_Bin3(nn.Module): # Stages {5, 6} -> 2 classes
    def __init__(self, tab_in_dim, num_classes=2): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'resnet50', dropout=0.25) 
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(512, num_classes)) 
    def forward(self, d): return self.classifier(self.features(d)) 

# ===================================================================================== 
# GLOBAL FALLBACK MODEL (Full 6-class Prediction)
# ===================================================================================== 

class Global_Fallback_Model(nn.Module): 
    def __init__(self, tab_in_dim, num_classes=6): 
        super().__init__() 
        self.features = CVMFeatureExtractor(tab_in_dim, 'convnext_base', dropout=0.3) 
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_classes)) 
    def forward(self, d): return self.classifier(self.features(d))