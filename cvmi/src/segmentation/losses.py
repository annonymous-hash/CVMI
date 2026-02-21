import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class BoundaryLoss(nn.Module):
    def __init__(self):
        super(BoundaryLoss, self).__init__()

    def forward(self, logits, dist_maps):
        probs = F.softmax(logits, dim=1)
        weighted_dist = torch.abs(probs * dist_maps)
        # Average over all pixels and channels (excluding background implied by indexing)
        loss = torch.mean(weighted_dist[:, 1:, :, :])
        return loss

class FocalBoundaryLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalBoundaryLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets, boundary_mask):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        probs = F.softmax(logits, dim=1)
        
        targets_one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        pt = torch.sum(probs * targets_one_hot, dim=1)
        
        focal_term = (1 - pt) ** self.gamma
        focal_loss = self.alpha * focal_term * ce_loss
        boundary_loss = (focal_loss * boundary_mask).sum() / (boundary_mask.sum() + 1e-8)
        
        return boundary_loss

class CombinedLoss(nn.Module):
    def __init__(self, num_classes):
        super(CombinedLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.tversky_loss = smp.losses.TverskyLoss(mode='multiclass', from_logits=True, alpha=0.7, beta=0.3)
        self.lovasz_loss = smp.losses.LovaszLoss(mode='multiclass', from_logits=True)
        self.boundary_loss = BoundaryLoss()
        self.focal_boundary_loss = FocalBoundaryLoss()
        
        # Learnable weight parameters
        self.log_vars = nn.Parameter(torch.zeros(5))

    def forward(self, logits, targets, dist_maps, boundary_mask):
        loss_ce = self.ce_loss(logits, targets)
        loss_tversky = self.tversky_loss(logits, targets)
        loss_lovasz = self.lovasz_loss(logits, targets)
        loss_boundary = self.boundary_loss(logits, dist_maps)
        loss_focal_boundary = self.focal_boundary_loss(logits, targets, boundary_mask)
        
        precision = torch.exp(-self.log_vars)
        total_loss = (
            precision[0] * loss_ce + self.log_vars[0] +
            precision[1] * loss_tversky + self.log_vars[1] +
            precision[2] * loss_lovasz + self.log_vars[2] +
            precision[3] * loss_boundary + self.log_vars[3] +
            precision[4] * loss_focal_boundary + self.log_vars[4]
        )
        
        return total_loss / 5.0, {
            'ce': loss_ce.item(),
            'tversky': loss_tversky.item(),
            'lovasz': loss_lovasz.item(),
            'boundary': loss_boundary.item(),
            'focal_boundary': loss_focal_boundary.item()
        }