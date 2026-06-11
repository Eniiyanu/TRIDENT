"""EfficientNet-B0 backbone + three heads, and the multi-task loss.

Verified: ~4.02M params (the commonly-cited 5.3M includes the original 1000-class head we drop).
"""
import torch
import torch.nn as nn

from .config import N_CLASSES


class TridentNet(nn.Module):
    """z = backbone(x) -> (disease logits, quality scalar, impetiginization logit).

    forward(x, return_feat=True) also returns the pre-dropout feature z (needed by the
    learnable triage head in Notebook 02).
    """
    def __init__(self, n_cls=N_CLASSES, pretrained=True, backbone="efficientnet_b0"):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="avg")
        d = self.backbone.num_features
        self.feat_dim = d
        self.drop = nn.Dropout(0.3)
        self.disease = nn.Linear(d, n_cls)
        self.quality = nn.Linear(d, 1)     # -> sigmoid -> [0,1], predicts 1-SSIM
        self.impetig = nn.Linear(d, 1)

    def forward(self, x, return_feat=False):
        z = self.backbone(x)
        zd = self.drop(z)
        out = (self.disease(zd), self.quality(zd).squeeze(1), self.impetig(zd).squeeze(1))
        if return_feat:
            return out, z
        return out


class TridentLoss(nn.Module):
    """L = class-weighted CE(disease) + w_imp * BCE(impetig, up-weighted) + w_q * MSE(quality)."""
    def __init__(self, class_weights=None, pos_weight=None, w_imp=1.0, w_q=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.mse = nn.MSELoss()
        self.w_imp = w_imp
        self.w_q = w_q

    def forward(self, out, dis_y, imp_y, q_y):
        dl, qp, il = out
        return (self.ce(dl, dis_y)
                + self.w_imp * self.bce(il, imp_y.float())
                + self.w_q * self.mse(torch.sigmoid(qp), q_y))
