"""EfficientNet-B0 backbone + three heads, and the multi-task loss.

Two architectures:
  - TridentNet      : single-branch. All three heads read the deep pooled feature z.
  - TridentNetDual  : dual-branch. Disease + impetiginization read z; the quality
                      head taps a SHALLOW backbone stage (where low-level JPEG/blur
                      artefacts live) instead of the semantic deep feature. This
                      decouples "can I see the lesion?" from "what is the lesion?",
                      fixing the entanglement that made the single-branch quality
                      head read clean images as mildly degraded.

Verified: ~4.02M params (the commonly-cited 5.3M includes the original 1000-class head we drop).
"""
import torch
import torch.nn as nn

from .config import N_CLASSES, IMG_SIZE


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
        self.quality = nn.Linear(d, 1)     # -> sigmoid -> [0,1], predicts degradation severity
        self.impetig = nn.Linear(d, 1)

    def forward(self, x, return_feat=False):
        z = self.backbone(x)
        zd = self.drop(z)
        out = (self.disease(zd), self.quality(zd).squeeze(1), self.impetig(zd).squeeze(1))
        if return_feat:
            return out, z
        return out


class TridentNetDual(nn.Module):
    """Dual-branch variant. Disease + impetiginization read the deep pooled feature z
    (1280-d, post conv-head); the quality head taps a SHALLOW EfficientNet stage via a
    forward hook, global-average-pools it, and passes it through a small MLP.

    Rationale: image-quality is a low-level signal (compression blocks, blur) that lives
    in early layers, whereas disease identity is semantic and lives in the deep feature.
    Sharing z across all heads let the dominant disease signal swamp the quality head
    (clean images read as q-hat ~0.24 instead of 0). Tapping shallow features for quality
    de-correlates the two so q-hat tracks the applied JPEG degradation.

    forward(x, return_feat=True) returns (out_tuple, z) for the learnable triage head.
    """
    def __init__(self, n_cls=N_CLASSES, pretrained=True, backbone="efficientnet_b0",
                 shallow_stage=2):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                           num_classes=0, global_pool="avg")
        d = self.backbone.num_features
        self.feat_dim = d

        # Register a forward hook on a shallow block stage to capture its feature map.
        blocks = self.backbone.blocks                      # timm EfficientNet stage container
        self.shallow_stage = min(shallow_stage, len(blocks) - 1)
        self._shallow = None
        blocks[self.shallow_stage].register_forward_hook(self._save_shallow)

        # Infer the shallow channel count with a dry forward (robust across timm versions).
        with torch.no_grad():
            self.backbone(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
        shallow_ch = int(self._shallow.shape[1])

        self.drop = nn.Dropout(0.3)
        self.disease = nn.Linear(d, n_cls)
        self.impetig = nn.Linear(d, 1)
        self.q_pool = nn.AdaptiveAvgPool2d(1)
        self.quality = nn.Sequential(                      # shallow GAP -> [0,1] (via sigmoid in loss)
            nn.Linear(shallow_ch, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def _save_shallow(self, module, inp, out):
        self._shallow = out

    def forward(self, x, return_feat=False):
        z = self.backbone(x)                               # fires the hook -> self._shallow
        s = self.q_pool(self._shallow).flatten(1)          # (B, shallow_ch)
        zd = self.drop(z)
        out = (self.disease(zd), self.quality(s).squeeze(1), self.impetig(zd).squeeze(1))
        if return_feat:
            return out, z
        return out


def build_model(arch="single", **kw):
    """Factory: arch in {'single', 'dual'} -> TridentNet / TridentNetDual."""
    return {"single": TridentNet, "dual": TridentNetDual}[arch](**kw)


def _binary_focal_loss(logit, target, gamma=2.0, alpha=0.75):
    """Binary focal loss with logits. alpha = weight for positive class."""
    import torch.nn.functional as F
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)          # prob of the true class
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    return (alpha_t * (1 - p_t) ** gamma * ce).mean()


class TridentLoss(nn.Module):
    """L = class-weighted CE(disease) + w_imp * loss_imp(impetig) + w_q * MSE(quality).

    focal_gamma > 0  ->  binary focal loss for the impetiginization head (recommended).
    focal_gamma = 0  ->  standard BCE with pos_weight (legacy behaviour).
    """
    def __init__(self, class_weights=None, pos_weight=None, w_imp=1.0, w_q=1.0,
                 label_smoothing=0.0, focal_gamma=0.0, focal_alpha=0.75):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.mse = nn.MSELoss()
        self.w_imp = w_imp
        self.w_q = w_q
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha

    def forward(self, out, dis_y, imp_y, q_y):
        dl, qp, il = out
        if self.focal_gamma > 0:
            imp_loss = _binary_focal_loss(il, imp_y.float(),
                                          gamma=self.focal_gamma, alpha=self.focal_alpha)
        else:
            imp_loss = self.bce(il, imp_y.float())
        return (self.ce(dl, dis_y)
                + self.w_imp * imp_loss
                + self.w_q * self.mse(torch.sigmoid(qp), q_y))
