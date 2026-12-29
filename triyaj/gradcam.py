"""Grad-CAM (Selvaraju ve ark. 2017), timm modellerinin son evrisim haritasi uzerinde."""
import torch
import torch.nn.functional as F


def risk_score(z, positive):
    """Riskli siniflarin toplam olasiliginin log-odds'u."""
    neg = [i for i in range(z.shape[1]) if i not in positive]
    return torch.logsumexp(z[:, list(positive)], 1) - torch.logsumexp(z[:, neg], 1)


def gradcam(model, x, positive, size=None):
    """Donus: (N, H, W) [0,1] harita ve logitler. Harita riskli siniflari ARTIRAN bolgeleri gosterir."""
    with torch.enable_grad():
        feat = model.forward_features(x).detach().requires_grad_(True)
        z = model.forward_head(feat)
        g, = torch.autograd.grad(risk_score(z, positive).sum(), feat)
    cam = F.relu((g.mean((2, 3), keepdim=True) * feat).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size or x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-8), z.detach()
