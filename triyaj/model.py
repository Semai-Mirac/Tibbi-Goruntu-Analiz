import timm
import torch

from .config import ARCHS


def build(task, arch, pretrained=True, drop=0.3):
    kw = dict(drop_rate=drop, drop_path_rate=0.2)
    return timm.create_model(ARCHS[arch], pretrained=pretrained, num_classes=len(task.classes), **kw)


def load_checkpoint(path, task, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = build(task, ck["arch"], pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck
