"""Classifieurs « Deep Learning » (PyTorch) : CNN léger et MobileNetV2 (transfert d'apprentissage).

Les deux modèles produisent UN logit par vignette : sigmoid(logit) = P(place occupée).
L'import de torch est paresseux pour que le reste du projet fonctionne sans PyTorch.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

DL_MODELS = ["small_cnn", "mobilenetv2"]
INPUT_SIZE = {"small_cnn": 64, "mobilenetv2": 96}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _torch():
    import torch  # noqa: WPS433
    return torch


def build_dl_model(name: str, pretrained: bool = True):
    torch = _torch()
    nn = torch.nn
    if name == "small_cnn":
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))
    if name == "mobilenetv2":
        from torchvision import models
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v2(weights=weights)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.last_channel, 1))
        return m
    raise ValueError(f"Modèle DL inconnu : {name}")


def _to_tensor(x_uint8: np.ndarray, size: int, device):
    """(N,S,S,3) uint8 -> tenseur normalisé (N,3,size,size)."""
    torch = _torch()
    F = torch.nn.functional
    x = torch.from_numpy(x_uint8).to(device).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _augment(x):
    """Augmentation par lot (sur GPU/CPU) : miroir, luminosité/contraste, petite translation."""
    torch = _torch()
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.8       # luminosité (espace normalisé)
    c = 1.0 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4  # contraste
    x = x * c + b
    pad = max(1, x.shape[-1] // 16)
    xp = torch.nn.functional.pad(x, (pad,) * 4, mode="replicate")
    dx, dy = np.random.randint(0, 2 * pad + 1, size=2)
    return xp[:, :, dy:dy + x.shape[-2], dx:dx + x.shape[-1]]


@lru_cache(maxsize=1)
def get_device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_proba_dl(model, patches: np.ndarray, input_size: int, batch_size: int = 256) -> np.ndarray:
    torch = _torch()
    device = get_device()
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            xb = _to_tensor(patches[i:i + batch_size], input_size, device)
            out.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def f1_at_half(y, p):
    pred = p >= 0.5
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return 2 * tp / max(1, 2 * tp + fp + fn)


def train_dl(name: str, Xtr, ytr, Xva, yva, out_path: str | Path, epochs: int = 15, batch_size: int = 128,
             lr: float = 1e-3, pretrained: bool = True, freeze_epochs: int = 2, patience: int = 5,
             seed: int = 42) -> dict:
    """Entraîne et sauvegarde le meilleur point de contrôle (selon le F1 de validation)."""
    torch = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    device = get_device()
    size = INPUT_SIZE[name]
    model = build_dl_model(name, pretrained).to(device)
    pos_weight = torch.tensor([float((ytr == 0).sum()) / max(1.0, float((ytr == 1).sum()))],
                              dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def set_backbone(trainable: bool):
        if name == "mobilenetv2":
            for p in model.features.parameters():
                p.requires_grad = trainable

    set_backbone(False if name == "mobilenetv2" and pretrained else True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train_loss": [], "val_f1": [], "val_loss": []}
    best, bad = -1.0, 0
    out_path = Path(out_path)
    for ep in range(epochs):
        if name == "mobilenetv2" and pretrained and ep == freeze_epochs:     # dégel du backbone
            set_backbone(True)
            opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.1, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - ep))
        model.train()
        perm = np.random.permutation(len(Xtr))
        tot = 0.0
        t0 = time.time()
        for i in range(0, len(perm), batch_size):
            idx = np.sort(perm[i:i + batch_size])
            xb = _augment(_to_tensor(Xtr[idx], size, device))
            yb = torch.from_numpy(ytr[idx]).float().to(device).unsqueeze(1)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        pv = predict_proba_dl(model, Xva, size)
        yv = np.asarray(yva)
        vl = float(-np.mean(yv * np.log(pv + 1e-7) + (1 - yv) * np.log(1 - pv + 1e-7)))
        f1 = f1_at_half(yv, pv)
        hist["train_loss"].append(tot / len(perm)); hist["val_loss"].append(vl); hist["val_f1"].append(f1)
        print(f"[{name}] epoch {ep + 1}/{epochs}  loss={tot / len(perm):.4f}  val_loss={vl:.4f}  "
              f"val_F1={f1:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best, bad = f1, 0
            torch.save({"arch": name, "input_size": size, "state_dict": model.state_dict()}, out_path)
        else:
            bad += 1
            if bad >= patience:
                print("Arrêt anticipé."); break
    out_path.with_suffix(".history.json").write_text(json.dumps(hist), encoding="utf-8")
    return {"best_val_f1": best, "history": hist}


def load_dl_checkpoint(path: str | Path):
    torch = _torch()
    ck = torch.load(str(path), map_location="cpu")
    model = build_dl_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.eval().to(get_device()), ck["input_size"]
