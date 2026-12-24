"""Classifieur « Deep Learning » actif (PyTorch) : Small CNN.

Produit UN logit par vignette : sigmoid(logit) = P(place occupée).
MobileNetV2 est archivé dans `parking/archive_models.py` pour reproductibilité.
L'import de torch est paresseux pour que le reste du projet fonctionne sans PyTorch.
"""
from __future__ import annotations

import gc
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

DL_MODELS = ["small_cnn"]
INPUT_SIZE = {"small_cnn": 64}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _torch():
    import torch  # noqa: WPS433
    return torch


def build_dl_model(name: str = "small_cnn", pretrained: bool = False):
    torch = _torch()
    nn = torch.nn
    if name == "small_cnn":
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        return nn.Sequential(
            block(3, 16),
            block(16, 32),
            block(32, 64),
            block(64, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
    raise ValueError(f"Modèle DL inconnu ou archivé : {name}")


def _to_tensor(x_uint8: np.ndarray, size: int, device):
    """(N,S,S,3) uint8 -> tenseur normalisé (N,3,size,size)."""
    torch = _torch()
    F = torch.nn.functional
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(device).permute(0, 3, 1, 2).float()
    x.mul_(1.0 / 255.0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    x.sub_(mean).div_(std)
    return x


def _augment(x):
    """Augmentation légère par lot : miroir horizontal, luminosité/contraste, translation."""
    torch = _torch()
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.8
    c = 1.0 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    x = x * c + b
    pad = max(1, x.shape[-1] // 16)
    xp = torch.nn.functional.pad(x, (pad,) * 4, mode="replicate")
    dx, dy = np.random.randint(0, 2 * pad + 1, size=2)
    return xp[:, :, dy:dy + x.shape[-2], dx:dx + x.shape[-1]]


@lru_cache(maxsize=1)
def get_device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_proba_dl(model, patches: np.ndarray, input_size: int, batch_size: int = 128) -> np.ndarray:
    """Inférence par petits lots (économe en RAM CPU)."""
    if len(patches) == 0:
        return np.zeros(0, np.float32)
    torch = _torch()
    device = get_device()
    model.eval().to(device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(patches), batch_size):
            xb = _to_tensor(patches[i:i + batch_size], input_size, device)
            out.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32, copy=False)


def f1_at_half(y: np.ndarray, p: np.ndarray) -> float:
    pred = p >= 0.5
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return 2 * tp / max(1, 2 * tp + fp + fn)


def train_dl(
    name: str,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    out_path: str | Path,
    epochs: int = 10,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    lr: float = 1e-3,
    pretrained: bool = False,
    patience: int = 4,
    seed: int = 42,
    num_threads: int | None = None,
) -> dict:
    """Entraîne Small CNN (CPU/8 GB RAM) et sauvegarde le meilleur checkpoint (F1 validation)."""
    torch = _torch()
    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = get_device()
    size = INPUT_SIZE[name]
    model = build_dl_model(name, pretrained=pretrained).to(device)
    n_neg = float((ytr == 0).sum())
    n_pos = max(1.0, float((ytr == 1).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    hist = {"train_loss": [], "val_f1": [], "val_loss": [], "val_acc": [], "epoch_seconds": []}
    best_f1, best_epoch, bad = -1.0, -1, 0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yv = np.asarray(yva, dtype=np.int64)

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(Xtr))
        tot = 0.0
        t0 = time.perf_counter()
        for i in range(0, len(perm), batch_size):
            idx = np.sort(perm[i:i + batch_size])
            xb = _augment(_to_tensor(Xtr[idx], size, device))
            yb = torch.from_numpy(ytr[idx]).float().to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()

        pv = predict_proba_dl(model, Xva, size, batch_size=eval_batch_size)
        pv_clip = np.clip(pv, 1e-7, 1.0 - 1e-7)
        vl = float(-np.mean(yv * np.log(pv_clip) + (1 - yv) * np.log(1.0 - pv_clip)))
        f1 = f1_at_half(yv, pv)
        acc = float(((pv >= 0.5).astype(int) == yv).mean())
        ep_s = time.perf_counter() - t0
        tr_loss = tot / len(perm)

        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(vl)
        hist["val_f1"].append(f1)
        hist["val_acc"].append(acc)
        hist["epoch_seconds"].append(round(ep_s, 2))
        print(
            f"[{name}] epoch {ep + 1:2d}/{epochs}  loss={tr_loss:.4f}  val_loss={vl:.4f}  "
            f"val_acc={acc:.4f}  val_F1={f1:.4f}  ({ep_s:.1f}s)",
            flush=True,
        )
        if f1 > best_f1:
            best_f1, best_epoch, bad = f1, ep + 1, 0
            torch.save(
                {"arch": name, "input_size": size, "state_dict": model.state_dict()},
                out_path,
            )
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] Arrêt anticipé (patience={patience}).", flush=True)
                break
        gc.collect()

    out_path.with_suffix(".history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    return {"best_val_f1": best_f1, "best_epoch": best_epoch, "history": hist}


def load_dl_checkpoint(path: str | Path):
    torch = _torch()
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    model = build_dl_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.eval().to(get_device()), int(ck["input_size"])
