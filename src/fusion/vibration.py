"""Analyse des vibrations : détection d'événements, descripteurs, et deux classifieurs
(descripteurs + LightGBM, et réseau convolutif 1D sur le signal brut)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import kurtosis

from .simulate import FS, WHEELBASE

BANDS = [(0.5, 3), (3, 8), (8, 15), (15, 25), (25, 45)]
WIN = int(1.2 * FS)  # fenêtre d'analyse autour d'un événement
_HP = butter(4, 5, btype="high", fs=FS, output="sos")
_LP = butter(4, [0.7, 3.5], btype="band", fs=FS, output="sos")


def _envelope(x: np.ndarray, n: int) -> np.ndarray:
    return np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same"))


def detect_events(accel: pd.DataFrame, k_hf: float = 3.0, k_lf: float = 7.0, min_gap: float = 1.0) -> pd.DataFrame:
    """Événements = dépassements de seuil adaptatif (médiane + k·MAD) de l'énergie
    haute fréquence (chocs : nids-de-poule, fissures, joints) ou basse fréquence
    (mouvements de caisse : ralentisseurs, affaissements)."""
    az = accel.az.to_numpy()
    hf = _envelope(sosfiltfilt(_HP, az), int(0.1 * FS))
    lf = _envelope(sosfiltfilt(_LP, az), int(0.4 * FS))
    events = []
    for env, k in ((hf, k_hf), (lf, k_lf)):
        med = np.median(env)
        thr = med + k * np.median(np.abs(env - med)) * 1.4826
        above = np.flatnonzero(env > thr)
        if len(above) == 0:
            continue
        groups = np.split(above, np.flatnonzero(np.diff(above) > min_gap * FS) + 1)
        events += [g[np.argmax(env[g])] for g in groups]
    events = np.sort(np.array(events, dtype=int))
    keep = [e for i, e in enumerate(events) if i == 0 or e - events[i - 1] > min_gap * FS]
    # Recaler chaque événement sur son premier impact (essieu avant) : début de la fenêtre.
    starts = [max(int(e - 0.3 * FS), 0) for e in keep]
    return pd.DataFrame({"i": keep, "i_start": starts, "t": accel.t.values[keep],
                         "vitesse": accel.vitesse.values[keep]})


def window(az: np.ndarray, i_start: int) -> np.ndarray:
    w = az[i_start:i_start + WIN]
    return np.pad(w, (0, WIN - len(w)))


def features(accel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    az = accel.az.to_numpy()
    rows = []
    for e in events.itertuples():
        w = window(az, e.i_start)
        f, pxx = welch(w, fs=FS, nperseg=64)
        band = {f"energie_{a}_{b}hz": float(pxx[(f >= a) & (f < b)].sum()) for a, b in BANDS}
        total = sum(band.values()) + 1e-9
        hp = sosfiltfilt(_HP, w)
        peaks = np.argsort(-np.abs(hp))[:2]
        rows.append({
            "pic": float(np.abs(w).max()), "rms": float(np.sqrt(np.mean(w ** 2))),
            "facteur_crete": float(np.abs(w).max() / (np.sqrt(np.mean(w ** 2)) + 1e-9)),
            "kurtosis": float(kurtosis(w)), "pic_hf": float(np.abs(hp).max()),
            "pic_sur_vitesse": float(np.abs(w).max() / e.vitesse), "vitesse": e.vitesse,
            # Deux impacts séparés de l'empattement / vitesse : signature d'un défaut ponctuel.
            "ecart_impacts_vs_empattement": float(abs(abs(peaks[0] - peaks[1]) / FS - WHEELBASE / e.vitesse)),
            **{k: v / total for k, v in band.items()},
        })
    return pd.DataFrame(rows)


def label_events(events: pd.DataFrame, accel: pd.DataFrame, defects: pd.DataFrame, tol_m: float = 6.0) -> pd.DataFrame:
    """Vérité terrain : défaut franchi le plus proche (en position vraie), sinon « aucun »."""
    s_ev = accel.s_vrai.values[events.i_start + int(0.3 * FS)]
    hit = defects[defects.sur_trajectoire].sort_values("s")
    j = np.clip(np.searchsorted(hit.s.values, s_ev), 1, len(hit) - 1)
    cand = np.where(np.abs(hit.s.values[j - 1] - s_ev) < np.abs(hit.s.values[j] - s_ev), j - 1, j)
    ok = np.abs(hit.s.values[cand] - s_ev) <= tol_m
    return pd.DataFrame({"defect_id": np.where(ok, hit.defect_id.values[cand], -1),
                         "type": np.where(ok, hit.type.values[cand], "aucun"),
                         "gravite": np.where(ok, hit.gravite.values[cand], 0)})


# ---------- Réseau convolutif 1D (PyTorch) ----------

def train_cnn(X: np.ndarray, speed: np.ndarray, y: np.ndarray, n_classes: int, epochs: int = 40, seed: int = 0):
    """CNN 1D sur la fenêtre brute (1,2 s) ; la vitesse est ajoutée avant la couche finale."""
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
            self.head = nn.Sequential(nn.Linear(33, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, n_classes))

        def forward(self, x, v):
            return self.head(torch.cat([self.conv(x).squeeze(-1), v], dim=1))

    scale = np.abs(X).max() + 1e-9
    xt = torch.tensor(X / scale, dtype=torch.float32).unsqueeze(1)
    vt = torch.tensor((speed / 16)[:, None], dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    counts = np.bincount(y, minlength=n_classes) + 1
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(yt), generator=gen).split(64):
            opt.zero_grad()
            loss_fn(net(xt[idx], vt[idx]), yt[idx]).backward()
            opt.step()

    def predict_proba(Xn: np.ndarray, sp: np.ndarray) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            logits = net(torch.tensor(Xn / scale, dtype=torch.float32).unsqueeze(1),
                         torch.tensor((sp / 16)[:, None], dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()

    return predict_proba


def sampling_report(accel: pd.DataFrame, fs: float = FS, tol: float = 0.5) -> dict[str, float]:
    """Contrôle de l'échantillonnage de l'accéléromètre avant la détection.

    Les seuils (MAD) et la fenêtre du CNN supposent une fréquence fixe `fs`. On estime
    la fréquence réelle (médiane des écarts entre échantillons) et on compte les
    échantillons perdus : un écart de plus de (1 + tol) / fs vaut round(écart x fs) - 1
    échantillons manquants. Renvoie la fréquence estimée, le nombre d'échantillons
    perdus et leur part par rapport au nombre attendu."""
    t = np.sort(accel["t"].to_numpy(dtype=float))
    if len(t) < 2:
        raise ValueError("au moins deux échantillons sont nécessaires")
    dt = np.diff(t)
    fs_est = 1.0 / float(np.median(dt))
    big = dt > (1 + tol) / fs
    lost = int(np.sum(np.round(dt[big] * fs) - 1))
    expected = int(round((t[-1] - t[0]) * fs)) + 1
    return {"fs_estimee": fs_est, "echantillons_perdus": lost, "part_perdue": lost / expected}
