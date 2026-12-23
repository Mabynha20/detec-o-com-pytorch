"""Classificação do andar: saudável ou manca (etapa 3), nos clipes de Çevik et al. (2026).

Dados: https://doi.org/10.5281/zenodo.24749537 (CC BY 4.0), em data/raw/lameness-cevik. Usamos o conjunto com fundo
preto, o único que diz de que vídeo cada clipe veio: os clipes de um vídeo ficam todos no treino ou todos no teste.

Rodar: python -m src.gait.lameness
"""

import csv
import io
import json
import sys
import warnings
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.gait.features import NAMES, clip_features, normalize, xy

# Nosso ponto -> ponto do DeepLabCut SuperAnimal-Quadruped. "thai" é a raiz da perna; o focinho faz o papel da cabeça.
CEVIK = {"Head-top": "nose", "Neck": "neck_base", "Spine": "back_middle", "Coccyx": "tail_base"}
CEVIK |= {f"{side.title()}_{leg}_{ours}": f"{dlc_leg}_{side}_{theirs}"
          for leg, dlc_leg in (("front", "front"), ("hind", "back"))
          for side in ("left", "right")
          for ours, theirs in (("leg_root", "thai"), ("knee", "knee"), ("hoof", "paw"))}
MIN_LIKELIHOOD = 0.5  # o mesmo limite do artigo
WINDOW, STRIDE = 64, 32  # janelas de ~2 s, como no artigo


def read_pose(text):
    """CSV do DeepLabCut -> sequência (quadros, 16, 3). Ponto não achado (x = y = −1) ou incerto fica invisível."""
    rows = list(csv.DictReader(io.StringIO(text)))
    sequence = np.zeros((len(rows), len(NAMES), 3))
    for t, row in enumerate(rows):
        for k, name in enumerate(NAMES):
            x, y, p = (float(row[f"{CEVIK[name]}_{c}"]) for c in ("x", "y", "likelihood"))
            sequence[t, k] = (x, y, 2 if p >= MIN_LIKELIHOOD and x >= 0 and y >= 0 else 0)
    return sequence


def load(root="data/raw/lameness-cevik"):
    """Clipes usados no artigo: [{clip_id, label (1 = manca), video, sequence}]."""
    root = Path(root)
    with open(root / "clips_black_background.csv", encoding="utf-8") as f:
        clips = [r for r in csv.DictReader(f) if r["included_in_analysis"] == "True"]
    with ZipFile(root / "pose_black_background.zip") as z:
        return [{"clip_id": c["clip_id"], "label": int(c["label_code"]), "video": c["source_video"],
                 "sequence": read_pose(z.read(f"black_background/{c['clip_id']}.csv").decode("utf-8"))} for c in clips]


def folds(clips, k=5, seed=0):
    """Validação cruzada em k partes, separando por vídeo e mantendo a proporção de mancas."""
    labels, videos = [c["label"] for c in clips], [c["video"] for c in clips]
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(clips)), labels, videos))


def report(labels, probability):
    labels, predicted = np.asarray(labels), np.asarray(probability) >= 0.5
    return {"acurácia": float((predicted == labels).mean()), "F1 (manca)": float(f1_score(labels, predicted)),
            "AUC": float(roc_auc_score(labels, probability)),
            "matriz (linhas: real saudável, manca)": confusion_matrix(labels, predicted).tolist()}


def logistic(clips, splits):
    """Linha de base: regressão logística nas medidas do andar de cada clipe."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # medida sem quadros suficientes vira NaN
        features = [clip_features(c["sequence"]) for c in clips]
    names = list(features[0])
    X = np.array([[f[n] for n in names] for f in features])
    y = np.array([c["label"] for c in clips])
    probability = np.zeros(len(clips))
    for train, test in splits:
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced"))
        model.fit(X[train], y[train])
        probability[test] = model.predict_proba(X[test])[:, 1]
    final = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced")).fit(X, y)
    weights = dict(zip(names, final[-1].coef_[0].round(3).tolist()))
    return probability, weights


def windows(sequence):
    """Pose normalizada e velocidade, em janelas de WINDOW quadros: (janelas, canais, WINDOW).
    Ponto ausente é preenchido pelo quadro vizinho, e um canal diz se ele foi visto."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pose = normalize(xy(sequence)).reshape(len(sequence), -1)
    seen = np.isfinite(pose[:, ::2])
    for j in range(pose.shape[1]):
        ok = np.isfinite(pose[:, j])
        pose[:, j] = np.interp(np.arange(len(pose)), np.flatnonzero(ok), pose[ok, j]) if ok.any() else 0
    channels = np.concatenate([pose, np.gradient(pose, axis=0), seen], 1).T.astype(np.float32)
    starts = range(0, max(len(sequence) - WINDOW, 0) + 1, STRIDE)
    return np.stack([channels[:, s:s + WINDOW] for s in starts if s + WINDOW <= len(sequence)] or [np.zeros((len(channels), WINDOW), np.float32)])


def cnn(channels):
    return nn.Sequential(
        nn.Conv1d(channels, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
        nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))


def conv1d(clips, splits, epochs=40, seed=0):
    """1D-CNN nas janelas de pose. A probabilidade do clipe é a média das janelas dele."""
    data = [windows(c["sequence"]) for c in clips]
    probability = np.zeros(len(clips))
    for train, test in splits:
        torch.manual_seed(seed)
        X = torch.from_numpy(np.concatenate([data[i] for i in train]))
        y = torch.tensor([float(clips[i]["label"]) for i in train for _ in range(len(data[i]))])
        mean, std = X.mean((0, 2), keepdim=True), X.std((0, 2), keepdim=True) + 1e-6
        model = cnn(X.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
        weight = (y == 0).sum() / (y == 1).sum()  # compensa ter menos mancas
        for _ in range(epochs):
            model.train()
            for batch in torch.randperm(len(X)).split(64):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model((X[batch] - mean) / std).squeeze(1), y[batch], pos_weight=weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            for i in test:
                probability[i] = torch.sigmoid(model((torch.from_numpy(data[i]) - mean) / std)).mean().item()
    return probability


if __name__ == "__main__":
    clips = load(*sys.argv[1:])
    labels = [c["label"] for c in clips]
    splits = folds(clips)
    print(f"{len(clips)} clipes ({sum(labels)} mancas) de {len({c['video'] for c in clips})} vídeos, em 5 partes por vídeo")
    result = {"sempre saudável": {"acurácia": 1 - np.mean(labels)}}
    probability, weights = logistic(clips, splits)
    result["regressão logística"] = {**report(labels, probability), "pesos": weights}
    result["1D-CNN"] = report(labels, conv1d(clips, splits))
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    Path("experiments").mkdir(exist_ok=True)
    Path("experiments/claudicacao-cevik.json").write_text(text, encoding="utf-8")
