"""Medidas do andar a partir dos pontos de cada quadro (etapa 2).

Uma sequência é um array (quadros, 16 pontos, 3) com x, y e visibilidade, na ordem do MOUNT-Cattle.
Ponto não visível vira NaN, e cada medida usa só os quadros em que seus pontos aparecem.

Rodar nos clipes do APTv2 (15 quadros em 3 s por vaca): python -m src.gait.features
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.pose.ap10k_to_test import MAPPING, remap

NAMES = list(MAPPING)
LEGS = [(side, leg) for leg in ("front", "hind") for side in ("Left", "Right")]


def xy(sequence):
    """Coordenadas (quadros, pontos, 2), com NaN nos pontos não visíveis."""
    sequence = np.asarray(sequence, dtype=float)
    return np.where(sequence[..., 2:] > 0, sequence[..., :2], np.nan)


def point(points, name):
    return points[:, NAMES.index(name)]


def angle(a, b, c):
    """Ângulo em b, em graus: θ = arccos(u·v / (‖u‖ ‖v‖)), com u = a − b e v = c − b."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def body_axis(points):
    """Meio das patas da frente e meio das de trás, em cada quadro."""
    front = np.nanmean([point(points, f"{s}_front_leg_root") for s in ("Left", "Right")], axis=0)
    hind = np.nanmean([point(points, f"{s}_hind_leg_root") for s in ("Left", "Right")], axis=0)
    return front, hind


def normalize(points):
    """Tira posição, tamanho e inclinação da câmera: centro no meio do corpo, corpo de comprimento 1 na horizontal,
    cabeça para a direita e y para cima. Assim dá para comparar vacas de tamanhos e distâncias diferentes."""
    front, hind = body_axis(points)
    axis = front - hind
    length = np.nanmedian(np.linalg.norm(axis, axis=-1))
    direction = np.nanmedian(axis / np.linalg.norm(axis, axis=-1, keepdims=True), axis=0)
    direction /= np.linalg.norm(direction)
    centered = (points - ((front + hind) / 2)[:, None]) / length
    if direction[0] < 0:  # vaca virada para a esquerda: espelha em vez de girar, para não ficar de cabeça para baixo
        centered[..., 0] *= -1
        direction[0] *= -1
    # Gira só a inclinação do corpo e inverte o y, que na imagem cresce para baixo.
    rotation = np.array([[direction[0], direction[1]], [direction[1], -direction[0]]])
    return np.einsum("ij,tkj->tki", rotation, centered)


def frame_features(sequence):
    """Medidas de cada quadro: ângulo de cada joelho, curvatura do dorso e altura da cabeça."""
    points = normalize(xy(sequence))
    result = {f"{s}_{leg}_knee": angle(point(points, f"{s}_{leg}_leg_root"), point(points, f"{s}_{leg}_knee"),
                                         point(points, f"{s}_{leg}_hoof")) for s, leg in LEGS}
    # Distância do dorso à reta pescoço–cauda, positiva quando o dorso sobe: dorso arqueado é sinal de claudicação.
    neck, spine, tail = point(points, "Neck"), point(points, "Spine"), point(points, "Coccyx")
    line = tail - neck
    # Com a cabeça à direita, a reta vai para a esquerda, e o produto vetorial é negativo com o dorso acima dela.
    result["back_curvature"] = -(line[:, 0] * (spine - neck)[:, 1] - line[:, 1] * (spine - neck)[:, 0]) / np.linalg.norm(line, axis=-1)
    result["head_height"] = point(points, "Head-top")[:, 1] - neck[:, 1]
    return result


def clip_features(sequence, min_frames=5):
    """Resumo de um clipe. A amplitude de um joelho é quanto ele dobra e estica; a assimetria compara os lados."""
    frames = frame_features(sequence)
    result = {}
    for s, leg in LEGS:
        values = frames[f"{s}_{leg}_knee"]
        enough = np.isfinite(values).sum() >= min_frames
        # Percentis 95 e 5, não máximo e mínimo: um quadro com o ponto errado não muda a amplitude.
        result[f"{s}_{leg}_knee_range"] = np.subtract(*np.nanpercentile(values, [95, 5])) if enough else np.nan
    for leg in ("front", "hind"):
        left, right = result[f"Left_{leg}_knee_range"], result[f"Right_{leg}_knee_range"]
        result[f"{leg}_asymmetry"] = abs(left - right) / ((left + right) / 2)
    for name, summary in (("back_curvature", np.nanmean), ("head_height", np.nanstd)):
        values = frames[name]
        result[f"{name}_{'mean' if summary is np.nanmean else 'std'}"] = summary(values) if np.isfinite(values).sum() >= min_frames else np.nan
    return result


def pca(poses, components=3):
    """PCA das poses normalizadas (N, pontos, 2): direções de maior variação e a fração da variância de cada uma.
    Ponto ausente é trocado pela média dele, que não acrescenta variância."""
    flat = poses.reshape(len(poses), -1)
    flat = flat[:, np.isfinite(flat).any(0)]
    flat = np.where(np.isfinite(flat), flat, np.nanmean(flat, axis=0))
    centered = flat - flat.mean(0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    explained = singular ** 2 / (singular ** 2).sum()
    return vectors[:components], explained[:components]


def aptv2_clips(annotations):
    """Sequências de cada vaca em cada clipe do APTv2: {(clipe, track_id): array (quadros, 16, 3)}."""
    clips = {}
    for path in sorted(Path(annotations).glob("*_annotations.json")):
        coco = json.loads(path.read_text(encoding="utf-8"))
        cow = next(c["id"] for c in coco["categories"] if c["name"] == "cow")
        images = {i["id"]: i["file_name"] for i in coco["images"]}
        for a in coco["annotations"]:
            if a["category_id"] == cow:
                folder, frame = images[a["image_id"]].rsplit("/", 1)
                clips.setdefault((folder, a["track_id"]), []).append((frame, remap(a["keypoints"])))
    return {key: np.array([k for _, k in sorted(frames)], dtype=float).reshape(len(frames), len(NAMES), 3)
            for key, frames in clips.items()}


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)  # média de quadros sem o ponto: vira NaN, que é o esperado
    annotations = sys.argv[1] if len(sys.argv) > 1 else "data/raw/APTv2/annotations"
    out = Path("data/processed/gait-aptv2.csv")
    clips = aptv2_clips(annotations)
    rows = [{"clipe": folder, "vaca": track, "quadros": len(seq), **clip_features(seq)} for (folder, track), seq in clips.items()]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} vacas em {len({r['clipe'] for r in rows})} clipes. Salvo em {out}")
    for name in rows[0]:
        if name not in ("clipe", "vaca", "quadros"):
            values = np.array([r[name] for r in rows], dtype=float)
            print(f"  {name}: mediana {np.nanmedian(values):.3f}, em {np.isfinite(values).sum()} vacas")
    with np.errstate(all="ignore"):
        poses = np.concatenate([normalize(xy(seq)) for seq in clips.values()])
    _, explained = pca(poses)
    print("PCA das poses: variância explicada pelos 3 primeiros componentes", np.round(explained, 3))
