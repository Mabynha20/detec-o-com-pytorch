"""Refaz a divisão do MOUNT-Cattle sem repetir cenas entre treino e validação.

A divisão original espalha quadros do mesmo vídeo entre treino, validação e teste. Aqui as três partes são juntadas,
as imagens parecidas viram grupos, e cada grupo vai inteiro para um lado só.

Rodar: python -m src.pose.split_by_scene
"""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# Em 256 bits. Até ~72 ainda apareceu a mesma vaca na mesma cena; pares ao acaso ficam perto de 127.
# shortcut: compara só a aparência, trocar pelo id do vídeo ou do animal se os autores publicarem.
MAX_DISTANCE = 80
VALIDATION = 0.1


def signature(path):
    """dHash de 256 bits, com valores -1 e 1: onde a imagem clareia ou escurece da esquerda para a direita."""
    pixels = np.asarray(Image.open(path).convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.where(pixels[:, 1:] > pixels[:, :-1], 1, -1).astype(np.float32)


def distances(a, b):
    """Bits diferentes entre cada par, ficando com o menor entre a imagem normal e a espelhada."""
    mirrored = -b[:, :, ::-1]
    flat = a.reshape(len(a), -1)
    return (flat.shape[1] - np.maximum(flat @ b.reshape(len(b), -1).T, flat @ mirrored.reshape(len(b), -1).T)) / 2


def group(near):
    """Componentes conexos: se A parece B e B parece C, os três ficam juntos."""
    pending, groups = set(range(len(near))), []
    while pending:
        stack, members = [pending.pop()], []
        while stack:
            i = stack.pop()
            members.append(i)
            found = pending.intersection(np.flatnonzero(near[i]).tolist())
            pending -= found
            stack += found
        groups.append(sorted(members))
    return sorted(groups)


def split(root, seed=0, largest=21):
    root = Path(root)
    parts = [json.loads((root / "annotations" / f"{s}.json").read_text(encoding="utf-8")) for s in ("train", "val", "test")]
    images = [i for p in parts for i in p["images"]]
    annotations = [{**a, "id": n} for n, a in enumerate((a for p in parts for a in p["annotations"]), 1)]
    with ThreadPoolExecutor() as pool:
        signatures = np.stack(list(pool.map(lambda i: signature(root / "images" / i["file_name"]), images)))
    distance = distances(signatures, signatures)
    groups = group(distance <= MAX_DISTANCE)

    # Grupos grandes ficam no treino, para a validação ter muitas cenas em vez de muitos quadros de poucas.
    target, validation = VALIDATION * len(images), []
    for members in random.Random(seed).sample(groups, len(groups)):
        if len(members) <= largest and len(validation) < target:
            validation += members
    inside = np.zeros(len(images), dtype=bool)
    inside[validation] = True
    for name, mask in (("train", ~inside), ("val", inside)):
        kept = [image for image, keep in zip(images, mask) if keep]
        ids = {i["id"] for i in kept}
        (root / "annotations" / f"{name}-scene.json").write_text(json.dumps({
            "images": kept, "annotations": [a for a in annotations if a["image_id"] in ids],
            "categories": parts[0]["categories"]}), encoding="utf-8")
    nearest = distance[inside][:, ~inside].min()
    print(f"{len(groups)} grupos, o maior com {max(map(len, groups))} imagens")
    print(f"treino: {(~inside).sum()} imagens, validação: {inside.sum()} imagens, menor distância entre elas: {nearest:.0f}")


if __name__ == "__main__":
    split(*(sys.argv[1:] or ["data/raw/mount-cattle"]))
