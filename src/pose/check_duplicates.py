"""Confere se a mesma foto aparece em mais de um conjunto (treino, validação, teste).

Rodar: python -m src.pose.check_duplicates
"""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from PIL import Image

MOUNT, AP10K = Path("data/raw/mount-cattle"), Path("data/raw/ap-10k")
SETS = {
    "treino": ("data/processed/train.json", "data/raw"),
    "validação APTv2": ("data/processed/val-aptv2.json", "data/raw"),
    "validação": (MOUNT / "annotations/val-scene.json", MOUNT / "images"),
    "teste": (AP10K / "annotations/cow-test.json", AP10K / "data"),
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(path):
    """Bytes e dimensões sozinhos não provam nada (muitas fotos têm 1920x1080); os hashes, sim.

    O hash dos pixels pega a mesma foto salva de novo sem perda ou com outros metadados.
    """
    with Image.open(path) as image:
        size, pixels = image.size, image.convert("RGB").tobytes()
    return {"bytes": Path(path).stat().st_size, "dimensões": size, "hash do arquivo": file_hash(path),
            "hash dos pixels": hashlib.sha256(repr(size).encode() + pixels).hexdigest()}


def same_photos(a, b):
    """Pares (nome em a, nome em b) com o mesmo hash de arquivo ou de pixels."""
    pairs = set()
    for key in ("hash do arquivo", "hash dos pixels"):
        index = {}
        for name, prints in b.items():
            index.setdefault(prints[key], []).append(name)
        pairs |= {(name, other) for name, prints in a.items() for other in index.get(prints[key], [])}
    return sorted(pairs)


def load(annotations, image_dir):
    names = [i["file_name"] for i in json.loads(Path(annotations).read_text(encoding="utf-8"))["images"]]
    with ThreadPoolExecutor() as pool:
        return dict(zip(names, pool.map(lambda n: fingerprint(Path(image_dir) / n), names)))


if __name__ == "__main__":
    sets = {name: load(*paths) for name, paths in SETS.items()}
    for name, photos in sets.items():
        print(f"{name}: {len(photos)} fotos, {len({p['hash dos pixels'] for p in photos.values()})} diferentes")
    repeated = 0
    for a, b in combinations(sets, 2):
        pairs = same_photos(sets[a], sets[b])
        repeated += len(pairs)
        print(f"{a} x {b}: {len(pairs)} fotos iguais {pairs[:5] or ''}")
    sys.exit(repeated > 0)
