"""Junta ao treino as vacas do APTv2, com cenas, raças e distâncias que o MOUNT-Cattle não tem.

Baixa só as vacas (1,3 GB de um zip de 27 GB), separa alguns vídeos inteiros para validação e grava em data/processed:
train.json (MOUNT-Cattle + APTv2) e val-aptv2.json, com as fotos relativas a data/raw.

Rodar, depois de fix_boxes: python -m src.pose.mix_aptv2
"""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from src.pose.ap10k_to_test import MAPPING, remap
from src.pose.yolo_to_coco import KEYPOINTS

ZIP = "datasets/DenisKochetov/APTv2/APTv2.zip"  # cópia do APTv2 oficial (Apache-2.0), que só está no OneDrive
VALIDATION = 0.15
# O MOUNT-Cattle marca estes pontos em outro lugar: meio do pescoço e garupa, em vez de base do pescoço e da cauda.
DIFFERENT = ("Neck", "Coccyx")


def download(root):
    """Baixa as vacas e as anotações. Se cair no meio, rodar de novo continua de onde parou."""
    from huggingface_hub import HfFileSystem

    def open_zip():
        return ZipFile(HfFileSystem().open(ZIP, "rb", block_size=2 ** 23))

    with open_zip() as z:
        files = [i for i in z.infolist() if "/28cow/" in i.filename and i.filename.endswith(".jpg")
                 or i.filename in {f"APTv2/annotations/{s}_annotations.json" for s in ("train", "val", "test")}]

    def fetch(part):
        with open_zip() as z:
            for info in part:
                path = root / info.filename
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    partial = path.with_suffix(".tmp")
                    partial.write_bytes(z.read(info))
                    partial.replace(path)

    size = -(-len(files) // 6)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [files[i:i + size] for i in range(0, len(files), size)]))


def load(annotations):
    """Vacas do APTv2 com os 16 pontos do MOUNT-Cattle: [(foto, anotações)]."""
    result = []
    for split in ("train", "val", "test"):
        coco = json.loads((annotations / f"{split}_annotations.json").read_text(encoding="utf-8"))
        cow = next(c for c in coco["categories"] if c["name"] == "cow")
        if cow["keypoints"] != KEYPOINTS:
            raise ValueError(f"Pontos diferentes dos do AP-10K: {cow['keypoints']}")
        by_image = {}
        for a in coco["annotations"]:
            if a["category_id"] == cow["id"]:
                by_image.setdefault(a["image_id"], []).append({"bbox": a["bbox"], "keypoints": remap(a["keypoints"])})
        result += [(i, by_image[i["id"]]) for i in coco["images"] if i["id"] in by_image]
    return result


def split(images, seed=0, largest=75):
    """Separa vídeos inteiros. Os muito longos ficam no treino, para a validação ter várias cenas."""
    videos = {}
    for item in images:
        videos.setdefault(item[0]["file_name"].split("/")[2].split("_")[0], []).append(item)
    train, val = [], []
    for name in random.Random(seed).sample(sorted(videos), len(videos)):
        small = len(videos[name]) <= largest and len(val) < VALIDATION * len(images)
        (val if small else train).extend(videos[name])
    return train, val


def coco(images):
    """Renumera fotos e anotações, que vêm de datasets diferentes."""
    annotations = [{**a, "image_id": n, "category_id": 1, "iscrowd": 0} for n, (_, anns) in enumerate(images, 1) for a in anns]
    return {"images": [{**i, "id": n} for n, (i, _) in enumerate(images, 1)],
            "annotations": [{**a, "id": n} for n, a in enumerate(annotations, 1)],
            "categories": [{"id": 1, "name": "cow", "keypoints": list(MAPPING)}]}


def load_mount(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["categories"][0]["keypoints"] != list(MAPPING):
        raise ValueError(f"{path} está com outros pontos")
    by_image = {i["id"]: [] for i in data["images"]}
    for a in data["annotations"]:
        keypoints = list(a["keypoints"])
        if not any(keypoints[2::3]):  # o fix_boxes não tem como corrigir a caixa destas
            continue
        for name in DIFFERENT:
            j = 3 * list(MAPPING).index(name)
            keypoints[j:j + 3] = [0, 0, 0]
        by_image[a["image_id"]].append({"bbox": a["bbox"], "keypoints": keypoints})
    return [(i, by_image[i["id"]]) for i in data["images"]]


def prefixed(images, folder):
    return [({**i, "file_name": f"{folder}/{i['file_name']}"}, anns) for i, anns in images]


if __name__ == "__main__":
    raw, out = Path("data/raw"), Path("data/processed")
    download(raw)
    train, val = split(load(raw / "APTv2/annotations"))
    mount = load_mount(raw / "mount-cattle/annotations/train-scene.json")
    for name, images in (("train", prefixed(mount, "mount-cattle/images") + prefixed(train, "APTv2/data")),
                         ("val-aptv2", prefixed(val, "APTv2/data"))):
        (out / f"{name}.json").write_text(json.dumps(coco(images)), encoding="utf-8")
    print(f"APTv2: {len(train)} fotos no treino e {len(val)} na validação, de vídeos diferentes")
