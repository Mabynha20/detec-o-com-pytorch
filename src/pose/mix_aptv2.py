"""Junta ao treino as vacas do APTv2 e do LivestockKeypoints, com cenas, raças e distâncias que o MOUNT-Cattle não tem.

Baixa só as vacas (1,3 GB de um zip de 27 GB do APTv2 e 130 MB do LivestockKeypoints), separa alguns vídeos inteiros
do APTv2 para validação e grava em data/processed: train.json (MOUNT-Cattle + APTv2 + LivestockKeypoints) e
val-aptv2.json, com as fotos relativas a data/raw.

Rodar, depois de fix_boxes: python -m src.pose.mix_aptv2
"""

import json
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from src.pose.ap10k_to_test import MAPPING, remap
from src.pose.yolo_to_coco import KEYPOINTS

ZIP = "datasets/DenisKochetov/APTv2/APTv2.zip"  # cópia do APTv2 oficial (Apache-2.0), que só está no OneDrive
VALIDATION = 0.15
# O MOUNT-Cattle marca estes pontos em outro lugar: meio do pescoço e garupa, em vez de base do pescoço e da cauda.
DIFFERENT = ("Neck", "Coccyx")

LIVESTOCK = "https://github.com/yww0411/Livestock-keypoint-detection.git"  # CC BY 4.0, Yiwei Wang et al.
LIVESTOCK_COMMIT = "d2fbc81e6181751f2e65eb6e393b10a9c7e16dfe"
# Ponto nosso -> ponto do LivestockKeypoints. Medido com o HRNet nas fotos deles: todos a menos de 3% do tamanho da
# caixa. Pescoço (7,6%) é marcado em outro lugar, e as raízes das pernas lá não têm lado; ficam de fora.
LIVESTOCK_POINTS = {
    "Right_front_knee": "fr1", "Right_front_hoof": "fr2", "Left_front_knee": "fl1", "Left_front_hoof": "fl2",
    "Coccyx": "body4",
    "Right_hind_knee": "br1", "Right_hind_hoof": "br2", "Left_hind_knee": "bl1", "Left_hind_hoof": "bl2",
}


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


def download_livestock(folder):
    """Só a pasta das vacas, na versão fixa, para o treino ser reproduzível."""
    if (folder / "LICENSE-DATA.txt").exists():
        return
    shutil.rmtree(folder, ignore_errors=True)  # download interrompido: começa de novo
    folder.mkdir(parents=True)
    for command in (["init", "-q"], ["remote", "add", "origin", LIVESTOCK], ["sparse-checkout", "set", "--no-cone", "/data_process/cattle/", "/LICENSE-DATA.txt"],
                    ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", LIVESTOCK_COMMIT], ["checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(folder), *command], check=True)


def load_livestock(root):
    """Vacas do LivestockKeypoints com os 16 pontos, nomes de foto relativos a root: [(foto, anotações)]."""
    result = []
    for group in ("A", "B", "C"):
        data = json.loads((root / group / "annotations/_annotations.coco.json").read_text(encoding="utf-8"))
        cattle = next(c for c in data["categories"] if c["name"] == "cattle")
        names = cattle["keypoints"]
        by_image = {}
        for a in data["annotations"]:
            if a["category_id"] != cattle["id"]:
                continue
            keypoints = []
            for ours in MAPPING:
                theirs = LIVESTOCK_POINTS.get(ours)
                keypoints += a["keypoints"][3 * names.index(theirs):3 * names.index(theirs) + 3] if theirs else [0, 0, 0]
            by_image.setdefault(a["image_id"], []).append({"bbox": a["bbox"], "keypoints": keypoints})
        result += [({**i, "file_name": f"{group}/images/{i['file_name']}"}, by_image[i["id"]])
                   for i in data["images"] if i["id"] in by_image]
    return result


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
    download_livestock(raw / "livestock-keypoints")
    livestock = load_livestock(raw / "livestock-keypoints/data_process/cattle")
    for name, images in (("train", prefixed(mount, "mount-cattle/images") + prefixed(train, "APTv2/data")
                          + prefixed(livestock, "livestock-keypoints/data_process/cattle")),
                         ("val-aptv2", prefixed(val, "APTv2/data"))):
        (out / f"{name}.json").write_text(json.dumps(coco(images)), encoding="utf-8")
    print(f"APTv2: {len(train)} fotos no treino e {len(val)} na validação, de vídeos diferentes")
    print(f"LivestockKeypoints: {len(livestock)} fotos no treino")
