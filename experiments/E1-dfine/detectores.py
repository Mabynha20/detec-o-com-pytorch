"""Compara detectores prontos nas fotos com vaca do COCO val2017. Foi assim que o D-FINE foi escolhido, sem usar o teste.

Antes: extrair instances_val2017.json (de annotations_trainval2017.zip, no site do COCO) em data/raw/coco/.
Rodar: python -m experiments.E1-dfine.detectores   (sem GPU, cerca de 5 minutos por detector)
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou

ROOT = Path("data/raw/coco")
MIN_AREA = 96 ** 2
MODELS = {"dfine": ("ustc-community/dfine-xlarge-obj2coco", "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d"),
          "rtdetr": ("PekingU/rtdetr_v2_r101vd", "2c5dbbd2d4d8c8814827a3b42737ba1afce3cf2a"), "frcnn": None}


def load():
    raw = json.loads((ROOT / "instances_val2017.json").read_text(encoding="utf-8"))
    cow = next(c["id"] for c in raw["categories"] if c["name"] == "cow")
    anns = {}
    for a in raw["annotations"]:
        if a["category_id"] == cow:
            anns.setdefault(a["image_id"], []).append(a)
    images = [i for i in raw["images"] if i["id"] in anns]
    (ROOT / "img").mkdir(exist_ok=True)
    for i in images:
        path = ROOT / "img" / i["file_name"]
        if not path.exists():
            url = "https://s3.amazonaws.com/images.cocodataset.org/val2017/" + i["file_name"]
            path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return [(ROOT / "img" / i["file_name"], anns[i["id"]]) for i in images]


@torch.no_grad()
def run(name, paths):
    if MODELS[name] is None:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        from torchvision.transforms.functional import to_tensor
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model, cow = fasterrcnn_resnet50_fpn_v2(weights=weights).eval(), weights.meta["categories"].index("cow")
        results = (model([to_tensor(Image.open(p).convert("RGB"))])[0] for p in paths)
        return [{k: r[k][r["labels"] == cow] for k in ("boxes", "scores")} for r in results]
    from src.pose import detect
    detect.MODEL, detect.REVISION = MODELS[name]
    return detect.detect(paths)


def boxes(anns):
    b = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32).view(-1, 4)
    b[:, 2:] += b[:, :2]
    return b


def ap50(photos, detections):
    """AP50 das vacas com MIN_AREA ou mais. Vacas menores e grupos não contam a favor nem contra."""
    found, total = [], 0
    for (_, anns), d in zip(photos, detections):
        big = [a for a in anns if not a["iscrowd"] and a["bbox"][2] * a["bbox"][3] >= MIN_AREA]
        cows, ignored = boxes(big), boxes([a for a in anns if a not in big])
        total += len(cows)
        free = torch.ones(len(cows), dtype=torch.bool)
        for k in d["scores"].argsort(descending=True):
            box = d["boxes"][k]
            area = ((box[2] - box[0]) * (box[3] - box[1])).item()
            iou, best = (box_iou(box[None], cows)[0] * free).max(0) if len(cows) else (torch.tensor(0.), 0)
            if iou >= 0.5:
                free[best] = False
                found.append((d["scores"][k].item(), True))
                continue
            inside = (torch.min(box[2:], ignored[:, 2:]) - torch.max(box[:2], ignored[:, :2])).clamp(min=0).prod(1) / area
            if area >= MIN_AREA and not (inside >= 0.5).any():
                found.append((d["scores"][k].item(), False))
    hits = np.array([h for _, h in sorted(found, reverse=True)])
    precision = hits.cumsum() / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return precision[hits].sum() / total, total


if __name__ == "__main__":
    photos = load()
    for name in MODELS:
        cache = ROOT / f"{name}.pt"
        if not cache.exists():
            torch.save(run(name, [p for p, _ in photos]), cache)
        ap, total = ap50(photos, torch.load(cache))
        print(f"{name}: AP50 {ap:.3f} em {total} vacas de {len(photos)} fotos")
