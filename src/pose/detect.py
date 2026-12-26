"""Acha as vacas com um detector pronto (D-FINE, licença Apache 2.0, pré-treinado no Objects365 e no COCO).

Rodar: python -m src.pose.detect experiments/predicoes-cow-test.pt
Depois: python -m src.pose.topdown evaluate experiments/E1-hrnet-lk/last.pt --detections experiments/predicoes-cow-test.pt
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from src.pose.dataset import CowPose

MODEL, REVISION = "ustc-community/dfine-xlarge-obj2coco", "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d"


def only(result, label):
    """Caixas (x0, y0, x1, y1) e scores de uma classe só, no formato que o topdown.py lê."""
    keep = result["labels"] == label
    return {"boxes": result["boxes"][keep].float().cpu(), "scores": result["scores"][keep].float().cpu()}


@torch.no_grad()
def detect(paths, min_score=0.05):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForObjectDetection.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    cow = next(i for i, name in model.config.id2label.items() if name == "cow")
    detections = []
    for n, path in enumerate(paths, 1):
        image = Image.open(path).convert("RGB")
        output = model(**processor(images=image, return_tensors="pt").to(device))
        result = processor.post_process_object_detection(output, threshold=min_score, target_sizes=[(image.height, image.width)])[0]
        detections.append(only(result, cow))
        if n % 50 == 0:
            print(f"{n}/{len(paths)} imagens", flush=True)
    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--annotations", default="data/raw/ap-10k/annotations/cow-test.json")
    parser.add_argument("--images", default="data/raw/ap-10k/data")
    args = parser.parse_args()
    dataset = CowPose(args.annotations, args.images)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(detect([dataset.image_dir / i["file_name"] for i in dataset.images]), args.out)
    print("Salvo em", args.out)
