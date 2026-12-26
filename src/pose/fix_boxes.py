"""Refaz as caixas do MOUNT-Cattle para cobrirem a vaca inteira.

As originais são só os pontos anotados, com folga de 25 pixels ou nenhuma: cortam focinho, orelhas e corpo, e o modelo
aprende a achar um pedaço da vaca. Aqui a caixa vem de um detector treinado no COCO, casada com os pontos de cada vaca.

Rodar, depois de split_by_scene: python -m src.pose.fix_boxes
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.ops import box_iou
from torchvision.transforms.functional import to_tensor


def points_box(ann):
    """Menor caixa (xyxy) com todos os pontos visíveis."""
    points = torch.tensor(ann["keypoints"], dtype=torch.float32).view(-1, 3)
    points = points[points[:, 2] > 0, :2]
    return torch.cat([points.amin(0), points.amax(0)])


def match(points, detected):
    """Para cada vaca, a posição da detecção dela, ou None. Cada detecção serve a uma vaca só."""
    result = [None] * len(points)
    if not len(points) or not len(detected):
        return result
    iou = box_iou(points, detected)
    overlap = torch.minimum(points[:, None, 2:], detected[:, 2:]) - torch.maximum(points[:, None, :2], detected[:, :2])
    inside = overlap.clamp(0).prod(2) / (points[:, 2:] - points[:, :2]).prod(1).clamp(1)[:, None]
    iou[inside < 0.8] = 0  # a vaca detectada tem de conter os pontos
    while iou.max() > 0:
        i, j = divmod(iou.argmax().item(), iou.shape[1])
        result[i] = j
        iou[i], iou[:, j] = 0, 0
    return result


@torch.no_grad()
def detect(images):
    """Caixas de vaca de cada imagem."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to(device)
    cow = weights.meta["categories"].index("cow")
    for path in images:
        output = model([to_tensor(Image.open(path).convert("RGB")).to(device)])[0]
        yield output["boxes"][(output["labels"] == cow) & (output["scores"] >= 0.5)].cpu()


def fix(coco, detections):
    """Troca o bbox de cada vaca. Quem não foi detectada recebe a folga mediana das detectadas. Devolve quantas foram."""
    sizes = {i["id"]: (i["width"], i["height"]) for i in coco["images"]}
    by_image = {}
    for ann in coco["annotations"]:
        if any(ann["keypoints"][2::3]):  # sem pontos visíveis, o CowPose ignora
            by_image.setdefault(ann["image_id"], []).append(ann)
    found, missing, margins = [], [], []
    for image, detected in zip(coco["images"], detections, strict=True):
        anns = by_image.get(image["id"], [])
        if not anns:
            continue
        points = torch.stack([points_box(a) for a in anns])
        for ann, box, j in zip(anns, points, match(points, detected)):
            if j is None:
                missing.append((ann, box))
                continue
            whole = torch.cat([torch.minimum(box[:2], detected[j, :2]), torch.maximum(box[2:], detected[j, 2:])])
            found.append((ann, whole))
            margins.append((whole - box).abs() / (box[2:] - box[:2]).max().clamp(1))
    if not found:
        raise ValueError("O detector não encontrou nenhuma vaca")
    margin = torch.stack(margins).median(0).values * torch.tensor([-1, -1, 1, 1])
    for ann, box in found + [(a, b + margin * (b[2:] - b[:2]).max()) for a, b in missing]:
        width, height = sizes[ann["image_id"]]
        x1, y1, x2, y2 = torch.minimum(box.clamp(0), torch.tensor([width, height, width, height])).tolist()
        ann["bbox"] = [x1, y1, x2 - x1, y2 - y1]
    return len(found), len(missing)


if __name__ == "__main__":
    root = Path(*(sys.argv[1:] or ["data/raw/mount-cattle"]))
    for name in ("train-scene", "val-scene"):
        path = root / "annotations" / f"{name}.json"
        coco = json.loads(path.read_text(encoding="utf-8"))
        found, missing = fix(coco, detect(root / "images" / i["file_name"] for i in coco["images"]))
        path.write_text(json.dumps(coco), encoding="utf-8")
        print(f"{name}: {found} caixas do detector, {missing} com a folga mediana", flush=True)
