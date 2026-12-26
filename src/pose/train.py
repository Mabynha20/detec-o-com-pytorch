"""Ajusta o Keypoint R-CNN (pré-treinado em pessoas, COCO) para vacas.

Rodar: python -m src.pose.train --out experiments/E1-real
Se for interrompido, o mesmo comando continua da última época completa.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection import KeypointRCNN, KeypointRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor

from src.pose.check_duplicates import file_hash
from src.pose.dataset import CowPose, collate


def build_model(num_keypoints, pretrained=True, **kwargs):
    model = KeypointRCNN(resnet_fpn_backbone(backbone_name="resnet50", weights=None), num_classes=2, num_keypoints=17, **kwargs)
    if pretrained:
        model.load_state_dict(KeypointRCNN_ResNet50_FPN_Weights.DEFAULT.get_state_dict(progress=True))
    # As últimas camadas sabem achar pessoas e os 17 pontos delas: recomeçam do zero para vacas.
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 2)
    heads.keypoint_predictor = KeypointRCNNPredictor(heads.keypoint_predictor.kps_score_lowres.in_channels, num_keypoints)
    return model


def mirrored(names):
    """Nome de cada ponto no espelho: o lado esquerdo do animal vira o direito."""
    swap = {"Left": "Right", "Right": "Left"}
    return ["_".join(swap.get(part, part) for part in name.split("_")) for name in names]


def flip(image, target, names):
    """Espelha a imagem. O lado esquerdo do animal vira o direito, então os pontos trocam de lugar."""
    width = image.shape[-1]
    boxes, keypoints = target["boxes"].clone(), target["keypoints"][:, [names.index(n) for n in mirrored(names)]]
    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    keypoints[..., 0] = width - keypoints[..., 0]
    return image.flip(-1), {**target, "boxes": boxes, "keypoints": keypoints}


def train(model, dataset, out, epochs=10, batch_size=4, lr=0.005, workers=2, seed=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(dataset, batch_size, shuffle=True, num_workers=workers, collate_fn=collate)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr, momentum=0.9, weight_decay=1e-4)
    # Aquecimento nos primeiros 500 passos e lr 10x menor nos últimos 30% do treino.
    total = epochs * len(loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1, (step + 1) / 500) * (0.1 if step >= 0.7 * total else 1))

    checkpoint, start = out / "last.pt", 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        if state["epochs"] != epochs:
            raise ValueError(f"{checkpoint} é de um treino de {state['epochs']} épocas. Use outra pasta em --out.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        start = state["epoch"]
        print(f"Continuando depois da época {start}")

    # Vai no checkpoint para o evaluate.py recusar fotos usadas no treino.
    hashes = [file_hash(dataset.image_dir / i["file_name"]) for i in dataset.images]
    model.train()
    for epoch in range(start, epochs):
        torch.manual_seed(seed + epoch)  # cada época é reproduzível, mesmo depois de continuar
        total_loss = 0
        for step, (images, targets) in enumerate(loader, 1):
            batch = [flip(i, t, dataset.keypoints) if torch.rand(1) < 0.5 else (i, t) for i, t in zip(images, targets)]
            images = [i.to(device) for i, _ in batch]
            targets = [{k: t[k].to(device) for k in ("boxes", "labels", "keypoints")} for _, t in batch]
            loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Loss {loss.item()} na época {epoch + 1}, passo {step}. Tente um --lr menor.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total_loss += loss.item()
            if step % 50 == 0:
                print(f"época {epoch + 1}/{epochs}, passo {step}/{len(loader)}, loss {total_loss / step:.3f}", flush=True)
        print(f"época {epoch + 1}/{epochs} completa, loss média {total_loss / len(loader):.3f}", flush=True)
        # Grava em outro arquivo e troca no fim: uma queda no meio não estraga o último checkpoint.
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "epoch": epoch + 1, "epochs": epochs, "keypoints": dataset.keypoints,
                    "image_hashes": hashes}, out / "tmp.pt")
        (out / "tmp.pt").replace(checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--annotations", default="data/processed/train.json")
    parser.add_argument("--images", default="data/raw")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dataset = CowPose(args.annotations, args.images, without_points=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, "config.json").write_text(json.dumps(
        {**vars(args), "torch": torch.__version__, "torchvision": torchvision.__version__}, indent=2))
    train(build_model(len(dataset.keypoints)), dataset, args.out, args.epochs, args.batch_size, args.lr, seed=args.seed)
