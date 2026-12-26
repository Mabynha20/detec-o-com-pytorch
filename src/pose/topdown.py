"""Pose em duas etapas: o Keypoint R-CNN acha as vacas e um HRNet marca os pontos em cada vaca recortada.

O Keypoint R-CNN marca os pontos num mapa de 56x56 da vaca inteira; o HRNet usa 64x64 de um recorte de 256x256,
com mais camadas em alta resolução. É o tipo de modelo do artigo do AP-10K.

Treinar:  python -m src.pose.topdown train --out experiments/E1-hrnet
Avaliar:  python -m src.pose.topdown evaluate experiments/E1-hrnet/last.pt --detections predicoes-cow-test.pt
          (as detecções vêm do evaluate.py do Keypoint R-CNN; as anotações e imagens são as mesmas dele)
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.pose.check_duplicates import file_hash
from src.pose.dataset import CowPose
from src.pose.evaluate import check_unseen, evaluate
from src.pose.train import mirrored

SIZE, STRIDE, SIGMA = 256, 4, 2
MARGIN = 1.25  # o recorte tem 25% a mais que a caixa, para não cortar casco nem cauda
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def crop_matrix(box, scale=1.0, angle=0.0, shift=(0.0, 0.0)):
    """Matriz afim da imagem para o recorte quadrado de SIZE pixels, centrado na caixa (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * MARGIN * scale
    cx, cy = (x0 + x1) / 2 + shift[0] * side, (y0 + y1) / 2 + shift[1] * side
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, SIZE / side)
    matrix[:, 2] += (SIZE / 2 - cx, SIZE / 2 - cy)
    return matrix


def warp(image, matrix):
    crop = cv2.warpAffine(image, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    return torch.from_numpy(((crop / 255 - MEAN) / STD).transpose(2, 0, 1)).float()


def to_crop(points, matrix):
    return points @ matrix[:, :2].T + matrix[:, 2]


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


class Crops(Dataset):
    """Uma vaca recortada por item, com mapas de calor como alvo. Em treino, aumenta os dados como no HRNet."""

    def __init__(self, dataset, train=True):
        self.dataset, self.train = dataset, train
        self.items = [(i["file_name"], a) for i in dataset.images for a in dataset.anns[i["id"]] if any(a["keypoints"][2::3])]
        self.flip = [dataset.keypoints.index(n) for n in mirrored(dataset.keypoints)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        file_name, ann = self.items[index]
        x, y, w, h = ann["bbox"]
        points = np.array(ann["keypoints"], dtype=np.float64).reshape(-1, 3)
        scale, angle, shift, flip = 1.0, 0.0, (0.0, 0.0), False
        if self.train:
            r = np.random.default_rng()
            scale = r.uniform(0.7, 1.3)
            angle = r.uniform(-30, 30) if r.random() < 0.6 else 0.0
            shift = tuple(r.uniform(-0.05, 0.05, 2))  # as caixas do detector não são perfeitas
            flip = r.random() < 0.5
        matrix = crop_matrix((x, y, x + w, y + h), scale, angle, shift)
        image = warp(read(self.dataset.image_dir / file_name), matrix)
        xy = to_crop(points[:, :2], matrix)
        visible = points[:, 2] > 0
        if flip:
            image, xy, visible = image.flip(-1), xy[self.flip], visible[self.flip]
            xy[:, 0] = SIZE - 1 - xy[:, 0]
        heat, weight = heatmaps(xy / STRIDE, visible)
        return image, heat, weight


def heatmaps(points, visible, size=SIZE // STRIDE):
    grid = np.arange(size)
    heat = np.exp(-((grid[None, None, :] - points[:, None, None, 0]) ** 2 + (grid[None, :, None] - points[:, None, None, 1]) ** 2)
                  / (2 * SIGMA ** 2))
    weight = visible & (points >= 0).all(1) & (points <= size - 1).all(1)
    return torch.from_numpy(heat).float(), torch.from_numpy(weight).float()


def decode(heat):
    """Posição do máximo de cada mapa, com o ajuste de 1/4 de pixel do HRNet. Devolve (K, 2) e a confiança (K,)."""
    k, size, _ = heat.shape
    flat = heat.reshape(k, -1)
    confidence, index = flat.max(1)
    x, y = (index % size).float(), (index // size).float()
    for i in range(k):
        xi, yi = int(x[i]), int(y[i])
        if 0 < xi < size - 1:
            x[i] += 0.25 * torch.sign(heat[i, yi, xi + 1] - heat[i, yi, xi - 1])
        if 0 < yi < size - 1:
            y[i] += 0.25 * torch.sign(heat[i, yi + 1, xi] - heat[i, yi - 1, xi])
    return torch.stack([x, y], 1) * STRIDE, confidence


class PoseNet(nn.Module):
    def __init__(self, num_keypoints, pretrained=True):
        super().__init__()
        # Saída de resolução 1/4 do HRNet-W32 (pré-treinado no ImageNet), que já junta as resoluções menores.
        self.backbone = timm.create_model("hrnet_w32", pretrained=pretrained, features_only=True, out_indices=(1,))
        self.head = nn.Conv2d(self.backbone.feature_info.channels()[0], num_keypoints, 1)

    def forward(self, x):
        return self.head(self.backbone(x)[0])


@torch.no_grad()
def predict(model, dataset, detections, flip_test=True, min_score=0.1):
    """Mesmo formato do evaluate.py: as caixas e scores do detector, com os pontos do HRNet."""
    device = next(model.parameters()).device
    model.eval()
    swap = [dataset.keypoints.index(n) for n in mirrored(dataset.keypoints)]
    outputs = []
    for n, (info, detection) in enumerate(zip(dataset.images, detections), 1):
        keep = detection["scores"] >= min_score
        boxes, scores = detection["boxes"][keep], detection["scores"][keep]
        keypoints = torch.zeros(len(boxes), len(dataset.keypoints), 3)
        if len(boxes):
            image = read(dataset.image_dir / info["file_name"])
            matrices = [crop_matrix(b.tolist()) for b in boxes]
            crops = torch.stack([warp(image, m) for m in matrices]).to(device)
            heat = model(crops).float().cpu()
            if flip_test:  # média dos mapas da vaca e da vaca espelhada, como no HRNet
                back = model(crops.flip(-1)).float().cpu().flip(-1)[:, swap]
                back[..., 1:] = back[..., :-1].clone()  # o espelho de 256 px desloca 3/4 de pixel do mapa: ~1
                heat = (heat + back) / 2
            for j, matrix in enumerate(matrices):
                xy, confidence = decode(heat[j])
                inverse = cv2.invertAffineTransform(matrix)
                keypoints[j, :, :2] = torch.from_numpy(to_crop(xy.double().numpy(), inverse)).float()
                keypoints[j, :, 2] = confidence
        outputs.append({"boxes": boxes, "scores": scores, "keypoints": keypoints})
        if n % 50 == 0:
            print(f"{n}/{len(dataset)} imagens", flush=True)
    return outputs


def truth_boxes(dataset):
    """As caixas anotadas como se fossem detecções: mede só os pontos, sem os erros do detector."""
    result = []
    for info in dataset.images:
        boxes = torch.tensor([a["bbox"] for a in dataset.anns[info["id"]]], dtype=torch.float32)
        boxes[:, 2:] += boxes[:, :2]
        result.append({"boxes": boxes, "scores": torch.ones(len(boxes))})
    return result


def train(model, dataset, out, epochs=100, batch_size=32, lr=1e-3, workers=4, validation=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(Crops(dataset), batch_size, shuffle=True, num_workers=workers, drop_last=True,
                        persistent_workers=workers > 0)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    # lr 10x menor em 70% e 100x menor em 90% do treino, como no HRNet (170 e 200 de 210 épocas).
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(0.7 * epochs), int(0.9 * epochs)], 0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    checkpoint, start = out / "last.pt", 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        if state["epochs"] != epochs:
            raise ValueError(f"{checkpoint} é de um treino de {state['epochs']} épocas. Use outra pasta em --out.")
        for name, part in (("model", model), ("optimizer", optimizer), ("schedule", schedule), ("scaler", scaler)):
            part.load_state_dict(state[name])
        start = state["epoch"]
        print(f"Continuando depois da época {start}")

    hashes = [file_hash(dataset.image_dir / i["file_name"]) for i in dataset.images]
    for epoch in range(start, epochs):
        model.train()
        total = 0
        for images, heat, weight in loader:
            images, heat, weight = images.to(device), heat.to(device), weight.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                predicted = model(images)
            # Erro quadrático só nos pontos visíveis; x1000 deixa a loss numa escala legível.
            loss = 1000 * (((predicted.float() - heat) ** 2).mean((2, 3)) * weight).mean()
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Loss {loss.item()} na época {epoch + 1}. Tente um --lr menor.")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        schedule.step()
        line = f"época {epoch + 1}/{epochs}, loss {total / len(loader):.3f}"
        if validation is not None and ((epoch + 1) % 10 == 0 or epoch + 1 == epochs):
            m = evaluate(validation, predict(model, validation, truth_boxes(validation), flip_test=False))
            line += f", validação com as caixas anotadas: PCK@0.1 {m['PCK@0.1']:.1%}"
        print(line, flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "epochs": epochs,
                    "keypoints": dataset.keypoints, "image_hashes": hashes}, out / "tmp.pt")
        (out / "tmp.pt").replace(checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--annotations", default="data/processed/train.json")
    t.add_argument("--images", default="data/raw")
    t.add_argument("--validation", default="data/processed/val-aptv2.json")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    e = commands.add_parser("evaluate")
    e.add_argument("checkpoint")
    e.add_argument("--detections", required=True, help="predicoes-*.pt salvo pelo evaluate.py")
    e.add_argument("--annotations", default="data/raw/ap-10k/annotations/cow-test.json")
    e.add_argument("--images", default="data/raw/ap-10k/data")
    e.add_argument("--no-flip", action="store_true")
    args = parser.parse_args()

    if args.command == "train":
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        Path(args.out, "config.json").write_text(json.dumps({**vars(args), "torch": torch.__version__, "timm": timm.__version__}, indent=2))
        dataset = CowPose(args.annotations, args.images)
        train(PoseNet(len(dataset.keypoints)), dataset, args.out, args.epochs, args.batch_size, args.lr,
              validation=CowPose(args.validation, args.images))
    else:
        dataset = CowPose(args.annotations, args.images)
        state = torch.load(args.checkpoint, map_location="cpu")
        if state["keypoints"] != dataset.keypoints:
            raise ValueError(f"O modelo foi treinado com outros pontos: {state['keypoints']}")
        check_unseen(dataset, state["image_hashes"])
        model = PoseNet(len(dataset.keypoints), pretrained=False)
        model.load_state_dict(state["model"])
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        detections = torch.load(args.detections)
        if len(detections) != len(dataset):
            raise ValueError(f"{args.detections} tem {len(detections)} imagens, e as anotações, {len(dataset)}")
        metrics = evaluate(dataset, predict(model, dataset, detections, flip_test=not args.no_flip))
        text = json.dumps(metrics, indent=2, ensure_ascii=False)
        print(text)
        out = Path(args.checkpoint).parent / f"metricas-{Path(args.annotations).stem}{'-sem-espelho' if args.no_flip else ''}.json"
        out.write_text(text, encoding="utf-8")
        print("Salvo em", out)
