"""Dataset de pose de bovinos: lê anotações COCO no formato do Keypoint R-CNN (torchvision)."""

import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class CowPose(Dataset):
    """Cada item é (imagem RGB float em [0, 1], target com todas as vacas da imagem)."""

    def __init__(self, annotations, image_dir):
        self.image_dir = Path(image_dir)
        coco = COCO(annotations)
        # Só vacas: outras espécies do arquivo (ex.: no AP-10K) são ignoradas.
        cow = next((c for c in coco.dataset["categories"] if c["name"] == "cow"), None)
        if cow is None:
            raise ValueError(f"{annotations} não tem a categoria 'cow'")
        self.keypoints = cow["keypoints"]

        self.anns = {}
        for ann in coco.loadAnns(coco.getAnnIds(catIds=[cow["id"]])):
            _, _, w, h = ann["bbox"]
            # O Keypoint R-CNN rejeita caixas vazias, e sem pontos visíveis não há o que aprender.
            if w > 0 and h > 0 and any(ann["keypoints"][2::3]):
                self.anns.setdefault(ann["image_id"], []).append(ann)
        self.images = coco.loadImgs(sorted(self.anns))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        anns = self.anns[info["id"]]
        image = to_tensor(Image.open(self.image_dir / info["file_name"]).convert("RGB"))

        boxes = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32)
        boxes[:, 2:] += boxes[:, :2]  # COCO usa xywh; o torchvision, xyxy
        return image, {
            "boxes": boxes,
            "labels": torch.ones(len(anns), dtype=torch.int64),  # 0 é o fundo
            "keypoints": torch.tensor([a["keypoints"] for a in anns], dtype=torch.float32).view(len(anns), -1, 3),
            "image_id": info["id"],
        }


def collate(batch):
    """As imagens têm tamanhos diferentes, então o lote é uma tupla de listas, não um tensor."""
    return tuple(zip(*batch))


if __name__ == "__main__":
    # Conta os dados: python -m src.pose.dataset [arquivo.json ...]
    root = Path("data/raw/mount-cattle/annotations")
    for path in sys.argv[1:] or [root / "train.json", root / "val.json", root / "test.json"]:
        dataset = CowPose(path, "")
        print(f"{path}: {len(dataset)} imagens, {sum(map(len, dataset.anns.values()))} vacas")
