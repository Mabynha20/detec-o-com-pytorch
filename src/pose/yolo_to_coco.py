"""Converte o ap10k-pose.zip (YOLO, do Hugging Face) para a estrutura do AP-10K oficial (COCO).

Rodar: python -m src.pose.yolo_to_coco [zip] [pasta de saída]
"""

import json
import re
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

# Ordem oficial: https://github.com/AlexTheBad/AP-10K#keypoint-definition
KEYPOINTS = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
]


def parse_label(line, width, height):
    """Uma linha é: classe cx cy w h (x y v)*17, com coordenadas normalizadas de 0 a 1."""
    category, *values = line.split()
    if len(values) != 4 + 3 * len(KEYPOINTS):
        raise ValueError(f"Linha com {len(values)} valores: {line[:80]}")
    cx, cy, w, h, *points = map(float, values)
    keypoints = []
    for x, y, v in zip(points[::3], points[1::3], points[2::3]):
        keypoints += [x * width, y * height, int(v)]
    w, h = w * width, h * height
    return {
        "category_id": int(category) + 1,  # no COCO, o id 0 costuma ser o fundo
        "bbox": [cx * width - w / 2, cy * height - h / 2, w, h],
        "area": w * h,
        "iscrowd": 0,
        "keypoints": keypoints,
        "num_keypoints": sum(v > 0 for v in keypoints[2::3]),
    }


def convert(zip_path, out):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    with ZipFile(zip_path) as z:
        config = z.read("ap10k-pose/ap10k-pose.yaml").decode()
        names = re.search(r"^names: \{(.*?)\}", config, re.S | re.M).group(1)
        categories = [{"id": int(i) + 1, "name": " ".join(name.split()), "keypoints": KEYPOINTS}
                      for i, name in re.findall(r"(\d+):\s*([^,]+)", names)]
        for split in ("train", "val"):
            images, annotations = [], []
            prefix = f"ap10k-pose/images/{split}/"
            for entry in sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".jpg")):
                name = Path(entry).name
                data = z.read(entry)
                (out / "data" / name).write_bytes(data)
                width, height = Image.open(BytesIO(data)).size
                image_id = int(Path(name).stem)
                images.append({"id": image_id, "file_name": name, "width": width, "height": height})
                label = z.read(entry.replace("/images/", "/labels/").replace(".jpg", ".txt")).decode()
                for line in label.splitlines():
                    annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                        **parse_label(line, width, height)})
            (out / "annotations" / f"ap10k-{split}-split1.json").write_text(json.dumps(
                {"images": images, "annotations": annotations, "categories": categories}), encoding="utf-8")
            print(f"{split}: {len(images)} imagens, {len(annotations)} animais de todas as espécies")


if __name__ == "__main__":
    convert(*(sys.argv[1:] or ["data/raw/ap10k-pose.zip", "data/raw/ap-10k"]))
