"""Junta as vacas do AP-10K em um só conjunto de teste, com os 16 pontos do MOUNT-Cattle.

Rodar: python -m src.pose.ap10k_to_test [pasta do AP-10K]
"""

import json
import sys
from pathlib import Path

# Ponto do MOUNT-Cattle -> posição no AP-10K. None: o AP-10K não tem, então fica "não anotado" (v=0).
MAPPING = {
    "Head-top": None, "Neck": 3, "Spine": None,
    "Right_front_leg_root": 8, "Right_front_knee": 9, "Right_front_hoof": 10,
    "Left_front_leg_root": 5, "Left_front_knee": 6, "Left_front_hoof": 7,
    "Coccyx": 4,
    "Right_hind_leg_root": 14, "Right_hind_knee": 15, "Right_hind_hoof": 16,
    "Left_hind_leg_root": 11, "Left_hind_knee": 12, "Left_hind_hoof": 13,
}

NOT_COWS = {2335}  # búfalo marcado como vaca no AP-10K


def remap(keypoints):
    return [v for i in MAPPING.values() for v in (keypoints[3 * i:3 * i + 3] if i is not None else (0, 0, 0))]


def build(root):
    root = Path(root)
    images, annotations = [], []
    # Nada do AP-10K entra no treino, então todas as divisões servem de teste.
    for path in sorted((root / "annotations").glob("ap10k-*-split1.json")):
        coco = json.loads(path.read_text(encoding="utf-8"))
        cow = next(c["id"] for c in coco["categories"] if c["name"] == "cow")
        cows = [a for a in coco["annotations"] if a["category_id"] == cow and a["image_id"] not in NOT_COWS]
        ids = {a["image_id"] for a in cows}
        images += [i for i in coco["images"] if i["id"] in ids]
        for a in cows:
            keypoints = remap(a["keypoints"])
            annotations.append({**a, "id": len(annotations) + 1, "category_id": 1, "keypoints": keypoints,
                                "num_keypoints": sum(v > 0 for v in keypoints[2::3])})
    if not annotations:
        raise FileNotFoundError(f"Nenhuma vaca em {root / 'annotations'}")
    out = root / "annotations" / "cow-test.json"
    out.write_text(json.dumps({
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "cow", "keypoints": list(MAPPING)}],
    }), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("Salvo em", build(*(sys.argv[1:] or ["data/raw/ap-10k"])))
