"""Rodar: python -m unittest tests.test_split_by_scene"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.pose.split_by_scene import split


class SplitBySceneTest(unittest.TestCase):
    def test_copies_and_mirrors_stay_on_the_same_side(self):
        # 60 cenas, cada uma com original, cópia e espelho espalhados pelas três partes originais.
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            parts = {"train": [], "val": [], "test": []}
            for scene in range(60):
                image = Image.fromarray(rng.integers(0, 256, (16, 17), dtype=np.uint8)).resize((170, 160), Image.BICUBIC)
                for k, (part, version) in enumerate(zip(parts, (image, image, ImageOps.mirror(image)))):
                    id = scene * 3 + k
                    version.save(root / "images" / f"{id}.png")
                    parts[part].append(id)
            for part, ids in parts.items():
                (root / "annotations" / f"{part}.json").write_text(json.dumps({
                    "images": [{"id": i, "file_name": f"{i}.png"} for i in ids], "categories": [{"id": 1, "name": "cow"}],
                    "annotations": [{"id": n, "image_id": i} for n, i in enumerate(ids)]}))
            # 180 imagens: com 10% de validação, grupos de 3 só entram se o limite de tamanho permitir.
            split(root, largest=3)
            train, val = (json.loads((root / "annotations" / f"{s}-scene.json").read_text()) for s in ("train", "val"))
        sides = [{i["id"] for i in part["images"]} for part in (train, val)]
        self.assertEqual(len(sides[0] | sides[1]), 180)
        self.assertEqual(len(sides[1]), 18)
        self.assertFalse({i // 3 for i in sides[0]} & {i // 3 for i in sides[1]})
        self.assertEqual({a["image_id"] for a in val["annotations"]}, sides[1])


if __name__ == "__main__":
    unittest.main()
