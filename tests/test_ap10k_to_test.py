"""Rodar: python -m unittest tests.test_ap10k_to_test"""

import json
import tempfile
import unittest
from pathlib import Path

from src.pose.ap10k_to_test import MAPPING, build
from src.pose.yolo_to_coco import KEYPOINTS


class Ap10kToTestTest(unittest.TestCase):
    def test_joins_splits_and_remaps_cows(self):
        # Cada ponto guarda a própria posição em x, para rastrear de onde veio.
        points = [v for i in range(len(KEYPOINTS)) for v in (i, 1, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "annotations").mkdir()
            for image_id, split in [(1, "train"), (2, "val")]:
                (Path(tmp) / "annotations" / f"ap10k-{split}-split1.json").write_text(json.dumps({
                    "images": [{"id": image_id}, {"id": image_id + 10}, {"id": 2335}],
                    "categories": [{"id": 5, "name": "cow"}, {"id": 4, "name": "buffalo"}],
                    "annotations": [{"id": 1, "image_id": image_id, "category_id": 5, "keypoints": points},
                                    {"id": 2, "image_id": image_id + 10, "category_id": 4, "keypoints": points},
                                    {"id": 3, "image_id": 2335, "category_id": 5, "keypoints": points}],
                }))
            result = json.loads(build(tmp).read_text())
        self.assertEqual([i["id"] for i in result["images"]], [1, 2])
        self.assertEqual([a["id"] for a in result["annotations"]], [1, 2])
        names = {"Neck": "neck", "Coccyx": "root_of_tail", "leg_root": ("shoulder", "hip"),
                 "knee": ("elbow", "knee"), "hoof": ("front_paw", "back_paw")}
        keypoints = result["annotations"][0]["keypoints"]
        for j, name in enumerate(MAPPING):
            x, _, v = keypoints[3 * j:3 * j + 3]
            if name in ("Head-top", "Spine"):
                self.assertEqual(v, 0)
            elif name in names:
                self.assertEqual(KEYPOINTS[x], names[name])
            else:
                side, half, part = name.split("_", 2)
                self.assertEqual(KEYPOINTS[x], f"{side.lower()}_{names[part][half == 'hind']}")


if __name__ == "__main__":
    unittest.main()
