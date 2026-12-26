"""Rodar: python -m unittest tests.test_mix_aptv2"""

import json
import tempfile
import unittest
from pathlib import Path

from src.pose.ap10k_to_test import MAPPING
from src.pose.mix_aptv2 import LIVESTOCK_POINTS, coco, load, load_livestock, load_mount, split
from src.pose.yolo_to_coco import KEYPOINTS

NAMES = list(MAPPING)


class MixAptv2Test(unittest.TestCase):
    def test_videos_stay_on_one_side(self):
        images = [({"file_name": f"{level}/28cow/video{v}_clip{c}_x/{f:04}.jpg"}, [])
                  for v in range(20) for c, level in enumerate(("easy", "hard")) for f in range(5)]
        images += [({"file_name": f"easy/28cow/video99_clip1/{f:04}.jpg"}, []) for f in range(80)]
        train, val = split(images)
        videos = [{i["file_name"].split("/")[2].split("_")[0] for i, _ in part} for part in (train, val)]
        self.assertFalse(videos[0] & videos[1])
        self.assertEqual(len(train) + len(val), 280)
        self.assertEqual(len(val), 50)  # 15% de 280 são 42, e cada vídeo tem 10
        self.assertIn("video99", videos[0])

    def test_loads_only_cows_and_joins_with_new_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in ("train", "val", "test"):
                (Path(tmp) / f"{s}_annotations.json").write_text(json.dumps({
                    "images": [{"id": 7, "file_name": f"{s}.jpg"}, {"id": 8, "file_name": "bufalo.jpg"}],
                    "categories": [{"id": 26, "name": "buffalo", "keypoints": KEYPOINTS}, {"id": 27, "name": "cow", "keypoints": KEYPOINTS}],
                    "annotations": [{"id": 1, "image_id": 7, "category_id": 27, "bbox": [0, 0, 9, 9], "keypoints": [1, 1, 2] * 17},
                                    {"id": 2, "image_id": 8, "category_id": 26, "bbox": [0, 0, 9, 9], "keypoints": [1, 1, 2] * 17}]}))
            result = coco(load(Path(tmp)))
        self.assertEqual([i["file_name"] for i in result["images"]], ["train.jpg", "val.jpg", "test.jpg"])
        self.assertEqual([(a["id"], a["image_id"]) for a in result["annotations"]], [(1, 1), (2, 2), (3, 3)])

    def test_hides_points_marked_elsewhere_in_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.json"
            path.write_text(json.dumps({"images": [{"id": 1}], "categories": [{"keypoints": NAMES}],
                                        "annotations": [{"image_id": 1, "bbox": [0, 0, 9, 9], "keypoints": [1, 1, 2] * 16},
                                                        {"image_id": 1, "bbox": [0, 0, 9, 9], "keypoints": [0, 0, 0] * 16}]}))
            (_, cows), = load_mount(path)
        self.assertEqual(len(cows), 1)
        visible = cows[0]["keypoints"][2::3]
        self.assertEqual([n for n, v in zip(NAMES, visible) if not v], ["Neck", "Coccyx"])

    def test_livestock_keeps_only_matching_points(self):
        theirs = ["mouth", "eye", "ear", "neck", "body1", "body2", "body3", "body4", "F", "fl1", "fl2", "fr1", "fr2",
                  "B", "bl1", "bl2", "br1", "br2"]
        with tempfile.TemporaryDirectory() as tmp:
            for g in "ABC":
                folder = Path(tmp) / g / "annotations"
                folder.mkdir(parents=True)
                (folder / "_annotations.coco.json").write_text(json.dumps({
                    "images": [{"id": 0, "file_name": "x.jpg"}],
                    "categories": [{"id": 0, "name": "animals"}, {"id": 1, "name": "cattle", "keypoints": theirs}],
                    "annotations": [{"image_id": 0, "category_id": 1, "bbox": [0, 0, 9, 9],
                                     "keypoints": [v for j in range(18) for v in (j, 100 + j, 2)]}]}))
            images = load_livestock(Path(tmp))
        self.assertEqual([i["file_name"] for i, _ in images], ["A/images/x.jpg", "B/images/x.jpg", "C/images/x.jpg"])
        points = images[0][1][0]["keypoints"]
        for j, name in enumerate(NAMES):
            x, y, v = points[3 * j:3 * j + 3]
            if name in LIVESTOCK_POINTS:
                self.assertEqual((x, y, v), (theirs.index(LIVESTOCK_POINTS[name]), 100 + theirs.index(LIVESTOCK_POINTS[name]), 2))
            else:
                self.assertEqual(v, 0, name)


if __name__ == "__main__":
    unittest.main()
