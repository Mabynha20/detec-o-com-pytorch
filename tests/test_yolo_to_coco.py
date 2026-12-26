"""Testa o conversor com um zip falso. Rodar: python -m unittest tests.test_yolo_to_coco"""

import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from src.pose.dataset import CowPose
from src.pose.yolo_to_coco import KEYPOINTS, convert, parse_label


class YoloToCocoTest(unittest.TestCase):
    def test_converted_zip_loads_in_dataset(self):
        jpg = BytesIO()
        Image.new("RGB", (200, 100)).save(jpg, "JPEG")
        with tempfile.TemporaryDirectory() as tmp:
            with ZipFile(Path(tmp) / "a.zip", "w") as z:
                z.writestr("ap10k-pose/ap10k-pose.yaml", "nc: 2\nnames: {0: arctic\n    fox, 1: cow}\nkpt_shape: [17, 3]\n")
                for id, split in [(7, "train"), (8, "val")]:
                    z.writestr(f"ap10k-pose/images/{split}/{id:012}.jpg", jpg.getvalue())
                    z.writestr(f"ap10k-pose/labels/{split}/{id:012}.txt",
                               "1 0.5 0.5 0.2 0.4" + " 0.25 0.5 2" + " 0 0 0" * 16 + "\n0 0.5 0.5 0.2 0.4" + " 0.5 0.5 2" * 17)
            convert(Path(tmp) / "a.zip", Path(tmp) / "out")
            annotations = Path(tmp) / "out/annotations/ap10k-val-split1.json"
            self.assertIn('"name": "arctic fox"', annotations.read_text())
            dataset = CowPose(annotations, Path(tmp) / "out/data")
            self.assertEqual(dataset.keypoints, KEYPOINTS)
            self.assertEqual(len(dataset), 1)
            _, target = dataset[0]
        self.assertEqual(target["image_id"], 8)
        for got, expected in zip(target["boxes"][0].tolist(), [80, 30, 120, 70]):
            self.assertAlmostEqual(got, expected, places=3)
        self.assertEqual(target["keypoints"][0, :2].tolist(), [[50, 50, 2], [0, 0, 0]])

    def test_malformed_line_fails(self):
        with self.assertRaises(ValueError):
            parse_label("1 0.5 0.5", 10, 10)


if __name__ == "__main__":
    unittest.main()
