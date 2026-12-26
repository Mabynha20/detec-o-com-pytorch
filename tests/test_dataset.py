"""Testa o Dataset com dados falsos, sem baixar nada. Rodar: python -m unittest tests.test_dataset"""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader
from torchvision.models.detection import keypointrcnn_resnet50_fpn

from src.pose.dataset import CowPose, collate

COW, DOG = 1, 2
KEYPOINTS = [f"k{i}" for i in range(16)]


def annotation(id, image_id, category_id, bbox=(10, 20, 30, 40), visibility=2):
    return {"id": id, "image_id": image_id, "category_id": category_id, "bbox": list(bbox),
            "keypoints": [15, 25, visibility] * len(KEYPOINTS)}


class CowPoseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # A imagem 2 é em tons de cinza, para conferir a conversão para RGB.
        for id, mode, width in [(1, "RGB", 100), (2, "L", 120), (3, "RGB", 100)]:
            Image.new(mode, (width, 80)).save(self.root / f"{id}.jpg")

    def load(self, categories, **options):
        path = self.root / "a.json"
        path.write_text(json.dumps({
            "images": [{"id": i, "file_name": f"{i}.jpg"} for i in (1, 2, 3)],
            "categories": [{"id": i, "name": name, "keypoints": KEYPOINTS} for i, name in categories],
            "annotations": [
                annotation(1, 1, COW), annotation(2, 1, COW), annotation(3, 1, DOG),
                annotation(4, 2, COW), annotation(5, 2, COW, bbox=(10, 20, 0, 40)), annotation(6, 2, COW, visibility=0),
                annotation(7, 3, DOG),
            ],
        }))
        return CowPose(path, self.root, **options)

    def test_keeps_only_valid_cows_and_converts(self):
        dataset = self.load([(COW, "cow"), (DOG, "dog")])
        self.assertEqual([(t["image_id"], len(t["boxes"])) for _, t in dataset], [(1, 2), (2, 1)])
        self.assertEqual(dataset.keypoints, KEYPOINTS)
        image, target = dataset[1]
        self.assertEqual(image.shape, (3, 80, 120))
        self.assertLessEqual(image.max(), 1)
        self.assertEqual(target["boxes"].tolist(), [[10, 20, 40, 60]])
        self.assertEqual(target["keypoints"].shape, (1, 16, 3))
        self.assertEqual(target["keypoints"][0, 0].tolist(), [15, 25, 2])

    def test_file_without_cows_fails(self):
        with self.assertRaises(ValueError):
            self.load([(DOG, "dog")])

    def test_keypoint_rcnn_accepts_batch(self):
        dataset = self.load([(COW, "cow")], without_points=True)
        self.assertEqual([len(t["boxes"]) for _, t in dataset], [2, 2])
        images, targets = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate)))
        model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2,
                                          num_keypoints=len(KEYPOINTS), min_size=96, max_size=128)
        losses = model(list(images), list(targets))
        self.assertIn("loss_keypoint", losses)
        self.assertTrue(all(loss.isfinite() for loss in losses.values()))


if __name__ == "__main__":
    unittest.main()
