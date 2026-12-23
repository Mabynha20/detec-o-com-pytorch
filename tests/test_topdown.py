"""Rodar: python -m unittest tests.test_topdown"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.pose.ap10k_to_test import MAPPING
from src.pose.dataset import CowPose
from src.pose.topdown import SIZE, STRIDE, Crops, PoseNet, crop_matrix, decode, heatmaps, predict, to_crop, train, truth_boxes
from src.pose.evaluate import check_unseen

NAMES = list(MAPPING)


class Dot(torch.nn.Module):
    """Modelo falso: todos os mapas mostram onde a imagem é clara. Basta para conferir as contas de posição."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        heat = torch.nn.functional.avg_pool2d(x[:, :1], STRIDE)
        return heat.expand(-1, len(NAMES), -1, -1) + self.p


class TopDownTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        image = np.zeros((200, 300, 3), np.uint8)
        image[118:123, 178:183] = 255  # um ponto claro centrado em (180, 120)
        Image.fromarray(image).save(self.root / "1.png")
        Image.fromarray(image[:, ::-1].copy()).save(self.root / "2.png")
        keypoints = [v for i in range(len(NAMES)) for v in (150 + 3 * i, 100 + 2 * i, 2)]
        (self.root / "a.json").write_text(json.dumps({
            "images": [{"id": i, "file_name": f"{i}.png"} for i in (1, 2)],
            "categories": [{"id": 1, "name": "cow", "keypoints": NAMES}],
            "annotations": [{"id": i, "image_id": i, "category_id": 1, "bbox": [140, 90, 100, 60], "keypoints": keypoints}
                            for i in (1, 2)]}))
        self.dataset = CowPose(self.root / "a.json", self.root)

    def test_crop_and_heatmap_go_back_to_the_same_point(self):
        matrix = crop_matrix((140, 90, 240, 150), scale=1.2, angle=25, shift=(0.03, -0.02))
        point = np.array([[183.0, 131.0]])
        heat, weight = heatmaps(to_crop(point, matrix) / STRIDE, np.array([True]))
        xy, _ = decode(heat)
        back = to_crop(xy.double().numpy(), __import__("cv2").invertAffineTransform(matrix))
        self.assertLess(np.linalg.norm(back - point), 2 ** 0.5 * 0.25 * STRIDE * 125 * 1.2 / SIZE)  # 1/4 de pixel do mapa em x e em y
        self.assertEqual(weight.tolist(), [1])

    def test_points_outside_the_crop_do_not_count(self):
        _, weight = heatmaps(np.array([[10.0, 10.0], [-1.0, 5.0], [10.0, 70.0]]), np.array([True, True, True]))
        self.assertEqual(weight.tolist(), [1, 0, 0])

    def test_augmented_crop_has_targets_for_visible_points(self):
        image, heat, weight = Crops(self.dataset)[0]
        self.assertEqual((tuple(image.shape), tuple(heat.shape)), ((3, SIZE, SIZE), (len(NAMES), SIZE // STRIDE, SIZE // STRIDE)))
        self.assertGreater(weight.sum(), len(NAMES) / 2)

    def test_prediction_finds_the_dot_with_and_without_flip(self):
        for flip_test in (False, True):
            outputs = predict(Dot(), self.dataset, truth_boxes(self.dataset), flip_test=flip_test)
            found = [o["keypoints"][0, 0, :2].tolist() for o in outputs]
            self.assertLess(np.abs(np.array(found[0]) - [180, 120]).max(), 1.5, flip_test)

    def test_trains_and_refuses_training_photos(self):
        train(PoseNet(len(NAMES), pretrained=False), self.dataset, self.root / "out", epochs=1, batch_size=2, workers=0,
              validation=self.dataset)
        state = torch.load(self.root / "out/last.pt")
        self.assertEqual((state["epoch"], state["keypoints"]), (1, NAMES))
        with self.assertRaisesRegex(ValueError, "2 fotos"):
            check_unseen(self.dataset, state["image_hashes"])


if __name__ == "__main__":
    unittest.main()
