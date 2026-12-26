"""Rodar: python -m unittest tests.test_train_evaluate"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.pose.ap10k_to_test import MAPPING
from src.pose.dataset import CowPose
from src.pose.evaluate import check_unseen, evaluate, predict
from src.pose.train import build_model, flip, train

NAMES = list(MAPPING)


class TrainEvaluateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        keypoints = [v for i in range(len(NAMES)) for v in (12 + 4 * i, 20 + 2 * i, 2)]
        keypoints[6:9] = [0, 0, 0]  # "Spine" sem anotação
        for id in (1, 2):
            Image.new("RGB", (100, 80)).save(self.root / f"{id}.jpg")
        (self.root / "a.json").write_text(json.dumps({
            "images": [{"id": i, "file_name": f"{i}.jpg"} for i in (1, 2)],
            "categories": [{"id": 1, "name": "cow", "keypoints": NAMES}],
            "annotations": [{"id": i, "image_id": i, "category_id": 1, "bbox": [10, 15, 70, 50], "keypoints": keypoints}
                            for i in (1, 2)],
        }))
        self.dataset = CowPose(self.root / "a.json", self.root)

    def perfect(self):
        return [{"boxes": t["boxes"], "scores": torch.ones(1), "keypoints": t["keypoints"].clone()} for _, t in self.dataset]

    def test_flip_swaps_sides_and_is_reversible(self):
        image, target = self.dataset[0]
        image = torch.rand_like(image)
        flipped, t = flip(image, target, NAMES)
        left, right = NAMES.index("Left_front_hoof"), NAMES.index("Right_front_hoof")
        self.assertEqual(t["keypoints"][0, left, 0], 100 - target["keypoints"][0, right, 0])
        self.assertEqual(t["boxes"].tolist(), [[20, 15, 90, 65]])
        back, t = flip(flipped, t, NAMES)
        self.assertTrue(torch.equal(back, image) and torch.equal(t["boxes"], target["boxes"]))
        self.assertTrue(torch.equal(t["keypoints"], target["keypoints"]))

    def test_metrics(self):
        metrics = evaluate(self.dataset, self.perfect())
        self.assertEqual((metrics["PCK@0.05"], round(metrics["OKS_AP"], 6)), (1, 1))
        self.assertNotIn("Spine", metrics["PCK@0.1_por_ponto"])

        outputs = self.perfect()
        outputs[0]["keypoints"][0, :, 0] += 5  # 5 px: acima de 5% e abaixo de 10% do maior lado (70)
        metrics = evaluate(self.dataset, outputs)
        self.assertEqual((metrics["PCK@0.05"], metrics["PCK@0.1"]), (0.5, 1))

        outputs[1] = {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "keypoints": torch.zeros(0, 16, 3)}
        self.assertEqual(evaluate(self.dataset, outputs)["PCK@0.1"], 0.5)

    def test_trains_resumes_and_predicts(self):
        model = lambda: build_model(len(NAMES), pretrained=False, min_size=96, max_size=128)
        options = dict(epochs=2, batch_size=2, lr=1e-4, workers=0)
        train(model(), self.dataset, self.root / "out", **options)
        state = torch.load(self.root / "out/last.pt")
        self.assertEqual((state["epoch"], state["keypoints"]), (2, NAMES))

        with self.assertRaisesRegex(ValueError, "2 fotos"):
            check_unseen(self.dataset, state["image_hashes"])
        check_unseen(self.dataset, ["hash de outra foto"])

        state["epoch"] = 1
        torch.save(state, self.root / "out/last.pt")
        resumed = model()
        train(resumed, self.dataset, self.root / "out", **options)
        self.assertEqual(torch.load(self.root / "out/last.pt")["schedule"]["last_epoch"], 3)
        with self.assertRaises(ValueError):
            train(model(), self.dataset, self.root / "out", **{**options, "epochs": 5})
        self.assertEqual(len(predict(resumed, self.dataset)), 2)


if __name__ == "__main__":
    unittest.main()
