"""Rodar: python -m unittest tests.test_fix_boxes"""

import unittest

import torch

from src.pose.fix_boxes import fix


def cow(id, image_id, *points):
    return {"id": id, "image_id": image_id, "bbox": [0, 0, 1, 1], "keypoints": [v for x, y in points for v in (x, y, 2)] + [0, 0, 0]}


class FixBoxesTest(unittest.TestCase):
    def test_uses_the_detection_of_each_cow_and_the_median_margin_without_one(self):
        coco = {"images": [{"id": i, "width": 400, "height": 200} for i in (1, 2, 3)], "annotations": [
            cow(1, 1, (20, 20), (120, 100)), cow(2, 1, (220, 20), (320, 100)),
            cow(3, 2, (100, 50), (200, 100)),
            {**cow(4, 3), "keypoints": [0, 0, 0]}]}
        detections = [
            # A vaca 2 primeiro, para conferir que a ordem não importa. A última caixa não contém os pontos de ninguém.
            torch.tensor([[210., 10, 330, 110], [10, 10, 130, 90], [130, 0, 210, 200]]),
            torch.zeros(0, 4), torch.zeros(0, 4)]
        self.assertEqual(fix(coco, detections), (2, 1))
        boxes = [[round(v) for v in a["bbox"]] for a in coco["annotations"]]
        self.assertEqual(boxes[0], [10, 10, 120, 90])  # cresce para não deixar ponto de fora
        self.assertEqual(boxes[1], [210, 10, 120, 100])
        self.assertEqual(boxes[2], [90, 40, 120, 60])  # folga mediana de 10%, menos embaixo, onde a mediana é 0
        self.assertEqual(boxes[3], [0, 0, 1, 1])  # sem pontos, não muda

    def test_stays_inside_the_image(self):
        coco = {"images": [{"id": 1, "width": 100, "height": 100}, {"id": 2, "width": 100, "height": 100}],
                "annotations": [cow(1, 1, (20, 20), (80, 80)), cow(2, 2, (0, 0), (100, 100))]}
        fix(coco, [torch.tensor([[10., 10, 90, 90]]), torch.zeros(0, 4)])
        self.assertEqual(coco["annotations"][1]["bbox"], [0, 0, 100, 100])


if __name__ == "__main__":
    unittest.main()
