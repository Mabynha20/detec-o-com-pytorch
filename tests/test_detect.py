"""Rodar: python -m unittest tests.test_detect"""

import unittest

import torch

from src.pose.detect import only


class DetectTest(unittest.TestCase):
    def test_keeps_only_cows(self):
        result = {"labels": torch.tensor([19, 17, 19]), "scores": torch.tensor([0.9, 0.8, 0.3]),
                  "boxes": torch.tensor([[0, 0, 4, 4], [1, 1, 5, 5], [2, 2, 6, 6]])}
        kept = only(result, 19)
        self.assertEqual(kept["boxes"].tolist(), [[0, 0, 4, 4], [2, 2, 6, 6]])
        self.assertEqual(len(kept["scores"]), 2)


if __name__ == "__main__":
    unittest.main()
