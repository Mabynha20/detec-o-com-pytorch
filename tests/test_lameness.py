"""Rodar: python -m unittest tests.test_lameness"""

import unittest

import numpy as np
import torch

from src.gait.features import NAMES
from src.gait.lameness import CEVIK, WINDOW, cnn, folds, read_pose, windows
from tests.test_gait_features import walking

# Os 18 pontos que o artigo usa, em keypoints.csv do dataset.
RETAINED = ["nose", "neck_base", "back_base", "back_end", "back_middle", "tail_base",
            "front_left_thai", "front_left_knee", "front_left_paw", "front_right_thai", "front_right_knee", "front_right_paw",
            "back_left_paw", "back_left_thai", "back_right_thai", "back_left_knee", "back_right_knee", "back_right_paw"]


class LamenessTest(unittest.TestCase):
    def test_every_point_maps_to_a_retained_one(self):
        self.assertEqual(sorted(CEVIK), sorted(NAMES))
        self.assertTrue(set(CEVIK.values()) <= set(RETAINED))
        self.assertEqual(CEVIK["Left_hind_knee"], "back_left_knee")
        self.assertEqual(CEVIK["Right_front_leg_root"], "front_right_thai")

    def test_missing_and_uncertain_points_become_invisible(self):
        columns = [f"{k}_{c}" for k in RETAINED for c in ("x", "y", "likelihood")]
        rows = [[10.0, 20.0, 0.9] * len(RETAINED) for _ in range(3)]
        i = RETAINED.index("nose") * 3
        rows[1][i:i + 3] = [-1, -1, -1]
        rows[2][i:i + 3] = [10, 20, 0.3]
        text = "frame," + ",".join(columns) + "\n" + "\n".join(f"{t}," + ",".join(map(str, r)) for t, r in enumerate(rows))
        sequence = read_pose(text)
        self.assertEqual(sequence.shape, (3, len(NAMES), 3))
        self.assertEqual(sequence[:, NAMES.index("Head-top"), 2].tolist(), [2, 0, 0])
        self.assertEqual(sequence[0, NAMES.index("Neck")].tolist(), [10, 20, 2])

    def test_windows_fill_gaps_and_overlap_by_half(self):
        sequence = np.concatenate([walking(40)] * 4)  # 160 quadros
        sequence[50:60, NAMES.index("Spine"), 2] = 0
        result = windows(sequence)
        self.assertEqual(result.shape, (4, len(NAMES) * 5, WINDOW))  # inícios 0, 32, 64 e 96
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(cnn(result.shape[1])(torch.from_numpy(result)).shape, (4, 1))
        self.assertEqual(windows(walking(20)).shape[0], 1)  # clipe curto ainda gera uma janela

    def test_clips_of_one_video_stay_together(self):
        clips = [{"label": i % 2, "video": f"V{i // 4}"} for i in range(40)]
        for train, test in folds(clips):
            self.assertFalse({clips[i]["video"] for i in train} & {clips[i]["video"] for i in test})


if __name__ == "__main__":
    unittest.main()
