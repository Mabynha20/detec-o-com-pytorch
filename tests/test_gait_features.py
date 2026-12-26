"""Rodar: python -m unittest tests.test_gait_features"""

import unittest

import numpy as np

from src.gait.features import NAMES, angle, clip_features, frame_features, normalize, pca, xy

# Vaca de lado, virada para a direita, em coordenadas da imagem (y para baixo).
COW = {"Head-top": (110, 10), "Neck": (95, 30), "Spine": (60, 25), "Coccyx": (20, 32),
       "Left_front_leg_root": (85, 50), "Left_front_knee": (85, 75), "Left_front_hoof": (85, 100),
       "Right_front_leg_root": (80, 50), "Right_front_knee": (80, 75), "Right_front_hoof": (80, 100),
       "Left_hind_leg_root": (30, 50), "Left_hind_knee": (30, 75), "Left_hind_hoof": (30, 100),
       "Right_hind_leg_root": (25, 50), "Right_hind_knee": (25, 75), "Right_hind_hoof": (25, 100)}


def walking(frames=12, swing=(20, 20, 20, 20)):
    """Cada joelho se move para a frente e para trás, com amplitude própria."""
    sequence = np.zeros((frames, len(NAMES), 3))
    for t in range(frames):
        pose = dict(COW)
        for (name, amount) in zip(("Left_front", "Right_front", "Left_hind", "Right_hind"), swing):
            x, y = pose[f"{name}_knee"]
            pose[f"{name}_knee"] = (x + amount * np.sin(2 * np.pi * t / frames) / 2, y)
        sequence[t] = [(*pose[n], 2) for n in NAMES]
    return sequence


class GaitFeaturesTest(unittest.TestCase):
    def test_angle(self):
        self.assertAlmostEqual(angle(np.array([1.0, 0]), np.zeros(2), np.array([0, 1.0])), 90)
        self.assertAlmostEqual(angle(np.array([0, -1.0]), np.zeros(2), np.array([0, 1.0])), 180)

    def test_same_cow_gives_same_features_from_any_side_size_and_place(self):
        sequence = walking()
        mirrored = sequence.copy()
        mirrored[..., 0] = 500 - mirrored[..., 0]  # a mesma vaca andando para a esquerda
        tilt = np.radians(10)
        moved = sequence.copy()
        moved[..., :2] = 3 * sequence[..., :2] @ np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]]).T + 40
        expected = clip_features(sequence)
        for other in (mirrored, moved):
            for name, value in clip_features(other).items():
                self.assertAlmostEqual(value, expected[name], 6, name)

    def test_normalized_cow_is_upright_and_facing_right(self):
        sequence = walking()
        sequence[..., 0] = 500 - sequence[..., 0]
        pose = normalize(xy(sequence))[0]
        self.assertGreater(pose[NAMES.index("Neck"), 0], pose[NAMES.index("Coccyx"), 0])
        self.assertGreater(pose[NAMES.index("Spine"), 1], pose[NAMES.index("Left_front_hoof"), 1])
        front = np.mean([pose[NAMES.index(f"{s}_front_leg_root")] for s in ("Left", "Right")], axis=0)
        hind = np.mean([pose[NAMES.index(f"{s}_hind_leg_root")] for s in ("Left", "Right")], axis=0)
        np.testing.assert_allclose(front - hind, [1, 0], atol=1e-9)

    def test_back_arched_up_is_positive(self):
        arched, flat = walking(), walking()
        flat[:, NAMES.index("Spine"), 1] = 30 + 2 * 35 / 75  # sobre a reta pescoço–cauda
        self.assertGreater(clip_features(arched)["back_curvature_mean"], 0.05)
        self.assertAlmostEqual(clip_features(flat)["back_curvature_mean"], 0, 6)

    def test_asymmetry_and_missing_points(self):
        features = clip_features(walking(swing=(20, 20, 30, 10)))
        self.assertAlmostEqual(features["front_asymmetry"], 0, 6)
        self.assertTrue(0.85 < features["hind_asymmetry"] < 1)  # |30 − 10| / 20 no deslocamento; em ângulo, um pouco menos
        sequence = walking()
        sequence[:, NAMES.index("Spine"), 2] = 0
        sequence[3:, NAMES.index("Left_hind_hoof"), 2] = 0
        features = clip_features(sequence)
        self.assertTrue(np.isnan(features["back_curvature_mean"]) and np.isnan(features["Left_hind_knee_range"]))
        self.assertTrue(np.isfinite(features["Right_hind_knee_range"]))
        self.assertEqual(len(frame_features(sequence)["Left_front_knee"]), 12)

    def test_pca_finds_the_main_movement(self):
        poses = normalize(xy(walking(40)))
        _, explained = pca(poses)
        self.assertGreater(explained[0], 0.9)  # todos os joelhos se movem juntos: um só padrão


if __name__ == "__main__":
    unittest.main()
