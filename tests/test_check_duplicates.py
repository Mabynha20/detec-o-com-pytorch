"""Rodar: python -m unittest tests.test_check_duplicates"""

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.pose.check_duplicates import fingerprint, same_photos


class CheckDuplicatesTest(unittest.TestCase):
    def test_finds_only_the_same_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = Image.effect_noise((40, 30), 50).convert("RGB")
            photo.save(root / "treino.png")
            shutil.copy(root / "treino.png", root / "copia.png")
            photo.save(root / "salva-de-novo.bmp")  # outro arquivo, mesmos pixels
            photo.putpixel((0, 0), (1, 2, 3))
            photo.save(root / "parecida.png")  # um pixel diferente: outra foto
            prints = {p.name: fingerprint(p) for p in root.iterdir()}
        train = {"treino.png": prints.pop("treino.png")}
        self.assertEqual(same_photos(train, prints), [("treino.png", "copia.png"), ("treino.png", "salva-de-novo.bmp")])


if __name__ == "__main__":
    unittest.main()
