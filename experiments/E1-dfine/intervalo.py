"""PCK@0.1 sem o pescoço no teste, com intervalo de 95% (sorteia as fotos com reposição).

Rodar: python -m experiments.E1-dfine.intervalo experiments/E1-hrnet-lk/last.pt experiments/predicoes-cow-test.pt
"""

import sys
from types import SimpleNamespace

import numpy as np
import torch

from src.pose.dataset import CowPose
from src.pose.evaluate import check_unseen, pck
from src.pose.topdown import PoseNet, predict

dataset = CowPose("data/raw/ap-10k/annotations/cow-test.json", "data/raw/ap-10k/data")
state = torch.load(sys.argv[1], map_location="cpu")
check_unseen(dataset, state["image_hashes"])
model = PoseNet(len(dataset.keypoints), pretrained=False)
model.load_state_dict(state["model"])
model.to("cuda" if torch.cuda.is_available() else "cpu")
outputs = predict(model, dataset, torch.load(sys.argv[2]))

each = [pck(SimpleNamespace(keypoints=dataset.keypoints, images=[image], anns=dataset.anns), [output], 0.1)
        for image, output in zip(dataset.images, outputs)]
correct, total = (torch.stack(x).numpy() for x in zip(*each))
used = [i for i, name in enumerate(dataset.keypoints) if name != "Neck" and total[:, i].sum() > 0]
correct, total = correct[:, used], total[:, used]
print(f"média simples dos {len(used)} pontos: {(correct.sum(0) / total.sum(0)).mean():.4f}")
print(f"pesada pelo número de pontos: {correct.sum() / total.sum():.4f} ({correct.sum():.0f} de {total.sum():.0f})")
rng = np.random.default_rng(0)
draws = [rng.integers(0, len(each), len(each)) for _ in range(5000)]
low, high = np.percentile([(correct[d].sum(0) / total[d].sum(0)).mean() for d in draws], [2.5, 97.5])
print(f"intervalo de 95%: {low:.3f} a {high:.3f}")
