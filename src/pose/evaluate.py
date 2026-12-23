"""Avalia um modelo treinado com PCK e OKS.

Rodar: python -m src.pose.evaluate experiments/E1-real/last.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

from src.pose.check_duplicates import file_hash
from src.pose.dataset import CowPose
from src.pose.train import build_model

# Tolerância de cada ponto no OKS: valores do AP-10K. "Head-top" e "Spine" não existem lá e usam o do pescoço.
SIGMAS = {"Head-top": 0.035, "Neck": 0.035, "Spine": 0.035, "Coccyx": 0.035,
          "front_leg_root": 0.079, "front_knee": 0.072, "front_hoof": 0.062,
          "hind_leg_root": 0.107, "hind_knee": 0.087, "hind_hoof": 0.089}


@torch.no_grad()
def predict(model, dataset):
    device = next(model.parameters()).device
    model.eval()
    outputs = []
    for i in range(len(dataset)):
        output = model([dataset[i][0].to(device)])[0]
        outputs.append({k: output[k].cpu() for k in ("boxes", "scores", "keypoints")})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(dataset)} imagens", flush=True)
    return outputs


def pck(dataset, outputs, threshold):
    """Fração de pontos a menos de threshold * (maior lado da caixa) do ponto real, por ponto.

    Vaca não encontrada (nenhuma detecção com score >= 0.5 e IoU >= 0.5) conta como todos os pontos errados.
    """
    correct = torch.zeros(len(dataset.keypoints))
    total = torch.zeros(len(dataset.keypoints))
    for info, output in zip(dataset.images, outputs):
        keep = output["scores"] >= 0.5
        boxes, predicted = output["boxes"][keep], output["keypoints"][keep]
        for ann in dataset.anns[info["id"]]:
            x, y, w, h = ann["bbox"]
            real = torch.tensor(ann["keypoints"], dtype=torch.float32).view(-1, 3)
            visible = real[:, 2] > 0
            total += visible
            if len(boxes) == 0:
                continue
            iou, best = box_iou(torch.tensor([[x, y, x + w, y + h]], dtype=torch.float32), boxes)[0].max(0)
            if iou >= 0.5:
                distance = (predicted[best, :, :2] - real[:, :2]).norm(dim=1)
                correct += visible & (distance <= threshold * max(w, h))
    return correct, total


def oks_ap(dataset, outputs):
    """AP e AP50 do COCO para keypoints."""
    anns = [a for image in dataset.images for a in dataset.anns[image["id"]]]
    truth = COCO()
    # A área é recalculada porque parte do MOUNT-Cattle traz a da imagem inteira, o que inflaria o OKS.
    truth.dataset = {"images": dataset.images, "categories": [{"id": 1, "name": "cow"}], "annotations": [
        {**a, "id": i, "category_id": 1, "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0,
         "num_keypoints": sum(v > 0 for v in a["keypoints"][2::3])} for i, a in enumerate(anns, 1)]}
    truth.createIndex()
    results = [{"image_id": image["id"], "category_id": 1, "score": score.item(), "keypoints": keypoints.flatten().tolist()}
               for image, output in zip(dataset.images, outputs)
               for score, keypoints in zip(output["scores"], output["keypoints"])]
    if not results:
        return 0.0, 0.0
    evaluation = COCOeval(truth, truth.loadRes(results), "keypoints")
    evaluation.params.kpt_oks_sigmas = np.array(
        [SIGMAS[n.removeprefix("Left_").removeprefix("Right_")] for n in dataset.keypoints])
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    return float(evaluation.stats[0]), float(evaluation.stats[1])


def evaluate(dataset, outputs):
    metrics = {"imagens": len(dataset), "vacas": sum(map(len, dataset.anns.values()))}
    metrics["OKS_AP"], metrics["OKS_AP50"] = oks_ap(dataset, outputs)
    for threshold in (0.05, 0.1):
        correct, total = pck(dataset, outputs, threshold)
        metrics[f"PCK@{threshold}"] = (correct.sum() / total.sum()).item()
        # Pontos que o dataset não anota ficam de fora, em vez de aparecer como zero.
        metrics[f"PCK@{threshold}_por_ponto"] = {
            n: (c / t).item() for n, c, t in zip(dataset.keypoints, correct, total) if t > 0}
    return metrics


def check_unseen(dataset, trained_hashes):
    """Avaliar com foto usada no treino mede memória, não aprendizado."""
    trained_hashes = set(trained_hashes)
    seen = [i["file_name"] for i in dataset.images if file_hash(dataset.image_dir / i["file_name"]) in trained_hashes]
    if seen:
        raise ValueError(f"{len(seen)} fotos desta avaliação foram usadas no treino, ex.: {seen[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--annotations", default="data/raw/ap-10k/annotations/cow-test.json")
    parser.add_argument("--images", default="data/raw/ap-10k/data")
    args = parser.parse_args()

    dataset = CowPose(args.annotations, args.images)
    state = torch.load(args.checkpoint, map_location="cpu")
    if state["keypoints"] != dataset.keypoints:
        raise ValueError(f"O modelo foi treinado com outros pontos: {state['keypoints']}")
    check_unseen(dataset, state["image_hashes"])
    model = build_model(len(dataset.keypoints), pretrained=False)
    model.load_state_dict(state["model"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    outputs = predict(model, dataset)
    metrics = evaluate(dataset, outputs)
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(text)
    out = Path(args.checkpoint).parent / f"metricas-{Path(args.annotations).stem}.json"
    out.write_text(text, encoding="utf-8")
    torch.save(outputs, out.with_name(f"predicoes-{Path(args.annotations).stem}.pt"))  # detecções para o topdown.py
    print("Salvo em", out)
