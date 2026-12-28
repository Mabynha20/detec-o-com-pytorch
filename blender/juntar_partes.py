"""Junta parte_*.json de gerar_sinteticas.py em anotacoes.json. Rodar: python juntar_partes.py PASTA TOTAL_DE_IMAGENS"""
import json
import sys
from pathlib import Path

pasta, total = Path(sys.argv[1]), int(sys.argv[2])
partes = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(pasta.glob("parte_*.json"))]
junto = {**partes[0], "images": [i for p in partes for i in p["images"]], "annotations": [a for p in partes for a in p["annotations"]]}
if any((p["info"], p["categories"]) != (junto["info"], junto["categories"]) for p in partes):
    raise SystemExit("As partes são de lotes diferentes")
ids = [i["id"] for i in junto["images"]]
if sorted(ids) != list(range(1, total + 1)) or ids != [a["image_id"] for a in junto["annotations"]]:
    raise SystemExit(f"Faltam ou sobram imagens: {len(ids)} de {total}")
if faltam := [i["file_name"] for i in junto["images"] if not (pasta / i["file_name"]).exists()]:
    raise SystemExit(f"Fotos que não existem: {faltam[:5]}")
(pasta / "anotacoes.json").write_text(json.dumps(junto, ensure_ascii=False), encoding="utf-8")
print(f"{len(ids)} imagens em {pasta / 'anotacoes.json'}")
