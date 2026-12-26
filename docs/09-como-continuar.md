# 09 — Como continuar

Ponto de partida para quem assume o projeto agora. Situação em 25/12/2026.

## Onde estamos

| Etapa | Situação |
|---|---|
| 1. Pose (E1, só dados reais) | Pronta: **90,0%** de PCK@0.1 sem pescoço no teste (IC 95%: 87,0% a 92,6%) |
| 2. Medidas do andar | Pronta: `src/gait/features.py` |
| 3. Classificador de claudicação | Primeira versão: 71,4% de acurácia (o teto estimado é ~84%) |
| **Blender (E2 a E5)** | **Não começou. É o próximo passo** |

O modelo tem duas partes: o D-FINE acha as vacas (`src/pose/detect.py`) e o HRNet marca os pontos em cada uma (`src/pose/topdown.py`).

Ao citar os 90,0%, dizer também que a meta foi atingida no limite, que o OKS AP caiu e que foi um treino só. Os detalhes estão em `05-metodologia-e-experimentos.md`.

## Regras que não mudam

- A mesma foto nunca entra no treino e na avaliação. Conferir com `python -m src.pose.check_duplicates`.
- O AP-10K é só teste. As escolhas são feitas na validação, e o teste só confirma.
- Imagens sintéticas entram só no treino.
- Só vacas: sem búfalo nem bisão.
- Nenhum número é arredondado para cima nem mostrado sem as ressalvas.

## Rodar o que já existe

1. Instalar: `pip install -r requirements.txt huggingface_hub`
2. Testes: `python -m unittest discover tests`
3. Preparar os dados: `04-datasets.md`.
4. Pegar o modelo treinado (`last.pt`, 354 MB). Ele não está no GitHub: pedir a Amabilly, ou treinar de novo com `notebooks/treino_hrnet_kaggle.ipynb` (cerca de 3h30 na GPU gratuita do Kaggle). Esse notebook ainda não foi rodado depois da troca para o D-FINE.
5. Avaliar no teste:

```bash
python -m src.pose.detect experiments/predicoes-cow-test.pt
python -m src.pose.topdown evaluate experiments/E1-hrnet-lk/last.pt --detections experiments/predicoes-cow-test.pt
python -m experiments.E1-dfine.intervalo experiments/E1-hrnet-lk/last.pt experiments/predicoes-cow-test.pt
```

O resultado esperado está em `experiments/E1-dfine/metricas-cow-test.json`.

## Próximo passo: Blender

1. Achar um modelo 3D de vaca com esqueleto, gratuito e com licença que permita uso em pesquisa. Anotar a licença em `04-datasets.md`.
2. Animar a caminhada normal e a mancando.
3. Escrever o script `bpy` em `blender/`: renderizar variando câmera, luz, fundo e pelagem, e projetar os ossos na imagem para obter os pontos.
4. Salvar em COCO, com os 16 pontos na ordem de `04-datasets.md`. O pescoço e a base da cauda devem ficar onde o APTv2 os marca.
5. Olhar as imagens com os pontos desenhados antes de treinar.
6. Rodar os experimentos E2 a E6, com o mesmo teste e o mesmo detector do E1. Usar uma pasta nova em `--out`, para não continuar o treino do E1.

## Pendências

- Repetir o treino do E1 com outras sementes. Hoje é um treino só, e diferenças pequenas entre experimentos podem ser sorte.
- Confirmar a licença do MOUNT-Cattle com os autores antes de publicar o modelo.
- Conferir se o D-FINE viu alguma foto do teste no pré-treino.
- Medir o D-FINE na validação do MOUNT-Cattle.
