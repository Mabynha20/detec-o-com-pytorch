# 05 — Metodologia e Experimentos

## Etapa 1 — Estimativa de pose (PyTorch)

- Modelo de partida: **Keypoint R-CNN** do `torchvision`, pré-treinado e ajustado para os keypoints de bovinos.
- Divisão dos dados: treino / validação / teste, sempre com o **mesmo teste real** para todos os experimentos: as vacas do AP-10K, que nunca entram no treino (ver `04-datasets.md`). O `evaluate.py` recusa, pelo hash, qualquer foto usada no treino do modelo.
- Métricas:
  - **PCK** (Percentage of Correct Keypoints): % de pontos previstos a menos de uma distância limite do ponto real. Usamos 5% e 10% do maior lado da caixa do animal, e uma vaca não detectada conta como todos os pontos errados.
  - **OKS / mAP** (padrão COCO): similaridade entre pose prevista e real, ajustada pelo tamanho do animal.
- **Meta da linha de base (E1), definida em 2026-12-20:** **PCK@0.1 ≥ 90%** no teste do AP-10K, com vaca não encontrada contando como erro.
  - Conta a média de todos os pontos, sem o pescoço, que os dois datasets marcam em lugares diferentes. O artigo mostra também a nota com ele, o PCK@0.05 e o OKS AP.
  - A meta não muda depois de ver os resultados, e nenhuma foto difícil sai do teste para alcançá-la.
  - As escolhas (modelo, dados, parâmetros) são feitas na validação, principalmente na do APTv2, que tem cenas variadas. O teste só confirma a versão escolhida.
  - Ponto de partida (primeiro treino, com as caixas originais): 58,1% no teste e 94,2% na validação.

## Etapa 2 — Features do andar (álgebra linear)

A partir dos keypoints de cada quadro:

- **Ângulo em uma articulação:** com vetores `u = A − B` e `v = C − B`, o ângulo é `θ = arccos( (u · v) / (‖u‖ ‖v‖) )`.
- **Curvatura do dorso:** distância dos pontos do dorso até a reta que liga pescoço e base da cauda (dorso arqueado é sinal clássico de claudicação).
- **Balanço da cabeça:** variação vertical do ponto da cabeça ao longo do tempo.
- **Assimetria do passo:** diferença entre os passos das patas esquerda e direita.
- **Normalização:** centralizar e escalar a pose (ex.: alinhamento de Procrustes) para comparar animais de tamanhos e distâncias diferentes.
- **PCA:** reduzir as sequências de pose a poucos componentes e visualizar os padrões de movimento.

## Etapa 3 — Classificação do andar (PyTorch)

- Entrada: sequência de features (ou keypoints normalizados) ao longo do tempo.
- Modelos: 1D-CNN ou LSTM pequena; comparar com uma linha de base simples (regressão logística nas features).
- Métricas: acurácia, F1 e matriz de confusão.

## Experimentos principais

| ID | Treino | Teste | Objetivo |
|---|---|---|---|
| E1 | 100% real | real | Linha de base |
| E2 | Só sintético | real | Medir o "salto" sintético → real |
| E3 | Pré-treino sintético + 10% real | real | H1/H2 |
| E4 | Pré-treino sintético + 25% real | real | H1/H2 |
| E5 | Pré-treino sintético + 50% real | real | H1/H2 |
| E6 | Só 10% / 25% / 50% real | real | Comparação justa com E3–E5 |

## Boas práticas

- Fixar a semente aleatória (`torch.manual_seed`) e registrar a versão das bibliotecas.
- Cada experimento em `experiments/EXX-nome/` com: configuração, métricas, gráficos e observações.
- Guardar exemplos de **erros** (oclusão, animal de lado, pouca luz): a análise de erro vale muito no artigo e na entrevista.
