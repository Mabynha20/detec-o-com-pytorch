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

### Resultados da linha de base

PCK@0.1 com todos os pontos. A meta usa a média sem o pescoço, na última coluna.

| Versão | Validação APTv2 | Validação MOUNT-Cattle | Teste AP-10K | Teste sem pescoço |
|---|---|---|---|---|
| Keypoint R-CNN, caixas originais | 64,1% | 94,1% | 53,1% | 58,1% |
| + caixas refeitas pelo detector | — | 94,1% | 63,1% | — |
| + vacas do APTv2 no treino | 79,6% | 87,7% | 75,3% | 81,3% |
| HRNet nas vacas recortadas (`topdown.py`) | em treino | | | |

- Com o APTv2, o modelo acha 92,9% das vacas do teste. 86% dos erros que sobram são pontos imprecisos em vacas encontradas, por isso a troca para o HRNet, que marca os pontos num mapa maior.
- O pescoço erra no teste porque o AP-10K o marca na base, quase no peito, e o modelo aprende a marcação do APTv2, mais acima.
- Média com a foto espelhada no Keypoint R-CNN: 78,9% na validação do APTv2, contra 79,6% sem ela. Descartada.
- A queda na validação do MOUNT-Cattle é esperada: o treino não usa mais o pescoço e a base da cauda dele, que são marcados em outro lugar.

## Etapa 2 — Features do andar (álgebra linear)

A partir dos keypoints de cada quadro:

- **Ângulo em uma articulação:** com vetores `u = A − B` e `v = C − B`, o ângulo é `θ = arccos( (u · v) / (‖u‖ ‖v‖) )`.
- **Curvatura do dorso:** distância dos pontos do dorso até a reta que liga pescoço e base da cauda (dorso arqueado é sinal clássico de claudicação).
- **Balanço da cabeça:** variação vertical do ponto da cabeça ao longo do tempo.
- **Assimetria do passo:** diferença entre os passos das patas esquerda e direita.
- **Normalização:** centralizar e escalar a pose (ex.: alinhamento de Procrustes) para comparar animais de tamanhos e distâncias diferentes.
- **PCA:** reduzir as sequências de pose a poucos componentes e visualizar os padrões de movimento.

Implementado em `src/gait/features.py`: ângulo de cada joelho, curvatura do dorso, altura da cabeça, assimetria entre os lados, normalização e PCA. Roda nos clipes do APTv2 com `python -m src.gait.features`.

- **Clipes do APTv2:** 218 vacas em 88 clipes. Amplitude mediana dos joelhos: 38° nas patas da frente e 29° nas de trás. As 3 primeiras direções da PCA explicam 45%, 15% e 10% da variação das poses.
- **Limites desses clipes:** são 3 s a 5 quadros por segundo, então cada perna dá no máximo um passo. A assimetria entre os lados sai alta até em vacas saudáveis (mediana de 0,47). Dorso e cabeça ficam vazios, porque o APTv2 não marca esses pontos.
- **Para medir claudicação:** vídeos de lado, com a vaca andando por pelo menos 3 passos de cada perna, a 25 quadros por segundo ou mais, e a avaliação de alguém dizendo quais vacas mancam.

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
