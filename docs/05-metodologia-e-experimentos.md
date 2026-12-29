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
| HRNet nas vacas recortadas (`topdown.py`) | 82,9% | 89,2% | 80,0% | 85,4% |
| + vacas do LivestockKeypoints no treino | 83,7% | 89,8% | 80,9% | 87,0% |
| + D-FINE no lugar do Keypoint R-CNN para achar as vacas (`detect.py`) | 84,1% | — | 83,9% | **90,0%** |

- Com o APTv2, o modelo acha 92,9% das vacas do teste. 86% dos erros que sobram são pontos imprecisos em vacas encontradas, por isso a troca para o HRNet, que marca os pontos num mapa maior.
- HRNet: OKS AP 0,474 no teste (0,426 antes) e 0,670 na validação do APTv2 (0,608). Com as caixas anotadas, a validação do APTv2 parou de subir perto de 85% a partir da época 50. A média sem pescoço do HRNet é a média simples dos 13 pontos; no Keypoint R-CNN essa conta dá 81,4%, contra 81,3% pesando pelo número de pontos.
- HRNet nas vacas encontradas pelo detector: 87,2% sem pescoço no teste; as vacas não encontradas causam 17% dos erros.
- Desvio médio do HRNet no teste, fora o pescoço: no máximo 1,7% do maior lado da caixa, em qualquer direção. Não há outra diferença de marcação como a do pescoço; os erros são pontos isolados longe do lugar, e 12% deles caíram no ponto do outro lado.
- Média do HRNet com o Keypoint R-CNN, peso escolhido na validação do APTv2 (0,9 para o HRNet): 84,1% contra 83,9% na validação e 85,2% contra 85,4% no teste. Descartada.
- Com o LivestockKeypoints (888 fotos a mais, treino do zero, mesmas caixas do detector): OKS AP 0,475 no teste (0,474 antes) e 0,665 na validação do APTv2 (0,670). O PCK@0.1 subiu nos três conjuntos, mas é um treino só de cada versão, sem repetição com outra semente.
- Troca do detector (mesmo HRNet, sem treino novo). Regra fixada antes do teste: melhor AP50 nas 87 fotos com vaca do COCO val2017, sem piorar o PCK na validação do APTv2, onde todos já acham pelo menos 97,9% das vacas. AP50 nas vacas com área de 96² pixels ou mais: D-FINE 0,980, RT-DETRv2 0,960, Faster R-CNN v2 0,944, Keypoint R-CNN 0,761. PCK@0.1 sem pescoço no APTv2: 84,8%, 84,8%, 85,8% e 84,4%. Só o D-FINE foi medido no teste. O MOUNT-Cattle ficou fora da escolha porque as caixas dele foram refeitas com o Faster R-CNN.
- Vacas achadas no teste: de 222 para 238 de 239. Caixas fora das vacas anotadas, com score de 0,5 ou mais: de 132 para 143; nas 12 fotos olhadas, quase todas são vacas de verdade que o AP-10K não anotou.
- **A meta foi atingida no limite, não com folga.** A média simples dos 13 pontos é 90,02%; pesando pelo número de pontos, 89,5% (1497 de 1672). Intervalo de 95%, sorteando as fotos do teste: 87,0% a 92,6%. O ganho sobre os 87,0% é de 1,2 a 4,6 pontos. É um treino só do HRNet.
- O OKS AP no teste caiu de 0,475 para 0,390, embora o OKS médio por vaca tenha subido de 0,662 para 0,693. O AP depende da ordem das notas, e a nota do D-FINE quase não acompanha a qualidade da pose (correlação de 0,09, contra 0,34). Com a nota do artigo do HRNet (caixa vezes confiança dos pontos), o AP seria 0,524, contra 0,501 do detector anterior; essa conta foi feita depois de ver o teste.
- O D-FINE foi pré-treinado no Objects365 e no COCO. Não foi possível conferir se alguma foto do teste está neles. O nosso treino não tem nenhuma foto do teste.
- LivestockKeypoints: o ponto deles que corresponde a cada ponto nosso foi escolhido medindo o HRNet nas fotos deles (mediana de 1,7% a 2,6% da caixa nos joelhos, cascos e base da cauda). Nenhuma foto é igual ou parecida com as da validação e do teste: a menor distância de dHash é 74 de 256 bits.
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

- **Clipes do APTv2:** 218 vacas em 88 clipes. Amplitude mediana dos joelhos (percentis 95 − 5): 29° nas patas da frente e 24° nas de trás. As 3 primeiras direções da PCA explicam 45%, 15% e 10% da variação das poses.
- **Limites desses clipes:** são 3 s a 5 quadros por segundo, então cada perna dá no máximo um passo. A assimetria entre os lados sai alta até em vacas saudáveis (mediana de 0,51 na frente e 0,35 atrás). Dorso e cabeça ficam vazios, porque o APTv2 não marca esses pontos.
- **Para medir claudicação:** vídeos de lado, com a vaca andando por pelo menos 3 passos de cada perna, a 25 quadros por segundo ou mais, e a avaliação de alguém dizendo quais vacas mancam.

## Etapa 3 — Classificação do andar (PyTorch)

- Entrada: sequência de features (ou keypoints normalizados) ao longo do tempo.
- Modelos: 1D-CNN ou LSTM pequena; comparar com uma linha de base simples (regressão logística nas features).
- Métricas: acurácia, F1 e matriz de confusão.

Implementado em `src/gait/lameness.py`, com os clipes de Çevik et al. (2026), ver `04-datasets.md`. Rodar: `python -m src.gait.lameness`.

- **Dados:** 648 clipes de vacas leiteiras andando (293 mancas), de 98 vídeos de três fazendas na Turquia, a ~30 quadros por segundo. Pontos do DeepLabCut, convertidos para os nossos 16 (o focinho faz o papel da cabeça).
- **Separação:** validação cruzada em 5 partes por vídeo, então nenhum vídeo tem clipes no treino e no teste. A mesma vaca ainda pode aparecer em vídeos diferentes, porque as vacas não foram identificadas.
- **Teto:** o mesmo avaliador discordou de si mesmo em 16% dos clipes avaliados duas vezes (κ = 0,67). Nenhum modelo deve passar muito de 84% de concordância com essas avaliações.

| Modelo | Acurácia | F1 (manca) | AUC |
|---|---|---|---|
| Sempre "saudável" | 54,8% | — | — |
| Regressão logística nas medidas do andar | 65,2% (64,0–66,7%) | 0,64 | 0,70 |
| 1D-CNN nas janelas de 64 quadros | 71,4% (70,5–72,7%) | 0,69 | 0,77 |

Média e faixa de 3 divisões diferentes em 5 partes. Na regressão logística, os maiores pesos para "manca" são o dorso arqueado e a amplitude das patas traseiras.

## Experimentos principais

| ID | Treino | Teste | Objetivo |
|---|---|---|---|
| E1 | 100% real | real | Linha de base |
| E2 | Só sintético | real | Medir o "salto" sintético → real |
| E3 | Pré-treino sintético + 10% real | real | H1/H2 |
| E4 | Pré-treino sintético + 25% real | real | H1/H2 |
| E5 | Pré-treino sintético + 50% real | real | H1/H2 |
| E6 | Só 10% / 25% / 50% real | real | Comparação justa com E3–E5 |
| E7 | Pré-treino sintético + 100% real, contra o mesmo treino sem sintético | real | Meta principal (`10-metas-sintetico.md`) |

### Resultado do E2 (só sintético)

PCK@0.1 sem o pescoço, com as caixas do D-FINE. Um treino só, com 2.000 vacas sintéticas (`notebooks/treino_e2_sintetico_kaggle.ipynb`).

| | Validação APTv2 | Validação MOUNT-Cattle (também sem a base da cauda) | Teste AP-10K |
|---|---|---|---|
| E1, só real | 84,8% | não medido | 90,0% |
| E2, só sintético | 43,7% | 60,0% | **37,7%** (IC 95%: 32,2% a 43,3%) |

- Só com imagens sintéticas o modelo fica longe do E1. Parte da diferença é quantidade: o E1 teve cerca de 3,7 vezes mais passos de treino.
- Pesando pelo número de pontos, 37,9% no teste (633 de 1672). O pior ponto é o casco traseiro esquerdo (24,5%) e o melhor, a base da cauda (55,7%).
- Nenhuma foto se repete entre treino, validação e teste.

### Como o E3 ao E7 comparam

- Cada notebook treina dois modelos com as mesmas fotos reais: um parte do E2 e o outro, do ImageNet. A única diferença é o ponto de partida.
- O sorteio das fotos reais é por cena, dentro de cada dataset, e os 10% estão contidos nos 25% e nos 50%. Cenas com mais de 21 fotos entram só na porcentagem do experimento, porque uma do MOUNT-Cattle tem 930. Essa regra foi fixada antes de qualquer resultado do E3 em diante.
- As fotos se repetem até igualar o número de passos do E1.
- A diferença entre os dois modelos sai com intervalo de 95%, sorteando vídeos no APTv2 e fotos nos outros.

### Resultados do E3 ao E7

PCK@0.1 sem o pescoço no teste do AP-10K, com as caixas do D-FINE. Tabela da validação, metas e ressalvas em `11-resumo-sintetico.md`.

| Experimento | Semente | Com sintético | Só real | Diferença (IC 95%) |
|---|---|---|---|---|
| E3, 10% real | 0 | 76,5% | 73,8% | +2,7 (-0,9 a +6,1) |
| E4, 25% real | 0 | 84,8% | 80,7% | **+4,1 (+1,7 a +6,8)** |
| E5, 50% real | 0 | 86,4% | 86,0% | +0,4 (-1,7 a +2,5) |
| E7, 100% real | 0 | 89,7% | 87,6% | +2,1 (+0,3 a +3,9) |
| E7, 100% real | 1 | 89,4% | 89,9% | -0,5 (-1,9 a +0,9) |

- O ganho do E7 na semente 0 não se repetiu na semente 1. O E3, o E4 e o E5 têm uma semente só.

## Boas práticas

- Fixar a semente aleatória (`torch.manual_seed`) e registrar a versão das bibliotecas.
- Cada experimento em `experiments/EXX-nome/` com: configuração, métricas, gráficos e observações.
- Guardar exemplos de **erros** (oclusão, animal de lado, pouca luz): a análise de erro vale muito no artigo e na entrevista.
