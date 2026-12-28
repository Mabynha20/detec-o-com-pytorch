# 04 — Datasets

> Antes de usar, confira a licença de cada dataset na página oficial e anote aqui. Dados **não** vão para o GitHub (ficam em `data/`, ignorada pelo `.gitignore`).

## Reais

| Dataset | O que tem | Uso no projeto | Licença | Link |
|---|---|---|---|---|
| **MOUNT-Cattle + NWAFU-Cattle** | Só bovinos (leiteiros e de corte, na China), 16 keypoints em COCO, com coluna | Treino do modelo de pose | A página diz MIT, mas o README não define e o artigo aparece como CC BY-NC-SA 4.0: confirmar com os autores | https://huggingface.co/datasets/eelianafang/MOUNT-Cattle |
| **APTv2** | Vídeos de 30 espécies, com os mesmos 17 pontos do AP-10K. Usamos só `cow`: 1320 fotos de 88 clipes, com várias raças, incluindo zebus com cupim | Treino do modelo de pose, com alguns vídeos só para validação | Apache-2.0 no repositório oficial; os quadros vêm do YouTube | https://github.com/ViTAE-Transformer/APTv2 |
| **Çevik et al. (2026)** | Pontos de 39 partes do corpo (DeepLabCut) em clipes de vacas leiteiras andando, com a avaliação de claudicação de cada clipe. Sem os vídeos | Etapa 3: classificador de claudicação. Usamos os 648 clipes com fundo preto, os únicos com o vídeo de origem | CC BY 4.0. Citar o artigo (doi:10.1186/s12917-026-06102-6) e o dataset (doi:10.5281/zenodo.24749537) | https://zenodo.org/records/24751533 |
| **LivestockKeypoints** (só `cattle`) | 888 fotos de vacas andando, de vídeos de fazendas e pastos, 1 vaca por foto, 18 pontos | Treino do modelo de pose, com joelhos, cascos e base da cauda; pescoço e raízes das pernas ficam de fora | CC BY 4.0 ("Yiwei Wang et al., LivestockKeypoints, v1.0") | https://github.com/yww0411/Livestock-keypoint-detection (commit d2fbc81) |
| AP-10K | Imagens de animais de várias espécies (inclui bovinos) com keypoints no formato COCO | **Só teste final** (categoria `cow`), nunca treino | CC-BY-4.0 no repositório oficial; o MMPose diz "somente uso não comercial" | https://github.com/AlexTheBad/AP-10K |
| COCO val2017 (só `cow`) | 87 fotos, só com caixas | Escolha do detector; nunca treino | Anotações CC BY 4.0; as fotos são do Flickr, cada uma com a sua licença | https://cocodataset.org |
| Animal Kingdom | Vídeos de animais com anotações de pose e comportamento | Testes em vídeo / generalização | conferir | buscar "Animal Kingdom dataset CVPR 2022" |
| Vídeos de bovinos andando | Vídeos públicos para testar o pipeline do andar | Etapas de features e classificação | conferir | a definir |

## Sintéticos (gerados por nós)

| Conjunto | Como é gerado | Keypoints | Pasta |
|---|---|---|---|
| Bovino sintético v1 | 2.000 fotos de 2.000 vacas, de um modelo 3D no Blender (`blender/README.md`), com caminhada normal e mancando e variação de corpo, pelagem, câmera, luz e fundo | Projeção 3D → 2D de pontos presos ao esqueleto (automática) | `data/synthetic/` |

O modelo 3D é uma adaptação de "Cow Idle", de kenchoo, sob CC BY 4.0. Créditos completos em `blender/CREDITOS.md`.

## Formato padrão

Todos os dados convertidos para o **formato COCO keypoints** (JSON com `images`, `annotations` e `categories`), para treinar e avaliar tudo com o mesmo código.

## Como preparar o MOUNT-Cattle (2 GB)

1. Baixar: `hf download eelianafang/MOUNT-Cattle --repo-type dataset --local-dir data/raw/mount-cattle` (o comando `hf` vem com `pip install huggingface_hub`).
2. Extrair `train.json`, `val.json` e `test.json` de `annotations/COCO.zip` para `data/raw/mount-cattle/annotations/`.
3. Refazer a divisão por cena: `python -m src.pose.split_by_scene`
4. Refazer as caixas, para cobrirem a vaca inteira: `python -m src.pose.fix_boxes` (baixa um detector de 167 MB; sem GPU leva horas)
5. Contar: `python -m src.pose.dataset`
6. Juntar o APTv2 e o LivestockKeypoints (abaixo). O `mix_aptv2` baixa os dois.
7. Depois de montar o teste com o AP-10K (abaixo), conferir se há fotos iguais entre os conjuntos: `python -m src.pose.check_duplicates`

| Divisão por cena (a que usamos) | Imagens | Vacas |
|---|---|---|
| Treino (`train-scene.json`) | 3854 | 4579 |
| Validação (`val-scene.json`) | 430 | 520 |

Cuidados:

- **Regra do projeto:** a mesma foto nunca pode estar no treino e na avaliação. O mesmo animal em outra foto pode.
- **Conferência de 2026-12-19:** comparando bytes, dimensões, hash do arquivo e hash dos pixels, há 0 fotos iguais entre treino, validação e teste.
- **Não usar a divisão original:** ela tem 7 fotos do treino repetidas byte a byte na validação e no teste, e espalha quadros do mesmo vídeo e cópias espelhadas entre as partes. Das 429 imagens do teste original, 242 (56%) têm uma quase igual no treino.
- **Validação e teste:** a validação vem das mesmas fazendas do treino e serve para ajustar o modelo. O resultado final é o do AP-10K, que vem de outra fonte.
- **Caixas originais ruins:** são só os pontos anotados, com folga fixa de 25 pixels (77% das vacas do treino) ou nenhuma. Ficam frouxas nas imagens pequenas e cortam a vaca nas grandes, por isso o `fix_boxes` as refaz com um detector treinado no COCO.
- **Vacas sem anotação:** em várias fotos só o animal principal está marcado, o que atrapalha o treino do detector.
- **Monta:** parte das imagens mostra uma vaca montada em outra, postura que não interessa para o andar.

## Como preparar o APTv2 (1,3 GB)

`python -m src.pose.mix_aptv2` baixa só as vacas, de uma [cópia no Hugging Face](https://huggingface.co/datasets/DenisKochetov/APTv2), e grava em `data/processed/` o treino completo (`train.json`) e a validação (`val-aptv2.json`). Precisa de `pip install huggingface_hub`. No Windows, use uma pasta de caminho curto.

| Conjunto | Imagens | Vacas com pontos |
|---|---|---|
| Treino: MOUNT-Cattle + APTv2 | 4934 | 6532 |
| Treino completo, com o LivestockKeypoints (`train.json`) | 5822 | 7420 |
| Validação do APTv2 | 240 | 332 |

- **Validação por vídeo:** quadros do mesmo vídeo ficam todos do mesmo lado.
- **Espécie:** búfalo é outra categoria. Olhamos uma foto de cada um dos 88 clipes e não há búfalos.
- **Pescoço e base da cauda:** no treino, usamos só os do APTv2, marcados no mesmo lugar que no AP-10K. Na validação do MOUNT-Cattle, a nota desses dois pontos não vale.
- **Vacas só com caixa:** entram no treino para ensinar a encontrar a vaca, mas não contam na nota.

## Como preparar o AP-10K

**Fonte oficial (preferida, tem treino, validação e teste):**

1. Baixar o `ap-10k.zip` pelo link "Download" do repositório oficial. O Google Drive pode responder "cota excedida".
2. Extrair em `data/raw/`, ficando com `data/raw/ap-10k/annotations/` e `data/raw/ap-10k/data/`.

**Cópia no Hugging Face (usada hoje, só treino e validação do split 1):**

1. Baixar o `ap10k-pose.zip` de https://huggingface.co/datasets/LibreYOLO/ap10k-pose para `data/raw/`.
2. Converter de YOLO para COCO: `python -m src.pose.yolo_to_coco`

**Montar o conjunto de teste:** `python -m src.pose.ap10k_to_test` junta as vacas de todas as divisões em `cow-test.json`, com os 16 pontos do MOUNT-Cattle.

- São 145 imagens e 239 vacas. Com o arquivo oficial entram também as vacas da divisão de teste dele.
- Coluna e topo da cabeça não existem no AP-10K, então são avaliados só na validação do MOUNT-Cattle, que vem das mesmas fazendas do treino.
- Nas vacas de pé e de lado, as alturas medianas de pernas e cascos diferem em até 4% da altura do animal entre os dois datasets. O pescoço é marcado em outro lugar: no meio do pescoço no MOUNT-Cattle, perto da base no AP-10K. A nota desse ponto no AP-10K não mede bem o modelo.
- Comparamos as 145 imagens com todo o MOUNT-Cattle, inclusive espelhadas, e nenhuma se repete.
- Búfalos e bisões ficam de fora, por decisão do projeto. A foto 2335 é um búfalo marcado como vaca no AP-10K, e o `ap10k_to_test` a exclui.

## Keypoints a usar

Os 16 do MOUNT-Cattle, nesta ordem: topo da cabeça, pescoço, coluna; perna dianteira direita e depois esquerda (raiz, joelho, casco); base da cauda; perna traseira direita e depois esquerda (raiz, joelho, casco).

O ponto da coluna permite estimar a curvatura do dorso pela distância até a reta entre pescoço e base da cauda. O AP-10K não tem ponto no dorso nem no topo da cabeça.
