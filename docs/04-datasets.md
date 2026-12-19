# 04 — Datasets

> Antes de usar, confira a licença de cada dataset na página oficial e anote aqui. Dados **não** vão para o GitHub (ficam em `data/`, ignorada pelo `.gitignore`).

## Reais

| Dataset | O que tem | Uso no projeto | Licença | Link |
|---|---|---|---|---|
| **MOUNT-Cattle + NWAFU-Cattle** | Só bovinos (leiteiros e de corte, na China), 16 keypoints em COCO, com coluna | Treino do modelo de pose | A página diz MIT, mas o README não define e o artigo aparece como CC BY-NC-SA 4.0: confirmar com os autores | https://huggingface.co/datasets/eelianafang/MOUNT-Cattle |
| AP-10K | Imagens de animais de várias espécies (inclui bovinos) com keypoints no formato COCO | **Só teste final** (categoria `cow`), nunca treino | CC-BY-4.0 no repositório oficial; o MMPose diz "somente uso não comercial" | https://github.com/AlexTheBad/AP-10K |
| Animal Kingdom | Vídeos de animais com anotações de pose e comportamento | Testes em vídeo / generalização | conferir | buscar "Animal Kingdom dataset CVPR 2022" |
| Vídeos de bovinos andando | Vídeos públicos para testar o pipeline do andar | Etapas de features e classificação | conferir | a definir |

## Sintéticos (gerados por nós)

| Conjunto | Como é gerado | Keypoints | Pasta |
|---|---|---|---|
| Bovino sintético v1 | Modelo 3D com esqueleto no Blender, animação de caminhada normal e alterada, variação de câmera, luz e fundo | Projeção 3D → 2D dos ossos do esqueleto (automática) | `data/synthetic/` |

## Formato padrão

Todos os dados convertidos para o **formato COCO keypoints** (JSON com `images`, `annotations` e `categories`), para treinar e avaliar tudo com o mesmo código.

## Como preparar o MOUNT-Cattle (2 GB)

1. Baixar: `hf download eelianafang/MOUNT-Cattle --repo-type dataset --local-dir data/raw/mount-cattle` (o comando `hf` vem com `pip install huggingface_hub`).
2. Extrair `train.json`, `val.json` e `test.json` de `annotations/COCO.zip` para `data/raw/mount-cattle/annotations/`.
3. Contar: `python -m src.pose.dataset`

| Divisão original | Imagens | Vacas |
|---|---|---|
| Treino | 3427 | 4060 |
| Validação | 428 | 520 |
| Teste | 429 | 519 |

Cuidados:

- **Vazamento entre treino e teste:** a divisão original mistura quadros do mesmo vídeo. Por comparação automática, pelo menos 106 das 429 imagens de teste têm uma quase igual no treino, e deve haver mais. Não usar esse teste para o resultado final.
- **Vacas sem anotação:** em várias fotos só o animal principal está marcado, o que atrapalha o treino do detector.
- **Monta:** parte das imagens mostra uma vaca montada em outra, postura que não interessa para o andar.

## Como preparar o AP-10K

**Fonte oficial (preferida, tem treino, validação e teste):**

1. Baixar o `ap-10k.zip` pelo link "Download" do repositório oficial. O Google Drive pode responder "cota excedida".
2. Extrair em `data/raw/`, ficando com `data/raw/ap-10k/annotations/` e `data/raw/ap-10k/data/`.

**Cópia no Hugging Face (usada hoje, só treino e validação do split 1):**

1. Baixar o `ap10k-pose.zip` de https://huggingface.co/datasets/LibreYOLO/ap10k-pose para `data/raw/`.
2. Converter de YOLO para COCO: `python -m src.pose.yolo_to_coco`

**Montar o conjunto de teste:** `python -m src.pose.ap10k_to_test` junta as vacas de todas as divisões em `cow-test.json`, com os 16 pontos do MOUNT-Cattle.

- São 146 imagens e 240 vacas. Com o arquivo oficial entram também as vacas da divisão de teste dele.
- Coluna e topo da cabeça não existem no AP-10K, então são avaliados só na validação do MOUNT-Cattle, com a ressalva do vazamento.
- Nas vacas de pé e de lado, as alturas medianas de pernas e cascos diferem em até 4% da altura do animal entre os dois datasets. No pescoço a diferença é de 8%, então o erro nesse ponto tende a sair um pouco maior.
- Búfalos e bisões ficam de fora, por decisão do projeto.

## Keypoints a usar

Os 16 do MOUNT-Cattle, nesta ordem: topo da cabeça, pescoço, coluna; perna dianteira direita e depois esquerda (raiz, joelho, casco); base da cauda; perna traseira direita e depois esquerda (raiz, joelho, casco).

O ponto da coluna permite estimar a curvatura do dorso pela distância até a reta entre pescoço e base da cauda. O AP-10K não tem ponto no dorso nem no topo da cabeça.
