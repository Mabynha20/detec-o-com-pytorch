# 04 — Datasets

> Antes de usar, confira a licença de cada dataset na página oficial e anote aqui. Dados **não** vão para o GitHub (ficam em `data/`, ignorada pelo `.gitignore`).

## Reais

| Dataset | O que tem | Uso no projeto | Licença | Link |
|---|---|---|---|---|
| AP-10K | Imagens de animais de várias espécies (inclui bovinos) com keypoints no formato COCO | Treino e teste do modelo de pose | conferir | buscar "AP-10K animal pose" no GitHub |
| Animal Kingdom | Vídeos de animais com anotações de pose e comportamento | Testes em vídeo / generalização | conferir | buscar "Animal Kingdom dataset CVPR 2022" |
| Vídeos de bovinos andando | Vídeos públicos para testar o pipeline do andar | Etapas de features e classificação | conferir | a definir |

## Sintéticos (gerados por nós)

| Conjunto | Como é gerado | Keypoints | Pasta |
|---|---|---|---|
| Bovino sintético v1 | Modelo 3D com esqueleto no Blender, animação de caminhada normal e alterada, variação de câmera, luz e fundo | Projeção 3D → 2D dos ossos do esqueleto (automática) | `data/synthetic/` |

## Formato padrão

Todos os dados convertidos para o **formato COCO keypoints** (JSON com `images`, `annotations` e `categories`), para treinar e avaliar tudo com o mesmo código.

## Keypoints a usar (definir na Semana 1)

Exemplo de partida, a ajustar ao AP-10K: olhos, nariz, pescoço, base da cauda, ombros, cotovelos, patas dianteiras, quadris, joelhos, patas traseiras.
