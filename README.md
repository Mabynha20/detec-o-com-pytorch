# Pose e Claudicação em Bovinos com Dados Sintéticos 3D

Projeto de pesquisa em visão computacional para **detectar sinais precoces de claudicação (manqueira) em bovinos a partir de vídeo**, usando **estimativa de pose (keypoints)** em PyTorch e **dados sintéticos gerados no Blender** para compensar a falta de dados reais rotulados.

> Status (29/12/2026): linha de base com dados reais pronta, com PCK@0.1 de 90,0% no teste (IC 95%: 87,0% a 92,6%; média sem o pescoço). Vacas sintéticas prontas; só com elas, 37,7%. Com 25% das fotos reais, o pré-treino sintético subiu a nota de 80,7% para 84,8% (um treino só); com 100%, não há ganho claro em 2 sementes. Resumo em `docs/11-resumo-sintetico.md`. Próximo passo: melhorar as vacas sintéticas. **Para continuar o projeto, comece por `docs/09-como-continuar.md`.** Primeira meta: resultado preliminar até 18/01/2027.

## Pergunta de pesquisa

Treinar com imagens sintéticas do Blender melhora a estimativa de pose e a detecção de claudicação em vídeos reais de bovinos, em comparação com treinar apenas com poucos dados reais rotulados?

## Visão geral do pipeline

```
Vídeo do animal
   │
   ▼
[1] Estimativa de pose (PyTorch)  →  keypoints por quadro (cabeça, dorso, patas...)
   │
   ▼
[2] Features do andar (álgebra linear)  →  ângulos, curvatura do dorso, balanço da cabeça, passo, PCA
   │
   ▼
[3] Classificador temporal (PyTorch)  →  andar normal × alterado
```

Os dados sintéticos do Blender entram na etapa [1], como pré-treino ou complemento dos dados reais.

## Estrutura do repositório

```
├── README.md              ← você está aqui
├── CONTRIBUTING.md        ← como trabalhar em dupla (branches, commits, PRs)
├── requirements.txt       ← bibliotecas Python
├── docs/
│   ├── 01-proposta-de-pesquisa.md
│   ├── 02-cronograma.md
│   ├── 03-divisao-de-tarefas.md
│   ├── 04-datasets.md
│   ├── 05-metodologia-e-experimentos.md
│   ├── 06-referencias.md
│   ├── 07-guia-de-estudos.md
│   ├── 08-diario-de-bordo.md
│   ├── 09-como-continuar.md
│   ├── 10-metas-sintetico.md
│   └── 11-resumo-sintetico.md
├── data/                  ← dados (NÃO vão para o GitHub, ver .gitignore)
│   ├── raw/               ← dados originais baixados
│   ├── processed/         ← dados tratados
│   └── synthetic/         ← imagens geradas no Blender
├── notebooks/             ← experimentos exploratórios (Jupyter/Colab)
├── src/
│   ├── pose/              ← treino e avaliação do modelo de pose
│   ├── gait/              ← extração de features do andar e classificador
│   └── synthetic/         ← scripts de geração/conversão de dados sintéticos
├── blender/               ← arquivos e scripts do Blender
├── experiments/           ← configs e resultados de cada experimento
└── paper/                 ← rascunho do artigo
```

## Como começar

```bash
git clone https://github.com/Mabynha20/detec-o-com-pytorch.git
cd detec-o-com-pytorch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Sem GPU em casa? `notebooks/treino_kaggle.ipynb` (**Kaggle**, roda em segundo plano) e `notebooks/treino_colab.ipynb` (**Google Colab**) baixam os dados, treinam e avaliam.

Com GPU local, depois de preparar os dados (`docs/04-datasets.md`):

```bash
python -m src.pose.train --out experiments/E1-real
python -m src.pose.evaluate experiments/E1-real/last.pt
```

## Equipe

| Pessoa | Papel principal |
|---|---|
| Amabilly Riva Dutra | Pesquisa, modelos de pose (PyTorch), experimentos e artigo |
| Gabryel | A definir — ver `docs/03-divisao-de-tarefas.md` |

## Licença

MIT (ver `LICENSE`). Os datasets usados têm licenças próprias, ver `docs/04-datasets.md`.
