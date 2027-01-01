# 12 — Gráficos e tabela final

Números de 29/12/2026. Para refazer: `python -m experiments.graficos`. Os dados do E3 ao E7 estão em `experiments/resultados-e3-e7.csv`. Quando sair uma semente nova, basta acrescentar a linha, rodar de novo e conferir os títulos e as notas dos gráficos.

## Tabela final

PCK@0.1 sem o pescoço no teste do AP-10K. Vaca não encontrada conta como erro.

| Experimento | Fotos reais | Semente | Com sintético | Só real | Diferença (IC 95%) |
|---|---|---|---|---|---|
| E1 | 100% | um treino | — | 90,0% (87,0% a 92,6%) | — |
| E2 | 0% | um treino | 37,7% (32,2% a 43,3%) | — | — |
| E3 | 10% | 0 | 76,5% | 73,8% | +2,7 (-0,9 a +6,1) |
| **E4** | **25%** | 0 | **84,8%** | 80,7% | **+4,1 (+1,7 a +6,8)** |
| E5 | 50% | 0 | 86,4% | 86,0% | +0,4 (-1,7 a +2,5) |
| E7 | 100% | 0 | 89,7% | 87,6% | +2,1 (+0,3 a +3,9) |
| E7 | 100% | 1 | 89,4% | 89,9% | -0,5 (-1,9 a +0,9) |

## Sintético + real

![Nota no teste por porcentagem de fotos reais](figuras/sintetico-por-fracao-real.png)

![Diferença com intervalo de 95%](figuras/diferenca-com-ic.png)

O ganho do E4 vem de um treino só. No E7, o ganho da semente 0 não se repetiu na semente 1.

## Linha de base (E1)

![Evolução da linha de base](figuras/evolucao-linha-de-base.png)

![Acerto por ponto do corpo](figuras/acerto-por-ponto.png)

A meta foi atingida no limite, e o OKS AP caiu na última troca (de 0,475 para 0,390). Detalhes em `05-metodologia-e-experimentos.md`.

## Claudicação

![Acurácia dos classificadores](figuras/claudicacao.png)

Os pontos destes clipes vêm do DeepLabCut, não do nosso modelo de pose.
