# 03 — Divisão de Tarefas

Proposta inicial para editar juntos. A ideia é cada pessoa ser "dona" de uma frente, mas revisar o trabalho da outra.

| Frente | Responsável | Apoio | Entregável |
|---|---|---|---|
| Pesquisa e revisão de literatura | Amabilly | Gabryel | `docs/06-referencias.md` atualizado |
| Modelo de pose (PyTorch) | Amabilly | — | `src/pose/` + resultados |
| Avaliação (PCK/OKS) | Amabilly | Gabryel | script de avaliação |
| Organização do repositório, ambiente e boas práticas | Gabryel | — | `requirements.txt`, estrutura, revisão de PRs |
| Pipeline de dados (download, conversão de formatos) | Gabryel | Amabilly | `src/synthetic/`, scripts em `data/` |
| Geração de dados sintéticos no Blender | Gabryel (a confirmar) | — | `blender/` + imagens em `data/synthetic/` |
| Features do andar e classificador | Amabilly | Gabryel | `src/gait/` |
| Escrita do artigo | Amabilly | Gabryel | `paper/` |

## Combinados

- Reunião rápida (15 min) 2× por semana para alinhar o que cada um fez.
- Tarefas ficam nas **Issues** do GitHub, uma por tarefa, com responsável.
- Ninguém envia direto para a `main`: tudo por Pull Request (ver `CONTRIBUTING.md`).
- Decisões importantes vão para o `docs/08-diario-de-bordo.md`.

## Autoria

Combinar desde já como fica a autoria no artigo (ordem dos autores conforme a contribuição), para não haver dúvida depois. Se a IC for aprovada, o orientador do ITA também entra nessa conversa.
