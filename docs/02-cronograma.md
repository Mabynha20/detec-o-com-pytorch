# 02 — Cronograma

Prazo da inscrição na IC do ITA: **18/01/2027**. Marque `[x]` quando concluir.

## Semana 1 — 21/12 a 27/12: Base

- [ ] Configurar repositório, ambiente Python e Google Colab
- [ ] Revisar PyTorch: tensores, `Dataset`, `DataLoader`, loop de treino (tutorial oficial "Learn the Basics")
- [ ] Revisar álgebra linear: vetores, produto escalar, ângulos, matrizes, PCA (3Blue1Brown — Essence of Linear Algebra)
- [ ] Rodar um modelo de pose pronto do `torchvision` em fotos de bovinos e salvar exemplos
- [ ] Baixar o AP-10K e separar as imagens de bovinos

## Semana 2 — 28/12 a 03/01: Pose com dados reais

- [ ] Escrever o `Dataset` em PyTorch para o AP-10K (bovinos)
- [ ] Ajustar (fine-tuning) o Keypoint R-CNN
- [ ] Implementar a avaliação com PCK e OKS
- [ ] Registrar resultados em `experiments/` e no diário de bordo

## Semana 3 — 04/01 a 10/01: Andar e dados sintéticos

- [ ] Aplicar o modelo em vídeos e salvar os keypoints por quadro
- [ ] Calcular features do andar (ângulos, curvatura do dorso, balanço da cabeça)
- [ ] Blender: modelo 3D de bovino com esqueleto, animação de caminhada, render com keypoints
- [ ] Converter os dados sintéticos para o mesmo formato do AP-10K

## Semana 4 — 11/01 a 18/01: Comparação e entrega

- [ ] Experimento real × sintético + real (frações 10%, 25%, 50%)
- [ ] Tabela e gráficos de resultados + exemplos de erros
- [ ] README final com resultados
- [ ] Atualizar currículo e fazer a inscrição
- [ ] Preparar explicação de 2 minutos do projeto para a entrevista

## Depois da inscrição

- [ ] Classificador temporal de claudicação
- [ ] Escrita do artigo (`paper/`)
