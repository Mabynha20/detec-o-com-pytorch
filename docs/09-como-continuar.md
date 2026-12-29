# 09 — Como continuar

Ponto de partida para quem assume o projeto agora. Situação em 29/12/2026.

## Onde estamos

| Etapa | Situação |
|---|---|
| 1. Pose (E1, só dados reais) | Pronta: **90,0%** de PCK@0.1 sem pescoço no teste (IC 95%: 87,0% a 92,6%) |
| 2. Medidas do andar | Pronta: `src/gait/features.py` |
| 3. Classificador de claudicação | Primeira versão: 71,4% de acurácia (o teto estimado é ~84%) |
| 4. Vacas sintéticas (`blender/README.md`) | Prontas: 2.000 fotos anotadas |
| 5. E2, só sintético | Pronto: 37,7% no teste (IC 95%: 32,2% a 43,3%) |
| 6. E3 a E5, sintético + 10%, 25% e 50% real | Prontos, com 1 semente (`11-resumo-sintetico.md`) |
| **7. E7, sintético + 100% real** | **Sementes 0 e 1 prontas. Falta a semente 2** |

O modelo tem duas partes: o D-FINE acha as vacas (`src/pose/detect.py`) e o HRNet marca os pontos em cada uma (`src/pose/topdown.py`).

Ao citar os 90,0%, dizer também que a meta foi atingida no limite, que o OKS AP caiu e que foi um treino só. Os detalhes estão em `05-metodologia-e-experimentos.md`.

## Regras que não mudam

- A mesma foto nunca entra no treino e na avaliação. Conferir com `python -m src.pose.check_duplicates`.
- O AP-10K é só teste. As escolhas são feitas na validação, e o teste só confirma.
- Imagens sintéticas entram só no treino.
- Só vacas: sem búfalo nem bisão.
- Nenhum número é arredondado para cima nem mostrado sem as ressalvas.

## Rodar o que já existe

1. Instalar: `pip install -r requirements.txt huggingface_hub`
2. Testes: `python -m unittest discover tests`
3. Preparar os dados: `04-datasets.md`.
4. Pegar o modelo treinado (`last.pt`, 354 MB). Ele não está no GitHub: pedir a Amabilly, ou treinar de novo com `notebooks/treino_hrnet_kaggle.ipynb` (cerca de 3h30 na GPU gratuita do Kaggle). Esse notebook ainda não foi rodado depois da troca para o D-FINE.
5. Avaliar no teste:

```bash
python -m src.pose.detect experiments/predicoes-cow-test.pt
python -m src.pose.topdown evaluate experiments/E1-hrnet-lk/last.pt --detections experiments/predicoes-cow-test.pt
python -m experiments.E1-dfine.intervalo experiments/E1-hrnet-lk/last.pt experiments/predicoes-cow-test.pt
```

O resultado esperado está em `experiments/E1-dfine/metricas-cow-test.json`.

## Próximo passo: E3 a E7

1. Gerar as vacas sintéticas (`blender/README.md`) e rodar `notebooks/treino_e2_sintetico_kaggle.ipynb`, ou pedir a Gabryel o modelo do E2 (`E2-sintetico/last.pt`).
2. Rodar no Kaggle, com a saída do E2 como entrada: `treino_e3_e6_10pct_kaggle.ipynb`, `treino_e7_e6_100pct_kaggle.ipynb`, `treino_e4_e6_25pct_kaggle.ipynb` e `treino_e5_e6_50pct_kaggle.ipynb`.
3. Comparar com as metas de `10-metas-sintetico.md`, que não mudam depois dos resultados.
4. Repetir com as sementes 1 e 2 (`SEED`, na primeira célula de código). A semente 0 está pronta em todos, e a 1, só no E7.

## Pendências

- O treino do E1 foi repetido com as sementes 0 e 1, dentro do E7: 87,6% e 89,9% no teste. Diferenças de até uns 2 pontos entre experimentos podem ser sorte.
- Confirmar a licença do MOUNT-Cattle com os autores antes de publicar o modelo.
- Conferir se o D-FINE viu alguma foto do teste no pré-treino.
- Medir o D-FINE na validação do MOUNT-Cattle.
