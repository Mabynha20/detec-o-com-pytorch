# 11 — Resumo da etapa sintética (E2 a E7)

O que foi feito com as vacas do Blender e o que os resultados mostram. Situação em 29/12/2026.

## Em poucas linhas

- Geramos 2.000 vacas sintéticas com os 16 pontos anotados e treinamos com 0%, 10%, 25%, 50% e 100% das fotos reais.
- **Onde mais ajudou: com 25% das fotos reais**, o sintético subiu a nota do teste de 80,7% para **84,8%** (+4,1 pontos; IC 95%: +1,7 a +6,8). É um treino só.
- **Com 100% das fotos reais, não há ganho claro.** Em duas sementes, uma subiu 2,1 pontos e a outra caiu 0,5.
- **A meta principal (E7) ainda não foi atingida**, e ficou improvável. Falta a terceira semente.

## O que foi feito

| Etapa | Situação |
|---|---|
| 1. Modelo 3D da vaca, com esqueleto refeito e caminhada normal e mancando | Pronto (`blender/README.md`) |
| 2. 2.000 fotos sintéticas, com variação de corpo, pelagem, câmera, luz e fundo | Prontas |
| 3. Metas do E3 ao E7, fixadas antes dos resultados | Prontas (`10-metas-sintetico.md`) |
| 4. E2, só sintético | Pronto |
| 5. E3, E4 e E5 contra o E6 (10%, 25% e 50% das fotos reais) | Prontos, com 1 semente |
| **6. E7 (100% das fotos reais)** | **2 de 3 sementes prontas** |

## Como a comparação funciona

- Cada experimento treina dois modelos com as **mesmas** fotos reais. Um parte do modelo treinado nas vacas sintéticas (E2), o outro parte do ImageNet. A única diferença é o ponto de partida.
- As fotos se repetem até igualar o número de passos do E1.
- A nota é a mesma do E1: PCK@0.1 sem o pescoço, com as caixas do D-FINE, e vaca não encontrada conta como erro.
- Nenhuma foto se repete entre treino, validação e teste.

## Resultados no teste (AP-10K)

Referências: E1, só real, 90,0% (IC 95%: 87,0% a 92,6%). E2, só sintético, 37,7% (IC 95%: 32,2% a 43,3%).

| Experimento | Fotos reais | Semente | Com sintético | Só real | Diferença | IC 95% da diferença |
|---|---|---|---|---|---|---|
| E3 | 10% (582) | 0 | 76,5% | 73,8% | +2,7 | -0,9 a +6,1 |
| **E4** | **25% (1456)** | 0 | **84,8%** | 80,7% | **+4,1** | **+1,7 a +6,8** |
| E5 | 50% (2911) | 0 | 86,4% | 86,0% | +0,4 | -1,7 a +2,5 |
| E7 | 100% (5822) | 0 | 89,7% | 87,6% | +2,1 | +0,3 a +3,9 |
| E7 | 100% (5822) | 1 | 89,4% | 89,9% | -0,5 | -1,9 a +0,9 |

Média das duas sementes do E7: 89,5% com sintético e 88,7% só com real.

## Resultados na validação do APTv2

| Experimento | Semente | Com sintético | Só real | Diferença | IC 95% da diferença |
|---|---|---|---|---|---|
| E3 | 0 | 78,8% | 76,6% | +2,2 | -0,4 a +5,9 |
| **E4** | 0 | **83,0%** | 80,7% | **+2,3** | **+0,3 a +4,4** |
| E5 | 0 | 85,8% | 85,0% | +0,8 | -0,8 a +2,9 |
| E7 | 0 | 87,0% | 86,9% | +0,1 | -1,8 a +2,3 |
| E7 | 1 | 86,6% | 87,2% | -0,6 | -2,9 a +2,2 |

- O E4 é o único com ganho acima de zero no teste e nesta validação.
- O ganho do E7 na semente 0 não aparece aqui.
- Na validação do MOUNT-Cattle, as diferenças são de no máximo 0,9 ponto.

## Metas

| Meta | Resultado | Situação |
|---|---|---|
| E7 acima de 90,0% no teste, na média de 3 sementes | 89,5% em 2 sementes | Improvável: a semente 2 precisaria passar de 90,9% |
| E7 acima do mesmo treino sem sintético, com o IC acima de zero | +2,1 e -0,5 | Em aberto, com sementes que discordam |
| E3 acima do E6 com 10%, com o IC acima de zero | +2,7 (-0,9 a +6,1) | Não atingida |
| E5 com 90% ou mais no teste | 86,4% | Não atingida |

## Cuidados ao citar

- **E3, E4 e E5 têm uma semente só.** O E7 mostra o risco: o ganho da semente 0 não se repetiu na semente 1.
- **O treino varia sozinho.** Sem nenhum sintético, repetir o treino com 100% das fotos deu 87,6% e 89,9%, contra 90,0% do E1. O intervalo de 95% sorteia as fotos da avaliação e não inclui essa variação.
- **O ganho não segue uma ordem:** +2,7, +4,1 e +0,4 com 10%, 25% e 50%. Ainda não dá para dizer a partir de quantas fotos o sintético deixa de ajudar.
- **Todas as vacas sintéticas vêm de um único modelo 3D.** A manqueira das patas da frente não foi calibrada com vacas reais.
- Estes experimentos medem só a **pose**. O efeito do sintético na detecção de claudicação ainda não foi testado.

## Próximos passos

1. Rodar o E7 com a semente 2, quando a cota semanal de GPU do Kaggle renovar. A meta foi fixada com 3 sementes, então roda mesmo sendo improvável.
2. Repetir o E4 com as sementes 1 e 2, para saber se o ganho com 25% se mantém. É uma proposta nova, fora das metas fixadas.
3. Melhorar as vacas do Blender (v2) e comparar com as atuais só na validação do APTv2, como pediu a Amabilly.

## Para decidir com a Amabilly

- Repetir o E4 é a melhor forma de usar a GPU até 18/01?
- O artigo pode destacar o ganho com poucas fotos reais, se ele se repetir, em vez do modelo completo?
- Quem confirma a licença do MOUNT-Cattle com os autores?
