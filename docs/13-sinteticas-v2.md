# 13 — Vacas sintéticas, versão 2

O gerador está pronto e testado. **Falta gerar o lote e treinar: ainda não há resultado que mostre se a v2 é melhor.**

![Quatro fotos da versão 2](figuras/sinteticas-v2.jpg)

## O que muda

| | Versão 1 (a do E2 ao E7) | Versão 2 |
|---|---|---|
| Postura | Sempre andando | 55% andando, 20% parada, 25% pastando; cabeça virada para os lados |
| Companhia | Sozinha | 0 a 3 outras vacas na cena, sem anotação |
| Câmera | Quase de lado (até 50°), vaca inteira | Também de frente, de trás e em diagonal; às vezes corta a vaca |
| Chão | Textura lisa | Capim que pode cobrir os cascos; palha e pedras na terra e no concreto |
| Fundo | Muro, cerca, moitas | Também galpão, árvores com folhas, morros e objetos coloridos |
| Foto | Limpa | Ruído, desfoque, baixa resolução, cor e contraste variados |
| Corpo | Até 6% maior ou menor | Até 12% a 14%; úbere pequeno em gado de corte e zebu, com a cor da pelagem |

O modelo 3D, a caminhada, a manqueira e o lugar dos 16 pontos não mudaram. As proporções acima foram escolhidas por bom senso, não medidas nas fotos reais.

## O que foi conferido

- **Pontos e caixas:** em 4 vacas (2 pastando, 1 parada e 1 andando), a diferença entre a anotação e o render ficou abaixo de 0,3 pixel nos pontos e, em 3 delas, de 1 pixel nas caixas, numa foto de 960 × 640.
- **Cascos no chão:** em 100 cenas com as vacas de companhia, a perna fica a no máximo 2 mm do casco.
- **Enquadramento:** toda foto é sorteada até ter pelo menos 8 pontos, 5 deles à vista antes de entrarem o capim e as outras vacas.
- **Versão 1:** as anotações continuam idênticas com o mesmo comando. Ela segue sendo o padrão.

## Regra da comparação (proposta, a combinar antes de treinar)

- Mesmo treino do E2: 2.000 fotos, 100 épocas, mesmo código (`notebooks/treino_e2_sintetico_v2_kaggle.ipynb`).
- Medida: PCK@0.1 sem o pescoço na **validação do APTv2**. A v1 fez 43,7%. O teste do AP-10K não entra na escolha.
- A v2 substitui a v1 se ganhar por **mais de 2 pontos**, porque treinos iguais já variaram cerca de 2 pontos entre sementes.
- Se passar, repetir o E4 (25% das fotos reais) partindo da v2. As metas de `10-metas-sintetico.md` não mudam, e os resultados da v1 continuam publicados.

## Limites

- Continua sendo um único modelo 3D. A v2 varia tamanho e forma, mas não a estrutura do corpo.
- Não há vaca deitada: o esqueleto não dobra as pernas desse jeito.
- As vacas de companhia não são anotadas, e a manqueira das patas da frente segue sem calibração.
