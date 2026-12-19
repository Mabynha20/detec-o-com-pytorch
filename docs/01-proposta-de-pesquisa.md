# 01 — Proposta de Pesquisa

## Título provisório

**PT:** Dados sintéticos 3D para estimativa de pose e detecção precoce de claudicação em bovinos

**EN:** Synthetic-to-Real Keypoint Estimation for Early Lameness Detection in Cattle

## Contexto e motivação

- A claudicação (manqueira) é um dos primeiros sinais visíveis de problemas de saúde em bovinos, principalmente no gado leiteiro.
- Hoje a avaliação costuma ser visual e feita por pessoas, o que é subjetivo e não escala para rebanhos grandes.
- A visão computacional permite medir o andar do animal em vídeo de forma automática e não invasiva.
- **Problema central:** existem poucos dados públicos de bovinos com pontos do corpo (keypoints) marcados, e menos ainda vídeos de animais mancando com rótulo. Rotular à mão é caro.
- **Ideia:** gerar dados sintéticos no Blender (modelo 3D de bovino animado andando normal e mancando), que já saem com os keypoints marcados automaticamente.

## Pergunta de pesquisa

Pré-treinar ou complementar um modelo de pose com dados sintéticos 3D melhora a estimativa de keypoints e a detecção de claudicação em vídeos reais, quando há poucos dados reais rotulados?

## Hipóteses

- **H1:** Pré-treinar com dados sintéticos e ajustar com poucos dados reais dá melhor PCK/OKS do que treinar só com a mesma quantidade de dados reais.
- **H2:** A vantagem do sintético é maior quanto menos dados reais houver (10% > 25% > 50%).
- **H3:** Features geométricas do andar (curvatura do dorso, balanço da cabeça, assimetria do passo) extraídas dos keypoints permitem separar andar normal de alterado.

## Objetivos

**Geral:** avaliar o uso de dados sintéticos 3D para estimativa de pose e detecção precoce de claudicação em bovinos.

**Específicos:**
1. Treinar um modelo de pose de bovinos em PyTorch com dados reais (linha de base).
2. Gerar um conjunto sintético no Blender com keypoints anotados automaticamente.
3. Comparar treino real, sintético e sintético + real com diferentes frações de dados reais.
4. Extrair features do andar a partir dos keypoints e treinar um classificador temporal.
5. Analisar os erros (oclusão, ângulo de câmera, iluminação) e as limitações.

## Contribuições esperadas

- Uma comparação controlada de sintético × real para pose de bovinos.
- Uma curva de "quanto dado real o sintético economiza".
- Um pipeline aberto (este repositório) de pose → features do andar → classificação.

## Escopo realista até 18/01/2027

- **Obrigatório:** pose funcionando com dados reais + avaliação documentada.
- **Desejável:** primeira versão do conjunto sintético e primeira comparação.
- **Depois (com orientação):** classificador de claudicação completo e artigo.

## Possíveis eventos para publicação

Confirmar prazos no site de cada um, pois mudam todo ano.

- SBIAgro — Congresso Brasileiro de Agroinformática
- WUW — Workshop of Undergraduate Works (SIBGRAPI)
- ENIAC — Encontro Nacional de Inteligência Artificial e Computacional (BRACIS)
