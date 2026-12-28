# 10 — Metas dos experimentos com sintético

Fixadas em 2026-12-28, com o E1 e o E2 prontos e antes de qualquer resultado do E3 em diante.

## Meta principal: o sintético melhora o modelo completo (E7)

O E7 pré-treina nas vacas sintéticas e ajusta com 100% das fotos reais. A meta foi atingida se as duas condições valerem, na média de 3 sementes:

1. E7 acima de 90,0% no teste, a nota do E1.
2. E7 acima do mesmo treino sem sintético (repetição do E1), com o intervalo de 95% da diferença acima de zero.

A segunda condição existe porque o intervalo do E1 vai de 87,0% a 92,6%: passar de 90% em um treino só pode ser sorte.

## Metas intermediárias

- **Pouco dado real:** E3 (10% real) acima do E6 com 10%, com o intervalo de 95% da diferença acima de zero (H1).
- **Economia de dado real:** E5 (50% real) com 90% ou mais no teste.

## Regras

- **Medida:** PCK@0.1, média simples dos pontos sem o pescoço, no teste do AP-10K, com as caixas do D-FINE. Vaca não encontrada conta como erro. É a conta do E1.
- **Ajustes só pela validação do APTv2**, onde o E1 fez 84,8%. O teste só confirma a versão escolhida.
- **Nada muda depois dos resultados:** nem a meta, nem as fotos do teste. Resultado abaixo da meta também é publicado.

## Ponto de partida

| | Validação APTv2 | Teste AP-10K |
|---|---|---|
| E1, só real | 84,8% | 90,0% |
| E2, só sintético | 43,7% | 37,7% (IC 95%: 32,2% a 43,3%) |
