# 08 — Diário de Bordo

Registro curto do que foi feito, decidido e aprendido. Ajuda a escrever o artigo e a responder na entrevista.

## Modelo de entrada

```
### AAAA-MM-DD — Nome
- Feito:
- Decisão:
- Problema / dúvida:
- Próximo passo:
```

---

### 2026-12-19 — Amabilly
- Feito: definição do tema, da pergunta de pesquisa e criação da estrutura do repositório.
- Decisão: foco em pose estimation + claudicação, com dados sintéticos do Blender como diferencial, alinhado à vaga de IC do ITA (IA na pecuária).
- Próximo passo: Semana 1 do cronograma.

### 2026-12-25 — Amabilly
- Feito: linha de base (E1) com HRNet, 888 fotos do LivestockKeypoints e D-FINE como detector. PCK@0.1 sem pescoço de 90,0% no teste.
- Decisão: o detector foi escolhido na validação, com a regra fixada antes de olhar o teste.
- Problema / dúvida: a meta foi atingida no limite (IC 95%: 87,0% a 92,6%), e o OKS AP caiu de 0,475 para 0,390.
- Próximo passo: Blender, provavelmente com o Gabryel. Ver `09-como-continuar.md`.

### 2026-12-28 — Gabryel
- Feito: modelo 3D com esqueleto refeito, caminhada normal e mancando, 2.000 vacas sintéticas anotadas e E2 (só sintético): 37,7% no teste.
- Decisão: metas do E3 ao E7 fixadas antes dos resultados (`10-metas-sintetico.md`). A principal é passar dos 90,0% do E1 com sintético + 100% real.
- Problema / dúvida: todas as vacas vêm de um único modelo 3D, e a manqueira das patas da frente não foi calibrada com vacas reais.
- Próximo passo: rodar os notebooks do E3 ao E7 e repetir com outras sementes.

### 2026-12-29 — Gabryel
- Feito: E3, E4 e E5 (semente 0) e E7 (sementes 0 e 1). Resumo em `11-resumo-sintetico.md`.
- Decisão: usar só recursos gratuitos e, a pedido da Amabilly, melhorar as vacas do Blender.
- Problema / dúvida: o ganho do E7 na semente 0 (+2,1) não se repetiu na semente 1 (-0,5).
- Próximo passo: vacas sintéticas v2, comparadas com as atuais só na validação do APTv2.
