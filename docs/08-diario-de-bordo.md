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
