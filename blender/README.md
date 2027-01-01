# Vacas sintéticas

Gera fotos de vacas com os 16 pontos anotados em COCO, na ordem de `docs/04-datasets.md`. **Só para treino, nunca para avaliação.** Feito com o Blender 5.3. Licença do modelo: `CREDITOS.md`.

## Gerar as imagens

Rodar dentro de `blender/`:

```bash
bash gerar_lote.sh ../data/synthetic/lote-2000 2000 1
python juntar_partes.py ../data/synthetic/lote-2000 2000
```

Para a **versão 2** (posturas, rebanho, capim e câmera variada, ver `docs/13-sinteticas-v2.md`), acrescentar `2` no fim e usar outra semente:

```bash
bash gerar_lote.sh ../data/synthetic/lote-v2-2000 2000 2 2
python juntar_partes.py ../data/synthetic/lote-v2-2000 2000
```

O primeiro comando usa 2 processos e, se parar, continua das partes prontas. A mesma semente repete o mesmo lote.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `cow-caminhada-calibrada.blend` | Modelo pronto, com a caminhada normal |
| `gerar_sinteticas.py` | Sorteia câmera, luz, chão e fundo, renderiza e anota |
| `variacoes.py` | Sorteia corpo, pelagem e a pata que manca |
| `versao2.py` | O que a versão 2 acrescenta: posturas, rebanho, cenário, câmera e defeitos de foto |
| `caminhada_mancando.py` | Refaz a caminhada, normal ou mancando |
| `pontos16.py` | Define onde fica cada um dos 16 pontos |
| `gerar_lote.sh`, `juntar_partes.py` | Geram um lote grande em partes e juntam as anotações |
| `conserto_esqueleto.py`, `caminhada_calibrada.py` | Fizeram o modelo a partir do original |

## Refazer o modelo

Só é preciso para mudar o esqueleto. Baixar "Cow Idle" (link em `CREDITOS.md`), importar o `.glb` num arquivo vazio do Blender, salvar como `original.blend` e rodar:

```bash
blender -b original.blend --python conserto_esqueleto.py -- corrigida.blend
blender -b corrigida.blend --python caminhada_calibrada.py -- cow-caminhada-calibrada.blend
```

## Limites

- A manqueira das patas de trás foi calibrada com vacas reais. A das patas da frente não: segue só a descrição da veterinária. O campo `manqueira_calibrada` do JSON diz qual é o caso.
- Todas as vacas vêm de um único modelo 3D.
