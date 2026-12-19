# 07 — Guia de Estudos

Ordem sugerida, do básico ao que o projeto usa.

## Python e PyTorch

1. Tutorial oficial do PyTorch: **"Learn the Basics"** (tensores, datasets, modelos, treino).
2. Tutorial do `torchvision` sobre **detecção de objetos / fine-tuning** (serve de modelo para o Keypoint R-CNN).
3. Prática: escrever um `Dataset` simples que lê imagem + JSON de anotações.

## Álgebra linear

1. **3Blue1Brown — Essence of Linear Algebra** (vídeos curtos e visuais).
2. Tópicos que o projeto usa: vetores, norma, produto escalar e ângulo, matrizes de transformação (rotação, escala, translação), projeção de câmera 3D → 2D, autovetores e PCA.

## Cálculo (para entender o treino)

- Derivadas, regra da cadeia e gradiente → é o que o `loss.backward()` calcula.

## Visão computacional

- O que são keypoints e pose estimation.
- Métricas PCK e OKS.
- Abordagens top-down (detecta o animal e depois os pontos) × bottom-up.

## Blender

- Interface básica, importar modelo 3D, armature (esqueleto), animação por keyframes.
- Script Python no Blender (`bpy`) para renderizar quadros e exportar posições dos ossos.

## Inglês para artigos

- Ler o resumo e a seção de metodologia dos artigos da lista de referências.
