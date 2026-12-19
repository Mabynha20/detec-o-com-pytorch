# Como contribuir

Guia rápido para trabalharmos juntos sem um apagar o trabalho do outro.

## Fluxo de trabalho

1. Pegue uma **Issue** (ou crie uma) e coloque seu nome como responsável.
2. Atualize sua `main` local:
   ```bash
   git checkout main
   git pull
   ```
3. Crie uma branch para a tarefa:
   ```bash
   git checkout -b feat/dataset-ap10k
   ```
4. Faça commits pequenos e com mensagem clara:
   ```bash
   git add .
   git commit -m "feat: cria Dataset do AP-10K para bovinos"
   ```
5. Envie e abra um **Pull Request** no GitHub:
   ```bash
   git push -u origin feat/dataset-ap10k
   ```
6. A outra pessoa revisa e aprova antes do merge na `main`.

## Nomes de branch

- `feat/...` → funcionalidade nova
- `fix/...` → correção
- `docs/...` → documentação
- `exp/...` → experimento

## Padrão de commits

`feat:`, `fix:`, `docs:`, `exp:`, `refactor:` + descrição curta no presente.

## Regras

- Nunca subir dados, modelos treinados (`.pt`, `.pth`) ou senhas/chaves. O `.gitignore` já bloqueia os principais.
- Notebooks: limpar as saídas antes do commit quando forem grandes.
- Código novo com um comentário curto explicando o que faz.
