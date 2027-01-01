"""Gera os gráficos de resultados em docs/figuras, a partir dos números já registrados.

Rodar: python -m experiments.graficos
"""

import json
from decimal import ROUND_HALF_DOWN, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("docs/figuras")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0,
})


def br(value, sign=False):
    """Número com uma casa e vírgula decimal. Meio (89,55) vai para baixo: nada é arredondado para cima."""
    value = float(Decimal(str(round(value, 4))).quantize(Decimal("0.1"), ROUND_HALF_DOWN))
    return f"{value:{'+' if sign else ''}.1f}".replace(".", ",")


def save(fig, name, title, note):
    fig.suptitle(title, x=0.02, y=0.98, ha="left", va="top", fontsize=12.5, fontweight="bold")
    fig.text(0.02, 0.02, note, ha="left", va="bottom", fontsize=8, color=MUTED)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


def real_fraction(results):
    """Nota no teste por porcentagem de fotos reais, com e sem o pré-treino sintético."""
    test = results[results.conjunto == "teste"]
    mean = test.groupby("pct_real")[["com_sintetico", "so_real"]].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.86, bottom=0.2)
    for column, color, label, side in (("com_sintetico", BLUE, "Pré-treino sintético + real", 1),
                                       ("so_real", ORANGE, "Só real", -1)):
        ax.plot(mean.index, mean[column], color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
        seeds = test[test.pct_real == 100]
        # ao lado da média, para não ficarem uma sobre a outra
        ax.scatter(seeds.pct_real + (2.5 if side > 0 else 4.5), seeds[column], s=38, facecolor="white", edgecolor=color, lw=1.5, zorder=4)
        for x, y in mean[column].items():
            ax.annotate(br(y), (x, y), (-4 if x == 100 else 0, 11 * side), textcoords="offset points", ha="center",
                        va="bottom" if side > 0 else "top", fontsize=9)
    ax.set(xlim=(5, 108), ylim=(70, 95), xticks=[10, 25, 50, 100], xlabel="Fotos reais usadas no treino",
           ylabel="PCK@0.1 no teste (%)")
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "sintetico-por-fracao-real.png", "O sintético ajudou mais com 25% das fotos reais",
         "Teste do AP-10K, média sem o pescoço. 10%, 25% e 50%: um treino só. 100%: média de 2 sementes,\n"
         "com cada semente em círculo vazio, ao lado. O eixo vertical começa em 70%.")


def differences(results):
    """Diferença com - sem sintético, com intervalo de 95%."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.8, bottom=0.24, wspace=0.08)
    for ax, (key, title) in zip(axes, (("teste", "Teste (AP-10K)"), ("val-aptv2", "Validação (APTv2)"))):
        rows = results[results.conjunto == key].reset_index(drop=True)
        ax.axvline(0, color=MUTED, lw=1)
        for y, r in rows.iterrows():
            clear = r.ic_min > 0 or r.ic_max < 0
            ax.plot([r.ic_min, r.ic_max], [y, y], color=BLUE, lw=2)
            ax.plot(r.diferenca, y, "o", ms=9, mfc=BLUE if clear else "white", mec=BLUE, mew=2)
            ax.annotate(br(r.diferenca, True), (r.diferenca, y), (0, 9), textcoords="offset points", ha="center",
                        fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Diferença em pontos de PCK@0.1")
    axes[0].set_yticks(range(len(rows)),
                       [f"{r.experimento}, {r.pct_real}% real\n(semente {r.semente})" for r in rows.itertuples()])
    axes[0].set_ylim(len(rows) - 0.5, -0.6)
    save(fig, "diferenca-com-ic.png", "Só o E4 tem ganho acima de zero no teste e na validação",
         "Com sintético menos só real, mesmas fotos reais. Barra: intervalo de 95%. Ponto cheio: o intervalo não inclui"
         " zero.\nO intervalo sorteia as fotos da avaliação e não inclui a variação entre treinos.")


def baseline():
    """Evolução da linha de base no teste (docs/05)."""
    steps = [("Keypoint R-CNN, caixas originais", 58.1), ("+ caixas refeitas e vacas do APTv2", 81.3),
             ("HRNet nas vacas recortadas", 85.4), ("+ vacas do LivestockKeypoints", 87.0),
             ("+ D-FINE para achar as vacas", 90.0)]
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.subplots_adjust(left=0.33, right=0.95, top=0.82, bottom=0.2)
    ax.barh([s[0] for s in steps], [s[1] for s in steps], height=0.5, color=BLUE)
    ax.axvline(90, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(90, -0.52, "meta: 90%", ha="center", va="bottom", fontsize=9)
    for y, (_, value) in enumerate(steps):
        ax.text(value - 1.2, y, br(value), ha="right", va="center", color="white", fontweight="bold")
    ax.set(xlim=(0, 100), ylim=(4.5, -0.5), xlabel="PCK@0.1 no teste (%)")
    ax.grid(axis="x")
    save(fig, "evolucao-linha-de-base.png", "Linha de base (E1): de 58,1% a 90,0% só com fotos reais",
         "Teste do AP-10K, média sem o pescoço, um treino de cada versão. Intervalo de 95% da última: 87,0% a 92,6%.")


def per_point():
    """Acerto do E1 em cada ponto do corpo."""
    scores = json.loads(Path("experiments/E1-dfine/metricas-cow-test.json").read_text())["PCK@0.1_por_ponto"]
    parts = {"front_leg_root": "Raiz da pata dianteira", "front_knee": "Joelho dianteiro",
             "front_hoof": "Casco dianteiro", "hind_leg_root": "Raiz da pata traseira",
             "hind_knee": "Joelho traseiro", "hind_hoof": "Casco traseiro"}
    rows = [("Pescoço (fora da média)", scores["Neck"]), ("Base da cauda", scores["Coccyx"])]
    rows += [(f"{name} {side}", scores[f"{prefix}_{part}"]) for part, name in parts.items()
             for prefix, side in (("Left", "esq."), ("Right", "dir."))]
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(8, 5.8))
    fig.subplots_adjust(left=0.3, right=0.95, top=0.9, bottom=0.17)
    ax.barh([r[0] for r in rows], [r[1] * 100 for r in rows], height=0.6,
            color=["#b5b5b5" if "Pescoço" in r[0] else BLUE for r in rows])
    for y, (_, value) in enumerate(rows):
        ax.text(value * 100 + 1, y, br(value * 100), va="center", fontsize=9)
    ax.set(xlim=(0, 100), ylim=(len(rows) - 0.4, -0.6), xlabel="PCK@0.1 no teste (%)")
    ax.grid(axis="x")
    save(fig, "acerto-por-ponto.png", "E1: fora o pescoço, a raiz da pata dianteira direita é o pior ponto",
         "Teste do AP-10K, com vaca não encontrada contando como erro. O pescoço é marcado em outro lugar\n"
         "no AP-10K e por isso não entra na média.")


def lameness():
    """Acurácia dos classificadores de claudicação (docs/05), média de 3 divisões."""
    rows = [('Sempre "saudável"', 54.8, None), ("Regressão logística", 65.2, (64.0, 66.7)), ("1D-CNN", 71.4, (70.5, 72.7))]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.76, bottom=0.27)
    ax.barh([r[0] for r in rows], [r[1] for r in rows], height=0.45, color=BLUE)
    for y, (_, value, span) in enumerate(rows):
        if span:
            ax.plot(span, [y, y], color=INK, lw=1.5)
        ax.text((span[1] if span else value) + 1, y, br(value), va="center")
    ax.axvline(84, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(84, -0.52, "teto estimado: ~84%", ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(0, 100), ylim=(2.5, -0.5), xlabel="Acurácia (%)")
    ax.grid(axis="x")
    save(fig, "claudicacao.png", "Claudicação: a 1D-CNN acerta 71,4% dos clipes",
         "648 clipes, validação cruzada por vídeo. Média de 3 divisões; traço preto: menor e maior valor.\n"
         "Teto: o mesmo avaliador discordou de si mesmo em 16% dos clipes avaliados duas vezes.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv("experiments/resultados-e3-e7.csv")
    real_fraction(table)
    differences(table)
    baseline()
    per_point()
    lameness()
