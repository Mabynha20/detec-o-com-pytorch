"""Variações da vaca: pata que manca, corpo e manchas. Usado por gerar_sinteticas.py.

Nenhuma variação de corpo mexe no esqueleto, então os 16 pontos continuam nas mesmas juntas.
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np

QUADROS = 46
PATAS = {"traseira esquerda": "Back.L", "traseira direita": "Back.R", "dianteira esquerda": "Front.L", "dianteira direita": "Front.R"}
INICIO = {"Back.L": 0, "Front.L": 10, "Back.R": 23, "Front.R": 33}  # quadro em que cada casco pousa na caminhada normal

# Intensidade 0, 1 (diferença mediana medida em Çevik et al.) e 2 (o dobro, extrapolado), da traseira esquerda.
TABELA = {
    "dorso": (0, .044540565547162986, .09170122406516755),
    "pescoco": (0, 4.84147834393274, 10.208458011404023),
    "cabeca1_re": (0, -.9821211471709838, -2.104646206730411),
    "cabeca1_im": (0, -2.087113676883585, -4.472600855527098),
    "MB_manca": (.6659, .6578888572098229, .6518421113449144),
    "LB_manca": (.0283, .06153226258972378, .09),
    "MB_outra": (.6659, .6634349937700799, .6606505711304045),
    "LB_outra": (.0283, .0327471165146942, .04038337538806066),
}


def manqueira(pata, s):
    """Parâmetros de caminhada_mancando.py para a pata e a intensidade s (0 a 2).

    Traseiras: calibradas com vacas reais (a direita é o espelho da esquerda). Dianteiras: NÃO calibradas, porque os
    dados não mostraram diferença clara nelas; seguem o conhecido da veterinária: a cabeça sobe quando a pata que dói
    apoia, o passo encurta e o dorso arqueia menos.
    """
    if not pata or s <= 0:
        return {}
    if not 0 < s <= 2:
        raise ValueError(f"intensidade fora de 0 a 2: {s}")
    v = {k: float(np.interp(s, (0, 1, 2), t)) for k, t in TABELA.items()}
    manca = PATAS[pata]
    tipo, lado = manca.split(".")
    outra = f"{tipo}.{'R' if lado == 'L' else 'L'}"
    cedo = round(s) if s >= 1 else (1 if s >= .5 else 0)  # quadros que a outra pata pousa antes
    # a cabeça segue o meio do apoio da pata manca; a tabela é da traseira esquerda, que pousa no quadro 0
    fase = np.exp(-2j * np.pi * INICIO[manca] / QUADROS) * complex(v["cabeca1_re"], v["cabeca1_im"])
    p = {"nome": "Caminhada_mancando", "passada": 1 - .068 * s, "folga": .03,
         "inicio": {outra: ((INICIO[outra] - cedo) % QUADROS) / QUADROS},
         "apoio": {manca: .65 - .02 * s, outra: .65 + .02 * s},
         "dorso": v["dorso"], "pescoco": v["pescoco"]}
    if tipo == "Back":
        p["pata"] = {manca: {"MB": v["MB_manca"], "LB": v["LB_manca"]}, outra: {"MB": v["MB_outra"], "LB": v["LB_outra"]}}
    else:
        fase, p["dorso"], p["pescoco"] = -fase, v["dorso"] / 2, v["pescoco"] / 2
    p["cabeca1"] = [fase.real, fase.imag]
    return p


def animar(parametros, pescoco=0.0):
    """Refaz a caminhada no arquivo aberto. pescoco: graus a mais (cabeça mais baixa) ou a menos."""
    script = Path(__file__).resolve().parent / "caminhada_mancando.py"
    antes = dict(os.environ), sys.argv
    os.environ["MANQUEIRA"] = json.dumps(parametros or {"nome": "Caminhada_normal"})
    os.environ["PR"] = json.dumps({"NECK": 15 + pescoco})
    sys.argv = ["-"]
    saida = io.StringIO()
    try:
        with contextlib.redirect_stdout(saida):
            exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), {"__name__": "caminhada"})
    finally:
        os.environ.clear()
        os.environ.update(antes[0])
        sys.argv = antes[1]
    return saida.getvalue()


# ---------------------------------------------------------------- corpo

TIPOS = ("leiteira", "corte", "zebu")
CUPIM_SEM_COLUNA = .04  # acima disto (m) o ponto da coluna não é anotado: a cernelha fica escondida sob o cupim


def sortear_corpo(r):
    """Medidas de uma vaca nova. gordura: -1 magra a 1 gorda; alturas e larguras são fatores; cupim e barbela em metros."""
    tipo = r.choices(TIPOS, (.5, .25, .25))[0]
    c = {"tipo": tipo, "gordura": round(r.uniform(-1, 1), 2), "chifre": round(r.choice([0, 0, r.uniform(.5, 1), r.uniform(1, 1.8)]), 2),
         "ubere": round(r.uniform(.5, 1.15) if tipo == "leiteira" else r.uniform(.2, .6), 2), "cupim": 0.0, "barbela": round(r.uniform(0, .03), 3),
         "pescoco": round(r.uniform(.9, 1.1), 2), "largura": round(r.uniform(.94, 1.06), 3),
         "comprimento": round(r.uniform(.94, 1.06), 3), "altura": round(r.uniform(.94, 1.06), 3), "orelha": 1.0}
    if tipo == "corte":
        c["gordura"], c["pescoco"] = round(r.uniform(0, 1), 2), round(r.uniform(1.1, 1.3), 2)
    if tipo == "zebu":
        c["cupim"], c["barbela"], c["orelha"] = round(r.uniform(.06, .16), 3), round(r.uniform(.05, .11), 3), round(r.uniform(1.1, 1.4), 2)
    return c


def _suave(x, a, b):
    q = np.clip((x - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


def _faixa(x, a, b, c, d):
    """0 fora de a..d, 1 entre b e c, com bordas suaves."""
    return _suave(x, a, b) * (1 - _suave(x, c, d))


def _ilhas(me):
    """Número da peça solta de cada vértice da malha."""
    pai = list(range(len(me.vertices)))

    def raiz(a):
        while pai[a] != a:
            pai[a] = pai[pai[a]]
            a = pai[a]
        return a
    for e in me.edges:
        a, b = map(raiz, e.vertices)
        pai[a] = b
    return np.array([raiz(i) for i in range(len(pai))])


def regioes(malha):
    """Posição em repouso e partes da malha: {nome: máscara de vértices}."""
    me = malha.data
    p = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3)
    ilha = _ilhas(me)
    partes = {n: np.zeros(len(p), bool) for n in ("chifre", "orelha", "ubere", "olho")}
    for i in np.unique(ilha):
        m = ilha == i
        a, b, n = p[m].min(0), p[m].max(0), m.sum()
        x0, x1 = np.abs(p[m][:, 0]).min(), np.abs(p[m][:, 0]).max()
        if n > 300 and a[2] > 1.25 and b[1] < -1.04 and x1 < .2:
            partes["chifre"] |= m
        elif n > 300 and a[2] > 1.15 and b[1] < -.9 and x1 > .25:
            partes["orelha"] |= m
        elif a[2] > .28 and b[2] < .72 and a[1] > .33 and b[1] < .75 and x1 < .19:
            partes["ubere"] |= m
        elif b[1] < -1.05 and a[2] > 1.05 and b[2] < 1.27 and n < 300:
            partes["olho"] |= m
    return p, partes


def aplicar_corpo(arm, malha, c):
    """Muda a forma da pele com uma shape key (corpo) e as proporções pela escala do esqueleto."""
    p, partes = regioes(malha)
    x, y, z = p.T
    q = p.copy()
    g = c["gordura"]
    tronco = _faixa(y, -.55, -.10, .40, .72)
    # pernas ficam de fora: só pele acima da linha da barriga
    barriga = tronco * _suave(z, .47, .62) * (1 - _suave(z, 1.10, 1.32))
    q[:, 0] += x * barriga * (.16 * g if g > 0 else .20 * g)
    meio = _faixa(y, -.40, -.12, .22, .36) * (1 - _suave(np.abs(x), .20, .30)) * (1 - _suave(z, .50, .85))
    q[:, 2] -= meio * (.06 * g if g > 0 else .12 * g)
    pesc = _faixa(y, -1.02, -.88, -.68, -.50) * _suave(z, .62, .80)
    q[:, 0] += x * pesc * (c["pescoco"] - 1)
    centro = 1 - _suave(np.abs(x), .02, .11)
    q[:, 2] -= c["barbela"] * centro * _faixa(y, -1.02, -.85, -.62, -.44) * (1 - _suave(z, .62, .98)) * _suave(z, .40, .47)
    cup = np.exp(-(((y + .50) / .13) ** 2)) * _suave(z, 1.08, 1.30) * (1 - _suave(np.abs(x), .03, .17))
    q[:, 2] += c["cupim"] * cup
    u = partes["ubere"]
    k = 1 - _suave(z[u], .56, .68)  # presa à barriga em cima, solta embaixo
    f = c["ubere"]
    q[u, 2] += k * (1 - f) * (.66 - z[u])
    q[u, 0] += k * (f - 1) * .5 * x[u]
    for parte, fator in (("chifre", c["chifre"]), ("orelha", c["orelha"])):
        for s in (1, -1):
            m = partes[parte] & (x * s > 0)
            if not m.any():
                continue
            perto = np.argsort(np.abs(x[m]))[:12]  # a base é a ponta mais perto do meio da cabeça
            base = p[m][perto].mean(0)
            if parte == "chifre" and fator < .3:
                q[m] = base + (p[m] - base) * .02 + [-s * .05, 0, -.03]  # recolhido para dentro da cabeça
            else:
                q[m] = base + (p[m] - base) * fator
    me = malha.data
    if not me.shape_keys:
        malha.shape_key_add(name="Basis")
    chave = malha.shape_key_add(name="corpo", from_mix=False)
    chave.data.foreach_set("co", q.ravel())
    chave.value = 1
    arm.scale = (c["largura"], c["comprimento"], c["altura"])


# ---------------------------------------------------------------- manchas

PELAGENS = {  # tipo de corpo: [(nome, mancha, fundo, fração manchada, tamanho das manchas em m)], cor linear
    "leiteira": [("preta e branca", (.012, .011, .011), (.62, .58, .52), (.25, .85), (.18, .45)),
                 ("vermelha e branca", (.17, .05, .02), (.62, .56, .48), (.25, .85), (.18, .45)),
                 ("parda", (.17, .10, .055), (.26, .17, .10), (.3, .7), (.5, .9))],
    "corte": [("preta", (.018, .016, .014), (.028, .023, .019), (.3, .7), (.4, .8)),
              ("vermelha", (.13, .035, .014), (.18, .055, .022), (.3, .7), (.4, .8)),
              ("creme", (.44, .32, .20), (.56, .44, .30), (.3, .7), (.4, .8)),
              ("vermelha cara branca", (.14, .038, .015), (.60, .54, .46), (.97, 1), (.4, .6))],
    "zebu": [("branca", (.42, .40, .37), (.60, .57, .52), (.2, .5), (.4, .8)),
             ("cinza", (.16, .155, .15), (.38, .36, .34), (.3, .6), (.5, .9)),
             ("vermelha", (.17, .055, .022), (.24, .085, .035), (.3, .7), (.4, .8)),
             ("chita", (.18, .05, .02), (.55, .47, .38), (.25, .65), (.06, .14))],
}


def _atributo(me, nome, tipo, campo, valores):
    a = me.attributes.get(nome) or me.attributes.new(nome, tipo, "POINT")
    a.data.foreach_set(campo, np.asarray(valores, np.float32).ravel())


def aplicar_manchas(malha, r, tipo):
    """Pelagem nova: manchas por ruído 3D na posição em repouso, então andam com a pele. Casco, úbere, focinho e olho ficam."""
    p, partes = regioes(malha)
    x, y, z = p.T
    nome, mancha, fundo, fracao, tamanho = r.choice(PELAGENS[tipo])
    fixo = np.maximum.reduce([partes["olho"] * 1., partes["chifre"] * 1., partes["ubere"] * 1., 1 - _suave(z, .035, .050),
                              1 - _suave(y, -1.385, -1.36)])
    branco = np.zeros(len(p))
    if nome == "vermelha cara branca":
        branco = np.maximum.reduce([1 - _suave(y, -1.10, -1.02), (1 - _suave(z, .28, .36)), 1 - _suave(z + .25 * (y + .5) ** 2, .50, .56)])
    elif nome in ("preta e branca", "vermelha e branca"):
        branco = (1 - _suave(z, .20, .45)) * r.choice([0, .5, 1])  # canelas claras são comuns
    me = malha.data
    _atributo(me, "repouso", "FLOAT_VECTOR", "vector", p)
    _atributo(me, "fixo", "FLOAT", "value", fixo)
    _atributo(me, "branco", "FLOAT", "value", branco)

    # limiar aproximado que deixa essa fração manchada, pela distribuição típica do ruído (não é exato)
    f = r.uniform(*fracao)
    limiar = float(np.interp(f, (0, .05, .25, .5, .75, .95, 1), (.80, .64, .555, .50, .445, .36, .15)))
    arvore = malha.data.materials[0].node_tree
    n, l = arvore.nodes, arvore.links
    for a in [a for a in n if a.name.startswith("pel_")]:
        n.remove(a)
    bsdf = next(a for a in n if a.type == "BSDF_PRINCIPLED")
    original = n["Image Texture"].outputs["Color"]

    def no(tipo_no, nome_no, **k):
        a = n.new(tipo_no)
        a.name = "pel_" + nome_no
        for c, v in k.items():
            setattr(a, c, v)
        return a

    def misturar(nome_no, fator, a, b, modo="MIX"):
        m = no("ShaderNodeMix", nome_no, data_type="RGBA", blend_type=modo)
        ea, eb = [s for s in m.inputs if s.type == "RGBA"]
        for s, v in ((m.inputs["Factor"], fator), (ea, a), (eb, b)):
            if hasattr(v, "links"):
                l.new(v, s)
            else:
                s.default_value = v
        return next(s for s in m.outputs if s.type == "RGBA")

    def ruido(nome_no, escala, detalhe, distorcao=0.):
        a = no("ShaderNodeTexNoise", nome_no)
        a.inputs["Scale"].default_value, a.inputs["Detail"].default_value, a.inputs["Distortion"].default_value = escala, detalhe, distorcao
        l.new(desloca.outputs[0], a.inputs["Vector"])
        return a.outputs[0]

    pos, fix, bra = (no("ShaderNodeAttribute", k, attribute_name=k) for k in ("repouso", "fixo", "branco"))
    desloca = no("ShaderNodeVectorMath", "semente", operation="ADD")
    desloca.inputs[1].default_value = [r.uniform(-50, 50) for _ in range(3)]
    l.new(pos.outputs["Vector"], desloca.inputs[0])
    borda = no("ShaderNodeMapRange", "borda", interpolation_type="SMOOTHSTEP")
    dura = nome in ("preta e branca", "vermelha e branca", "vermelha cara branca", "chita")
    larg = .006 if dura else .12
    borda.inputs["From Min"].default_value, borda.inputs["From Max"].default_value = limiar - larg, limiar + larg
    l.new(ruido("manchas", .5 / r.uniform(*tamanho), 4, r.uniform(0, .6)), borda.inputs["Value"])
    brilho = r.uniform(.85, 1.2)
    cor = misturar("cores", borda.outputs["Result"], (*[min(1, c * brilho) for c in fundo], 1), (*[min(1, c * brilho) for c in mancha], 1))
    cor = misturar("branco", bra.outputs["Fac"], cor, (*[min(1, c * brilho) for c in fundo], 1))
    pelo = no("ShaderNodeMapRange", "pelo")
    pelo.inputs["From Min"].default_value, pelo.inputs["From Max"].default_value = .3, .7
    pelo.inputs["To Min"].default_value, pelo.inputs["To Max"].default_value = .78, 1.15
    l.new(ruido("fios", 22, 8), pelo.inputs["Value"])
    cor = misturar("fios_cor", 1., cor, pelo.outputs["Result"], "MULTIPLY")
    cor = misturar("final", fix.outputs["Fac"], cor, original)
    l.new(cor, bsdf.inputs["Base Color"])
    return {"pelagem": nome, "fracao_manchada": round(f, 2)}
