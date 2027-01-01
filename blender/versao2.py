"""Versão 2 das fotos sintéticas: posturas, rebanho, cenário com relevo, câmera em volta da vaca e defeitos de foto.

Usado por gerar_sinteticas.py com --versao 2. O modelo 3D, a caminhada e o lugar dos 16 pontos são os da versão 1.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import variacoes

# ---------------------------------------------------------------- postura


def sortear_postura(r):
    """andando mantém a caminhada (normal ou mancando); parada e pastando refazem a pose."""
    tipo = r.choices(["andando", "parada", "pastando"], [.55, .2, .25])[0]
    p = {"postura": tipo, "virada": round(max(-45, min(45, r.gauss(0, 16))), 1)}
    if tipo == "parada":
        p["pescoco"] = round(r.uniform(-18, 30), 1)
    if tipo == "pastando":
        p["pescoco"] = round(r.uniform(62, 82), 1)
    if tipo != "andando":
        p["patas"] = {f"{a}Foot.{s}": round(r.uniform(-.17, .17), 3) for a in ("Front", "Back") for s in "LR"}
    return p


def _girar(arm, nome, x=0., z=0., somar=False):
    """Gira o osso em eixos do mundo (graus), em torno da junta. x positivo abaixa a cabeça."""
    b = arm.pose.bones[nome]
    base = b.bone.matrix_local.to_3x3()
    giro = Matrix.Rotation(math.radians(z), 3, "Z") @ Matrix.Rotation(math.radians(x), 3, "X")
    q = (base.inverted() @ giro @ base).to_quaternion()
    b.rotation_mode = "QUATERNION"
    b.rotation_quaternion = q @ b.rotation_quaternion if somar else q


def _apoiar(arm):
    """Baixa o corpo até as quatro pernas, abertas, alcançarem os cascos no chão."""
    b, desce = arm.pose.bones, 0
    for _ in range(40):
        falta = max((b[f"{a}LowLeg.{s}"].tail - b[f"{a}Ankle.{s}"].head).length for a in ("Front", "Back") for s in "LR")
        if falta < .002:
            return
        desce += max(falta / 2, .002)
        b["Body"].location = b["Body"].bone.matrix_local.to_3x3().inverted() @ Vector((0, 0, -desce))
        bpy.context.view_layer.update()
    raise RuntimeError(f"Casco a {falta * 1000:.0f} mm do chão")


def aplicar_postura(arm, quadro, p):
    """Congela a caminhada no quadro e aplica a postura por cima. A animação sai: o render a aplicaria de novo."""
    cena = bpy.context.scene
    cena.frame_set(quadro)
    pose = {b.name: (b.location.copy(), b.rotation_quaternion.copy()) for b in arm.pose.bones}
    arm.animation_data_clear()
    for b in arm.pose.bones:
        b.rotation_mode = "QUATERNION"
        b.location, b.rotation_quaternion = pose[b.name]
        if p["postura"] != "andando":
            b.location, b.rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
    if p["postura"] != "andando":
        for nome, d in p["patas"].items():
            b = arm.pose.bones[nome]
            b.location = b.bone.matrix_local.to_3x3().inverted() @ Vector((0, d, 0))
        g = p["pescoco"]
        if p["postura"] == "pastando":
            _girar(arm, "Body", x=3)
            _girar(arm, "Shoulders", x=.32 * g, z=.15 * p["virada"])
            _girar(arm, "Neck", x=.60 * g, z=.5 * p["virada"])
            _girar(arm, "Head", x=-.12 * g)
        else:
            _girar(arm, "Shoulders", x=.15 * g)
            _girar(arm, "Neck", x=.7 * g)
            _girar(arm, "Head", x=.15 * g)
    if p["postura"] != "pastando":
        _girar(arm, "Shoulders", z=.15 * p["virada"], somar=True)
        _girar(arm, "Neck", z=.5 * p["virada"], somar=True)
        _girar(arm, "Head", z=.35 * p["virada"], somar=True)
    bpy.context.view_layer.update()
    if p["postura"] != "andando":
        _apoiar(arm)


# ---------------------------------------------------------------- corpo


def sortear_corpo(r):
    """Como na versão 1, com tamanhos mais variados e úbere pequeno em vacas que não são de leite."""
    c = variacoes.sortear_corpo(r)
    c["largura"], c["comprimento"], c["altura"] = (round(r.uniform(a, b), 3) for a, b in ((.90, 1.14), (.88, 1.12), (.88, 1.14)))
    if c["tipo"] != "leiteira":
        c["ubere"] = round(r.uniform(.05, .4), 2)
    return c


def pintar_ubere(malha, r, tipo):
    """Na versão 1 o úbere era sempre branco. Aqui a cor da pelagem aparece nele, mais ou menos."""
    _, partes = variacoes.regioes(malha)
    fixo = malha.data.attributes["fixo"].data
    v = np.empty(len(fixo), np.float32)
    fixo.foreach_get("value", v)
    v[partes["ubere"]] = r.uniform(.25, .9) if tipo == "leiteira" else r.uniform(0, .35)
    fixo.foreach_set("value", v)


# ---------------------------------------------------------------- rebanho


def assar_vaca(arm, malha, nome):
    """Cópia parada da vaca atual (pose, corpo e pelagem), e devolve o modelo limpo para a próxima."""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    e = malha.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(e, preserve_all_data_layers=True, depsgraph=dg)
    me.transform(e.matrix_world)
    me.materials.clear()
    me.materials.append(malha.data.materials[0].copy())
    o = bpy.data.objects.new(nome, me)
    limpar(arm, malha)
    return o


def limpar(arm, malha):
    malha.shape_key_clear()
    arm.scale = (1, 1, 1)
    arm.animation_data_clear()
    for b in arm.pose.bones:
        b.rotation_mode = "QUATERNION"
        b.location, b.rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)


def criar_rebanho(r, arm, malha):
    """0 a 3 vacas de companhia. Não são anotadas, como acontece em boa parte das fotos reais."""
    vacas = []
    for i in range(r.choices([0, 1, 2, 3], [.4, .25, .2, .15])[0]):
        variacoes.animar({}, r.uniform(-10, 12))
        aplicar_postura(arm, r.randint(1, variacoes.QUADROS), sortear_postura(r))
        corpo = sortear_corpo(r)
        variacoes.aplicar_corpo(arm, malha, corpo)
        variacoes.aplicar_manchas(malha, r, corpo["tipo"])
        pintar_ubere(malha, r, corpo["tipo"])
        vacas.append(assar_vaca(arm, malha, f"companhia_{i}"))
    return vacas


def _circulos(x, y, giro):
    """O corpo visto de cima como 4 círculos ao longo do comprimento. A vaca olha para -Y."""
    return [Vector((x + math.sin(giro) * d, y - math.cos(giro) * d)) for d in (-.75, -.1, .55, 1.15)]


def espalhar_rebanho(r, vacas, col, cam):
    """Põe cada vaca num lugar livre: sem atravessar outra vaca, o muro, a cerca nem a câmera. Devolve quantas couberam."""
    ocupado = _circulos(0, 0, 0)
    paredes = {round(o.location.x, 2) for o in col.objects if o.name.startswith(("muro", "tabua", "cano"))}
    olho, n = cam.location.to_2d(), 0
    for o in vacas:
        for _ in range(60):
            a, d = r.uniform(0, 2 * math.pi), r.uniform(1.2, 9)
            giro = r.gauss(0, .35) + r.choice([0, math.pi]) if r.random() < .6 else r.uniform(0, 2 * math.pi)
            x, y = math.cos(a) * d, math.sin(a) * d
            c = _circulos(x, y, giro)
            na_frente = Vector((x, y)).dot(olho) > .25 * d * olho.length
            if (any((p - q).length < .95 for p in c for q in ocupado) or any((p - olho).length < 2.5 for p in c)
                    or any(min(p.x for p in c) - .5 < w < max(p.x for p in c) + .5 for w in paredes)
                    or (na_frente and r.random() < .85)):
                continue
            o.location, o.rotation_euler = (x, y, 0), (0, 0, giro)
            col.objects.link(o)
            ocupado += c
            n += 1
            break
    return n


# ---------------------------------------------------------------- cenário


def _material_cor(nome):
    """Material fosco com a cor guardada em cada vértice."""
    m = bpy.data.materials.new("cena_" + nome)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value, b.inputs["Specular IOR Level"].default_value = .9, .15
    a = n.new("ShaderNodeAttribute")
    a.attribute_name = "cor"
    l.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


def triangulos(col, nome, v, cores):
    """Um objeto só com todos os triângulos. v: (n, 3, 3) em metros; cores: (n, 3) lineares."""
    n = len(v)
    me = bpy.data.meshes.new("cena_" + nome)
    me.vertices.add(n * 3)
    me.vertices.foreach_set("co", v.astype(np.float32).ravel())
    me.loops.add(n * 3)
    me.loops.foreach_set("vertex_index", np.arange(n * 3, dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    a = me.attributes.new("cor", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.repeat(np.c_[cores, np.ones(n)], 3, 0).astype(np.float32).ravel())
    me.materials.append(_material_cor(nome))
    o = bpy.data.objects.new(nome, me)
    col.objects.link(o)
    return o


def capim(g, col, cam, seco, altura, quantidade):
    """Folhas de capim em tufos, mais densas perto da vaca e entre ela e a câmera."""
    olho = np.array(cam.location.to_2d())
    m = quantidade // 9
    perto = g.normal(0, 1, (m // 2, 2)) * (2.2, 2.6)
    t = g.uniform(0, .93, (m - m // 2, 1))
    caminho = olho * t + g.normal(0, 1, (len(t), 2)) * (.5 + 2.2 * (1 - t))
    longe = g.uniform(-16, 16, (m // 2, 2))
    tufo = np.r_[perto, caminho, longe]
    tufo = tufo[np.linalg.norm(tufo - olho, axis=1) > 1.1]
    p = np.repeat(tufo, 9, 0) + g.normal(0, .035, (len(tufo) * 9, 2))
    n = len(p)
    h = altura * np.repeat(g.lognormal(0, .35, len(tufo)), 9) * g.uniform(.5, 1.2, n)
    a = g.uniform(0, 2 * np.pi, n)
    larg = g.uniform(.003, .007, n)
    lado = np.c_[np.cos(a), np.sin(a), np.zeros(n)] * larg[:, None]
    base = np.c_[p, np.zeros(n)]
    ponta = base + np.c_[g.normal(0, .35, (n, 2)) * h[:, None], h]
    c1, c2 = ((.30, .23, .09), (.50, .42, .22)) if seco else ((.045, .09, .012), (.17, .26, .05))
    k = np.repeat(g.uniform(0, 1, len(tufo)), 9)[:, None] * .7 + g.uniform(0, .3, (n, 1))
    cor = np.array(c1) * (1 - k) + np.array(c2) * k
    triangulos(col, "capim", np.stack([base - lado, base + lado, ponta], 1), cor)


def sujeira(g, col, cam, quantidade, cores):
    """Palha, pedras e restos espalhados no chão sem capim."""
    p = np.r_[g.normal(0, 1, (quantidade, 2)) * 2.5, np.array(cam.location.to_2d()) * g.uniform(0, .9, (quantidade // 2, 1)) + g.normal(0, 1.3, (quantidade // 2, 2))]
    n = len(p)
    v = np.c_[p, np.full(n, .004)][:, None] + g.normal(0, 1, (n, 3, 3)) * (np.minimum(g.lognormal(-4.6, .6, n), .03)[:, None, None] * (1, 1, .25))
    a, b = np.array(cores[0]), np.array(cores[1])
    triangulos(col, "sujeira", v, a + (b - a) * g.uniform(0, 1, (n, 1)))


def arvore(g, col, x, y, tronco):
    """Tronco e copa feita de folhas soltas."""
    alto, raio = g.uniform(2.5, 7), g.uniform(1, 2.6)
    bpy.ops.mesh.primitive_cone_add(vertices=9, radius1=.06 * alto, radius2=.03 * alto, depth=alto, location=(x, y, alto / 2))
    o = bpy.context.object
    o.data.materials.append(tronco)
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)
    n, bolas = 5500, g.normal(0, 1, (7, 3)) * (raio * .55, raio * .55, raio * .4)
    d = g.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    p = bolas[g.integers(0, 7, n)] + d * raio * .6 * g.uniform(.5, 1, (n, 1)) ** .5 + (x, y, alto)
    v = p[:, None] + g.normal(0, 1, (n, 3, 3)) * .085
    claro = np.clip((d[:, 2] + 1) / 2, 0, 1)[:, None] * .7 + g.uniform(0, .3, (n, 1))
    tom = np.array((.02, .045, .010)) * (1 - claro) + np.array((.11, .17, .04)) * claro
    triangulos(col, "folhas", v, tom * g.uniform(.7, 1.3) * (g.uniform(.8, 1.5), 1, 1))


def morros(g, col, lado):
    """Linha de morros ou mata no fundo, para o horizonte não ser uma reta."""
    y = np.linspace(-90, 90, 400)
    z = sum(g.uniform(.3, 1) * np.sin(y * f + g.uniform(0, 6)) / (1 + 6 * f) for f in (.05, .11, .23, .9)) * g.uniform(1, 2.5) + g.uniform(2, 6)
    z = np.maximum(z, .2) + g.uniform(0, .5, len(y))
    x = np.full(len(y), -lado * g.uniform(45, 70))
    a, b = np.c_[x, y, np.zeros(len(y)) - 1], np.c_[x, y, z]
    v = np.r_[np.stack([a[:-1], a[1:], b[:-1]], 1), np.stack([a[1:], b[1:], b[:-1]], 1)]
    triangulos(col, "morros", v, np.array((.07, .10, .08)) * g.uniform(.6, 1.6) * g.uniform(.98, 1.02, (len(v), 1)))


def galpao(r, col, lado, caixa, material):
    """Telhado sobre a vaca, com pilares e cocho atrás dela."""
    t = r.uniform(.15, .45)
    m = material("cena_telha", (t * .7,) * 3, (t,) * 3, 3)
    fundo, alto = -lado * r.uniform(4, 9), r.uniform(2.8, 4)
    caixa(col, "telhado", (fundo / 2, 0, alto), (abs(fundo) + 2.5, 50, .08), m)
    for y in range(-24, 25, 4):
        caixa(col, "pilar", (-lado * 2.6, y + .8, alto / 2), (.18, .18, alto), m)
    caixa(col, "muro", (fundo, 0, .5), (.2, 50, r.uniform(1, 2.4)), m)


def tralha(r, col, lado, caixa, material):
    """Caixas e tambores de cores quaisquer atrás da vaca, para o modelo não associar tudo que é colorido à vaca."""
    for i in range(r.choice([0, 0, 1, 2, 3])):
        c = [r.uniform(.02, .6) for _ in range(3)]
        m = material("cena_tralha", c, [x * .7 for x in c], 8)
        x, y = -lado * r.uniform(1.4, 7), r.uniform(-5, 5)
        t = [r.uniform(.25, 1.1) for _ in range(3)]
        caixa(col, "tralha", (x, y, t[2] / 2), t, m).rotation_euler.z = r.uniform(0, 3)


def enriquecer(r, col, cam, lado, info, caixa, material):
    """Acrescenta à cena da versão 1 o que faltava. Chamar com a câmera já no lugar."""
    g = np.random.default_rng(r.getrandbits(32))
    for o in [o for o in col.objects if o.name.startswith("Icosphere")]:  # as moitas da versão 1 dão lugar às árvores
        bpy.data.objects.remove(o, do_unlink=True)
    rn = next(n for n in bpy.data.materials["cena_chao"].node_tree.nodes if n.type == "TEX_NOISE")
    rn.inputs["Roughness"].default_value = r.uniform(.65, .8)
    if info["fundo"] in ("horizonte", "muro") and not info["chao"].startswith("pasto") and r.random() < .6:
        galpao(r, col, lado, caixa, material)
        info["fundo"] = "galpao"
    if info["fundo"] != "galpao":
        if r.random() < .6:
            morros(g, col, lado)
        madeira = material("cena_tronco", (.05, .035, .022), (.16, .12, .08), 9)
        for _ in range(r.randint(5, 9) if info["fundo"] == "mato" else r.choice([0, 0, 1, 3])):
            arvore(g, col, -lado * r.uniform(7, 22), r.uniform(-16, 16), madeira)
    tralha(r, col, lado, caixa, material)
    if info["chao"].startswith("pasto"):
        info["capim_m"] = round(r.choice([r.uniform(.03, .09), r.uniform(.08, .2), r.uniform(.15, .32)]), 2)
        capim(g, col, cam, info["chao"] == "pasto seco", info["capim_m"], 110_000)
    else:
        sujeira(g, col, cam, 2500, ((.10, .07, .04), (.45, .36, .2)) if r.random() < .7 else ((.08, .08, .08), (.35, .34, .32)))


# ---------------------------------------------------------------- câmera


def por_camera(r, cena, cam, lado):
    """Câmera em volta da vaca: metade quase de lado, o resto de frente, de trás e em diagonal, às vezes cortando a vaca."""
    desvio = max(-60, min(60, r.gauss(0, 22))) if r.random() < .55 else r.uniform(-88, 88)
    a = math.radians(desvio)
    cam.data.sensor_width, cam.data.lens = 36, r.uniform(26, 110)
    perto = abs(desvio) < 50 and r.random() < .22  # a vaca não cabe inteira na foto
    tamanho = r.uniform(.95, 1.35) if perto else r.uniform(.35, .88)
    visto = max(1.5, 2.45 * abs(math.cos(a)) + .8 * abs(math.sin(a)))
    alvo = Vector((0, -.22 + (r.uniform(-.5, .5) if perto else 0), .72))
    dist = max(2.3, visto / tamanho * cam.data.lens / 36)
    altura = min(r.uniform(.5, 2.1) if r.random() < .8 else r.uniform(2.1, 3.4), .5 + .4 * dist)
    cam.location = (alvo.x + lado * math.cos(a) * dist, alvo.y - math.sin(a) * dist, altura)
    giro = (alvo - cam.location).to_track_quat("-Z", "Y") @ Matrix.Rotation(math.radians(r.gauss(0, 3)), 4, "Z").to_quaternion()
    cam.rotation_euler = giro.to_euler()
    cam.data.shift_x, cam.data.shift_y = r.uniform(-.10, .10), r.uniform(-.06, .06)
    cena.camera = cam
    return {"lado": "esquerdo" if lado > 0 else "direito", "desvio_graus": round(desvio, 1), "distancia_m": round(dist, 2),
            "lente_mm": round(cam.data.lens, 1), "altura_m": round(altura, 2)}


# ---------------------------------------------------------------- defeitos de foto


def _borrar(x, k, eixo):
    """Média de k pixels vizinhos no eixo."""
    if k < 2:
        return x
    p = [(0, 0)] * 3
    p[eixo] = (k // 2 + 1, k - k // 2 - 1)
    c = np.cumsum(np.pad(x, p, mode="edge"), axis=eixo, dtype=np.float64)
    a, b = [slice(None)] * 3, [slice(None)] * 3
    a[eixo], b[eixo] = slice(k, None), slice(None, -k)
    return ((c[tuple(a)] - c[tuple(b)]) / k).astype(np.float32)


def estragar(x, g):
    """Defeitos de câmera comum numa foto (altura, largura, RGB) de 0 a 1. Nada sai do lugar: os pontos continuam valendo."""
    alvo = g.uniform(.33, .55)  # exposição automática, como nos celulares
    x = x * np.clip(alvo / max(np.median(x), .02), .75, 1.9)
    quente = np.clip(g.normal(0, .05), -.1, .1)  # balanço de branco: mais amarelo ou mais azul
    x = x * (1 + quente, 1 + np.clip(g.normal(0, .01), -.02, .02), 1 - quente)
    cinza = x.mean(2, keepdims=True)
    x = cinza + (x - cinza) * g.uniform(.6, 1.15)
    x = (x - alvo) * g.uniform(.9, 1.35) + alvo
    if g.random() < .35:  # foto pequena ampliada
        k = int(g.integers(2, 4))
        a, l = x.shape[0] // k * k, x.shape[1] // k * k
        menor = x[:a, :l].reshape(a // k, k, l // k, k, 3).mean((1, 3))
        x[:a, :l] = menor.repeat(k, 0).repeat(k, 1)
        x = _borrar(_borrar(x, k, 0), k, 1)
    elif g.random() < .4:  # fora de foco ou movimento na horizontal
        k = int(g.integers(2, 5))
        x = _borrar(x, k, 1) if g.random() < .5 else _borrar(_borrar(x, k, 0), k, 1)
    x = x + g.normal(0, 1, (*x.shape[:2], 1)) * g.uniform(0, .03) * g.random() + g.normal(0, 1, x.shape) * g.uniform(0, .012)
    return np.clip(x, 0, 1).astype(np.float32)


def salvar_foto(png, jpg, r):
    """Lê o render, aplica os defeitos e grava o JPEG uma vez só."""
    im = bpy.data.images.load(str(png))
    l, a = im.size
    v = np.empty(l * a * 4, np.float32)
    im.pixels.foreach_get(v)
    v = v.reshape(a, l, 4)
    v[..., :3], v[..., 3] = estragar(v[..., :3], np.random.default_rng(r.getrandbits(32))), 1
    im.pixels.foreach_set(v.ravel())
    im.file_format, im.filepath_raw = "JPEG", str(jpg)
    im.save(quality=r.randint(45, 95))
    bpy.data.images.remove(im)
    png.unlink()
