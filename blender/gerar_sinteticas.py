"""Gera imagens sintéticas de vacas com os 16 pontos anotados em COCO. Só para treino, nunca para avaliação.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python gerar_sinteticas.py -- \
    --saida ../data/synthetic/lote-teste --vacas 24 --fotos 1 --semente 0

Cada vaca sorteia corpo, manchas, postura e pata que manca (variacoes.py); cada foto sorteia câmera, luz, chão, fundo,
quadro da passada e cerca na frente. A mesma semente repete o mesmo lote. "vaca" no json identifica o animal: para
separar os dados, use esse campo, não a foto.
Visibilidade: 2 = visível, 1 = escondido atrás de algo, 0 = fora da foto.
--versao 2 (versao2.py) acrescenta posturas, rebanho, capim, câmera em volta da vaca e defeitos de foto. A 1 é a do E2.
--conferir grava também a máscara da vaca e uma foto só com os pontos, para testar as anotações.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pontos16  # noqa: E402
import variacoes  # noqa: E402
import versao2  # noqa: E402

LARGURA, ALTURA = 960, 640
# Quanto pode haver de corpo entre a câmera e o ponto (m) e ele ainda contar como visível: os pontos ficam dentro da perna.
FOLGA = {"root": .20, "knee": .10, "hoof": .09, "Neck": .22, "Spine": .15, "Coccyx": .15, "Head-top": .25}

def novo_material(nome, cor1, cor2, escala, rugosidade=.95, relevo=.0):
    m = bpy.data.materials.new(nome)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = rugosidade
    coord, ruido, rampa = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeTexNoise"), n.new("ShaderNodeValToRGB")
    ruido.inputs["Scale"].default_value, ruido.inputs["Detail"].default_value = escala, 12
    rampa.color_ramp.elements[0].position, rampa.color_ramp.elements[1].position = .35, .68
    rampa.color_ramp.elements[0].color, rampa.color_ramp.elements[1].color = (*cor1, 1), (*cor2, 1)
    l.new(coord.outputs["Position"], ruido.inputs["Vector"])  # em metros, para a textura não esticar com o objeto
    l.new(ruido.outputs[0], rampa.inputs[0])
    l.new(rampa.outputs[0], b.inputs["Base Color"])
    if relevo:
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = relevo, .05
        l.new(ruido.outputs[0], bump.inputs["Height"])
        l.new(bump.outputs[0], b.inputs["Normal"])
    return m


def caixa(col, nome, centro, tamanho, material):
    bpy.ops.mesh.primitive_cube_add(size=1, location=centro)
    o = bpy.context.object
    o.name, o.scale = nome, tamanho
    o.data.materials.append(material)
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)
    return o


def montar_cena(r, cena, col):
    """Chão, céu, sol e fundo novos. Devolve a descrição do que foi sorteado."""
    for o in list(col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for m in [m for m in bpy.data.materials if m.name.startswith("cena_")]:
        bpy.data.materials.remove(m)

    chao = r.choice(["pasto", "pasto seco", "terra", "concreto"])
    c1, c2, escala, relevo = {"pasto": ((.030, .055, .010), (.10, .16, .035), 6, 1), "pasto seco": ((.13, .10, .035), (.34, .27, .12), 7, 1),
                              "terra": ((.09, .055, .032), (.24, .16, .10), 3, .8), "concreto": ((.16, .155, .14), (.33, .32, .29), 1.5, .3)}[chao]
    k = r.uniform(.75, 1.3)
    mat = novo_material("cena_chao", [x * k for x in c1], [x * k for x in c2], escala, relevo=relevo)
    caixa(col, "chao", (0, 0, -.05), (160, 160, .1), mat)

    lado = r.choice([1, -1])  # de que lado da vaca a câmera fica (+1 = esquerdo)
    fundo = r.choice(["horizonte", "muro", "cerca", "mato"])
    if fundo == "muro":
        t = r.uniform(.12, .5)
        m = novo_material("cena_muro", (t, t * r.uniform(.8, 1), t * r.uniform(.6, .9)), (t * 1.4, t * 1.3, t * 1.15), 2)
        caixa(col, "muro", (-lado * r.uniform(1.6, 5), 0, 1.2), (.2, 60, r.uniform(2, 5)), m)
    if fundo in ("cerca", "mato"):
        m = novo_material("cena_madeira", (.07, .045, .025), (.22, .16, .10), 9)
        x = -lado * r.uniform(1.3, 3)
        for z in (.45, .85, 1.25):
            caixa(col, "tabua", (x, 0, z), (.04, 40, .10), m)
        for y in range(-18, 19, 2):
            caixa(col, "poste", (x, y + .3, .7), (.12, .12, 1.4), m)
    if fundo == "mato":
        folhas = novo_material("cena_folhas", (.012, .025, .006), (.07, .12, .025), 5, relevo=1)
        for _ in range(26):
            raio = r.uniform(.8, 2.6)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=raio, location=(-lado * r.uniform(6, 14), r.uniform(-18, 18), raio * .5))
            o = bpy.context.object
            d = o.modifiers.new("folhas", "DISPLACE")
            d.texture = bpy.data.textures.get("cena_nuvem") or bpy.data.textures.new("cena_nuvem", "CLOUDS")
            d.texture.noise_scale, d.strength, d.texture_coords = .35, .9, "GLOBAL"
            o.data.materials.append(folhas)
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
    frente = r.random() < .2
    if frente:  # cerca entre a câmera e a vaca
        m = novo_material("cena_ferro", (.10, .10, .10), (.28, .27, .25), 12, .5)
        for z in (r.uniform(.3, .5), r.uniform(.75, .95)):
            caixa(col, "cano", (lado * .95, 0, z), (.045, 30, .045), m)
        caixa(col, "poste", (lado * .95, r.uniform(-1.2, 1.2), .6), (.07, .07, 1.2), m)

    tempo = r.choice(["sol", "sol", "nublado", "fim de tarde"])
    alto, energia, angulo, cor, ceu, forca = {
        "sol": ((35, 70), (3.5, 5.5), .01, (1, .96, .90), ((.55, .68, .85), (.13, .28, .62)), (.9, 1.4)),
        "nublado": ((50, 85), (.4, 1), .6, (1, 1, 1), ((.75, .77, .80), (.50, .54, .60)), (1.2, 1.8)),
        "fim de tarde": ((10, 25), (3, 5), .02, (1, .74, .48), ((.85, .60, .42), (.22, .30, .50)), (.7, 1.1))}[tempo]
    luz = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
    col.objects.link(luz)
    luz.data.energy, luz.data.angle, luz.data.color = r.uniform(*energia), angulo, cor
    luz.rotation_euler = (math.radians(90 - r.uniform(*alto)), 0, r.uniform(0, 2 * math.pi))
    mundo = cena.world = bpy.data.worlds.get("cena_ceu") or bpy.data.worlds.new("cena_ceu")
    mundo.use_nodes = True
    n, l = mundo.node_tree.nodes, mundo.node_tree.links
    n.clear()
    coord, sep, rampa = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeValToRGB")
    fundo_no, saida = n.new("ShaderNodeBackground"), n.new("ShaderNodeOutputWorld")
    rampa.color_ramp.elements[0].color, rampa.color_ramp.elements[1].color = (*ceu[0], 1), (*ceu[1], 1)
    rampa.color_ramp.elements[1].position = .6
    fundo_no.inputs["Strength"].default_value = r.uniform(*forca)
    l.new(coord.outputs["Generated"], sep.inputs[0])
    l.new(sep.outputs["Z"], rampa.inputs[0])
    l.new(rampa.outputs[0], fundo_no.inputs[0])
    l.new(fundo_no.outputs[0], saida.inputs[0])
    return lado, {"chao": chao, "fundo": fundo, "tempo": tempo, "cerca_na_frente": frente}


def por_camera(r, cena, cam, lado):
    """Vaca quase de lado, como no uso real. A distância sai do ângulo da lente e do tamanho desejado na foto."""
    desvio = max(-50, min(50, r.gauss(0, 20)))  # 0 = de lado; positivo = câmera mais para a frente da vaca
    cam.data.sensor_width, cam.data.lens = 36, r.uniform(28, 85)
    tamanho = r.uniform(.45, .80)
    a = math.radians(desvio)
    alvo = Vector((0, -.22, .72))
    dist = 2.45 / tamanho * cam.data.lens / 36
    altura = r.uniform(.7, 2.0)
    cam.location = (alvo.x + lado * math.cos(a) * dist, alvo.y - math.sin(a) * dist, altura)
    giro = (alvo - cam.location).to_track_quat("-Z", "Y") @ Matrix.Rotation(math.radians(r.gauss(0, 1.5)), 4, "Z").to_quaternion()
    cam.rotation_euler = giro.to_euler()
    cam.data.shift_x, cam.data.shift_y = r.uniform(-.06, .06), r.uniform(-.05, .05)
    cena.camera = cam
    return {"lado": "esquerdo" if lado > 0 else "direito", "desvio_graus": round(desvio, 1), "distancia_m": round(dist, 2),
            "lente_mm": round(cam.data.lens, 1), "altura_m": round(altura, 2)}


def na_foto(cena, cam, p):
    u = world_to_camera_view(cena, cam, p)
    return u.x * LARGURA, (1 - u.y) * ALTURA, u.z


def anotar(cena, cam, malha, vazios):
    dg = bpy.context.evaluated_depsgraph_get()
    olho = cam.matrix_world.translation
    pontos = []
    for nome, e in zip(pontos16.NOMES, vazios):
        p = e.evaluated_get(dg).matrix_world.translation
        x, y, z = na_foto(cena, cam, p)
        if not (0 <= x < LARGURA and 0 <= y < ALTURA and z > 0):
            pontos += [0, 0, 0]
            continue
        d = p - olho
        bateu, onde, *_ = cena.ray_cast(dg, olho, d.normalized(), distance=d.length)
        folga = next(v for k, v in FOLGA.items() if k in nome)
        pontos += [round(x, 2), round(y, 2), 1 if bateu and (p - onde).length > folga else 2]
    m = malha.evaluated_get(dg)
    me = m.to_mesh()
    xy = [na_foto(cena, cam, m.matrix_world @ v.co)[:2] for v in me.vertices]
    m.to_mesh_clear()
    x0, x1 = max(0, min(p[0] for p in xy)), min(LARGURA, max(p[0] for p in xy))
    y0, y1 = max(0, min(p[1] for p in xy)), min(ALTURA, max(p[1] for p in xy))
    return [round(v, 2) for v in (x0, y0, x1 - x0, y1 - y0)], pontos


def enquadrar(r, cena, cam, malha, vazios, lado):
    """Sorteia a câmera da versão 2 até sobrarem pelo menos 8 pontos dentro da foto, 5 deles à vista."""
    for _ in range(50):
        info = versao2.por_camera(r, cena, cam, lado)
        bpy.context.view_layer.update()
        vistos = anotar(cena, cam, malha, vazios)[1][2::3]
        if sum(v > 0 for v in vistos) >= 8 and vistos.count(2) >= 5:
            return info
    raise SystemExit("Não achou enquadramento com 8 pontos")


def conferir(cena, col, malha, vazios, pasta, nome):
    """Máscara da vaca e bolinhas nos 16 pontos, feitas pelo próprio render, para comparar com as anotações."""
    motor, transp, vista = cena.render.engine, cena.render.film_transparent, cena.view_settings.view_transform
    cena.render.film_transparent, cena.view_settings.view_transform = True, "Standard"
    cena.render.image_settings.file_format, cena.render.image_settings.color_mode = "PNG", "RGBA"
    lista = [o for o in col.objects if o.type == "MESH"]
    for o in lista:
        o.hide_render = True
    cena.render.filepath = str(pasta / f"{nome}_mascara.png")
    bpy.ops.render.render(write_still=True)
    malha.hide_render = True
    dg = bpy.context.evaluated_depsgraph_get()
    bolas = []
    for i, e in enumerate(vazios):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.02, location=e.evaluated_get(dg).matrix_world.translation)
        bolas.append(bpy.context.object)
    for i, b in enumerate(bolas):
        for o in bolas:
            o.hide_render = o is not b
        cena.render.filepath = str(pasta / f"{nome}_ponto{i:02d}.png")
        cena.render.resolution_percentage = 100
        bpy.ops.render.render(write_still=True)
    for b in bolas:
        bpy.data.objects.remove(b, do_unlink=True)
    malha.hide_render = False
    for o in lista:
        o.hide_render = False
    cena.render.engine, cena.render.film_transparent, cena.view_settings.view_transform = motor, transp, vista


def sortear_manqueira(r):
    """40% normais, 40% mancando de trás (calibrado) e 20% da frente (não calibrado)."""
    grupo = r.choices(["normal", "traseira", "dianteira"], [.4, .4, .2])[0]
    if grupo == "normal":
        return None, 0.0
    return f"{grupo} {r.choice(['esquerda', 'direita'])}", round(r.uniform(.3, 2), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default=str(Path(__file__).resolve().parent / "cow-caminhada-calibrada.blend"))
    p.add_argument("--saida", required=True)
    p.add_argument("--vacas", type=int, default=24)
    p.add_argument("--inicio", type=int, default=0, help="número da primeira vaca, para gerar em partes")
    p.add_argument("--fotos", type=int, default=1, help="por vaca")
    p.add_argument("--parte", action="store_true", help="grava parte_NNNNN.json, para juntar_partes.py")
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--conferir", type=int, default=0, help="confere a primeira foto das primeiras N vacas")
    p.add_argument("--versao", type=int, choices=(1, 2), default=1)
    p.add_argument("--rascunho", action="store_true", help="metade do tamanho e menos amostras, só para olhar")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    saida = Path(a.saida).resolve()
    (saida / "imagens").mkdir(parents=True, exist_ok=True)
    if a.conferir:
        (saida / "conferencia").mkdir(exist_ok=True)
    if a.versao == 2 and a.fotos != 1:
        p.error("a versão 2 faz uma foto por vaca")
    imagens, anotacoes = [], []
    for k in range(a.inicio, a.inicio + a.vacas):
        r = random.Random(f"{a.semente}-vaca-{k}")
        bpy.ops.wm.open_mainfile(filepath=str(Path(a.modelo).resolve()), use_scripts=False)
        cena = bpy.context.scene
        arm, malha = bpy.data.objects["Vaca_esqueleto"], bpy.data.objects["Vaca_malha"]
        rebanho, pose = [], None
        if a.versao == 2:
            rebanho = versao2.criar_rebanho(r, arm, malha)
            pose = versao2.sortear_postura(r)
        pata, intensidade = sortear_manqueira(r)
        if pose and pose["postura"] != "andando":  # parada ou pastando não dá para dizer que manca
            pata, intensidade = None, 0.0
        postura = round(r.uniform(-10, 12), 1)
        variacoes.animar(variacoes.manqueira(pata, intensidade), postura)
        corpo = (versao2 if a.versao == 2 else variacoes).sortear_corpo(r)
        variacoes.aplicar_corpo(arm, malha, corpo)
        vaca = {"vaca": f"{a.semente:03d}-{k:05d}", "manca": pata, "intensidade": intensidade,
                "manqueira_calibrada": not (pata or "").startswith("dianteira"), "postura_pescoco": postura, "corpo": corpo,
                **variacoes.aplicar_manchas(malha, r, corpo["tipo"])}
        if a.versao == 2:
            vaca |= pose
            versao2.pintar_ubere(malha, r, corpo["tipo"])
        vazios = pontos16.marcar(arm, malha)
        col = bpy.data.collections.new("cena")
        cena.collection.children.link(col)
        cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
        cena.collection.objects.link(cam)
        cena.render.engine = "BLENDER_EEVEE"
        cena.eevee.taa_render_samples = 32
        cena.eevee.use_raytracing = True
        cena.render.resolution_x, cena.render.resolution_y, cena.render.resolution_percentage = LARGURA, ALTURA, 100
        if a.rascunho:
            cena.eevee.taa_render_samples, cena.render.resolution_percentage = 8, 50
        for f in range(a.fotos):
            r = random.Random(f"{a.semente}-vaca-{k}-foto-{f}")
            nome, numero = f"sint_{a.semente:03d}_{k:05d}_{f:02d}", k * a.fotos + f + 1
            quadro = r.randint(1, int(arm["quadros_por_passada"]))
            cena.frame_set(quadro)
            lado, info = montar_cena(r, cena, col)
            if a.versao == 2:
                versao2.aplicar_postura(arm, quadro, pose)
                camera = enquadrar(r, cena, cam, malha, vazios, lado)
                info |= camera
                versao2.enriquecer(r, col, cam, lado, info, caixa, novo_material)
                info["companhia"] = versao2.espalhar_rebanho(r, rebanho, col, cam)
            else:
                info |= por_camera(r, cena, cam, lado)
            cena.view_settings.exposure = r.uniform(-.1, .7)
            bpy.context.view_layer.update()
            caixa_vaca, pontos = anotar(cena, cam, malha, vazios)
            if corpo["cupim"] > variacoes.CUPIM_SEM_COLUNA:  # a cernelha some sob o cupim: ponto não anotado
                j = 3 * pontos16.NOMES.index("Spine")
                pontos[j:j + 3] = [0, 0, 0]
            cena.render.image_settings.file_format, cena.render.image_settings.color_mode = "JPEG", "RGB"
            cena.render.image_settings.quality = r.randint(75, 95)
            cena.render.filepath = str(saida / "imagens" / f"{nome}.jpg")
            if a.versao == 2:
                png = saida / "imagens" / f"{nome}.png"
                cena.render.image_settings.file_format, cena.render.filepath = "PNG", str(png)
                bpy.ops.render.render(write_still=True)
                versao2.salvar_foto(png, png.with_suffix(".jpg"), r)
            else:
                bpy.ops.render.render(write_still=True)
            imagens.append({"id": numero, "file_name": f"imagens/{nome}.jpg", "width": LARGURA, "height": ALTURA,
                            "quadro": quadro, **vaca, **info})
            anotacoes.append({"id": numero, "image_id": numero, "category_id": 1, "iscrowd": 0, "bbox": caixa_vaca,
                              "area": round(caixa_vaca[2] * caixa_vaca[3], 1), "keypoints": pontos,
                              "num_keypoints": sum(v > 0 for v in pontos[2::3])})
            if f == 0 and k - a.inicio < a.conferir:
                conferir(cena, col, malha, vazios, saida / "conferencia", nome)
            print("OK", nome, corpo["tipo"], vaca["pelagem"], pata, intensidade, flush=True)
    arquivo = saida / (f"parte_{a.inicio:05d}.json" if a.inicio or a.parte else "anotacoes.json")
    temporario = arquivo.with_suffix(".tmp")
    temporario.write_text(json.dumps({
        "info": {"description": "Vacas sintéticas, só para treino", "semente": a.semente,
                 **({"versao": 2} if a.versao == 2 else {}), "creditos": "ver CREDITOS.md"},
        "images": imagens, "annotations": anotacoes,
        "categories": [{"id": 1, "name": "cow", "keypoints": pontos16.NOMES}]}, ensure_ascii=False), encoding="utf-8")
    temporario.replace(arquivo)


main()
