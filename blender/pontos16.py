"""Marca no modelo os 16 pontos do projeto, na ordem do MOUNT-Cattle, como objetos vazios que seguem o esqueleto.

Pescoço e base da cauda ficam onde o APTv2 os marca: mediana de 61 clipes com a vaca de lado, em relação às raízes das
pernas (pescoço no meio da lateral, logo à frente do ombro; cauda no alto da garupa). Coluna = cernelha, como no
MOUNT-Cattle. "Joelho" de trás = jarrete. Raiz da perna = cotovelo (frente) e joelho anatômico (trás).
"""
import bpy
from mathutils import Matrix, Vector

NOMES = ["Head-top", "Neck", "Spine",
         "Right_front_leg_root", "Right_front_knee", "Right_front_hoof",
         "Left_front_leg_root", "Left_front_knee", "Left_front_hoof",
         "Coccyx",
         "Right_hind_leg_root", "Right_hind_knee", "Right_hind_hoof",
         "Left_hind_leg_root", "Left_hind_knee", "Left_hind_hoof"]


def definicoes(arm):
    """{ponto: (osso, posição em repouso, em metros)}. A vaca olha para -Y; o lado esquerdo dela é +X."""
    b = arm.data.bones
    d = {"Head-top": ("Head", b["Head"].head_local.copy()),
         "Neck": ("Shoulders", Vector((-.01, -.70, 1.10))),
         "Spine": ("Body", Vector((-.01, -.44, 1.30))),
         "Coccyx": ("Back", Vector((0, .77, 1.34)))}
    for lado, s in (("Right", "R"), ("Left", "L")):
        for perna, o in (("front", "Front"), ("hind", "Back")):
            d[f"{lado}_{perna}_leg_root"] = (f"{o}UpLeg.{s}", b[f"{o}UpLeg.{s}"].head_local.copy())
            d[f"{lado}_{perna}_knee"] = (f"{o}LowLeg.{s}", b[f"{o}LowLeg.{s}"].head_local.copy())
            casco = b[f"{o}Hoof.{s}"]
            d[f"{lado}_{perna}_hoof"] = (casco.name, (casco.head_local + casco.tail_local) / 2)
    return {n: d[n] for n in NOMES}


def pesos_da_pele(malha, pos, vizinhos=12):
    """Pesos dos ossos na pele em volta de pos, dos dois lados do corpo: {osso: peso}, somando 1."""
    ossos = {g.index: g.name for g in malha.vertex_groups}
    total = {}
    for lado in (1, -1):
        verts = [v for v in malha.data.vertices if v.co.x * lado > 0]
        perto = sorted(verts, key=lambda v: (v.co.y - pos.y) ** 2 + (v.co.z - pos.z) ** 2)[:vizinhos]
        for v in perto:
            for g in v.groups:
                total[ossos[g.group]] = total.get(ossos[g.group], 0) + g.weight
    soma = sum(total.values())
    return {o: w / soma for o, w in total.items() if w / soma > .001}


def marcar(arm, malha):
    """Cria os 16 objetos vazios (ponto_*) e os devolve na ordem do projeto."""
    vazios = []
    for nome, (osso, pos) in definicoes(arm).items():
        e = bpy.data.objects.get("ponto_" + nome)
        if e is None:
            e = bpy.data.objects.new("ponto_" + nome, None)
            bpy.context.scene.collection.objects.link(e)
        e.empty_display_type, e.empty_display_size, e.show_in_front = "SPHERE", .03, True
        if nome in ("Neck", "Spine"):  # a pele aqui mistura vários ossos: o ponto usa os mesmos pesos dela
            e.parent, e.parent_type = arm, "OBJECT"  # herda a escala do corpo
            e.matrix_parent_inverse, e.matrix_basis = Matrix(), Matrix.Translation(pos)
            c = e.constraints.get("pele") or e.constraints.new("ARMATURE")
            c.name = "pele"
            c.targets.clear()
            for o, w in pesos_da_pele(malha, pos).items():
                t = c.targets.new()
                t.target, t.subtarget, t.weight = arm, o, w
            vazios.append(e)
            continue
        bone = arm.data.bones[osso]
        e.parent, e.parent_type, e.parent_bone = arm, "BONE", osso
        e.matrix_parent_inverse = Matrix()
        # o pai de tipo osso tem origem na ponta (tail) do osso
        e.matrix_basis = (bone.matrix_local @ Matrix.Translation((0, bone.length, 0))).inverted() @ Matrix.Translation(pos)
        vazios.append(e)
    return vazios
