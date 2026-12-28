"""Refaz as juntas e os pesos da pele do modelo "Cow Idle". Uso no README.md."""
import bpy,sys
import numpy as np
from collections import defaultdict
from mathutils import Vector
from mathutils.kdtree import KDTree
dst=sys.argv[-1]; D=bpy.data
o=D.objects['Cow_Body_material43_0.001']; arm=D.objects['Armature']; me=o.data
D.objects.remove(D.objects['Icosphere'])
for a in list(D.actions): D.actions.remove(a)      # o balanco parado foi feito para os ossos antigos
arm.animation_data_clear()
def sm(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
# ---------- pesos antigos (n x grupo)
G=[g.name for g in o.vertex_groups]; gi={n:i for i,n in enumerate(G)}
v=np.array([x.co for x in me.vertices]); n=len(v); W=np.zeros((n,len(G)))
for i,x in enumerate(me.vertices):
    for g in x.groups: W[i,g.group]=g.weight
W/=np.maximum(W.sum(1,keepdims=True),1e-9)
# ---------- ossos
F=dict(sho=(.150,-.500,1.12),elb=(.135,-.440,.66),knee=(.1272,-.480,.355),fet=(.121,-.490,.110),toe=(.134,-.590,.03),sole=(.134,-.545,0))
B=dict(knee=(.1985,.795,.465),fet=(.184,.795,.120),toe=(.197,.700,.03),sole=(.197,.740,0))
bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode='EDIT'); eb=arm.data.edit_bones
def new(name,h,t,parent,s,fwd=True):
    b=eb.get(name) or eb.new(name); b.use_connect=False; b.head=(h[0]*s,h[1],h[2]); b.tail=(t[0]*s,t[1],t[2]); b.parent=eb[parent]; b.align_roll(Vector((0,-1,0)) if fwd else Vector((0,0,1))); return b
for s,S in((1,'L'),(-1,'R')):
    new('FrontLeg.'+S,F['sho'],F['elb'],'Body',s); new('FrontUpLeg.'+S,F['elb'],F['knee'],'FrontLeg.'+S,s); new('FrontLowLeg.'+S,F['knee'],F['fet'],'FrontUpLeg.'+S,s)
    h=eb['BackLeg.L'].tail.copy() if S=='L' else hipL; hipL=h
    new('BackLeg.'+S,(.150,.640,1.08),h,'Body',s); new('BackUpLeg.'+S,h,B['knee'],'BackLeg.'+S,s); new('BackLowLeg.'+S,B['knee'],B['fet'],'BackUpLeg.'+S,s)
    for A,Q in(('Front',F),('Back',B)):
        new(f'{A}Hoof.{S}',Q['fet'],Q['toe'],f'{A}LowLeg.{S}',s,False)
        c=new(f'{A}Foot.{S}',Q['sole'],(Q['sole'][0],Q['sole'][1]-.25,0),'root',s,False); c.use_deform=False
        a=new(f'{A}Ankle.{S}',Q['fet'],Q['toe'],f'{A}Foot.{S}',s,False); a.use_deform=False
for s,S in((1,'L'),(-1,'R')):        # guias: joelho aponta para a frente, jarrete para tras
    for A,Q,dy in(('Front',F,-.7),('Back',B,.7)):
        k=Q['knee']; c=new(f'{A}Pole.{S}',(k[0],k[1]+dy,k[2]),(k[0],k[1]+dy,k[2]+.12),'Body',s); c.use_deform=False
eb['root'].use_deform=False
bpy.ops.object.mode_set(mode='POSE')
for S in 'LR':
    for A in('Front','Back'):
        low=arm.pose.bones[f'{A}LowLeg.{S}']; c=low.constraints.new('IK'); c.name='casco no chao'; c.target=arm; c.subtarget=f'{A}Ankle.{S}'; c.chain_count=2
        c.pole_target=arm; c.pole_subtarget=f'{A}Pole.{S}'; best=None
        for ang in(-90,90,0,180):                      # fica com o angulo que mantem a pose original
            c.pole_angle=np.radians(ang); bpy.context.view_layer.update()
            e=max(abs(low.matrix[i][j]-low.bone.matrix_local[i][j]) for i in range(3) for j in range(4))
            if best is None or e<best[0]: best=(e,ang)
        c.pole_angle=np.radians(best[1]); print('guia',A,S,'angulo',best[1],'erro',round(best[0],5))
        c=arm.pose.bones[f'{A}Hoof.{S}'].constraints.new('COPY_ROTATION'); c.target=arm; c.subtarget=f'{A}Ankle.{S}'
bpy.ops.object.mode_set(mode='OBJECT')
# ---------- pesos novos, calculados no lado esquerdo e espelhados
N=G+[f'{A}Hoof.{S}' for A in('Front','Back') for S in'LR']; ni={k:i for i,k in enumerate(N)}
V=np.zeros((n,len(N))); V[:,:len(G)]=W
q=v.copy(); z,y=q[:,2],q[:,1]; left=q[:,0]>=0
fr=(y<-.25)&left; hi=(y>.35)&left
low3=[ni[k+'.L'] for k in('FrontUpLeg','FrontLowLeg','FrontFoot')]
V[:,ni['FrontLeg.L']]+=V[:,low3].sum(1)*fr; V[np.ix_(fr,low3)]=0
e,k=np.array(F['elb']),np.array(F['knee']); t=np.clip((z-k[2])/(e[2]-k[2]),0,1.2)[:,None]; axis=k+(e-k)*t; d=np.hypot(q[:,0]-axis[:,0],y-axis[:,1])
chest=np.clip(np.maximum(axis[:,1]-y,axis[:,0]-q[:,0])/.05,0,1)   # 1 = lado do peito, onde a pata nao pode puxar a pele
limb=np.where(z<.405,1.,(1-sm(z,.45,.70))*(1-sm(d,.065+.015*(1-chest),.125+.085*(1-chest))))*fr
V[fr]*=(1-limb[fr])[:,None]
# o peito fica com o tronco: tira do osso do ombro o que esta longe da pata ou perto do meio do corpo
s0=np.array(F['sho']); t=np.clip((z-e[2])/(s0[2]-e[2]),0,1)[:,None]; ax=e+(s0-e)*t; d=np.hypot((q[:,0]-ax[:,0])*.6,y-ax[:,1])
keep=(1-sm(d,.08,.20))*sm(q[:,0],.05,.12); lost=V[:,ni['FrontLeg.L']]*(1-np.where(z<.405,1,keep*limb+keep*(1-limb)*sm(z,.42,.60)))*fr
V[:,ni['FrontLeg.L']]-=lost; V[:,ni['Torso']]+=lost*sm(y,-.62,-.42); V[:,ni['Shoulders']]+=lost*(1-sm(y,-.62,-.42))
# escapula: a pele do ombro acompanha o osso, perdendo forca para cima e para o meio do corpo
s0=np.array(F['sho']); t=np.clip((z-e[2])/(s0[2]-e[2]),0,1)[:,None]; ax=e+(s0-e)*t; d=np.hypot((q[:,0]-ax[:,0])*.8,y-ax[:,1])
sh=.85*(1-sm(z,.80,1.16))*(1-sm(d,.07,.24))*fr; old=V[:,ni['FrontLeg.L']].copy(); none=(V.sum(1)<1e-6)&fr; V[none,ni['Torso']]=1; V[fr]/=np.maximum(V[fr].sum(1,keepdims=True),1e-9); V[fr]*=(1-limb[fr])[:,None]; old=V[:,ni['FrontLeg.L']].copy(); body=1-limb-old; add=np.clip(sh*(1-limb)-old,0,None)
others=[i for i,g in enumerate(N) if g not in('FrontLeg.L','FrontUpLeg.L','FrontLowLeg.L','FrontHoof.L')]
V[np.ix_(fr,others)]*=np.clip(1-add/np.maximum(body,1e-6),0,1)[fr][:,None]; V[:,ni['FrontLeg.L']]+=add
up=sm(z,k[2]-.045,k[2]+.045); hoof=1-sm(z,F['fet'][2]-.03,F['fet'][2]+.03)
for name,w in(('FrontUpLeg.L',up),('FrontLowLeg.L',(1-up)*(1-hoof)),('FrontHoof.L',(1-up)*hoof)): V[:,ni[name]]+=limb*w
# atras: articulacao boa, so separa canela e casco no boleto
bl=(V[:,ni['BackLowLeg.L']]+V[:,ni['BackFoot.L']])*hi; bl=np.where(hi&(z<.30),1.,bl); clean=hi&(z<.30); V[clean]=0
hoof=1-sm(z,B['fet'][2]-.03,B['fet'][2]+.03)
V[hi,ni['BackLowLeg.L']]=(bl*(1-hoof))[hi]; V[hi,ni['BackHoof.L']]=(bl*hoof)[hi]; V[hi,ni['BackFoot.L']]=0
right=[i for i,g in enumerate(N) if g.endswith('.R')]; V[np.ix_(left,right)]=0
V/=np.maximum(V.sum(1,keepdims=True),1e-9)
# vertices duplicados do glTF contam como um so
kd=KDTree(n); [kd.insert(p,i) for i,p in enumerate(v)]; kd.balance()
uid=-np.ones(n,int); m=0
for i in range(n):
    if uid[i]<0:
        for _,j,_ in kd.find_range(v[i],1e-5): uid[j]=m
        m+=1
E=np.array([e.vertices[:] for e in me.edges]); U=np.unique(np.sort(uid[E],1),axis=0); U=U[U[:,0]!=U[:,1]]
first=np.zeros(m,int); first[uid]=np.arange(n); X=V[first]; pz,py,px=v[first,2],v[first,1],v[first,0]
act=((py<-.2)&(pz>.40)&(pz<1.2)|(py>.35)&(pz>.35)&(pz<.95))&(px>=-1e-6)
deg=np.bincount(U.ravel(),minlength=m)[:,None]
for _ in range(9):   # suaviza so onde a pata entra no corpo
    a=np.zeros_like(X); np.add.at(a,U[:,0],X[U[:,1]]); np.add.at(a,U[:,1],X[U[:,0]]); a/=np.maximum(deg,1); X[act]=.5*X[act]+.5*a[act]
# pecas soltas atras do boleto: peso unico, igual ao da pele mais perto
par=list(range(m))
def f(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for a,b in U: par[f(a)]=f(b)
comp=defaultdict(list); [comp[f(i)].append(i) for i in range(m)]
main=max(comp.values(),key=len); mk=KDTree(len(main)); [mk.insert(v[first[i]],i) for i in main]; mk.balance(); claws=0
for ix in comp.values():
    if pz[ix].max()<.2 and len(ix)<400:
        w=np.mean([X[mk.find(v[first[i]])[1]] for i in ix],0); X[ix]=w; claws+=1
# espelha
ku=KDTree(m); [ku.insert(v[first[i]],i) for i in range(m)]; ku.balance()
sw=np.array([ni[g[:-1]+'R'] if g.endswith('.L') else ni[g[:-1]+'L'] if g.endswith('.R') else i for i,g in enumerate(N)]); worst=0; X0=X.copy()
for i in range(m):
    if px[i]<-1e-6:
        c=v[first[i]]; _,j,dd=ku.find((-c[0],c[1],c[2])); worst=max(worst,dd); X[i]=X0[j][sw]
    elif px[i]<1e-6: X[i]=(X0[i]+X0[i][sw])/2
# no maximo 4 ossos por vertice
cut=np.sort(X,1)[:,-4][:,None]; X=np.where(X>=np.maximum(cut,1e-3),X,0); X/=X.sum(1,keepdims=True); V=X[uid]
o.vertex_groups.clear()
for j,g in enumerate(N):
    ix=np.flatnonzero(V[:,j]>0)
    if len(ix):
        h=o.vertex_groups.new(name=g)
        for i in ix: h.add([int(i)],float(V[i,j]),'REPLACE')
bad=[g.name for g in o.vertex_groups if not arm.data.bones[g.name].use_deform]
print("OK pecas",claws,"erro espelho",round(worst,5),"soma pesos",V.sum(1).min().round(4),V.sum(1).max().round(4),"grupos em osso de controle",bad)
arm.name='Vaca_esqueleto'; o.name='Vaca_malha'
bpy.ops.wm.save_as_mainfile(filepath=dst,compress=True)
