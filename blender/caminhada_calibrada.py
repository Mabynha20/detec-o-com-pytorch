"""Caminhada normal da vaca, em loop e sem sair do lugar (o chao anda para tras). Uso no README.md."""
import bpy,sys,json
import numpy as np
from mathutils import Matrix,Vector,Quaternion
N,FPS,DUTY,A=46,30,.65,.39            # quadros por passada, fps, fracao do ciclo com casco no chao, meio percurso no apoio (m)
STRIDE=2*A/DUTY; SPEED=STRIDE*FPS/N   # m e m/s
START={'Back.L':0,'Front.L':10/46,'Back.R':.5,'Front.R':33/46}   # ordem do passo: tras E, frente E, tras D, frente D
import os
# ajustado aos 167 clipes saudaveis de Cevik et al. 2026 (doi:10.5281/zenodo.24749537)
PR={"MF": 0.5525, "LF": 0.0371, "PF": 31.9077, "UPF": 0.0767, "RF": 0.6135, "LB": 0.0283, "PB": 25.4792, "UPB": 0.0579, "RB": 0.3, "MB": 0.6659, "BZ": -0.006, "NECK": 15, "HEAD": 5, "bz": [4.461967928240828, -5.393592699430525], "bp": [-0.6966687673145301, 0.08162929734462562], "to": [1.2616497728264349, 0.7966130870451504], "sh": [1.633391610586704, 0.7545210158643819], "nk": [-1.1494438684809667, -2.3483179181901668]}
PR|=json.loads(os.environ.get('PR','{}')); LF,LB,PF,PB,UPF,UPB,MF,MB,BZ=[PR.get(k,d) for k,d in(('LF',.02),('LB',.02),('PF',25),('PB',20),('UPF',.035),('UPB',.035),('MF',.5505),('MB',.664),('BZ',-.028))]
TR={k:complex(*PR.get(k,(0,0))) for k in('bz','bp','to','sh','nk')}   # balanco do tronco, 2 vezes por passada (mm ou graus)
def two(k,t): return (TR[k]*np.exp(4j*np.pi*t)).real
NECK,HEAD=PR.get('NECK',10),PR.get('HEAD',4)   # cabeca baixa, como nas vacas medidas (graus)
LIFT={'Front':LF,'Back':LB}; REACH={'Front':PR.get('RF',.52),'Back':PR.get('RB',.36)}; MAXL={'Front':MF,'Back':MB}; CENTER={'Front':.0,'Back':-.03}
arm=bpy.data.objects['Vaca_esqueleto']; pb=arm.pose.bones; sc=bpy.context.scene
def curve(u,ks):                      # passa pelos pontos com derivada suave (pchip simples)
    x,y=np.array(ks,float).T; h=np.diff(x); d=np.diff(y)/h; m=np.zeros(len(x))
    for i in range(1,len(x)-1):
        if d[i-1]*d[i]>0: m[i]=2*d[i-1]*d[i]/(d[i-1]+d[i])
    i=min(max(np.searchsorted(x,u,'right')-1,0),len(h)-1); t=(u-x[i])/h[i]
    return (2*t**3-3*t*t+1)*y[i]+(t**3-2*t*t+t)*h[i]*m[i]+(3*t*t-2*t**3)*y[i+1]+(t**3-t*t)*h[i]*m[i+1]
def hoof(leg,p):
    """posicao da ponta do casco (y,z) relativa ao repouso e inclinacao (graus, + = ponta para baixo)"""
    a=leg.split('.')[0]; c=CENTER[a]
    if p<DUTY: return c-A+2*A*p/DUTY,0.,curve(p/DUTY,[(0,0),(.80,0),(1,18 if a=='Front' else 16)])
    u=(p-DUTY)/(1-DUTY); v=2*A/DUTY*(1-DUTY)      # mesma velocidade do chao ao sair e ao pousar
    y=(2*u**3-3*u*u+1)*A+(u**3-2*u*u+u)*v+(3*u*u-2*u**3)*-A+(u**3-u*u)*v
    z=LIFT[a]*curve(u,[(0,0),(.42,1),(1,0)]); rx=curve(u,[(0,18 if a=='Front' else 16),(.25,PF if a=='Front' else PB),(.75,-3),(1,0)])
    return c+y,z,rx
rest={b.name:b.bone.matrix_local.copy() for b in pb}
arm.animation_data_clear(); arm.animation_data_create(); act=bpy.data.actions.new('Caminhada_normal'); act.use_fake_user=True; arm.animation_data.action=act
sc.render.fps=FPS; sc.frame_start=1; sc.frame_end=N
def rot(name,x=0,y=0,z=0):            # rotacao em eixos do mundo, em torno da cabeca do osso
    R=rest[name].to_3x3(); w=(Matrix.Rotation(np.radians(z),3,'Z')@Matrix.Rotation(np.radians(y),3,'Y')@Matrix.Rotation(np.radians(x),3,'X')); b=pb[name]; b.rotation_mode='QUATERNION'; b.rotation_quaternion=(R.inverted()@w@R).to_quaternion()
def loc(name,d): pb[name].location=rest[name].to_3x3().inverted()@Vector(d)
toe={'Front':-.617,'Back':.673}; w=2*np.pi; ankle={}; foot={}
for leg,s0 in START.items():          # posicao do boleto em cada quadro
    a,S=leg.split('.'); f=rest[f'{a}Foot.{S}']; piv=Vector((f.translation.x,toe[a],0))
    for i in range(N):
        y,z,rx=hoof(leg,(i/N-s0)%1); M=Matrix.Translation(piv+Vector((0,y,z)))@Matrix.Rotation(np.radians(rx),4,'X')@Matrix.Translation(-piv)
        foot[leg,i]=M@f; ankle[leg,i]=(M@rest[f'{a}Ankle.{S}']).translation
def body(i):
    t=i/N; return Vector((.010*np.sin(w*(t-.10)),0,BZ+two('bz',t)/1000))
def tilt(i,p):                         # inclinacao do corpo, que leva ombro e quadril junto
    t=i/N; c=rest['Body'].translation; return c+Matrix.Rotation(np.radians(np.sin(w*(t-.10))),3,'Y')@Matrix.Rotation(np.radians(two('bp',t)),3,'X')@(p-c)
slide={}; ang={}
for leg,s0 in START.items():          # ombro/quadril: gira e desliza o bastante para a pata alcancar o chao
    a,S=leg.split('.'); top=rest[f'{a}Leg.{S}'].translation; j=rest[f'{a}UpLeg.{S}'].translation; r=j-top; need=[]
    for i in range(N):
        y=hoof(leg,(i/N-s0)%1)[0]; th=np.arcsin(np.clip(REACH[a]*(y-CENTER[a]*.5)/r.length,-.6,.6)); ang[leg,i]=np.degrees(th)
        e=tilt(i,top+Matrix.Rotation(th,3,'X')@r)+body(i); k=ankle[leg,i]; h=np.hypot(e.x-k.x,e.y-k.y); z=k.z+np.sqrt(MAXL[a]**2-min(h,MAXL[a]*.95)**2)
        need.append(z-e.z)
    st=int(np.ceil(DUTY*N)); o=round(s0*N)%N; seq=[need[(o+i)%N] for i in range(N)]
    if a=='Back': seq=[min(x,0) for x in seq]
    for i in range(st,N):             # no ar: volta suave de um apoio ao outro
        u=(i-st+1)/(N-st+1); q=u*u*(3-2*u); g=seq[st-1]*(1-q)+seq[0]*q; seq[i]=g+(UPF if a=='Front' else UPB)*np.sin(np.pi*u)**2   # ombro/anca sobe um pouco com a pata no ar
    seq=np.clip(seq,-.075,.045)
    for _ in range(2): seq=(np.roll(seq,1)+2*seq+np.roll(seq,-1))/4
    lim=[need[(o+i)%N]+(.001 if i<st else -.002) for i in range(N)]; seq=-.004*np.log(np.exp(-seq/.004)+np.exp(-np.array(lim)/.004)); seq=np.minimum((np.roll(seq,1)+2*seq+np.roll(seq,-1))/4,np.array(lim)+.001)
    for i in range(N): slide[leg,(o+i)%N]=float(seq[i])
for i in range(N+1):                  # quadro N+1 = quadro 1
    k=i%N; t=k/N; B=body(k); loc('Body',B); rot('Body',x=two('bp',t),y=1.0*np.sin(w*(t-.10)))
    rot('Back',x=two('to',t),z=1.6*np.sin(w*(t-.02))); rot('Hips',x=-two('to',t),z=.8*np.sin(w*(t-.02)))
    rot('Torso',x=two('to',t),z=-1.4*np.sin(w*(t-.02))); rot('Shoulders',x=two('sh',t),z=-1.2*np.sin(w*(t-.05)))
    rot('Neck',x=NECK+two('nk',t),z=1.0*np.sin(w*(t-.10))); rot('Head',x=HEAD-.5*two('nk',t),z=.6*np.sin(w*(t-.12)))
    for n,(name,g) in enumerate((('Tail1',1.5),('Tail2',3),('Tail3',4),('Tail4',4))): rot(name,y=g*np.sin(w*(t-.10-.07*n)))
    keyed=['Body','Back','Hips','Torso','Shoulders','Neck','Head','Tail1','Tail2','Tail3','Tail4']
    for leg in START:
        a,S=leg.split('.'); n=f'{a}Leg.{S}'; rot(n,x=ang[leg,k]); loc(n,(0,0,slide[leg,k])); f=f'{a}Foot.{S}'
        pb[f].rotation_mode='QUATERNION'; L=rest[f].inverted()@foot[leg,k]; pb[f].location=L.to_translation(); pb[f].rotation_quaternion=L.to_quaternion(); keyed+=[n,f]
    for n in keyed:
        pb[n].keyframe_insert('rotation_quaternion',frame=i+1)
        if n=='Body' or 'Leg' in n or 'Foot' in n: pb[n].keyframe_insert('location',frame=i+1)
from bpy_extras import anim_utils
bag=anim_utils.action_get_channelbag_for_slot(act,arm.animation_data.action_slot)
for c in bag.fcurves:
    for p in c.keyframe_points: p.interpolation='LINEAR'
    c.modifiers.new('CYCLES')         # repete para sempre
arm['passada_m']=STRIDE; arm['velocidade_m_s']=SPEED; arm['quadros_por_passada']=N
print(f'OK passada {STRIDE:.2f} m, {N/FPS:.2f} s, {SPEED:.2f} m/s, curvas {len(bag.fcurves)}; desliza ombro {min(v for (l,_),v in slide.items() if "Front" in l):.3f}..{max(v for (l,_),v in slide.items() if "Front" in l):.3f} quadril {min(v for (l,_),v in slide.items() if "Back" in l):.3f}; ombro graus {max(abs(v) for (l,_),v in ang.items() if "Front" in l):.0f} quadril {max(abs(v) for (l,_),v in ang.items() if "Back" in l):.0f}')
for leg in START:
    a,S=leg.split('.'); x=[]
    for f in range(1,N+1):
        sc.frame_set(f); h,k,t=pb[f'{a}UpLeg.{S}'].head,pb[f'{a}LowLeg.{S}'].head,pb[f'{a}LowLeg.{S}'].tail; x.append(np.degrees((h-k).angle(t-k)))
    x=np.array(x); print('OK',leg,'min',round(x.min()),'max',round(x.max()),'p95-p5',round(np.subtract(*np.percentile(x,[95,5]))),'salto',round(np.abs(np.roll(x,-1)-x).max(),1))
if sys.argv[-1]!='-': bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1],compress=True)
