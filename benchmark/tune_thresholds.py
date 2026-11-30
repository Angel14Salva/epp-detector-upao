"""Calibra un umbral de confianza por clase maximizando el F1 en VALIDACIÓN
y lo comprueba en TEST. Genera api/weights/best.thresholds.json.

Uso (desde la raíz del repo, con el dataset en datasets/construction-ppe):
    BACKEND=onnx python benchmark/tune_thresholds.py
"""
import os,sys,glob,cv2,json,numpy as np
os.environ.setdefault("BACKEND","onnx"); ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.join(ROOT,"api")); sys.path.insert(0,os.path.join(ROOT,"benchmark"))
import benchmark as B
from app import detector
def collect(split):
    out=[]
    for p in sorted(glob.glob(str(B.DATA/"images"/split/"*"))):
        img=cv2.imread(p); h,w=img.shape[:2]
        lab=B.DATA/"labels"/split/(os.path.splitext(os.path.basename(p))[0]+".txt")
        rows=[l.split() for l in open(lab)] if lab.exists() else []
        gts=[(B.OURS[int(r[0])],B.xywhn_to_xyxy([float(v) for v in r[1:5]],w,h)) for r in rows if r]
        out.append((gts,detector.predict(img,0.05)))
    return out
def prf(cache,cls,t):
    tp=fp=n=0
    for gts,(xyxy,c,cf) in cache:
        g=[b for k,b in gts if k==cls]; n+=len(g)
        d=sorted([(s,bx) for bx,k,s in zip(xyxy,c,cf) if detector.NAMES[int(k)]==cls and s>=t],key=lambda x:-x[0])
        used=set()
        for s,bx in d:
            m=[(B.iou(list(bx),gb),j) for j,gb in enumerate(g) if j not in used]
            m=[x for x in m if x[0]>=0.5]
            if m: used.add(max(m)[1]); tp+=1
            else: fp+=1
    p=tp/max(tp+fp,1); r=tp/max(n,1); f=2*p*r/max(p+r,1e-9)
    return p,r,f
val=collect("val"); test=collect("test")
grid=np.round(np.arange(0.1,0.71,0.05),2)
thr={}; rows=[]
for cls in B.OURS:
    best=max(grid,key=lambda t:prf(val,cls,t)[2]); thr[cls]=float(best)
    p5,r5,f5=prf(test,cls,0.5); pb,rb,fb=prf(test,cls,best)
    rows.append((cls,best,p5,r5,f5,pb,rb,fb))
print(f"{'clase':<10} umbral | TEST @0.50: P    R    F1  | TEST @óptimo: P    R    F1")
for r in rows: print(f"{r[0]:<10} {r[1]:.2f}   |        {r[2]:.2f} {r[3]:.2f} {r[4]:.2f} |          {r[5]:.2f} {r[6]:.2f} {r[7]:.2f}")
print("F1 medio test: @0.50 =",round(np.mean([r[4] for r in rows]),3)," @óptimo =",round(np.mean([r[7] for r in rows]),3))
json.dump(thr,open(os.path.join(ROOT,"api","weights","best.thresholds.json"),"w"),indent=1); print(thr)
