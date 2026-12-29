"""Isi haritasi modelin kararini yansitiyor mu? Haritanin gosterdigi yerler bulaniklastirilinca risk skoru,
rastgele yerlere gore daha cok dusmeli: python -m triyaj.cam_denetim skin (ornek goruntuler SAMPLES altinda olmali)"""
import sys, time

import cv2
import numpy as np

from .inference import decode
from .preprocess import preprocess
from .config import TASKS,SAMPLES,MODELS
import onnxruntime as ort
from scipy.stats import spearmanr
name=sys.argv[1]; task=TASKS[name]; o=ort.SessionOptions(); o.intra_op_num_threads=4
s=ort.InferenceSession(str(MODELS/f"{name}.onnx"),o,providers=["CPUExecutionProvider"])
pos=list(task.positive)
def score(z): 
    neg=[i for i in range(z.shape[1]) if i not in pos]
    lse=lambda a:np.log(np.exp(a-a.max(1,keepdims=True)).sum(1))+a.max(1)
    return lse(z[:,pos])-lse(z[:,neg])
R=[];rng=np.random.default_rng(0);G=8
files=[f for f in sorted((SAMPLES/name).glob("*")) if int(f.name.split("_")[1]) in pos][:12]
t0=time.time()
for f in files:
    if time.time()-t0>75: break
    im=preprocess(decode(f.read_bytes()),task); im=im if im.ndim==3 else np.repeat(im[...,None],3,2)
    x=im.transpose(2,0,1)[None].astype(np.float32)/255; z,_,cam=s.run(None,{"image":x}); S=x.shape[-1]; b=score(z)[0]
    bl=cv2.GaussianBlur(im,(0,0),S/16).transpose(2,0,1)/255.
    c=cv2.resize(cam[0],(G,G),interpolation=cv2.INTER_AREA).ravel(); k=S//G; d=[]
    for i in range(G*G):
        y=x.copy(); r,q=divmod(i,G); y[0,:,r*k:(r+1)*k,q*k:(q+1)*k]=bl[:,r*k:(r+1)*k,q*k:(q+1)*k]; d.append(b-score(s.run(None,{"image":y})[0])[0])
    d=np.array(d)
    def drop(idx):
        y=x.copy()
        for i in idx: r,q=divmod(int(i),G); y[0,:,r*k:(r+1)*k,q*k:(q+1)*k]=bl[:,r*k:(r+1)*k,q*k:(q+1)*k]
        return b-score(s.run(None,{"image":y})[0])[0]
    inside=np.where(cv2.resize(im.mean(2),(G,G),interpolation=cv2.INTER_AREA).ravel()>10)[0]
    n=10; R.append((spearmanr(c[inside],d[inside])[0],drop(np.argsort(-c)[:n]),drop(np.argsort(-d)[:n]),np.mean([drop(rng.choice(inside,min(n,len(inside)),False)) for _ in range(5)])))
R=np.array(R); print(name,len(R),"goruntu | cam-kapatma siralama uyumu %.2f | skor dususu: cam %.2f, kapatma %.2f, rastgele %.2f | cam>rastgele %d/%d"%(*R.mean(0),(R[:,1]>R[:,3]).sum(),len(R)))
