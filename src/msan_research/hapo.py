import numpy as np
from . import adaptive,acpo
RADII=acpo.RADII
evaluate=acpo.evaluate

def stats(L,y,g,t):
    a,b=evaluate(L,y,g,t); a0,b0=evaluate(L,y,g,np.zeros(4))
    return vector(a,b,y,a0,b0,abs(1+(L+t>0).sum(1)-y),abs(1+(L>0).sum(1)-y))

def vector(a,b,y,a0,b0,e,e0):
    da,rg,sg,ag=acpo.metrics(a,b,y,a0,b0)
    return np.array([da,rg.mean(),sg.mean(),sg.min(),rg.min(),-np.mean(e-e0),ag.min()])

def feasible(v):
    return v[0]>=-.0025-1e-12 and v[6]>=-.01-1e-12 and v[5]>=-1e-12

def pareto(v):
    v=np.asarray(v); return np.array([not np.any(np.all(v>=x-1e-12,axis=1)&np.any(v>x+1e-12,axis=1)) for x in v])

def score(v): return .55*v[1]+.25*v[2]+.1*v[3]+.1*v[4]+.05*v[5]

def fit(L,y,g,mode):
    if mode<2:return adaptive.search(L,y,g,mode)
    if mode<5:return acpo.search(L,y,g,mode-2)
    candidates=[np.zeros(4)]+[adaptive.search(L,y,g,i) for i in range(2)]+[acpo.search(L,y,g,i) for i in range(3)]
    gaps=np.min(-np.diff(L,axis=1),axis=0); scale=np.median(L[:,0]-L[:,3]); best=np.zeros(4); bv=stats(L,y,g,best)
    for t in candidates:
        v=stats(L,y,g,t)
        if feasible(v) and score(v)>score(bv):best,bv=t,v
    for step in scale*np.array([.05,.025,.0125]):
        for direction in list(np.eye(4))+[np.eye(4)[i]-np.eye(4)[i+1] for i in range(3)]:
            for sign in (-1,1):
                t=best+sign*step*direction
                if np.any(np.diff(t)>=.99*gaps) or np.max(abs(t))>scale*.5:continue
                v=stats(L,y,g,t)
                if feasible(v) and score(v)>score(bv):best,bv=t,v
    return best
