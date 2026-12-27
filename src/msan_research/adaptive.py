import numpy as np
RADII=np.array([.025,.05,.1,.2])

def evaluate(L,y,g,t):
    Q=L+t
    if not np.all(np.diff(Q,axis=1)<0): raise ValueError('unordered thresholds')
    a=1+(Q>0).sum(1)==y
    margin=np.where(y[:,None]>np.arange(1,5),Q,-Q).min(1)/g
    return a,a[:,None]&(margin[:,None]>RADII)

def search(L,y,g,mode,eta=.0025):
    zero=np.zeros(4); a0,b0=evaluate(L,y,g,zero)
    gaps=np.min(-np.diff(L,axis=1),axis=0); scale=float(np.median(L[:,0]-L[:,3])); eps=min(gaps)*.01
    def score(t):
        if np.any(np.diff(t)>gaps-eps): return (-np.inf,0,0)
        a,b=evaluate(L,y,g,t)
        if a.mean()<a0.mean()-eta: return (-np.inf,0,0)
        by=[b[y==k].mean() for k in range(1,6) if np.any(y==k)]
        objective=b.mean() if mode==0 else .5*b.mean()+.5*min(by)
        return (objective,a.mean(),-np.linalg.norm(t))
    t=zero.copy(); best=score(t)
    for step in scale*np.array([.2,.1,.05,.025,.0125]):
        for sweep in range(2):
            for j in range(4):
                for sign in (-1,1):
                    v=t.copy(); v[j]+=sign*step
                    q=score(v)
                    if q>best: t,best=v,q
    return t
