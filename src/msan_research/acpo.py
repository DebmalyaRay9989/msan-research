import numpy as np
RADII=np.array([.025,.05,.1,.2])

def evaluate(L,y,g,t):
    Q=L+t
    if not np.all(np.diff(Q,axis=1)<0): raise ValueError('unordered thresholds')
    a=1+(Q>0).sum(1)==y
    margin=np.where(y[:,None]>np.arange(1,5),Q,-Q).min(1)/g
    return a,a[:,None]&(margin[:,None]>RADII)

def metrics(a,b,y,a0,b0):
    delta=a.mean()-a0.mean()
    rg=(b.astype(float)-b0).mean(0)
    groups=[y==k for k in range(1,6) if np.any(y==k)]
    sg=np.array([(b[k].astype(float)-b0[k]).mean() for k in groups])
    ag=np.array([a[k].mean()-a0[k].mean() for k in groups])
    return delta,rg,sg,ag

def objective(a,b,y,a0,b0,mode):
    da,rg,sg,ag=metrics(a,b,y,a0,b0)
    if da<-.0025-1e-12 or min(ag)<-.02-1e-12: return -np.inf
    if mode==0: return float(rg.mean())
    if mode==1: return float(.5*rg.mean()+.25*rg.min()+.25*sg.min())
    return float(.5*rg.mean()+.5*np.sort(sg)[:2].mean())

def search(L,y,g,mode,eta=.0025):
    zero=np.zeros(4); a0,b0=evaluate(L,y,g,zero)
    gaps=np.min(-np.diff(L,axis=1),axis=0); scale=float(np.median(L[:,0]-L[:,3])); eps=min(gaps)*.01
    bound=.25*scale
    def score(t):
        if np.max(abs(t))>bound or np.any(np.diff(t)>gaps-eps): return (-np.inf,0,0)
        a,b=evaluate(L,y,g,t)
        return (objective(a,b,y,a0,b0,mode),a.mean(),-np.linalg.norm(t))
    t=zero.copy(); best=score(t)
    directions=list(np.eye(4))+[np.eye(4)[j]+sign*np.eye(4)[j+1] for j in range(3) for sign in (-1,1)]+[np.ones(4),np.array([1,-1,1,-1])]
    for step in scale*np.array([.1,.05,.025,.0125]):
        for direction in directions:
            for sign in (-1,1):
                v=t+sign*step*direction; q=score(v)
                if q>best: t,best=v,q
        for j in range(4):
            events=np.concatenate([-L[:,j], *[-L[:,j]+sign*r*g for r in RADII for sign in (-1,1)]])
            events=events[abs(events-t[j])<=step]
            if len(events):
                for e in np.quantile(events,[.1,.3,.5,.7,.9]):
                    for z in (np.nextafter(e,-np.inf),np.nextafter(e,np.inf)):
                        v=t.copy(); v[j]=z; q=score(v)
                        if q>best: t,best=v,q
    return t
