"""Fit by history, plan at midnight, then settle ten minutes at a time."""
from core import *
def pv_est(W,method):
    if method=='old':
        return np.maximum(0,1.5*W[-5:].mean(0)-.5*W[-10:-5].mean(0))
    # Several horizons of ordinary least squares. Next day has time index zero.
    def extrap(k):
        z=W[-k:];x=np.arange(-len(z),0,dtype=float);u=x-x.mean()
        return z.mean(0)-x.mean()*(u[:,None]*z).sum(0)/(u@u)
    a=extrap(14); b=extrap(28); c=extrap(7)
    if method=='trend':pred=.50*a+.35*b+.15*c
    elif method=='short':pred=.65*a+.35*c
    elif method=='mix':pred=.5*a+.25*b+.25*pv_est(W,'old')
    elif method=='level':
        # Separate daily irradiance level and the profile shape.
        shape=W[-8:]/np.maximum(W[-8:].sum(1,keepdims=True),1.)
        pred=(.5*a.sum()+.25*b.sum()+.25*c.sum())*shape.mean(0)
    else:raise ValueError(method)
    return np.maximum(0,pred)
def predictions(load=L,pv=V,solar_model='old'):
    ll=np.zeros_like(load);vv=np.zeros_like(pv)
    for d in range(14,len(load)):
        ll[d]=base(load,d); vv[d]=pv_est(pv[:d],solar_model)
    return ll,vv
def paths(d,ll,vv,obs,K=35,spread=1.,mirror=False,season=False):
    m=ll[d]-vv[d]; past=slice(max(14,d-K),d)
    r=obs[past]-ll[past]+vv[past]
    if season:
        w=np.clip(vv[d].sum()/np.maximum(vv[past].sum(1),1),.6,1.5)
        r=r*(.25+.75*w[:,None])
    rc=r-r.mean(0)
    if mirror:rc=np.concatenate([rc,-rc])
    return m,np.ascontiguousarray(m+spread*rc)
def optimizer(n,ns,y,kind='adam',iters=240,step=23.,penalty=.32,weight=1.,reserve=0):
    ps=np.broadcast_to(p,ns.shape).copy()
    if kind=='old':
        q=solve(n,p,ns,ps,y,None,'A',85,penalty,80.,(0.,.25,.50,.85))
        if reserve:q[90:96]+=reserve/6
        return q
    K=len(ns);gradient=np.empty_like(n)
    v=float(p[-12:].mean()/eta)
    ps[:,108:131]*=weight
    def fn(z):
        return p@z+replay(144,K,y,v,penalty,ns,ps,z,gradient)
    cand=[perfect(n+a*ns.std(0),p,y)[0] for a in (0.,.25,.5,.85)]
    q=min(cand,key=fn)
    zbest=q.copy();value=fn(q);m=0.;h=0.
    for k in range(1,iters+1):
        g=gradient+p
        m=.9*m+.1*g
        h=.99*h+.01*g*g
        lr=step*(1.-(k-1)/iters)**1.2
        direction=(m/(1-.9**k))/(np.sqrt(h/(1-.99**k))+.00001)
        q=np.maximum(0.,q-lr*direction)
        curr=fn(q)
        if curr<value:
            zbest=q.copy();value=curr
    return zbest
def simulate(end=365,begin=31,solar_model='old',K=35,spread=1.,mirror=False,season=False,
             y=4800.,ll=None,vv=None,obs=N,**kwargs):
    if ll is None:ll,vv=predictions(solar_model=solar_model)
    a=np.zeros((end,144));states=np.zeros((end,144,5))
    for d in range(begin,end):
        n,ns=paths(d,ll,vv,obs,K,spread,mirror,season)
        a[d]=optimizer(n,ns,y,**kwargs)
        states[d]=act(a[d],obs[d],y)
        y=states[d,-1,4]
    c,u,e,w,st=states.transpose(2,0,1)
    return dict(a=a,c=c,u=u,e=e,w=w,E=st+1200,base=a*p,urgent=5*e*p,fee=(a+5*e)*p)
def totals(x,begin=31,end=None):
    h=slice(begin,end);endE=x['E'][h][-1,-1];initial=6000 if begin==31 else x['E'][begin-1,-1]
    z={k:float(x[k][h].sum()) for k in ('fee','base','urgent','a','e','w','c','u')}
    z['days']=int((x['e'][h].sum(1)>1.e-7).sum())
    z['start']=initial;z['end']=endE;z['corrected']=z['fee']+.45*(initial-endE)
    z['evening']=x['e'][h,120:126].sum()
    z['worst10']=np.sort(x['urgent'][h].sum(1))[-10:].mean()
    return z
def test(kw,end=181):
    x=simulate(end=end,**kw)
    z=totals(x)
    print(kw, *[round(z[k]) for k in ('corrected','urgent','e','w','end','days')],flush=True)
if __name__=='__main__':
    for k in ('old','trend','short','mix','level'):
        ll,vv=predictions(solar_model=k)
        h=slice(31,181)
        print('Solar',k, np.round([np.abs(V[h]-vv[h]).mean()*6, np.abs((V[h]-vv[h]).sum(1)).mean(),np.abs((N[h]-ll[h]+vv[h])[:,36:96].sum(1)).mean()],1))
    for opt in [dict(kind='old'),dict(kind='old',reserve=350),dict(),dict(iters=500),dict(iters=100,step=40.),dict(mirror=True)]:
        test(opt)
