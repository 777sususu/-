"""Question 2. Only columns from attachment 2 and the fixed prices from attachment 1."""
import sys,datetime as dt
from pathlib import Path
from bisect import insort
import numpy as np
root=Path(__file__).resolve().parent
prior=root.parents[1]/'02_第二问/02_基础调度模型'
sys.path.insert(0,str(prior))
from kernel import replay
data=root.parents[1]/'01_第一问/02_数据与调度'/'数据'
L,V,FIX=np.loadtxt(data/'03_全年实测与电价.csv',delimiter=',',skiprows=1,usecols=(6,7,10),encoding='utf-8-sig').T.reshape(3,365,144).copy()
p=FIX[0]
assert (FIX==p).all() and np.all(p>0)
dates=np.arange('2025-01-01','2026-01-01',dtype='datetime64[D]').astype(str)
N=L-V
days=np.arange(365)
# Two lowest weekdays in January. Use the same calendar throughout.
low=np.argsort([L[:31][days[:31]%7==i,:143].mean() for i in range(7)])[:2]
key=np.isin((days[:,None]+(np.arange(144)==143))%7,low).astype(float)
def base(X,d):
    h=slice(d-min(56,d//7*7),d)
    k=key[h]; z=X[h]
    # Normalise past profiles to the new day's type before applying local level correction.
    diff=(z*k).sum(0)/k.sum(0)-(z*(1-k)).sum(0)/(1-k).sum(0)
    adj=z+(key[d]-k)*diff
    shape=adj.mean(0)
    day=(dt.date(2025,1,1)+dt.timedelta(days=d)).day
    # Short local residuals in two-hour groups, with a reset after a month change.
    r=min(4,day-1 if day>1 else 4)
    bias=(adj[-r:]-shape).reshape(r,12,12).mean((0,2))
    adj0=shape+np.repeat(.90*bias+.10*bias.mean(),12)
    if day==1:
        # Prior day's final (00:00) meter reading is already available at plan time.
        jump=X[d-1,-1]-adj0[0]
        adj0+=.75*jump
    return adj0
def solar(d):
    return np.maximum(0,1.5*V[d-5:d].mean(0)-.5*V[d-10:d-5].mean(0))
M=5000/6; cap=9600.; eta=.9
def perfect(net,p,start=4800.,terminal=4800.):
    """Exact convex storage DP. State = stored energy minus 1200 kWh."""
    lo=start; widths=0.; q=[]; change=np.empty(len(net))
    for t,(n,cost) in enumerate(zip(net,p)):
        dis=min(M,max(0.,n))/eta
        sun=eta*min(M,max(0.,-n))
        lo-=dis; change[t]=-dis
        for slope,w in ((cost*eta,dis),(0.,sun),(cost/eta,M*eta-sun)):
            if w>1e-10:
                insort(q,(slope,t,w));widths+=w
        a,b=(terminal,terminal) if terminal is not None and t==len(net)-1 else (0.,cap)
        while lo<a-1e-8:
            k,i,w=q.pop(0)
            r=min(w,a-lo); change[i]+=r; widths-=r; lo+=r
            if w>r+1.e-10:q.insert(0,(k,i,w-r))
        while lo+widths>b+1e-8:
            k,i,w=q.pop()
            r=min(w,lo+widths-b); widths-=r
            if w>r+1.e-10:q.append((k,i,w-r))
    return np.maximum(0.,net+np.where(change>0,change/eta,eta*change)),change
def act(a,net,y):
    """Causal battery dispatch. Columns = charge, discharge, emergency, unused, end state."""
    out=np.empty((len(a),5))
    for t,x in enumerate(a-net):
        if x>=0.:
            c=min(M,x,max(0.,(cap-y)/eta)); y=min(cap,y+eta*c)
            out[t]=c,0.,0.,x-c,y
        else:
            u=min(M,-x,max(0.,y*eta)); y=max(0.,y-u/eta)
            out[t]=0.,u,-x-u,0.,y
    return out
def solve(n,p,ns,ps,y,g,mode,iters,penalty,scale0,init):
    # Minimise the empirical recourse function by descent and exact proximal
    # steps for piecewise-linear contract costs. Retain only improving proposals.
    H=len(n); K=len(ns)
    grad=np.empty(H)
    v=float(p[-12:].mean()/eta)
    def score(z):
        extra=replay(H,K,y,v,penalty,ns,ps,z,grad)
        return extra+p@z+(.5*(p@np.abs(z-g)) if g is not None else 0.)
    if g is None:
        candidates=[perfect(n+r*ns.std(axis=0),p,y)[0] for r in np.atleast_1d(init)]
        q=min(candidates,key=score)
    else:q=g.copy()
    obj=score(q); alpha=scale0
    for k in range(iters):
        saved=grad.copy()
        z=q-alpha*(grad+p)
        if g is None:z=np.maximum(0.,z)
        elif mode=='B':z=np.maximum(g,z-.5*alpha*p)
        else:z=np.maximum(0.,g+np.sign(z-g)*np.maximum(0.,np.abs(z-g)-.5*alpha*p))
        new=score(z)
        if new<obj-1e-7:
            obj=new; q=z; alpha=min(alpha*1.18,300.)
        else:
            grad[:]=saved; alpha*=.5
            if alpha<.03:break
    return q
