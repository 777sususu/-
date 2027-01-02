"""Dispatch, scenario cost minimisation and chronological backtest."""
from bisect import insort
from predict import *
from kernel import replay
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
def plan(d,j,y,g,*,variable=False,known=False,source='hist',refresh=3,mode='A',iters=50,K=35,
         penalty=.32,scale0=80.,init=(0.,.25,.50,.85),mult=1.,method='risk',calibrate=None):
    s=slice(j*36,144); prev=slice(max(14,d-K),d); k=min(j,refresh)
    m=lh[d,j,s]-pv[source][d,k,s]
    p=P[d,s] if known else (ph[d,j,s] if variable else FIX[d,s])
    if method=='week':return perfect(N[d-7,s],P[d-7,s] if variable else p,y)[0]
    if method=='point':return perfect(m,p,y)[0]
    err=N[prev,s]-lh[prev,j,s]+pv[source][prev,k,s]
    if calibrate is not None and d>=90:mult=calibrate
    if isinstance(mult,tuple):mult=mult[int(j>0)]
    ns=np.ascontiguousarray(m+mult*(err-err.mean(0)))
    if method=='quantile':return np.maximum(0,np.quantile(ns,.80,axis=0))
    if variable and not known:
        pe=P[prev,s]-ph[prev,j,s]
        ps=np.maximum(.001,p+pe-pe.mean(0))
        ps*=p/ps.mean(0)
    else:ps=np.broadcast_to(p,ns.shape).copy()
    return solve(m,p,ns,np.ascontiguousarray(ps),y,g,mode,iters,penalty,scale0,init)
# Matrices are indexed with day zero = 1 Jan. Use rows 31: for main evaluation.
def run(variable=False,adjust=0,source=None,mode='A',begin=31,end=365,y=4800.,**params):
    if source is None:source='fused' if adjust else 'hist'
    versions=np.full((end,4,144),np.nan)
    results=np.zeros((end,144,5)); a=np.zeros((end,144))
    for d in range(begin,end):
        h=36 if adjust else 144
        for j in range(1+adjust):
            b=36*j
            g=versions[d,0,b:] if j else None
            z=plan(d,j,y,g,variable=variable,source=source,mode=mode,**params)
            versions[d,j,b:]=z
            s=slice(b,b+h if j<adjust else 144)
            a[d,s]=z[:s.stop-b]
            results[d,s]=act(a[d,s],N[d,s],y)
            y=results[d,s.stop-1,4]
    g=versions[:,0,:].copy();g[:begin]=0.
    c,u,e,w,soc=results.transpose(2,0,1)
    pr=(P if variable else FIX)[:end]
    up=np.maximum(0.,a-g);down=np.maximum(0.,g-a)
    basefee=pr*g; more=pr*1.5*up; less=pr*(.5 if mode=='B' else -.5)*down
    urgent=5*pr*e
    fee=basefee+more+less+urgent
    return dict(g=g,a=a,c=c,u=u,e=e,w=w,E=soc+1200.,pr=pr,up=up,down=down,base=basefee,
                more=more,less=less,urgent=urgent,fee=fee,versions=versions)
def summary(x,start=31):
    print('C, urg fee, urg MWh, waste MWh, end, up/down MWh',np.round([x['fee'][start:].sum(),x['urgent'][start:].sum(),
        x['e'][start:].sum()/1000,x['w'][start:].sum()/1000,x['E'][-1,-1],x['up'][start:].sum()/1000,x['down'][start:].sum()/1000],2))
def q1():
    n,p=np.loadtxt(data.parent/'第一问'/'01_十分钟调度.csv',delimiter=',',skiprows=1,usecols=(6,3),encoding='utf-8-sig').T
    a,y=perfect(n,p)
    print('Q1',a@p,a.sum(),y.sum(),np.cumsum(y).min(),np.cumsum(y).max())
    assert abs(a@p-35126.94858929)<1e-4
def floor(variable,end=365):
    n=N[31:end].ravel();p=(P if variable else FIX)[31:end].ravel()
    a,y=perfect(n,p,terminal=None)
    es=4800+y.cumsum()
    assert es.min()>-1e-5 and es.max()<9600+1e-5
    assert np.max(np.where(y>0,y/eta,-y*eta))<=M+1e-4
    return a@p
if __name__=='__main__':
    import time
    q1()
    for var in (False,True):
        print('floor',floor(var))
        for arg in [dict(method='week'),dict(method='point'),dict(),dict(adjust=3),dict(adjust=3,mode='B')]:
            start=time.time()
            x=run(variable=var,**arg); print(var,arg,round(time.time()-start,2));summary(x)
