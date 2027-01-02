"""Day-ahead and rolling policies. The older solvers and data are imported read-only."""
import sys,os,csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parents[1]/'02_第二问/02_基础调度模型'
q2=root.parents[1]/'02_第二问/01_零点签约'
sys.path[:0]=[str(old),str(q2)]
from dispatch import act,perfect,solve,plan as oldplan
from predict import L,V,FIX,P,F,N,lh,ph,raw,hist,fused,data,mae,base,estimates
from improve import pv_est
import numpy as np
from functools import lru_cache
out=root/'计算结果'
out.mkdir(exist_ok=True)
store=root/'实验记录'
store.mkdir(exist_ok=True)
days=np.arange('2025-01-01','2026-01-01',dtype='datetime64[D]').astype(str)
def level():
    hh=np.zeros_like(V)
    for d in range(14,365):hh[d]=pv_est(V[:d],'level')
    return hh
H=level()
def estimate_solar(raw,H,mode):
    """Rolling block regression for each issue. Earlier issues are observed predictors."""
    if mode=='history':return np.broadcast_to(H[:,None,:],raw.shape)
    if mode=='raw':return raw
    result=np.zeros_like(raw)
    for d in range(14,365):
        h=slice(max(14,d-42),d)
        for j in range(4):
            for b in range(36*j,144,18):
                s=slice(b,b+18)
                y=V[h,s]-H[h,s]
                ym=y.sum()/(y.size+72)
                if mode=='single' or j==0:
                    x=raw[h,j,s]-H[h,s]
                    xm=x.sum()/(x.size+72)
                    beta=np.clip(((x-xm)*(y-ym)).sum()/(((x-xm)**2).sum()+1000.),.05,1.)
                    u=ym+beta*(raw[d,j,s]-H[d,s]-xm)
                else:
                    ids=[0,j] if mode in ('only12','only18') else list(range(j+1))
                    past=raw[h,:j+1,s]
                    current=raw[d,:j+1,s]
                    if mode in ('only12','only18'):
                        past=past[:,ids,:]
                        current=current[ids,:]
                    x=(past-H[h,None,s]).transpose(0,2,1).reshape(-1,len(ids))
                    xm=x.sum(0)/(len(x)+72)
                    X=x-xm
                    B=np.linalg.solve(X.T@X+np.eye(len(ids))*20000.,X.T@(y.ravel()-ym))
                    u=ym+B@(current-H[d,None,s]-xm[:,None])
                result[d,j,s]=np.maximum(0.,H[d,s]+u)
    return result
@lru_cache(None)
def sun(mode):
    return estimate_solar(raw,H,mode)
def fit_prices():
    """Daily price structure plus endogenous load and PV effects from past data only."""
    curve=np.zeros_like(P); b=np.zeros((365,2))
    for d in range(14,365):
        sa=slice(max(0,d-56),d)
        xx=np.stack([L[sa],V[sa]],2)
        x=(xx-xx.mean(0)).reshape(-1,2)
        y=(P[sa]-P[sa].mean(0)).ravel()
        b[d]=np.linalg.solve(x.T@x+np.eye(2)*1.e5,x.T@y)
        p0=P[sa]-xx@b[d]
        curve[d]=p0.mean(0)+.75*(p0[-3:]-p0.mean(0)).mean()
    return curve,b
intercept,slopes=fit_prices()
@lru_cache(None)
def price_model(source,refresh,pricing):
    if pricing=='base':return ph
    if pricing=='known':return np.broadcast_to(P[:,None,:],ph.shape)
    prices=np.zeros_like(ph)
    solar=sun(source)
    for j in range(4):
        b=36*j
        residual=P[:,:b]-intercept[:,:b]-slopes[:,0,None]*L[:,:b]-slopes[:,1,None]*V[:,:b]
        shift=.65*residual.mean(1)[:,None] if b else 0.
        s=slice(b,144)
        fit=intercept[:,s]+slopes[:,0,None]*lh[:,j,s]+slopes[:,1,None]*solar[:,min(j,refresh),s]+shift
        rho=1. if pricing=='joint' else .5
        prices[:,j,s]=np.maximum(.005,rho*fit+(1-rho)*ph[:,j,s])
    return prices
def plan(d,j,y,g,*,variable=False,source='multi',refresh=3,mode='A',pricing='base',
         spread=(.55,.85),stage='E',form='new',pair=True,uniform=False):
    if source in ('only12','only18'):
        batch=2 if source=='only12' else 3
        refresh=batch if j>=batch else 0
    if stage=='G' and d<181 or form=='old':
        mult=(1.,1.) if source=='history' or d<90 or uniform else (.55,.85)
        return oldplan(d,j,y,g,variable=variable,known=(variable and pricing=='known'),
            source='hist' if source=='history' else ('raw' if source=='raw' else 'fused'),
            refresh=refresh,mode=mode,iters=85,mult=mult)
    h=slice(max(14,d-55),d);s=slice(j*36,144); k=min(j,refresh)
    pv=sun(source)
    m=lh[d,j,s]-pv[d,k,s]
    err=N[h,s]-lh[h,j,s]+pv[h,k,s]
    scale=.25+.75*np.clip(H[d].sum()/np.maximum(H[h].sum(1),1.),.6,1.5)
    err*=scale[:,None];err-=err.mean(0);err=np.r_[err,-err]
    mult=spread[j] if len(spread)==4 else spread[int(j>0)]
    ns=np.ascontiguousarray(m+mult*err)
    if variable:
        prices=price_model(source,refresh,pricing);p=prices[d,j,s]
        if pricing=='known':ps=np.broadcast_to(p,ns.shape).copy()
        else:
            pe=P[h,s]-prices[h,j,s];pe-=pe.mean(0)
            if not pair:pe=np.roll(pe,len(pe)//2,axis=0)
            ps=np.maximum(.001,p+np.r_[pe,-pe])
            ps*=p/ps.mean(0)
    else:
        p=FIX[d,s];ps=np.broadcast_to(p,ns.shape).copy()
    return solve(m,p,ns,np.ascontiguousarray(ps),y,g,mode,85,.32,80.,(0.,.25,.50,.85))
def run(variable=False,adjust=0,source=None,mode='A',begin=31,end=365,y=4800.,**params):
    if source is None:source='multi' if adjust else 'history'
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

def sums(x,lo=31,hi=None):
    h=slice(lo,hi)
    z={k:float(x[k][h].sum()) for k in ('fee','base','more','less','urgent','g','a','up','down','e','c','u','w')}
    z['start']=6000. if lo==31 else float(x['E'][lo-1,-1])
    z['end']=float(x['E'][h][-1,-1])
    z['corrected']=z['fee']+.45*(z['start']-z['end'])
    z['days']=int((x['e'][h].sum(1)>1.e-7).sum())
    z['intervals']=int(np.sum((x['e'][h]>1e-7)&~np.c_[np.zeros(len(x['e'][h]),bool),x['e'][h,:-1]>1e-7]))
    z['cost10']=float(np.sort(x['urgent'][h].sum(1))[-10:].mean())
    z['paididle']=float(np.maximum(0,x['w'][h]-V[lo:lo+len(x['w'][h])]).sum())
    z['fees']=x['fee'][h].sum(1).tolist()
    return z
def task(t,**kw):
    opt=dict(variable=t!='3',adjust=0 if t in ('2','42') else 3,source='history' if t in ('2','42') else 'multi',spread=(1.,1.) if t in ('2','42') else (.55,.85))
    opt['variable']=t in ('42','43')
    return run(**(opt|kw))
if __name__=='__main__':
    for z in ['history','single','multi','raw']:
        print(z,'solar MAE',np.round([6*mae((sun(z)[:,j]-V)[31:181,36*j:]) for j in range(4)],3))
        for m in ['base','joint','blend']:
            print(m,np.round([mae((price_model(z,3,m)[:,j]-P)[31:181,36*j:]) for j in range(4)],5))
    print('q2',sums(task('2'))['fee'])
