from early_paths import routed
"""Independent checks on saved schedules and decision-time information."""
import json,csv,hashlib
import pandas as pd
from experiment import *
def assertclose(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-11,atol=2e-6)
def validate(i,name):
    path=routed(out,name)
    x=pd.read_csv(path/'十分钟调度.csv')
    y=pd.read_csv(path/'逐日统计.csv')
    def col(k):return x.iloc[:,k].to_numpy()
    assert len(x)==48096 and len(y)==334
    assert np.array_equal(col(0),np.repeat(dates[31:],144))
    for j in [1,2]:
        assert np.array_equal(col(j),np.tile([timestamp(t+j-1) for t in range(144)],334))
    l,v,p,s,g,a,up,down,c,u,e,w,E,base,more,less,urgent,fee,real,curt,unused=[col(k) for k in range(3,24)]
    for z,raw0 in [(l,L),(v,V),(p,P if i>=2 else FIX)]:
        assertclose(z,raw0[31:].ravel())
    err=l+c+w-v-a-e-u
    assertclose(err,0)
    assertclose(E,s+.9*c-u/.9)
    assertclose(s,np.r_[6000.,E[:-1]])
    assert E.min()>=1200-1e-7 and E.max()<=10800+1e-7
    assert max(c.max(),u.max())<=5000/6+1e-7
    assert min(k.min() for k in [a,g,up,down,c,u,e,w,curt,unused])>=-1e-7
    assertclose(u*c,0.)
    assertclose(up,np.maximum(0,a-g));assertclose(down,np.maximum(0,g-a))
    assertclose(real,a+e);assertclose(w,curt+unused)
    assertclose(e,np.maximum(l-v-a-np.minimum(M,.9*(s-1200)),0.))
    assertclose(base,p*g);assertclose(urgent,5*p*e);assertclose(more,1.5*p*up)
    assertclose(less,-.5*p*down)
    assertclose(fee,p*(a+.5*np.abs(a-g)+5*e))
    if i%2:
        z=pd.read_csv(path/'四版计划.csv')
        assertclose(z.iloc[:,3],g)
        assertclose(z.iloc[:,7],a)
        for j in range(4):
            b=np.arange(len(x))%144
            assert np.array_equal(z.iloc[:,3+j].notna().values,b>=36*j)
            active=b//36==j
            assertclose(z.iloc[active,3+j],a[active])
    else:assertclose(a,g)
    assertclose(y.iloc[:,1],s[::144])
    for k in range(7,24):
        assertclose(y.iloc[:,k-5],col(k).reshape(334,144).sum(1) if k!=15 else E[143::144])
    h=pd.read_csv(path/'四小时充放电.csv')
    assertclose(h.iloc[:,3],c.reshape(-1,24).sum(1));assertclose(h.iloc[:,4],u.reshape(-1,24).sum(1))
    assertclose(h.iloc[:,5],s[::24]);assertclose(h.iloc[:,6],E[23::24])
    z=pd.read_csv(path/'紧急时段.csv')
    assertclose(z.iloc[:,2].sum(),e.sum())
    nb=0
    for d,row in zip(dates[31:],e.reshape(-1,144)):
        runs=intervals(row);nb+=len(runs)
        seg=z[z.iloc[:,0]==d]
        assert seg.iloc[:,1].tolist()==[t for t,w0 in runs]
        assertclose(seg.iloc[:,2].values,[w0 for t,w0 in runs])
    assert nb==len(z)
    r=json.loads((path/'各方案对照.json').read_text(encoding='utf8'))['main']
    assertclose(r['fee'],fee.sum());assertclose(r['fees'],fee.reshape(-1,144).sum(1))
    return [name,len(x),max(abs(err)),max(abs(E-s-.9*c+u/.9)),E.min(),E.max(),max(c.max(),u.max()),nb,fee.sum()]
def causal_check():
    # Alter unobserved actuals and later forecasts while keeping the currently issued one.
    import predict,dispatch
    par=read()
    def choose(d,j,variable,adj):
        return plan(d,j,4300.,np.full(144-j*36,510.) if j else None,
           source='fused' if adj else 'hist',variable=variable,calibrate=par[adj],iters=85)
    count=0
    for j,d in enumerate([151,172,265,354]):
        b=j*36
        opts=[(v,a) for v in [False,True] for a in ([3] if j else [0,3])]
        ref=[choose(d,j,*k) for k in opts]
        orig=[x[d].copy() for x in (L,V,P,N,F)]
        L[d,b:]+=125.;V[d,b:]+=80.;P[d,b:]+=.3;N[d]=L[d]-V[d]
        F[d,j+1:]+=100.
        a0,b0,c0,r0,t0=predict.estimates()
        dispatch.lh=a0;dispatch.ph=b0;dispatch.pv=dict(hist=c0,raw=r0,fused=t0)
        for k,q in zip(opts,ref):
            assertclose(q,choose(d,j,*k));count+=1
        for x,t in zip((L,V,P,N,F),orig):x[d]=t
        dispatch.lh=lh;dispatch.ph=ph;dispatch.pv=pv
    return count
if __name__=='__main__':
    rows=[validate(i,name) for i,name in enumerate(names)]
    with outfile('逐时核验.csv') as f:
        a=csv.writer(f);a.writerow(['题号','时段数','供需平衡最大误差kWh','电池递推最大误差kWh','最低储电kWh','最高储电kWh','最大充放电kWh','应急区间数','合计元'])
        a.writerows(rows)
    cnt=causal_check()
    entries=list(csv.reader((data/'05_原件校验.csv').open(encoding='utf-8-sig')))[1:]
    assert all(hashlib.sha256((root.parents[3]/'C题'/Path(f.replace('\\','/'))).read_bytes()).hexdigest()==h for f,h in entries)
    print(rows)
    print(cnt,'decision tests and',len(entries),'source file checks passed')
