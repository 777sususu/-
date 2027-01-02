from rolling_paths import routed
"""Independent checks on saved schedules and decision-time information."""
import json,csv,hashlib
import pandas as pd
from evaluate import *
M=5000/6
def assertclose(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-11,atol=2e-6)
def validate(i,name,t,key):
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
    r=json.loads((store/(t+'_'+key+'.json')).read_text(encoding='utf8'))['all']
    assertclose(r['fee'],fee.sum());assertclose(r['fees'],fee.reshape(-1,144).sum(1))
    return [name,len(x),max(abs(err)),max(abs(E-s-.9*c+u/.9)),E.min(),E.max(),max(c.max(),u.max()),nb,fee.sum()]

def causal():
    import predict,models as md,dispatch
    def rebuild():
        md.lh,md.ph,md.hist,md.raw,md.fused=predict.estimates()
        dispatch.lh=md.lh;dispatch.ph=md.ph
        dispatch.pv=dict(hist=md.hist,raw=md.raw,fused=md.fused)
        md.H=md.level();md.intercept,md.slopes=md.fit_prices()
        md.price_model.cache_clear();md.sun.cache_clear()
    xs={t:dict(np.load(store/(t+'_G.npz'))) for t in ['3','42','43']}
    trials=[]
    for d in [78,265]:
        for j in range(4):
            b=j*36
            ori=[z[d:].copy() for z in (L,V,N,P,F)]
            L[d,b:]+=83.;V[d,b:]+=32.;P[d,b:]+=.41
            L[d+1:]+=90;V[d+1:]+=10;P[d+1:]+=.2
            N[d:]=L[d:]-V[d:]
            F[d,j+1:]+=55.;F[d+1:]+=80.
            rebuild()
            for t,x in xs.items():
                if j and t=='42':continue
                g=x['g'][d,b:] if j else None
                y=x['E'][d,b-1] if j else x['E'][d-1,-1]
                q=plan(d,j,y-1200,g,variable=t!='3',**designs(t)['G'])
                ref=x['versions'][d,j,b:]
                assertclose(q,ref)
                trials.append([labels[t],days[d],timestamp(b),len(q),float(max(abs(q-ref)))])
            for z,k in zip((L,V,N,P,F),ori):z[d:]=k
    rebuild()
    with outfile('时间边界核验.csv') as f:
        w=csv.writer(f);w.writerow(['题号','日期','时刻','决策项数','扰动未来观测后的最大差kWh']);w.writerows(trials)
    print('future perturbations checked',len(trials))
if __name__=='__main__':
    if len(sys.argv)==1 or 'check' in sys.argv:
        rows=[]
        for i,t in enumerate(['3','42','43'],1):
            for key in designs(t):
                if key not in ('G','E','safe','known'):continue
                z=validate(i,location(t,key),t,key);rows.append(z)
                print(z[0],round(z[-1],2),flush=True)
        with outfile('逐时核验.csv') as f:
            a=csv.writer(f);a.writerow(['题号','时段数','供需平衡最大误差kWh','电池递推最大误差kWh','最低储电kWh','最高储电kWh','最大充放电kWh','应急区间数','合计元'])
            a.writerows(rows)
        files=list(csv.reader((data/'05_原件校验.csv').open(encoding='utf-8-sig')))[1:]
        assert all(hashlib.sha256((root.parents[3]/'C题'/Path(n.replace('\\','/'))).read_bytes()).hexdigest()==h for n,h in files)
        print(len(files),'unchanged')
    if len(sys.argv)==1 or 'future' in sys.argv:causal()
