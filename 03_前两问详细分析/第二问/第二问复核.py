"""问题二，重算零点合同并核对 48,096 段。Python >=3.10, NumPy, C++14.
在完整仓库中运行本文件。只读既有数据和核心函数，重写同目录下的派生表格。
"""
import sys, csv, itertools
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
out=Path(__file__).resolve().parent
hist=out.parents[1]/'01_历次分析与解答'/'C题_四问解析与成果'/'配套资料'
if not hist.exists(): hist=out.parent
sys.path.insert(0,str(hist/'第四部分_第二问深化'))
from improve import L,V,N,p,dates,paths,optimizer,predictions,act,perfect,M,eta
old=hist/'第四部分_第二问深化'/'结果'
src=old/'G七月切换'
def dump(name,head,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head.split(','));w.writerows(rows)
def read(name,cols):
    return np.loadtxt(src/(name+'.csv'),skiprows=1,encoding='utf-8-sig',delimiter=',',usecols=cols).T
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)
obs=read('十分钟策略',range(3,21)).reshape(18,334,144)
l,v,lh,vh,price,g,c,u,e,w,S,T,reg,urg,bill,total,curt,untaken=obs
assert np.isfinite(obs).all()
check(l,L[31:]);check(v,V[31:]);check(price,np.tile(p,(334,1)))
check(S.ravel(),np.r_[6000.,T.ravel()[:-1]])
check(g+e+v+u,l+c+w);check(T,S+eta*c-u/eta)
check(c*u,0);check(e*w,0);check(total,g+e);check(w,curt+untaken)
check(reg,price*g);check(urg,5*price*e);check(bill,reg+urg)
check(e,(l-v-g-np.minimum(M,(S-1200)*eta)).clip(0))
assert T.min()>=1200-1e-7 and T.max()<=10800+1e-7
assert max(c.max(),u.max())<=M+1e-7 and min(x.min() for x in (g,c,u,e,w))>=-1e-7
check(read('四小时充放电',(3,4,5,6)),np.array([c.reshape(-1,24).sum(1),u.reshape(-1,24).sum(1),S[:,::24].ravel(),T[:,23::24].ravel()]))
check(read('逐日统计',(5,8,14)),np.array([x.sum(1) for x in (g,e,bill)]))
clock=lambda i:f'{i//6:02}:{i%6*10:02}'
blocks=[]
for day,ser in zip(dates[31:],e):
    for a,b in np.flatnonzero(np.diff(np.r_[False,ser>1e-7,False])).reshape(-1,2):
        blocks.append([day,clock(a)+'–'+clock(b),ser[a:b].sum()])
with (src/'紧急购电.csv').open(encoding='utf-8-sig') as f:
    tab=list(csv.reader(f))[1:]
assert [r[:2] for r in tab]==[r[:2] for r in blocks]
check([float(r[2]) for r in tab],[r[2] for r in blocks])
print('实付、计划、紧急量、区间数、时段数、库存',bill.sum(),g.sum(),e.sum(),len(blocks),(e>1e-7).sum(),T[-1,-1],flush=True)
pred={name:predictions(solar_model=name) for name in ['old','level']}
check(lh,pred['old'][0][31:])
check(vh,np.vstack([pred['old'][1][31:181],pred['level'][1][181:]]))
def sample(d,improved,forecasts=pred,actual=N):
    name='level' if improved else 'old'
    return paths(d,*forecasts[name],actual,55 if improved else 35,1.,improved,improved)
def plan(n,ns,y,mode='G',mult=1.,penalty=.32,rng=None):
    if mode=='逐段分位':
        return np.maximum(0,np.quantile(ns,.8,axis=0,method='inverted_cdf'))
    if mode=='点预测':
        return perfect(n,p,y)[0]
    if mode=='打乱':
        ns=rng.permuted(ns,axis=0)
    if mult!=1.:
        ns[:,108:132]=n[108:132]+mult*(ns[:,108:132]-n[108:132])
    return optimizer(n,np.ascontiguousarray(ns),y,kind='old',penalty=penalty)
def run(first=31,last=365,y=4800.,stage='G',mode='G',mult=1.,penalty=.32,seed=2026):
    rng=np.random.default_rng(seed);a=[];z=[]
    for d in range(first,last):
        n,ns=sample(d,stage=='E' or (stage=='G' and d>=181))
        q=plan(n,ns,y,mode,mult,penalty,rng)
        if mode=='逐段分位':
            state=np.zeros((144,5));state[:,4]=y
            state[:,2]=(N[d]-q).clip(0);state[:,3]=(q-N[d]).clip(0)
        else:state=act(q,N[d],y)
        y=state[-1,4];a.append(q);z.append(state)
    return np.array(a),np.array(z)
def stats(x):
    a,z=x;em=z[:,:,2];end=z[-1,-1,4]+1200
    base=(p*a).sum();extra=(5*p*em).sum()
    return [base+extra,base,extra,em.sum(),(em.sum(1)>1e-7).sum(),end,base+extra+.45*(6000-end)]
def both(x,y):
    return tuple(np.concatenate(pair) for pair in zip(x,y))
head='实付元,计划费元,紧急费元,紧急量kWh,紧急天数,期末储电kWh,按6000折算元'
if __name__=='__main__':
    G=run()
    print('全期重新求解最大合同偏差',np.max(abs(G[0]-g)),flush=True)
    check(G[0],g);check(G[1],np.stack([c,u,e,w,T-1200],axis=2))
    # 把当日及以后数据置空。对全部日期从历史前缀重新预测并求计划。
    guard=[]
    for d in range(31,365):
        im=d>=181; key='level' if im else 'old'
        x=L[:d+1].copy();s=V[:d+1].copy();x[-1]=0.;s[-1]=0.
        f={key:predictions(x,s,key)}
        n,ns=sample(d,im,f,(x-s)[:d])
        q=plan(n,ns,S[d-31,0]-1200)
        check(q,g[d-31]);guard.append([dates[d],dates[d-1],len(ns),np.max(abs(q-g[d-31]))])
    dump('逐日信息检查','计划日,实测截止日,场景数,最大合同差kWh',guard)
    # 全部部署对照从同一初值出发，日末真实库存由各自递推产生。
    A=run(stage='A')
    results=[['基线A',*stats(A)],['主方案G',*stats(G)]]
    for m in ['逐段分位','点预测']:
        results.append([m,*stats(run(mode=m))])
    for seed in (2025,2026,2027):
        results.append(['打乱'+str(seed),*stats(run(mode='打乱',seed=seed))])
    print('对照组',results,flush=True)
    # 仅使用2—6月：晚间残差倍率×期末惩罚。实际切换在7月。
    train=[]
    for mult,pen in itertools.product((.8,1.,1.2),(.16,.32,.64)):
        t=run(last=181,stage='E',mult=mult,penalty=pen)
        train.append([mult,pen,*stats(t)])
    train.sort(key=lambda r:r[-1])
    dump('九组参数筛选','晚峰残差倍率,期末系数,'+head,train)
    print('筛选',train,flush=True)
    mult,pen=train[0][:2]
    H=both(tuple(a[:150] for a in G),run(first=181,y=T[149,-1]-1200,mult=mult,penalty=pen))
    results.append(['二次筛选H',*stats(H)])
    dump('策略复算对照','规则,'+head,results)
    # 下界：完美信息，可按普通价补齐；库存自由或与 G 同终值。
    benchmarks=[]
    for end in (None,T[-1,-1]-1200):
        a,h=perfect(N[31:].ravel(),price.ravel(),4800.,end)
        st=np.cumsum(h)+6000.
        assert st.min()>=1200-1e-5 and st.max()<=10800+1e-5
        if end is not None: check(st[-1],end+1200)
        benchmarks.append(['末值自由' if end is None else '末值同G',a@price.ravel(),st[-1]])
    dump('完全信息下界','条件,费用元,末库存kWh',benchmarks)
    print('下界',benchmarks,flush=True)
    hours=[]
    floor=np.maximum(l-v-g-M,0)
    for hour in range(24):
        idx=slice(hour*6,hour*6+6)
        hours.append([clock(hour*6),clock(hour*6+6),int((e[:,idx]>1e-7).sum()),*[x[:,idx].sum() for x in (e,urg,floor,e-floor)]])
    dump('紧急量逐小时分解','起点,终点,十分钟段数,补购kWh,紧急费元,单段限功率下界kWh,其余缺口kWh',hours)
    B=lambda x: ((x[0]+5*x[1][:,:,2])*p).sum(1)
    delta=B(A)-B(G);dH=B(G)-B(H)
    dump('同起点逐日比较','日期,A费用元,G费用元,H费用元,A减G元,G减H元,G期末kWh,H期末kWh,G紧急量kWh,H紧急量kWh',
        zip(dates[31:],B(A),B(G),B(H),delta,dH,T[:,-1],H[1][:,-1,4]+1200,e.sum(1),H[1][:,:,2].sum(1)))
    boot=[]
    for label,z in [('A减G',delta[150:]),('G减H',dH[150:])]:
        for size in (3,7,14,28):
            r=np.random.default_rng(2026);n=len(z)
            k=r.integers(n,size=(5000,(n+size-1)//size))
            idx=((k[:,:,None]+np.arange(size))%n).reshape(5000,-1)[:,:n]
            boot.append([label,size,z.sum(),(z>1e-5).sum(),(z<-1e-5).sum(),*np.quantile(z[idx].sum(1),[.025,.975])])
    dump('后184天区组重采样','方向,区组长度天,净节省元,省钱天数,多付天数,下分位元,上分位元',boot)
    print('复核通过',results[-1],boot,flush=True)
