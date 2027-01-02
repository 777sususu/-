"""对照实验。复用旧预测、约束和实时控制，分离情景、搜索次数和初始库存的影响。"""
from 第二问复核 import *
from core import solve,replay
def simulation(budget=85,stage='G',start=31,stop=365,E0=6000.,single=False,freeze=False):
    y=E0-1200.
    qlist=[]; zs=[];objs=[]
    for d in range(start,stop):
        if freeze:y=S[d-31,0]-1200.
        n,ns=sample(d,stage=='E' or d>=181)
        if single:ns=np.ascontiguousarray(n[None,:])
        ps=np.broadcast_to(p,ns.shape).copy()
        q=solve(n,p,ns,ps,y,None,'A',budget,.32,80.,(0.,.25,.50,.85))
        val=p@q+replay(144,len(ns),y,p[-12:].mean()/eta,.32,ns,ps,q,np.empty(144))
        z=act(q,N[d],y)
        y=z[-1,4];qlist.append(q);zs.append(z);objs.append(val)
    return np.array(qlist),np.array(zs),np.array(objs)
def evaluate(path,E0):
    aa,zz,j=path
    R=stats((aa,zz));R[-1]+=.45*(E0-6000.)
    return [*R,j.sum()]
def detail340(q,z):
    rows=[];picked=[]
    for i,day in enumerate(dates[181:]):
        x=z[i];eps=x[:,2]
        start=S[150,0] if i==0 else z[i-1,-1,4]+1200
        bill0=q[i]@p;extra=5*p@eps
        check(q[i]+eps+x[:,1],N[181+i]+x[:,0]+x[:,3])
        check(x[:,4],np.r_[start-1200,x[:-1,4]]+.9*x[:,0]-x[:,1]/.9)
        assert x[:,4].min()>=-1e-6 and x[:,4].max()<=9600.+1e-6
        rows.append([day,start,x[-1,4]+1200,q[i].sum(),eps.sum(),bill0,extra,bill0+extra,bill[150+i].sum()-(bill0+extra)])
        if day in ('2025-09-23','2025-12-21'):
            for t in range(144):
                picked.append([day,clock(t),clock(t+1),q[i,t],*x[t,:4],x[t,4]+1200,(q[i,t]+5*eps[t])*p[t]])
            print('340',day,rows[-1],q[i,60:121:12],np.flatnonzero(eps>1e-7))
    dump('搜索340次后184天明细','日期,期初库存,期末库存,计划量,紧急量,计划费,紧急费,实付,G减本方案元',rows)
    dump('搜索340次九月与十二月指定日','日期,起点,终点,计划量,充电,放电,紧急量,未利用,期末库存,实付',picked)
if __name__=='__main__':
    summary=[];daily=[]
    def add(label,period,E0,run):
        summary.append([label,period,E0,*evaluate(run,E0)])
        print(label,period,*[round(a,4) for a in summary[-1][3:]],flush=True)
    orig=simulation()
    check(orig[0],g);check(orig[1][:,:,2],e)
    add('主方案G','2—12月',6000.,orig)
    for y in (1200.,10800.):
        trial=simulation(E0=y)
        add('改初值','2—12月',y,trial)
    single=simulation(single=True)
    add('单一点预测同末值项','2—12月',6000.,single)
    point=run(mode='点预测')
    print('单轨搜索与确定性初值最大逐笔偏差',np.max(abs(single[0]-point[0])))
    # 比较相同的迭代前缀，不改变步长与提前停止条件。
    options=[40,85,170,340]
    frozen=[];last=None
    for b in options:
        a,z,obj=simulation(b,freeze=True)
        if last is not None:assert np.max(obj-last)<1.e-6
        last=obj
        if b==85:check(a,g)
        for d in ['2025-03-20','2025-06-21','2025-09-23','2025-12-21']:
            j=list(dates[31:]).index(d)
            frozen.append([b,d,obj[j],a[j,123],p@(a[j]+5*z[j,:,2]),z[j,-1,4]+1200])
        frozen.append([b,'334个独立日合计',obj.sum(),'',((a+5*z[:,:,2])*p).sum(),''])
    dump('固定期初的搜索精度','搜索上限,日期,零点目标元,20时半合同,当日实付元,末库存',frozen)
    scores={}
    for b in options:
        test=simulation(b,stage='E',stop=181)
        add('新规则搜索上限'+str(b),'2—6月筛选',6000.,test)
        scores[b]=summary[-1][-2]
    best=min(scores,key=scores.get)
    print('按筛选期折算费用最低选择',best,flush=True)
    base=tuple(x[150:] for x in orig)
    add('主方案G','7—12月',S[150,0],base)
    # 仅两段分别记账。筛选期使用 A 的实际合同，后期用同一起点启动选出的规则。
    alt=simulation(best,start=181,E0=S[150,0])
    add('按期启用'+str(best),'7—12月',S[150,0],alt)
    new=tuple(np.concatenate((x[:150],r)) for x,r in zip(orig,alt))
    add('按期启用'+str(best),'2—12月',6000.,new)
    # 这组仅说明数值搜索的灵敏度。后期已被查看，不据此重选主方案。
    contrast=[]
    for b in options:
        q,z,j=simulation(b,start=181,E0=S[150,0])
        if b==340:detail340(q,z)
        first=np.sum(bill[:150])
        cst=(q+5*z[:,:,2])*p
        allcost=first+cst.sum()
        contrast.append([b,scores[b],cst.sum(),allcost,(q*p).sum(),(5*z[:,:,2]*p).sum(),
                         z[:,:,2].sum(),(z[:,:,2].sum(1)>1.e-7).sum(),z[-1,-1,4]+1200,
                         np.sum(bill)-allcost])
        if b==85:check(q,g[150:])
    dump('七月同起点四档搜索','迭代上限,筛选期折算元,后184天实付,全期实付,后期计划费,后期紧急费,后期补购量,后期紧急天数,期末库存,G全期实付减本方案',contrast)
    for i in range(184):
        row=[dates[181+i]]
        for a,z,j in [base,alt]:
            row.extend([j[i],p@a[i],5*p@z[i,:,2],p@(a[i]+5*z[i,:,2]),z[i,-1,4]+1200])
        daily.append(row)
    dump('搜索与初值实测对比','方案,区间,起始库存,实付元,计划费元,紧急费元,紧急量kWh,紧急天数,末库存,按实际首末差折算元,零点目标累计值',summary)
    dump('搜索次数逐日对比','日期,G零点目标,G计划费,G紧急费,G实付,G期末,入选零点目标,入选计划费,入选紧急费,入选实付,入选期末',daily)
