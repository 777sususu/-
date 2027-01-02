"""第二问补充实验。先重算零点合同，再用实测逆推晚峰库存门槛。
在第二问目录运行 python -X utf8 -B 零点签约与晚峰验算.py。
复用第二问复核.py 的输入校验、清洗数据及核心求解函数。只写入本目录派生表。
"""
from 第二问复核 import *
from core import key,replay
from datetime import date
persons=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']
def byblock():
    result=[];stats6=[]
    for ix,day in enumerate(dates[31:]):
        if day in persons:
            for t in range(0,144,24):
                chunk=slice(t,t+24)
                row=[day,clock(t),clock(t+24),*[k[ix,chunk].sum() for k in (l,v,lh-vh,l-v,g,c,u,w,e,reg,urg,bill)],S[ix,t],T[ix,t+23]]
                check(row[6]+row[8]+row[10],row[7]+row[9]+row[11])
                check(row[-2]+eta*row[8]-row[9]/eta,row[-1])
                result.append(row)
        if e[ix,108:132].sum()>1e-7:
            for t in range(108,132):
                if e[ix,t]>1.e-7:
                    stats6.append([day,clock(t),l[ix,t]-v[ix,t],g[ix,t],S[ix,t],u[ix,t],e[ix,t],T[ix,t],max(l[ix,t]-v[ix,t]-g[ix,t]-M,0)])
    dump('四个指定日分组能量与费用','日期,起始,结束,负载,光伏,预测净需求,实际净需求,零点合同,充电,放电,未利用,补购,计划费,紧急费,实付,期初,期末',result)
    dump('晚峰补购逐段成因','日期,起始,实际净需求,零点合同,期初,放电,补购,期末,功率造成的最小缺口',stats6)
def point(d,t):
    h=min(56,d//7*7)
    x=L[d-h:d]; k=key[d-h:d]
    diff=(x*k).sum(0)/k.sum(0)-(x*(1-k)).sum(0)/(1-k).sum(0)
    adj=x+(key[d]-k)*diff
    shape=adj.mean(0)
    j=date.fromisoformat(dates[d]).day
    r=min(4,j-1 if j>1 else 4)
    bias=(adj[-r:]-shape).reshape(r,12,12).mean((0,2))
    base=shape+np.repeat(.9*bias+.1*bias.mean(),12)
    if j==1:base+=.75*(L[d-1,-1]-base[0])
    ll,vv=pred['level' if d>=181 else 'old'];check(base,ll[d])
    W=V[:d]
    def intercept(k):
        z=W[-k:];x=np.arange(-len(z),0,dtype=float);u=x-x.mean()
        return (z.mean(0)-x.mean()*(u[:,None]*z).sum(0)/(u@u)).sum()
    a,b,c1=map(intercept,(7,14,28))
    shapeV=(W[-8:]/np.maximum(W[-8:].sum(1,keepdims=True),1.)).mean(0)
    v1=W[-5:].mean(0);v0=W[-10:-5].mean(0)
    if d>=181:check(vv[d],np.maximum(0,(.5*b+.25*c1+.25*a)*shapeV))
    else:check(vv[d],np.maximum(0,1.5*v1-.5*v0))
    return [dates[d],clock(t),dates[d-h],key[d,t],diff[t],shape[t],r,bias[t//12],bias.mean(),ll[d,t],v1[t],v0[t],a,b,c1,shapeV[t],vv[d].sum(),vv[d,t],ll[d,t]-vv[d,t]]
def replay_parts(ns,q,y):
    z=np.asarray([act(q,rr,y) for rr in ns])
    delta=z[:,-1,4]-4800
    ordinary=p@q; emergency=z[:,:,2]@(5*p)
    phi=-p[-12:].mean()/eta*delta+.32*delta**2/9600
    return [ordinary,emergency.mean(),phi.mean(),ordinary+emergency.mean()+phi.mean(),(emergency>1e-7).sum()]
def trace(d):
    idx=d-31;y=S[idx,0]-1200
    n,ns=sample(d,d>=181);K=len(ns)
    prices=np.broadcast_to(p,ns.shape).copy()
    grad=np.empty(144)
    def obj(q):
        return replay(144,K,y,float(p[-12:].mean()/eta),.32,ns,prices,q,grad)+p@q
    alt=[(z,perfect(n+z*ns.std(0),p,y)[0]) for z in (0.,.25,.5,.85)]
    def report(label,q):
        parts=replay_parts(ns,q,y)
        check(parts[3],obj(q))
        scores.append([dates[d],label,K,*parts,q[72],q[123],q[130]])
    for z,q in alt:report(z,q)
    z,q=min(alt,key=lambda x:obj(x[1]));f=obj(q);step=80.
    cost0=f;chosen=z;ok=0
    for k in range(85):
        prev=grad.copy()
        change=prev+p
        trial=np.maximum(0,q-step*change)
        new=obj(trial);accept=new<f-1.e-7
        steps.append([dates[d],k+1,step,f,new,int(accept),q[123],change[123],trial[123],q[72],change[72],trial[72],q[130],change[130],trial[130]])
        if accept:q=trial;f=new;ok+=1;step=min(300.,1.18*step)
        else:
            grad[:]=prev;step*=.5
            if step<.03:break
    check(q,g[idx]);report('签约',q)
    print(dates[d],chosen,k+1,ok,round(cost0-f,6),round(step,6),'maxdiff',abs(q-g[idx]).max())
    for t in (72,123,130):
        r0=replay_parts(ns,q,y)
        for x in (-100.,-1.,1.,100.):
            qq=q.copy();qq[t]=max(0,q[t]+x)
            move=qq[t]-q[t]
            if abs(move)<1e-7:continue
            rr=replay_parts(ns,qq,y)
            acts=act(qq,N[d],y)
            actual=(qq+5*acts[:,2])@p
            changes.append([dates[d],clock(t),move,*[a-b for a,b in zip(rr[:4],r0[:4])],actual-bill[idx].sum(),acts[-1,4]+1200-T[idx,-1]])
        ll,vv=pred['level' if d>=181 else 'old']
        days0=np.arange(max(14,d-(55 if d>=181 else 35)),d)
        sc=np.ones(len(days0))
        if d>=181:sc=.25+.75*np.clip(vv[d].sum()/np.maximum(vv[days0].sum(1),1),.6,1.5)
        res=N[days0,t]-ll[days0,t]+vv[days0,t]
        mean=(sc*res).mean()
        for j,dd in enumerate(days0):
            check(n[t]+sc[j]*res[j]-mean,ns[j,t])
            if d>=181:check(n[t]-sc[j]*res[j]+mean,ns[j+len(days0),t])
            resrows.append([dates[d],clock(t),dates[dd],n[t],N[dd,t],ll[dd,t]-vv[dd,t],res[j],sc[j],mean,ns[j,t],ns[j+len(days0),t] if d>=181 else '',ns[:,t].std(),np.quantile(ns[:,t],.8,method='inverted_cdf'),q[t]])
def threshold(net,q):
    """18:00—22:00，无需补购的最小内部储电量。忽略功率超限时另作标记。"""
    target=0.;peak=0.;power=0.
    for a in (net-q)[::-1]:
        power=max(power,a-M)
        target=max(0.,target+a/eta) if a>0 else max(0.,target-eta*min(M,-a))
        peak=max(peak,target)
    if power>1e-7:return '功率超限',np.nan
    if peak>9600.+1.e-7:return '容量超限',np.nan
    return '可行',target+1200.
def backtest():
    diag=[]
    for ix,day in enumerate(dates[31:]):
        ss=slice(108,132);a=S[ix,108];net=N[ix+31,ss];q=g[ix,ss]
        prednet=lh[ix,ss]-vh[ix,ss]
        label,need=threshold(net,q)
        full=act(q,net,9600.)
        ecost=full[:,2]@(5*p[ss])
        em=e[ix,ss].sum()
        assert (label=='可行')==(full[:,2].sum()<1e-7)
        if label=='可行':
            assert act(q,net,need-1200)[:,2].sum()<=1e-7
            if need>1200.01:assert act(q,net,need-1200.01)[:,2].sum()>1e-7
            assert (a+1e-7>=need)==(em<=1e-7)
        plabel,pneed=threshold(prednet,q)
        diag.append([day,plabel,pneed if np.isfinite(pneed) else '无可行值',a,label,need if np.isfinite(need) else '无可行值',need-a if np.isfinite(need) else '无可行值',em,urg[ix,ss].sum(),full[:,2].sum(),ecost])
    dump('晚峰零补购库存门槛','日期,按预测是否可行,预测轨迹所需库存,实际18时库存,按实测是否可行,实测轨迹所需库存,所需减实际kWh,实际补购kWh,实际紧急费元,18时满电仍需补购kWh,18时满电仍需紧急费元',diag)
    for s in ('可行','功率超限','容量超限'):
        pick=[row for row in diag if row[4]==s]
        print(s,len(pick),sum(row[7]>1e-7 for row in pick),[round(sum(r[j] for r in pick),4) for j in (7,8,9,10)])
    for row in diag:
        if row[0] in persons+['2025-06-24']:print(row)
if __name__=='__main__':
    scores=[];steps=[];changes=[];resrows=[];features=[]
    for day in persons:
        d=list(dates).index(day)
        features.extend(point(d,t) for t in (72,123,130))
        trace(d)
    dump('零点预测拆解','日期,起点,历史首日,低负载日标志,低减常规,日型基线,修正天数,两小时偏差,全日偏差,预测负载,近五日光伏均值,再前五日光伏均值,七日外推,十四日外推,二十八日外推,八日形状占比,所用日光伏预测,所用段光伏预测,预测净需求',features)
    dump('误差到情景逐条推演','目标日,起点,历史日,目标日净需求预测,历史净需求,历史净需求预测,残差,尺度系数,加权残差均值,正向情景,镜像情景,净需求标准差,未截断80分位,实际合同',resrows)
    dump('零点四个初值与签约结果','日期,倍数或签约,情景数,计划费元,平均紧急费元,平均末值项元,零点目标元,补购情景数,12时合同,20时半合同,21时40分合同',scores)
    dump('零点搜索逐步记录','日期,尝试序号,步长,原目标,试探目标,接受为1,20时半原量,20时半斜率,20时半试探,12时原量,12时斜率,12时试探,21时40原量,21时40斜率,21时40试探',steps)
    dump('签约时与事后改量对比','日期,起点,变更kWh,计划费差,预期紧急费差,预期末值项差,零点目标差,事后实付差,期末库存差',changes)
    backtest()
    byblock()
    print('分星期功率',[(k,round(6*L[:31][np.arange(31)%7==k,:143].mean(),3))for k in range(7)])
    print('自然缺口 余量 富余时段 清洁供电 直接取电费',np.maximum(l-v,0).sum(),np.maximum(v-l,0).sum(),(v>l).sum(),np.minimum(l,v).sum(),(p*np.maximum(l-v,0)).sum())
