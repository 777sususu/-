"""Produce text schedules and verify the saved values, including boundary and causality checks."""
import csv,hashlib
from trials import *
times=['%02d:%02d'%(t//6,t%6*10) for t in range(145)]
systems={f.stem:dict(np.load(f)) for f in sorted(out.glob('*.npz'))}
a,b,c,d,e,f,g=systems.values()
pred={k:predictions(solar_model=k) for k in ('old','level')}
def periods(row):
    change=np.flatnonzero(np.diff(np.r_[False,row>1.e-7,False])).reshape(-1,2)
    return [(times[i]+'–'+times[j],row[i:j].sum()) for i,j in change]
def save_csv(name,columns,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(columns);w.writerows(rows)
def diff(u,v,start=31):
    delta=(u['fee'][start:]-v['fee'][start:]).sum(1)
    n=len(delta)
    rng=np.random.default_rng(2026)
    sample=rng.integers(n,size=(5000,(n+6)//7))
    idx=((sample[:,:,None]+np.arange(7))%n).reshape(5000,-1)[:,:n]
    return [delta.sum(),(delta>1e-5).sum(),(delta<-1e-5).sum(),*np.quantile(delta[idx].sum(1),[.025,.975])]
def store_plan(label,z):
    h=slice(31,None)
    ll,vv=pred['level']
    if label[0]=='G':vv=np.concatenate((pred['old'][1][:181],vv[181:]))
    es=np.r_[6000.,z['E'][h].ravel()[:-1]].reshape(-1,144)
    w=z['w'][h]
    n=label+'/'
    (out/label).mkdir(exist_ok=True)
    cols=['实测负载','实测光伏','预测负载','预测光伏','固定电价元每kWh','零点计划','充电输入','放电输出','紧急购电','未利用量','期初储电','期末储电','计划费元','紧急费元','实付元','结算购电','弃光','付费未取']
    raw=[L[h],V[h],ll[h],vv[h],FIX[h],z['a'][h],z['c'][h],z['u'][h],z['e'][h],w,es,z['E'][h],z['base'][h],z['urgent'][h],z['fee'][h],z['a'][h]+z['e'][h],np.minimum(w,V[h]),np.maximum(w-V[h],0)]
    cols=[s if '元' in s else s+'kWh' for s in cols]
    save_csv(n+'十分钟策略',['日期','起始','结束']+cols,
        ([dates[i+31],times[t],times[t+1],*[col[i,t] for col in raw]] for i in range(334) for t in range(144)))
    save_csv(n+'四小时充放电',['日期','起始','结束','充电输入kWh','放电输出kWh','期初储电kWh','期末储电kWh'],
        ([dates[i+31],times[t],times[t+24],raw[6][i,t:t+24].sum(),raw[7][i,t:t+24].sum(),es[i,t],raw[11][i,t+23]] for i in range(334) for t in range(0,144,24)))
    save_csv(n+'逐日统计',['日期']+[c for j,c in enumerate(cols) if j!=4],
        ([dates[i+31],*[x[i,0] if j==10 else x[i,-1] if j==11 else x[i].sum() for j,x in enumerate(raw) if j!=4]] for i in range(334)))
    save_csv(n+'紧急购电',['日期','起止时间','购电量kWh'],
        ([dates[i],span,amount] for i in range(31,365) for span,amount in periods(z['e'][i])))
    q=np.loadtxt(out/n/'十分钟策略.csv',skiprows=1,usecols=range(3,21),delimiter=',',encoding='utf-8-sig').T
    assert q.shape==(18,48096)
    l,v,lp,vp,price,plan,charge,dis,em,unused,beg,end,base,urg,fee,bought,curt,un=q
    close=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)
    close(l,L[h].ravel());close(v,V[h].ravel());close(price,FIX[h].ravel())
    close(beg,np.r_[6000.,end[:-1]])
    close(plan+em+v+dis,l+charge+unused);close(end,beg+.9*charge-dis/.9)
    close(charge*dis,0.);close(plan+em,bought);close(un+curt,unused)
    close(em,np.maximum(0,l-v-plan-np.minimum(M,(beg-1200)*.9)))
    close(base,price*plan);close(urg,5*price*em);close(fee,base+urg)
    assert min(end)>=1200-1.e-8 and max(end)<=10800+1.e-8
    assert max(charge.max(),dis.max())<=M+1.e-8 and min(plan.min(),charge.min(),dis.min(),em.min(),unused.min())>=-1.e-8
    close(fee.sum(),totals(z)['fee'])
    close(np.loadtxt(out/n/'紧急购电.csv',skiprows=1,usecols=2,encoding='utf-8-sig',delimiter=',').sum(),em.sum())
    grp=np.loadtxt(out/n/'四小时充放电.csv',skiprows=1,usecols=(3,4,5,6),encoding='utf-8-sig',delimiter=',').T
    close(grp,np.array([charge.reshape(-1,24).sum(1),dis.reshape(-1,24).sum(1),beg[::24],end[23::24]]))
    daily=np.loadtxt(out/n/'逐日统计.csv',skiprows=1,usecols=(5,8,14),encoding='utf-8-sig',delimiter=',').T
    close(daily,np.array([k.reshape(-1,144).sum(1) for k in (plan,em,fee)]))
    print(label,'readback OK',fee.sum())
def cutoff():
    for day in [31,78,151,171,181,265,354]:
        load=L.copy();pv=V.copy()
        load[day:]+=700.;pv[day:]+=300.
        ll,vv=predictions(load,pv,solar_model='level')
        m,ns=paths(day,ll,vv,load-pv,55,1.,True,True)
        p0=optimizer(m,ns,e['E'][day-1,-1]-1200 if day>31 else 4800,kind='old')
        np.testing.assert_allclose(p0,e['a'][day],rtol=0,atol=1e-7)
    print('7 causal checks OK')
def summary_tables():
    rec=[]
    for name,z in systems.items():
        for label,begin,end in [('2至6月',31,181),('7至12月',181,365),('2至12月',31,365)]:
            rec.append([name,label,*totals(z,begin,end).values()])
    save_csv('策略与风险对照',['方案','区间','实付元','计划费元','紧急费元','计划量kWh','紧急量kWh','未利用kWh','总充电kWh','总放电kWh','紧急天数','期初库存','期末库存','折算元','20至21点紧急量kWh','紧急费最高10天平均元'],rec)
    save_csv('逐日节省',['日期','原方案元','全期新方案元','七月切换元','保守备选元','原方案减全期新方案元','原方案减七月切换元'],
        ([dates[i],*[z['fee'][i].sum() for z in [a,e,g,f]],*[(a['fee'][i]-z['fee'][i]).sum() for z in [e,g]]] for i in range(31,365)))
    rows=[]
    for j in range(2,13):
        month='2025-%02d'%j;s=np.char.startswith(dates,month)
        rows.append([month,a['fee'][s].sum(),e['fee'][s].sum(),(a['fee'][s]-e['fee'][s]).sum(),a['e'][s].sum(),e['e'][s].sum(),g['fee'][s].sum()])
    save_csv('月度对照',['月份','旧实付元','新实付元','节省元','旧紧急量kWh','新紧急量kWh','七月切换实付元'],rows)
    print('months',[(x[0],round(x[3])) for x in rows])
if __name__=='__main__':
    for name,z in systems.items():
        if name[0] in 'EFG':store_plan(name,z)
    summary_tables()
    cutoff()
    print(diff(a,e),diff(a,g,181))
    entries=list(csv.reader((data/'05_原件校验.csv').open(encoding='utf-8-sig')))[1:]
    assert all(hashlib.sha256((root.parents[3]/'C题'/Path(t.replace('\\','/'))).read_bytes()).hexdigest()==h for t,h in entries)
    print('sources',len(entries))
