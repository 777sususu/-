from rolling_paths import routed
"""Reconcile actual bills, changes of contract versions, and controlled comparisons."""
from evaluate import *
import pandas as pd
tlist=['2','3','42','43']
Z={t:{key:json.loads((store/(t+'_'+key+'.json')).read_text(encoding='utf8')) for key in designs(t)} for t in tlist}
def res(t,key='G',h='all'):return Z[t][key][h]
@lru_cache(None)
def rawx(t,key='G'):return dict(np.load(store/(t+'_'+key+'.npz')))
def repricing(t):
    x=rawx(t); q=x['g']+1.5*x['up']-.5*x['down']+5*x['e']
    return (P*q).sum(),(P[31:]-FIX[31:]).mean()*q.sum()
def revision(t):
    x=rawx(t);m=x['versions'][31:]
    change=np.nan_to_num(np.diff(m,axis=1))
    p=x['pr'][31:]
    extra=.5*(p*(np.abs(change).sum(1)-np.abs(x['a'][31:]-x['g'][31:]))).sum()
    return extra
def price_effect(t):
    raw,avg=repricing(t)
    oldfee=res(t)['fee']
    newfee=res('4'+t)['fee']
    return [oldfee,raw,avg,raw-oldfee-avg,raw-newfee,newfee,newfee-oldfee]
def forecast_stats(j):
    s=slice(36*j,144);d=slice(31,None)
    pred=np.concatenate([fused[:181],sun('multi')[181:]],0)
    def mae6(x):return mae(V[d,s]-x[d,s])*6
    return [mae6(raw[:,j]),mae6(pred[:,max(0,j-1)]),mae6(pred[:,j]),mae6(pred[:,0])]
def price_stats(t,j):
    q=choice(t)
    s=slice(36*j,144);h=slice(181,None)
    def score(m):
        z=price_model(q['source'],3,m)
        return mae(P[h,s]-z[h,j,s])
    return [score(m) for m in ('base','joint','blend')]
def data(t,key='G'):
    folder=routed(out,location(t,key))
    return pd.read_csv(folder/'十分钟调度.csv'),pd.read_csv(folder/'紧急时段.csv')
selected=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']
def datepos(day):return int(np.where(dates==day)[0][0])
def boot(x,y):
    # Paired circular moving blocks. Measures variation within this data set.
    z=np.subtract(x['fees'],y['fees'])
    n=len(z);rng=np.random.default_rng(2026)
    starts=rng.integers(0,n,size=(5000,(n+6)//7))
    sample=(starts[:,:,None]+np.arange(7))%n
    totals=z[sample.reshape(5000,-1)[:,:n]].sum(1)
    return [z.sum(),*np.quantile(totals,[.025,.975]),np.sum(z>1e-6),np.sum(z<-1.e-6)]
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,q))+' |' for q in [headers,['---']+['---:']*(len(headers)-1),*rows]])
def fmt(v):return f'{v:,.2f}' if abs(v)>=.005 else '0.00'
def group(a):return list(map(fmt,a))
def detail(t,key='G'):
    i=tlist.index(t)
    x,r=data(t,key)
    def matrix(i,k):return x[k].values.reshape(-1,144)
    result=[]
    for day in selected:
        j=datepos(day)-31
        row=[day[5:]]
        for fld in ['零点计划kWh','最终合同kWh','实际购电kWh']:
            row+=[fmt(matrix(i,fld)[j].sum())]
        row+=group([matrix(i,k)[j].sum() for k in ['计划费元','增购费元','减购净变动元','紧急费元','实付元']])
        result.append(row)
    rows=[];storage=[];em=[]
    for d in selected:
        j=datepos(d)-31
        for k in (['零点计划kWh','最终合同kWh'] if i%2 else ['零点计划kWh']):
            rows.append([d[5:],k[:-3],*group(matrix(i,k)[j,60:121:12])])
        for k in ['充电输入kWh','放电输出kWh']:
            storage.append([d[5:],k[:2],*group(matrix(i,k)[j].reshape(6,24).sum(1))])
        seg=r[r['日期']==d]
        if len(seg):
            for _,v in seg.iterrows():
                em.append([d[5:],v.iloc[1],fmt(v.iloc[2])])
        else:em.append([d[5:],'无','0.00'])
    for a in range(0,len(storage),2):
        j=datepos(selected[a//2])-31
        storage[a]+=group([matrix(i,'期初储电kWh')[j,0],matrix(i,'期末储电kWh')[j,-1]])
        storage[a+1]+=['同上','同上']
    return '\n\n'.join([
        '### '+labels[t]+'的指定日期',
        '**表 1a　六个指定区间的合同电量**（kWh）',
        table(['日期','版本','10:00','12:00','14:00','16:00','18:00','20:00'],rows),
        '**表 1b　日购电量和实付账单**（电量为 kWh，费用为元）',
        table(['日期','零点计划','最终合同','含紧急总购电','计划费','增购费','减购净额','紧急费','实付'],result),
        '**表 2　各四小时段的充放电量及首末储电量**（kWh）',
        table(['日期','方向','0–4','4–8','8–12','12–16','16–20','20–24','日初','日末'],storage),
        '**表 3　紧急购电区间**',
        table(['日期','时间段','紧急购电量（kWh）'],em)])

cn={'G':'7月切换','E':'全期新规则','old':'旧版策略','safe':'全幅度保守方案','lock':'只执行零点合同','standard':'零点预报全幅度且不调整','until6':'只开放6点','until12':'开放6及12点','freeze0':'预报只用零点批次','freeze6':'预报更新到6点','freeze12':'预报更新到12点','B':'减购不退原费另罚','onlylast':'只校准最近批次','raw':'直接使用原始插值','known':'当天电价提前公开','unpaired':'错开价量误差对照','pbase':'原价格预测','pjoint':'价量回归','pblend':'混合价预测','matched':'与4-2相同价格模型与宽度','sameprice':'与4-2相同价格模型'}
cn.update(only12='零点以外只引入12点预报',only18='零点以外只引入18点预报')
def export():
    keys=['fee','base','more','less','urgent','g','a','up','down','e','days','intervals','cost10','c','u','w','paididle','start','end','corrected']
    with outfile('全部方案与费用.csv') as f:
        wr=csv.writer(f);wr.writerow(['问题','方案','时期','实付元','零点费元','增购费元','减购净变动元','紧急费元','零点计划kWh','最终合同kWh','增购kWh','减购kWh','紧急kWh','紧急天数','紧急区间数','最高十天平均紧急费元','充电输入kWh','放电输出kWh','未利用kWh','付费未取kWh','期初库存','期末库存','库存折算元'])
        for t in tlist:
            for k in Z[t]:
                for h,name in [('all','2至12月'),('first','2至6月'),('late','7至12月')]:
                    wr.writerow([labels[t],cn[k],name,*[res(t,k,h)[v] for v in keys]])
    with outfile('逐日对照.csv') as f:
        w=csv.writer(f);w.writerow(['日期','第二问元','第三问元','第四问之二元','第四问之三元','固定价滚动节省元','波动价滚动节省元','固定价新预报节省元','波动价新预报节省元'])
        for i in range(334):
            q=[res(t)['fees'][i] for t in tlist]
            w.writerow([days[i+31],*q,q[0]-q[1],q[2]-q[3],res('3','freeze0')['fees'][i]-q[1],res('43','freeze0')['fees'][i]-q[3]])
    with outfile('各批预报误差.csv') as f:
        w=csv.writer(f);w.writerow(['发布','原始光伏MAE_kW','延用上批光伏MAE_kW','本次融合MAE_kW','沿用零点MAE_kW','4-3原价预测MAE元每kWh_后半年','4-3回归MAE_后半年','4-3混合MAE_后半年'])
        for j in range(4):w.writerow([timestamp(j*36),*forecast_stats(j),*price_stats('43',j)])
if __name__=='__main__':
    export()
    for t in tlist:
        print(t,'main',np.round([res(t)[k] for k in ('fee','base','more','less','urgent','e','days','end')],2))
        if t in ['3','43']:
            print('delta',np.round(boot(res('2' if t=='3' else '42'),res(t)),2),'repeated',round(revision(t),2))
            print('PV',np.round(boot(res(t,'freeze0'),res(t)),2),'18',np.round(boot(res(t,'freeze12'),res(t)),2))
        if t in ['2','3']:print('price',np.round(price_effect(t),2))
    print('forecast',np.round([forecast_stats(i) for i in range(4)],2))
    print('price',np.round([price_stats('42',0),*[price_stats('43',i) for i in range(4)]],5))
    for t in ['3','43']:
        z=np.subtract(res('2' if t=='3' else '42')['fees'],res(t)['fees'])
        print('extremes',t,dates[31+z.argmax()],round(z.max(),1),dates[31+z.argmin()],round(z.min(),1))
