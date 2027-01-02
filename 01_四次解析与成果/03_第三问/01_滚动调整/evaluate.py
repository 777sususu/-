from rolling_paths import routed
"""Backtest with inherited state and a single midnight contractual reference."""
from choose import *
from early_paths import routed as early_result
dates=days
labels={'2':'第二问','3':'第三问','42':'第四问之二','43':'第四问之三'}
def location(t,key):
    return labels[t]+'_'+{'G':'七月切换','E':'全期新规则','known':'全天电价已知','safe':'保守对照'}[key]
def timestamp(t):return '%02d:%02d'%(t//6,t%6*10)
def outfile(name):
    return (routed(out,name)).open('w',encoding='utf-8-sig',newline='')
def intervals(row):
    idx=np.flatnonzero(np.diff(np.r_[False,row>1e-7,False])).reshape(-1,2)
    return [(timestamp(a)+'–'+timestamp(b),float(row[a:b].sum())) for a,b in idx]
def store_result(x,name):
    (routed(out,name)).mkdir(exist_ok=True)
    keys=['g','a','up','down','c','u','e','w','E','base','more','less','urgent','fee']
    labels=['零点计划kWh','最终合同kWh','增购kWh','减购kWh','充电输入kWh','放电输出kWh','紧急购电kWh','未利用kWh','期末储电kWh',
            '计划费元','增购费元','减购净变动元','紧急费元','实付元']
    with outfile(name+'/十分钟调度.csv') as f,outfile(name+'/逐日统计.csv') as g,outfile(name+'/四小时充放电.csv') as h,outfile(name+'/紧急时段.csv') as z:
        a,b,c,e=map(csv.writer,(f,g,h,z))
        a.writerow(['日期','区间起','区间止','负载kWh','光伏kWh','实价元每kWh','期初储电kWh',*labels,'实际购电kWh','弃光kWh','付费未用kWh'])
        b.writerow(['日期','日初储电kWh',*labels,'实际购电kWh','弃光kWh','付费未用kWh'])
        c.writerow(['日期','区间起','区间止','充电输入kWh','放电输出kWh','期初储电kWh','期末储电kWh'])
        e.writerow(['日期','紧急购电时间段','紧急购电量kWh'])
        st=6000.
        for d in range(31,365):
            day=dates[d]; ini=st
            used=x['a'][d]+x['e'][d]
            curtail=np.minimum(V[d],x['w'][d])
            unused=x['w'][d]-curtail
            for i in range(144):
                a.writerow([day,timestamp(i),timestamp(i+1),L[d,i],V[d,i],x['pr'][d,i],st,*[x[k][d,i] for k in keys],
                        used[i],curtail[i],unused[i]])
                st=x['E'][d,i]
            b.writerow([day,ini,*[x[k][d].sum() if k!='E' else st for k in keys],used.sum(),curtail.sum(),unused.sum()])
            for i in range(0,144,24):
                c.writerow([day,timestamp(i),timestamp(i+24),x['c'][d,i:i+24].sum(),x['u'][d,i:i+24].sum(),
                            x['E'][d,i-1] if i else ini,x['E'][d,i+23]])
            for span,amt in intervals(x['e'][d]):e.writerow([day,span,amt])
    if '第三问' in name or '之三' in name:
        with outfile(name+'/四版计划.csv') as f:
            a=csv.writer(f);a.writerow(['日期','区间起','区间止','零点版kWh','六点版kWh','十二点版kWh','十八点版kWh','最终合同kWh'])
            for d in range(31,365):
                for i in range(144):
                    a.writerow([dates[d],timestamp(i),timestamp(i+1),*[v if np.isfinite(v) else '' for v in x['versions'][d,:,i]],x['a'][d,i]])

def designs(t):
    if t=='2':return {'G':dict(stage='G'),'E':dict(stage='E')}
    common=choice(t)
    changes={'G':{},'E':dict(stage='E'),'old':dict(form='old'),'safe':dict(spread=(1.,)*4,uniform=True)}
    if t in ('3','43'):
        changes.update(lock=dict(adjust=0),standard=dict(adjust=0,spread=(1.,)*4,uniform=True),
             until6=dict(adjust=1),until12=dict(adjust=2),freeze0=dict(refresh=0),
             freeze6=dict(refresh=1),freeze12=dict(refresh=2),B=dict(mode='B'),onlylast=dict(source='single'),
             raw=dict(source='raw'),only12=dict(source='only12'),only18=dict(source='only18'))
    if t!='3':
        changes.update(known=dict(pricing='known'),unpaired=dict(pair=False),pbase=dict(pricing='base'),
                pjoint=dict(pricing='joint'),pblend=dict(pricing='blend'))
    if t=='43':
        changes.update(matched=dict(pricing=choice('42')['pricing'],spread=choice('42')['spread'],uniform=True),
                       sameprice=dict(pricing=choice('42')['pricing']))
    return {key:dict(stage='G')|common|kw for key,kw in changes.items()}
def save(t,key,kw):
    x=task(t,**kw)
    a=sums(x);stats=dict(all=a,first=sums(x,31,181),late=sums(x,181,365),params=kw)
    if key in ['G','E','known','safe']:
        np.savez_compressed(store/(t+'_'+key+'.npz'),**x)
        if t!='2':store_result(x,location(t,key))
    if key=='old':
        prev=json.loads((early_result(old/'计算结果',labels[t])/'各方案对照.json').read_text(encoding='utf8'))['main']
        np.testing.assert_allclose(a['fees'],prev['fees'],atol=1.e-5,rtol=0.)
    if t=='2':
        priorx=np.load(next((q2/'结果').glob(key+'*.npz')))
        np.testing.assert_allclose(x['fee'][31:],priorx['fee'][31:],atol=1e-6,rtol=0.)
    (store/(t+'_'+key+'.json')).write_text(json.dumps(stats,ensure_ascii=False),encoding='utf8')
    print(t,key,round(a['fee'],2),round(a['urgent'],2),flush=True)
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='single':
    t,k=sys.argv[2:4]
    save(t,k,designs(t)[k])
elif __name__=='__main__':
    i,n=map(int,sys.argv[1:]) if len(sys.argv)>1 else (0,1)
    todo=[(t,k,z) for t in ['3','43','42','2'] for k,z in designs(t).items()]
    todo.sort(key=lambda y:0 if y[1] in ('G','E','old','known') else 1)
    for t,k,z in todo[i::n]:save(t,k,z)
