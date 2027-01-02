from early_paths import routed
"""Run all experiments. File-backed primary schedules and compact benchmark summaries."""
from tune import *
import json,sys
out=root/'计算结果'
out.mkdir(exist_ok=True)
names=['第二问','第三问','第四问之二','第四问之三']
dates=np.arange('2025-01-01','2026-01-01',dtype='datetime64[D]').astype(str)
def timestamp(t):return '%02d:%02d'%(t//6,t%6*10)
def outfile(name):
    return (routed(out,name)).open('w',encoding='utf-8-sig',newline='')
def total(x):
    r={k:float(z[31:].sum()) for k,z in x.items() if k not in ('pr','versions','E')}
    r['end']=x['E'][-1,-1];r['corrected']=r['fee']+.45*(6000-r['end'])
    r['days']=int((x['e'][31:].sum(1)>1e-7).sum())
    r['count']=int((x['e'][31:]>1e-7).sum())
    r['fees']=x['fee'][31:].sum(1).tolist()
    r['valid']=sum(r['fees'][59:])
    r['valid_corr']=r['valid']+.45*(x['E'][89,-1]-r['end'])
    return r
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
    if name in (names[1],names[3]):
        with outfile(name+'/四版计划.csv') as f:
            a=csv.writer(f);a.writerow(['日期','区间起','区间止','零点版kWh','六点版kWh','十二点版kWh','十八点版kWh','最终合同kWh'])
            for d in range(31,365):
                for i in range(144):
                    a.writerow([dates[d],timestamp(i),timestamp(i+1),*[v if np.isfinite(v) else '' for v in x['versions'][d,:,i]],x['a'][d,i]])
def group(variable,adjust):
    par=read()
    base=dict(variable=variable,iters=85,calibrate=par[adjust])
    name=names[variable*2+int(adjust>0)]
    paths={}
    cases={'main':dict(adjust=adjust)}
    if not adjust:
        cases.update(week=dict(method='week'),point=dict(method='point'),wide=dict(mult=1.3,calibrate=None),
                     thin=dict(mult=.70,calibrate=None),nostorage=dict(method='quantile'))
    else:
        dyn=dict(adjust=3)
        cases.update(lock=dict(source='fused',adjust=0),lock_std=dict(source='fused',adjust=0,calibrate=None),
            stop6=dict(adjust=1),stop12=dict(adjust=2),fixed0=dict(**dyn,refresh=0),fixed6=dict(**dyn,refresh=1),
            fixed12=dict(**dyn,refresh=2),B=dict(**dyn,mode='B'),full=dict(**dyn,calibrate=None))
    if variable:cases['known']=dict(adjust=adjust,known=True)
    for key,params in cases.items():
        x=run(**(base|params))
        if key=='nostorage':
            x['e']=np.maximum(0,N-x['a']);x['w']=np.maximum(0,x['a']-N)
            x['urgent']=x['pr']*5*x['e'];x['fee']=x['base']+x['urgent']
            x['c'][:]=0.;x['u'][:]=0.;x['E'][:]=6000.
        r=total(x)
        if key=='main':
            store_result(x,name)
            r['pvunused']=np.minimum(V[31:],x['w'][31:]).sum()
            r['intervals']=sum(len(intervals(row)) for row in x['e'][31:])
            r['rated']=np.maximum(N[31:]-x['a'][31:]-M,0.).sum()
        paths[key]=r
        print(name,key,round(r['fee'],2),round(r['urgent'],2),round(r['end'],2),flush=True)
    if not adjust:paths['floor']=float(floor(variable))
    (routed(out,name)/'各方案对照.json').write_text(json.dumps(paths,ensure_ascii=False,indent=1),encoding='utf-8')
if __name__=='__main__':
    for n in (map(int,sys.argv[1:]) if sys.argv[1:] else range(4)):
        group(bool(n//2),3*(n%2))
