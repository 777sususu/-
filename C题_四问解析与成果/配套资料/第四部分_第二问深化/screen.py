"""Replay candidate comparisons on 1 Feb - 30 Jun only. Run one group or all."""
from improve import *
import csv
def grid(grp):
    if grp in ['old','level','trend']:
        for K,mi,se in [(35,False,False),(35,True,False),(55,True,True),(75,False,True),(70,True,False)]:
            yield dict(kind='old',solar_model=grp,K=K,mirror=mi,season=se)
    if grp in ['optimizer','spread','window']:
        for K in [35,55,90]:
            if grp=='window' and K==55:continue
            yield dict(solar_model='level',kind='adam' if grp=='optimizer' else 'old',mirror=True,
                       K=K,season=True,spread=1.1 if grp=='spread' else 1.,iters=115)
def screen(grp):
    rows=[]
    for args in grid(grp):
        opts=dict(args)
        sm=opts.pop('solar_model')
        ll,vv=predictions(L[:181],V[:181],sm)
        x=simulate(end=181,ll=ll,vv=vv,obs=N[:181],**opts)
        z=totals(x)
        rows.append([sm,args['K'],int(args['mirror']),int(args['season']),args.get('spread',1.),args['kind'],
                     *[z[k] for k in ('fee','urgent','end','corrected')]])
    return rows
groups=['old','level','trend','optimizer','spread','window']
tgt=root/'结果'/'筛选'
tgt.mkdir(exist_ok=True,parents=True)
if __name__=='__main__':
    for name in (sys.argv[1:] or groups):
        if name=='collect':
            rows=[]
            for k in groups:
                with (tgt/(k+'.csv')).open(encoding='utf-8-sig') as fp:rows+=list(csv.reader(fp))[1:]
            rows.sort(key=lambda x:float(x[-1]))
            print(len(rows),rows[0])
        else:rows=screen(name)
        with ((tgt/(name+'.csv')) if name!='collect' else (tgt.parent/'二至六月选择记录.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['预测','误差天数上限','镜像','光伏规模修正','宽度','求解器','实付元','紧急费元','末日库存kWh','折算元'])
            w.writerows(rows)
