"""迭代预算与跨期检验。运行 python -B 迭代复核.py [3/42/43]，默认全跑。"""
import csv,sys,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
def result_dir(label):
    target=out.parents[1]/'04_第四问'/'03_复算资料' if label.startswith('第四') else out
    target.mkdir(parents=True,exist_ok=True)
    return target
root=next(p for p in out.parents if (p/'01_四次解析与成果').exists() )
if (root/'01_四次解析与成果').exists():
    root=root/'01_四次解析与成果'
path=root/'03_第三问/01_滚动调整'
sys.path.insert(0,str(path))
import models as m
import numpy as np
old=m.solve
def solve(*args):
    return old(*args[:7],budget,*args[8:])
m.solve=solve
for t in sys.argv[1:] or ['3','42','43']:
    title={'3':'第三问','42':'第四问之二','43':'第四问之三'}[t]
    cfg=dict(source='history' if t=='42' else 'multi',pricing={'3':'base','42':'joint','43':'blend'}[t],spread=[.9]*4 if t=='42' else [.55,.65,.75,1.])
    with ((root/'04_第四问/01_波动电价' if title.startswith('第四') else path)/'计算结果'/(title+'_七月切换')/'逐日统计.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    start=float(rows[150]['日初储电kWh'])
    with (result_dir(title)/(title+'_迭代实验.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['时期','迭代上限','实付元','紧急费元','紧急电量kWh','紧急天数','最高十日平均紧急费元','初始电量','期末电量','折算费用元','较85次节约元','改善天数','最差日差额元','最差日','最好日差额元','最好日'])
        for lo,hi,E0 in [(31,181,6000.),(181,365,start)]:
            for budget in (85,40,170,340):
                x=m.task(t,begin=lo,end=hi,y=E0-1200.,**cfg)
                v=m.sums(x,lo=lo)
                daily=np.array(v['fees'])
                if budget==85:
                    if lo==181:assert np.allclose(daily,[float(i['实付元']) for i in rows[150:]],atol=1e-4,rtol=1e-8)
                    ref=daily
                z=ref-daily
                row=['2至6月' if lo==31 else '7至12月',budget,v['fee'],v['urgent'],v['e'],v['days'],v['cost10'],E0,v['end'],v['fee']+.45*(E0-v['end']),z.sum(),sum(z>1e-6),z.min(),m.days[lo+z.argmin()],z.max(),m.days[lo+z.argmax()]]
                wr.writerow(row);f.flush();print(t,*row[:4],flush=True)
