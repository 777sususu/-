"""运行 python -B 账单与缺口.py 。读取原 G 与优化档案。"""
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
import io,zipfile
import numpy as np
sys.path.insert(0,str(root/'02_第二问/02_基础调度模型'))
from dispatch import perfect
def read(f):
    return list(csv.DictReader(f))
def vector(rows,key):
    return np.array([float(r[key]) for r in rows])
with (out/'费用与缺口复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['题号','策略','常规实价元','调整摩擦元','紧急费元','实付元','紧急电量kWh','功率必缺量kWh','剩余库存缺口kWh','期末电量','同末值完全信息下界元','相对下界高出百分比','后半年最贵十日平均紧急费元','九月三十日常规费','九月三十日调整费','九月三十日紧急费'])
    for label in ['第二问','第三问','第四问之二','第四问之三']:
        for method in (['G'] if label=='第二问' else ['G','340']):
            if method=='340':
                with zipfile.ZipFile(result_dir(label)/(label+'_七月起340次.zip')) as z:
                    with io.TextIOWrapper(z.open('十分钟调度.csv'),encoding='utf-8-sig') as x:rows=read(x)
            else:
                name=root/'02_第二问/01_零点签约'/'结果'/'G七月切换'/'十分钟策略.csv' if label=='第二问' else (root/'04_第四问/01_波动电价' if label.startswith('第四') else path)/'计算结果'/(label+'_七月切换')/'十分钟调度.csv'
                with name.open(encoding='utf-8-sig') as x:rows=read(x)
            k=lambda key:vector(rows,key)
            second=label=='第二问'
            n=k('实测负载kWh' if second else '负载kWh')-k('实测光伏kWh' if second else '光伏kWh')
            p=k('固定电价元每kWh' if second else '实价元每kWh')
            g=k('零点计划kWh');a=g if second else k('最终合同kWh')
            e=k('紧急购电kWh');E=k('期末储电kWh');c=k('充电输入kWh');d=k('放电输出kWh')
            w=k('未利用量kWh' if second else '未利用kWh')
            assert len(a)==48096 and max(abs(np.diff(np.r_[6000,E])-.9*c+d/.9))<1e-6 and max(abs(a+e+d-c-w-n))<1e-6
            assert np.max(abs(k('期初储电kWh')-np.r_[6000,E[:-1]]))<1e-6
            assert min(E)>1199.999999 and max(E)<10800.000001 and max(c*d)<1e-6 and max(max(c),max(d))<5000/6+1e-6
            ordinary=p*a;adj=p*.5*abs(a-g);urgent=5*p*e;fee=ordinary+adj+urgent
            assert np.max(abs(fee-k('实付元')))<1e-6
            floor=np.maximum(n-a-5000/6,0)
            assert (floor<=e+1e-6).all()
            buy,de=perfect(n,p,4800,E[-1]-1200)
            soc=6000+de.cumsum()
            assert min(soc)>1199.99999 and max(soc)<10800.00001 and abs(soc[-1]-E[-1])<1e-5
            lower=buy@p
            idx=np.array([r['日期']=='2025-09-30' for r in rows])
            wr.writerow([label,method,ordinary.sum(),adj.sum(),urgent.sum(),fee.sum(),e.sum(),floor.sum(),(e-floor).sum(),E[-1],lower,100*(fee.sum()/lower-1),np.sort(urgent.reshape(334,144)[150:].sum(1))[-10:].mean(),*[x[idx].sum() for x in (ordinary,adj,urgent)]])
