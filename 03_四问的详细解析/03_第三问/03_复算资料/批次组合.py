"""运行 python -B 批次组合.py 。固定三次修改机会，比较所有光伏信息子集。"""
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
import itertools
orig=m.plan
sun0=m.sun
def sun(key):
    if key!='masked':return sun0(key)
    return masked
def plan(d,j,y,g,**kw):
    if j==3:kw.update(source='masked',refresh=3)
    elif j in subset:kw.update(source='multi' if j==1 else 'only12')
    else:kw.update(refresh=max([0]+[k for k in subset if k<j]))
    return orig(d,j,y,g,**kw)
m.sun=sun
m.plan=plan
with (path/'计算结果'/'全部方案与费用.csv').open(encoding='utf-8-sig') as f:
    A={(r['问题'],r['方案']):r for r in csv.DictReader(f) if r['时期']=='2至12月'}
labels={0:'预报只用零点批次',1:'预报更新到6点',2:'零点以外只引入12点预报',3:'预报更新到12点',4:'零点以外只引入18点预报',7:'7月切换'}
for t,title in [('3','第三问'),('43','第四问之三')]:
    if len(sys.argv)>1 and t not in sys.argv[1:]:continue
    res={}
    for i,label in labels.items():
        r=A[title,label]
        res[i]=[float(r[k]) for k in ['实付元','紧急费元','期末库存']]
    for i in (5,6):
        subset=[j for j in range(1,4) if i&(1<<(j-1))]
        masked=sun0('multi' if i==5 else 'only12').copy()
        ids=[0]+subset
        for d in range(14,365):
            h=slice(max(14,d-42),d)
            for b in (108,126):
                s=slice(b,b+18)
                y=m.V[h,s]-m.H[h,s];ym=y.sum()/(y.size+72)
                X=(m.raw[h,:,s][:,ids,:]-m.H[h,None,s]).transpose(0,2,1).reshape(-1,len(ids))
                xm=X.sum(0)/(len(X)+72);X=X-xm
                B=np.linalg.solve(X.T@X+np.eye(len(ids))*20000.,X.T@(y.ravel()-ym))
                masked[d,3,s]=np.maximum(0,m.H[d,s]+ym+B@(m.raw[d,ids,s]-m.H[d,s]-xm[:,None]))
        m.price_model.cache_clear()
        z=m.sums(m.task(t,stage='G',source='multi',pricing='base' if t=='3' else 'blend',spread=(.55,.65,.75,1.)))
        res[i]=[z['fee'],z['urgent'],z['end']]
        print(t,i,res[i],flush=True)
    def label(i):return '+'.join(str(6*(k+1)) for k in range(3) if i&(1<<k)) or '无'
    with (result_dir(title)/(title+'_组合.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['新增预报','实付元','紧急费元','期末库存','相对零点节省元','库存折算后节省元'])
        for i in [0,1,2,4,3,5,6,7]:
            diff=res[0][0]-res[i][0]
            wr.writerow([label(i),*res[i],diff,diff+.45*(res[i][2]-res[0][2])])
    with (result_dir(title)/(title+'_贡献.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['加入顺序','六点边际元','十二点边际元','十八点边际元'])
        vals=[]
        for order in itertools.permutations(range(3)):
            s=0;a=[0.]*3
            for k in order:
                a[k]=res[s][0]-res[s+2**k][0]; s+=2**k
            vals.append(a);wr.writerow(['→'.join(str(6*(k+1)) for k in order),*a])
        wr.writerow(['平均贡献',*np.mean(vals,axis=0)])
