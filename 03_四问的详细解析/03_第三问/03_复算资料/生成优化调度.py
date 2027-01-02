"""运行 python -B 生成优化调度.py ，保存完整340次对照。"""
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
    import evaluate,zipfile,tempfile
    budget=340
    x=m.task(t,stage='G',**cfg)
    sl=slice(31,None)
    E=x['E'][sl];prev=np.r_[6000.,E.ravel()[:-1]].reshape(E.shape)
    c,d,e,w,a,g,p,fee=[x[k][sl] for k in ('c','u','e','w','a','g','pr','fee')]
    assert np.max(abs(E-prev-.9*c+d/.9))<1e-6 and np.min(E)>1199.999 and np.max(E)<10800.001
    assert np.max(c*d)<1e-6 and max(np.max(c),np.max(d))<=5000/6+1e-6
    assert np.max(abs(a+e+d-c-w-m.N[sl]))<1e-6
    assert np.max(abs(fee-p*(a+.5*abs(a-g)+5*e)))<1e-6
    for j in range(4):
        block=slice(36*j,36*j+36)
        assert np.allclose(a[:,block],x['versions'][sl,0 if t=='42' else j,block])
    with tempfile.TemporaryDirectory() as dest:
        evaluate.out=Path(dest)
        name=title+'_七月起340次'
        evaluate.store_result(x,name)
        with zipfile.ZipFile(result_dir(name)/(name+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted((Path(dest)/name).glob('*.csv')):z.write(file,file.name)
    print(title,fee.sum(),(5*p*e).sum(),flush=True)
