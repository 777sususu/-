"""Fixed comparative runs. The candidate was selected with February-June results."""
from improve import *
import csv
out=root/'结果'
out.mkdir(exist_ok=True)
model=dict(kind='old',solar_model='level',K=55,mirror=True,season=True)
profiles={
    'A旧方案':dict(kind='old'),
    'B下午多订350':dict(kind='old',reserve=350),
    'C只换光伏预测':dict(kind='old',solar_model='level'),
    'D只换误差场景':dict(kind='old',K=55,mirror=True,season=True),
    'E联合改进':model,
    'F保守备选':dict(model,spread=1.1),
}
def load_old():
    z=np.loadtxt(prior/'计算结果'/'第二问'/'逐日统计.csv',skiprows=1,encoding='utf-8-sig',delimiter=',',usecols=(10,15))
    return z
def roll_in(x):
    # Only start the tuned model in July. Do not reset the battery.
    old=load_old()
    y0=old[149,0]-1200.
    h=simulate(begin=181,y=y0,**model)
    for k in x:h[k][:181]=x[k][:181]
    return h
def show(key,x):
    print(key,[[round(t[k]) for k in ['fee','base','urgent','e','end','days']] for t in
               (totals(x,end=181),totals(x,begin=181),totals(x))],flush=True)
def save(key,x):
    show(key,x)
    np.savez_compressed(out/(key+'.npz'),**x)
if __name__=='__main__':
    for key in list(profiles):
        if len(sys.argv)>1 and key[0] not in sys.argv[1]:continue
        x=simulate(**profiles[key])
        if key.startswith('A'):
            np.testing.assert_allclose(x['fee'][31:].sum(1),load_old()[:,1],atol=1.e-5)
            save('G七月切换',roll_in(x))
        save(key,x)
