"""Policy selection through June 30. Only prior dates enter each optimization."""
from models import *
widths=[(.55,.85,.85,.85),(.40,.70,.70,.70),(.70,.90,.90,.90),(.35,.55,.75,1.),
        (.55,.65,.75,1.),(.45,.75,.90,1.),(.55,.85,.95,1.10),(1.,1.,1.,1.)]
def cases(t):
    if t=='42':
        return [dict(source='history',pricing=p,spread=(w,)*4) for p in ('base','joint','blend') for w in (1.,.90,1.1)]
    return [dict(source=s,pricing=p,spread=w) for s in ['single','multi'] for p in (['base'] if t=='3' else ['base','joint','blend']) for w in widths
            if t=='3' or s=='multi' and p=='blend' or w in (widths[0],widths[3],widths[4])]
def choice(t):
    return json.loads((store/('选定'+t+'.json')).read_text(encoding='utf-8'))
def runcase(t,i,config):
    x=task(t,end=181,**config)
    z=sums(x);z.pop('fees')
    (store/f'sel_{t}_{i}.json').write_text(json.dumps(z),encoding='utf-8')
    print(t,i,round(z['corrected'],1),round(z['urgent'],1),flush=True)
def collect():
    with (out/'二至六月方案筛选.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['题号','方案序号','预报融合','价格模型','零点误差倍数','六点','十二点','十八点','实付元','紧急费元','紧急量kWh','末库存kWh','库存折算费用元'])
        for t in ['3','42','43']:
            results=[]
            for i,c in enumerate(cases(t)):
                z=json.loads((store/f'sel_{t}_{i}.json').read_text(encoding='utf8'))
                results.append([t,i,c['source'],c['pricing'] if t!='3' else 'fixed',*c['spread'],z['fee'],z['urgent'],z['e'],z['end'],z['corrected']])
            results.sort(key=lambda x:x[-1])
            w.writerows(results)
            (store/('选定'+t+'.json')).write_text(json.dumps(cases(t)[results[0][1]]),encoding='utf8')
            print(t,len(results),[(q[1],round(q[-1]),round(q[9])) for q in results[:4]],choice(t))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='collect':collect()
    else:
        a,n=map(int,sys.argv[1:]) if len(sys.argv)>1 else (0,1)
        todo=[(t,i,c) for t in ['3','43','42'] for i,c in enumerate(cases(t))]
        for v in todo[a::n]:runcase(*v)
        if n==1:collect()
