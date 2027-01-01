"""Select scenario spread with data through March 31. No later outcomes used."""
from dispatch import *
import csv
def evaluate(ad):
    spread=[(.70,.70),(.85,.85),(1.,1.),(1.15,1.15),(1.3,1.3)] if not ad else [
        (1.,1.),(.35,.85),(.55,.85),(.75,.85),(.90,.85),(.55,.65),(.75,.65),(.55,1.),(.75,1.)]
    scores=[]
    for m in spread:
        x=run(adjust=ad,end=90,mult=m,iters=85)
        scores.append([ad,*m,x['fee'].sum(),x['urgent'].sum(),x['E'][-1,-1],
                     x['fee'].sum()+.45*(6000-x['E'][-1,-1])])
    best=min(scores,key=lambda a:a[-1])
    return tuple(best[1:3]),scores
def read():
    with (root/'参数验证.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.reader(f))[1:]
    return {ad:tuple(map(float,min((x for x in data if int(x[0])==ad),key=lambda x:float(x[-1]))[1:3])) for ad in (0,3)}
if __name__=='__main__':
    with (root/'参数验证.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['调整机会数','零点误差系数','日内误差系数','2至3月实付元','紧急费元','期末电量kWh','折算费用元'])
        for a in (0,3):
            m,scores=evaluate(a)
            writer.writerows(scores)
            print(a,m,[(x[1],x[2],round(x[-1])) for x in scores])
