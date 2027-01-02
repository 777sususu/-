from early_paths import routed
"""Derived cost comparisons, interval tables and day-level diagnostics."""
import pandas as pd
import json,csv
from predict import *
out=root/'计算结果'
names=['第二问','第三问','第四问之二','第四问之三']
labels=['第 2 问','第 3 问','第 4 问（2）','第 4 问（3）']
dates=np.arange('2025-01-01','2026-01-01',dtype='datetime64[D]').astype(str)
R=[json.loads((routed(out,name)/'各方案对照.json').read_text(encoding='utf8')) for name in names]
A=[r['main'] for r in R]
X=[pd.read_csv(routed(out,name)/'十分钟调度.csv') for name in names]
D=[pd.read_csv(routed(out,name)/'逐日统计.csv') for name in names]
I=[pd.read_csv(routed(out,name)/'紧急时段.csv') for name in names]
selected=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']
def matrix(i,k):
    return X[i][k].values.reshape(-1,144)
def datepos(day):
    return np.where(dates==day)[0][0]
def col(i,k,day):
    return matrix(i,k)[datepos(day)-31]
def repriced(i):
    q=matrix(i,'零点计划kWh')+1.5*matrix(i,'增购kWh')-.5*matrix(i,'减购kWh')+5*matrix(i,'紧急购电kWh')
    return (P[31:]*q).sum()
def boot(x,y):
    # Paired circular moving blocks. Measures variation within this data set.
    z=np.subtract(x['fees'],y['fees'])
    n=len(z);rng=np.random.default_rng(2026)
    starts=rng.integers(0,n,size=(5000,(n+6)//7))
    sample=(starts[:,:,None]+np.arange(7))%n
    totals=z[sample.reshape(5000,-1)[:,:n]].sum(1)
    return [z.sum(),*np.quantile(totals,[.025,.975]),np.sum(z>1e-6),np.sum(z<-1.e-6)]
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,q))+' |' for q in [headers,['---']+['---:']*(len(headers)-1),*rows]])
def fmt(v):return f'{v:,.2f}' if abs(v)>=.005 else '0.00'
def group(a):return list(map(fmt,a))
def detail(i):
    result=[]
    for day in selected:
        j=datepos(day)-31
        row=[day[5:]]
        for fld in ['零点计划kWh','最终合同kWh','实际购电kWh']:
            row+=[fmt(matrix(i,fld)[j].sum())]
        row+=group([matrix(i,k)[j].sum() for k in ['计划费元','增购费元','减购净变动元','紧急费元','实付元']])
        result.append(row)
    rows=[];storage=[];em=[];r=I[i]
    for d in selected:
        j=datepos(d)-31
        for k in (['零点计划kWh','最终合同kWh'] if i%2 else ['零点计划kWh']):
            rows.append([d[5:],k[:-3],*group(matrix(i,k)[j,60:121:12])])
        for k in ['充电输入kWh','放电输出kWh']:
            storage.append([d[5:],k[:2],*group(matrix(i,k)[j].reshape(6,24).sum(1))])
        seg=r[r['日期']==d]
        if len(seg):
            for _,v in seg.iterrows():
                em.append([d[5:],v.iloc[1],fmt(v.iloc[2])])
        else:em.append([d[5:],'无','0.00'])
    for a in range(0,len(storage),2):
        j=datepos(selected[a//2])-31
        storage[a]+=group([matrix(i,'期初储电kWh')[j,0],matrix(i,'期末储电kWh')[j,-1]])
        storage[a+1]+=['同上','同上']
    return '\n\n'.join([
        '### '+labels[i]+'的指定日期',
        '**表 1a　六个指定区间的合同电量**（kWh）',
        table(['日期','版本','10:00','12:00','14:00','16:00','18:00','20:00'],rows),
        '**表 1b　日购电量和实付账单**（电量为 kWh，费用为元）',
        table(['日期','零点计划','最终合同','含紧急总购电','计划费','增购费','减购净额','紧急费','实付'],result),
        '**表 2　各四小时段的充放电量及首末储电量**（kWh）',
        table(['日期','方向','0–4','4–8','8–12','12–16','16–20','20–24','日初','日末'],storage),
        '**表 3　紧急购电区间**',
        table(['日期','时间段','紧急购电量（kWh）'],em)])
def special(day):
    d=datepos(day);i=d-31
    print(day,'netpred err vs obs: hist, fused',np.round([(N[d]-lh[d,0]+w[d,0]).sum() for w in (hist,fused)],2))
    print('solar hist/0/actual',np.round([hist[d,0].sum(),fused[d,0].sum(),V[d].sum()],2))
    for j in range(2):
        print('cost,urgent kWh/fee,up,down,first/last stock',np.round(D[j].iloc[i,[15,8,14,4,5,1,10]].astype(float).values,2),I[j][I[j]['日期']==day].iloc[:,1].tolist())
    print('hourly stores',np.round([col(j,'期末储电kWh',day)[[35,71,95,107,119,125,131,143]] for j in range(2)],1))
if __name__=='__main__':
    for i,r in enumerate(R):
        print(i,round(repriced(i)),round(100*r['main']['fee']/R[2*(i//2)]['floor']-100,2))
        if i%2:
            for g,h in [('fixed0','main'),('fixed12','main'),('stop12','main'),('lock_std','main'),('full','main')]:
                print(g,h,np.round(boot(r[g],r[h]),2))
            print('comparison',np.round(boot(A[i-1],A[i]),2))
    special('2025-06-24')
    print(detail(1)[0:260])
