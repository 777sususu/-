"""Rolling forecasts. All energy series are in kWh per ten minutes."""
from pathlib import Path
import datetime as dt
import numpy as np
root=Path(__file__).resolve().parent
data=root.parents[1]/'01_第一问/02_数据与调度'/'数据'
L,V,P,FIX=np.loadtxt(data/'03_全年实测与电价.csv',delimiter=',',skiprows=1,usecols=(6,7,9,10),encoding='utf-8-sig').T.reshape(4,365,144).copy()
F=np.loadtxt(data/'04_分批光伏预报.csv',delimiter=',',skiprows=1,usecols=4,encoding='utf-8-sig').reshape(365,4,24)/6
N=L-V
days=np.arange(365)
# Two lowest weekdays in January. Use the same calendar throughout.
low=np.argsort([L[:31][days[:31]%7==i,:143].mean() for i in range(7)])[:2]
key=np.isin((days[:,None]+(np.arange(144)==143))%7,low).astype(float)
def base(X,d):
    h=slice(d-min(56,d//7*7),d)
    k=key[h]; z=X[h]
    # Normalise past profiles to the new day's type before applying local level correction.
    diff=(z*k).sum(0)/k.sum(0)-(z*(1-k)).sum(0)/(1-k).sum(0)
    adj=z+(key[d]-k)*diff
    shape=adj.mean(0)
    day=(dt.date(2025,1,1)+dt.timedelta(days=d)).day
    # Short local residuals in two-hour groups, with a reset after a month change.
    r=min(4,day-1 if day>1 else 4)
    bias=(adj[-r:]-shape).reshape(r,12,12).mean((0,2))
    adj0=shape+np.repeat(.90*bias+.10*bias.mean(),12)
    if day==1:
        # Prior day's final (00:00) meter reading is already available at plan time.
        jump=X[d-1,-1]-adj0[0]
        adj0+=.75*jump
    return adj0
def solar(d):
    return np.maximum(0,1.5*V[d-5:d].mean(0)-.5*V[d-10:d-5].mean(0))
def interpolation(d,j):
    b=36*j; H=144-b
    return np.interp(np.arange(1,H+1),np.arange(0,H+1,6),np.r_[V[d,b-1] if b else 0.,F[d,j,:H//6]])
def estimates():
    load,price,history,raw,fused=np.zeros((5,365,4,144))
    for d in range(14,365):
        l=base(L,d); p=base(P,d); hist=solar(d)
        for j in range(4):
            b=36*j
            load[d,j,b:]=l[b:]+(.40*(L[d,:b]-l[:b]).mean() if j else 0.)
            price[d,j,b:]=np.maximum(.005,p[b:]+(.55*(P[d,:b]-p[:b]).mean() if j else 0.))
            history[d,j,b:]=hist[b:]
            raw[d,j,b:]=interpolation(d,j)
            # Separately shrink the hourly forecast deviations in 3-hour blocks.
            past=slice(max(14,d-42),d)
            for t in range(b,144,18):
                s=slice(t,t+18)
                x=raw[past,j,s]-history[past,j,s]
                y=V[past,s]-history[past,j,s]
                xm=x.sum()/(x.size+72)
                ym=y.sum()/(y.size+72)
                beta=np.clip(((x-xm)*(y-ym)).sum()/(((x-xm)**2).sum()+1000.),.05,1.)
                fused[d,j,s]=np.maximum(0.,hist[s]+ym+beta*(raw[d,j,s]-hist[s]-xm))
    return load,price,history,raw,fused
lh,ph,hist,raw,fused=estimates()
pv={'hist':hist,'raw':raw,'fused':fused}
def mae(x):return np.abs(x).mean()
if __name__=='__main__':
    for j in range(4):
        s=slice(36*j,144);h=slice(31,365)
        print(j,'load, price',mae(lh[h,j,s]-L[h,s])*6,mae(ph[h,j,s]-P[h,s]))
        print('pv hist, raw0, raw, fused0, fused',np.round([mae(a[h,k,s]-V[h,s])*6 for a,k in [(hist,j),(raw,0),(raw,j),(fused,0),(fused,j)]],3))
    print('weekly load pv price',*[mae(a[31:]-a[24:-7])*m for a,m in [(L,6),(V,6),(P,1)]])
