"""分开修正负载和光伏的历史误差幅度。只用2至6月筛选，由7月1日起切换。"""
from 第二问复核 import *
def split(d,al,ap):
    # al,ap 分别使用目标日预测的负荷比、光伏比，取0时保留原残差的尺度。
    if (al,ap)==(-1,-1):return sample(d,True)
    ll,vv=pred['level'];h=slice(max(14,d-55),d)
    def adjust(actual,predicted,k):
        ratio=np.clip(predicted[d].sum()/np.maximum(predicted[h].sum(1),1.),.6,1.5)
        return (actual[h]-predicted[h])*(1+k*(ratio-1))[:,None]
    r=adjust(L,ll,al)-adjust(V,vv,ap)
    rc=r-r.mean(0);n=ll[d]-vv[d]
    return n,np.ascontiguousarray(n+np.concatenate([rc,-rc]))
def simulate2(a,b,first,last,y):
    qs=[];zs=[]
    for d in range(first,last):
        q=plan(*split(d,a,b),y)
        z=act(q,N[d],y);y=z[-1,4];qs.append(q);zs.append(z)
    return np.array(qs),np.array(zs)
if __name__=='__main__':
    results=[]
    for a,b in [(-1,-1),*itertools.product((0,.5,1.),(0,.75,1.))]:
        row=[a,b,*stats(simulate2(a,b,31,181,4800.))]
        print(row[:3],flush=True);results.append(row)
    results.sort(key=lambda r:r[-1])
    dump('分项尺度筛选','负载权重,光伏权重,'+head,results)
    best=results[0][:2]
    alt=simulate2(*best,181,365,T[149,-1]-1200)
    gtail=(g[150:],np.stack([c,u,e,w,T-1200],axis=-1)[150:])
    d0=(g[:150],np.stack([c,u,e,w,T-1200],axis=-1)[:150])
    comparison=[]
    for tag,path in [('G',gtail),('分项筛选',alt)]:
        comparison.extend([[tag,'7至12月',*stats(path)],[tag,'2至12月',*stats(both(d0,path))]])
    dump('分项同起点复核','规则,区间,'+head,comparison)
    print(best,comparison,flush=True)
    altc=((alt[0]+5*alt[1][:,:,2])*p).sum(1)
    dump('分项逐日差','日期,G费用元,分项筛选元,G减分项元,分项补购kWh,分项期末kWh',
         zip(dates[181:],bill[150:].sum(1),altc,bill[150:].sum(1)-altc,alt[1][:,:,2].sum(1),alt[1][:,-1,4]+1200))
