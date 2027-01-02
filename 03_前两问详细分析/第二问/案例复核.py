"""用同一份 G 合同回放实测、点预测和单段加购，导出四个指定日的表 1—3。"""
from 第二问复核 import *
def cash(a):return f'{a:,.2f}'
def at(t):return clock(t)+'–'+clock(t+1)
picks=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']
days=list(dates[31:])
if __name__=='__main__':
    rows=['# 第二问指定日期的表 1、表 2 和表 3','',
          '四日均由方案 G 的连续运行记录提取。电量为 kWh，费用为元。表 1 的六个时段展示零点计划，这 24 个指定时段恰好均无紧急量。全天购电量按合同加紧急量统计，全天购电费含五倍价补购。各日计划量、紧急量和分项费用在末表拆开。所有汇总先计算再舍入。','']
    for day in picks:
        i=days.index(day)
        rows+=['## '+day,'','**表 1　指定时段与全天结算**','','| 时间段 | 购电量 | 时间段 | 购电量 | 时间段 | 购电量 |','| --- | ---: | --- | ---: | --- | ---: |']
        for j in (60,96):
            rows+=['| '+' | '.join(f'{at(t)} | {cash(g[i,t])}' for t in (j,j+12,j+24))+' |']
        rows+=[f'| 全天购电量 | {cash(total[i].sum())} | 全天购电费 | {cash(bill[i].sum())} | | |','',
               '**表 2　分时充放电量与首末储电量**','','| 时间段 | 充电量 | 放电量 | 时间段 | 充电量 | 放电量 |','| --- | ---: | ---: | --- | ---: | ---: |']
        for j in (0,48,96):
            rows+=['| '+' | '.join(f'{clock(t)}–{clock(t+24)} | {cash(c[i,t:t+24].sum())} | {cash(u[i,t:t+24].sum())}' for t in [j,j+24])+' |']
        rows+=[f'| 00:00 储电量 | {cash(S[i,0])} | | 24:00 储电量 | {cash(T[i,-1])} | |','']
    rows+=['## 表 3　指定日期连续紧急购电','', '| '+' | '.join(d[5:]+' 时段 | 购电量' for d in picks)+' |','| --- | ---: | --- | ---: | --- | ---: | --- | ---: |']
    z=[[a+' | '+cash(b) for day,a,b in blocks if day==pick] or ['无 | 0.00'] for pick in picks]
    for row in itertools.zip_longest(*z,fillvalue='— | —'):rows+=['| '+' | '.join(row)+' |']
    rows+=['','## 分项结算复核','','| 日期 | 计划量 | 紧急量 | 合计购电 | 计划费 | 紧急费 | 实付 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for day in picks:
        i=days.index(day)
        rows+=['| '+day+' | '+' | '.join(cash(x[i].sum()) for x in [g,e,total,reg,urg,bill])+' |']
    rows+=['','9 月 23 日的紧急量实为 0.050653 kWh。表中 0.05 与 0.00 的物理意义不同。3 月 20 日的两段紧急量中间有正常供电记录，故分行填报。','',
        '表 1 底行若需区分合同统计与实际结算，可在表下注明两部分电量和费用。排入正式稿时，按全文统一编号，并在 Word 中合并底行的空单元格。','']
    (out/'指定日期与题面三表.md').write_text('\n'.join(rows),encoding='utf8')
    replaydays=[];trial=[]
    for day in picks+['2025-06-24','2025-07-06']:
        i=days.index(day);y=S[i,0]-1200
        state=act(g[i],lh[i]-vh[i],y)
        replaydays.append([day,state[107,4]+1200,S[i,108],state[122,4]+1200,S[i,123],state[:,2].sum(),e[i].sum(),urg[i].sum()])
        for j in range(144):
            q=g[i].copy();q[j]+=100
            z=act(q,l[i]-v[i],y)
            saved=urg[i].sum()-5*p@z[:,2]
            trial.append([day,at(j),p[j]*100,e[i].sum()-z[:,2].sum(),saved,saved-p[j]*100,z[-1,4]+1200-T[i,-1]])
    dump('同一合同两种轨迹','日期,预测18点库存,实测18点库存,预测20点半库存,实测20点半库存,预测紧急量,实测紧急量,实测紧急费元',replaydays)
    dump('单段加购100度','日期,时段,增加计划费元,减少补购kWh,减少紧急费元,当日净节省元,日末库存变化kWh',trial)
    err=l-v-lh+vh
    print('相邻误差相关',np.corrcoef(err[:,:-1].ravel(),err[:,1:].ravel())[0,1])
    print('非正误差仍补购',((e>1e-7)&(err<=0)).sum(),e[err<=0].sum())
    print('最大平衡残差',abs(g+e+v+u-l-c-w).max(),abs(T-S-.9*c+u/.9).max())
