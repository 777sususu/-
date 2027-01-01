"""用已保存的逐时段结果绘图。需要 numpy、matplotlib 和本地中文字体。"""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
path=Path(__file__).resolve().parent/'第一问'
with (path/'01_十分钟调度.csv').open(encoding='utf-8-sig') as f:
 r=list(csv.reader(f))[1:]
p,L,V,N,G,C,D,S,A,B,*_=np.array([row[3:] for row in r],float).T
E=np.r_[A,B[-1]]
x=np.arange(145)/6
mid=x[:-1]+1/12
ink='#16334A'
teal='#007F78'
gold='#BC681B'
blue='#2856AB'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink})
fig,ax=plt.subplots(4,1,figsize=(13.2,10.0),sharex=True,gridspec_kw={'height_ratios':[1,1.15,1,1]})
fig.subplots_adjust(top=.878,bottom=.102,left=.095,right=.97,hspace=.45)
fig.text(.095,.952,'第一问  |  一天内，电池怎样改变购电时间',size=21,weight='bold')
fig.text(.095,.913,'附件 1 预测情景     ·     每段 10 分钟     ·     充、放电效率各 90%     ·     浅绿色区域为光伏超过负载的时段',size=11)
for i,(a,label) in enumerate(zip(ax,['电价（元/kWh）','每段电量（kWh）','每段电量（kWh）','电池内部储电量（kWh）'])):
 a.set_title(label,loc='left',size=11,pad=10,weight='bold')
 a.axvspan(9.5,14.5,color='#EBF6F1',zorder=-5)
 a.set_xlim(0,24)
 a.set_axisbelow(True)
 a.grid(color='#DEE6EA',lw=.65)
 a.spines[:].set_visible(False)
 a.tick_params(length=0,pad=6,labelsize=10)
ax[0].stairs(p,x,color=blue,lw=1.8)
ax[0].set_ylim(.25,1.65)
ax[0].set_yticks([.4,.7,1,1.3,1.6])
for i,dx,dy in [(33,-2.9,.26),(72,-.92,.86),(123,-3.7,.07)]:
 ax[0].plot(mid[i],p[i],'o',c=blue,ms=4)
 ax[0].annotate(f'{r[i][1]}   {p[i]:.4f}',xy=(mid[i],p[i]),xytext=(mid[i]+dx,p[i]+dy),arrowprops={'arrowstyle':'-','color':blue,'lw':.9},fontsize=10)
ax[1].stairs(L,x,color=ink,lw=1.8,label='小区负载')
ax[1].stairs(V,x,color=gold,lw=2,label='光伏发电')
ax[1].stairs(G,x,color=teal,lw=1.6,label='外网购电')
ax[1].set_yticks([0,500,1000,1500])
ax[2].bar(mid,C,width=.145,color=teal,label='充电输入')
ax[2].bar(mid,-D,width=.145,color=gold,label='放电输出（向下）')
ax[2].axhline(0,color=ink,lw=.8)
ax[2].set_yticks([-800,-400,0,400,800])
for a in ax[1:3]:
 a.legend(loc='lower right',bbox_to_anchor=(1,1.016),ncol=3,frameon=False,fontsize=10,borderaxespad=0)
ax[3].plot(x,E,color=blue,lw=2.2)
for e in [1200,10800]:ax[3].axhline(e,lw=1,color=gold,ls='--')
ax[3].set_yticks([1200,3600,6000,8400,10800])
ax[3].set_ylim(400,11700)
ax[3].scatter([0,24],[6000,6000],s=26,color=blue,clip_on=False)
ax[3].set_xticks(range(0,25,2),[f'{i:02}:00' for i in range(0,25,2)])
fig.text(.095,.027,'外网购电量包含电池充电所需的外购电。电池曲线按时段边界绘制，虚线表示允许的储电上下限。',color=ink,size=10)
fig.savefig(path/'05_全天调度图.png',dpi=180)
fig.savefig(path/'05_全天调度图.pdf')
