"""Two descriptive charts for the text report."""
from analyse import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
    'text.color':'#162d43','axes.labelcolor':'#36506a','xtick.color':'#42596c','ytick.color':'#42596c',
    'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
ink='#204875';teal='#007e78';orange='#c15420';gold='#dca449';soft='#c1d0db'
fig,ax=plt.subplots(4,1,figsize=(11.3,10.8),sharex=True,gridspec_kw={'height_ratios':[1.15,1.,1.,.8]})
fig.subplots_adjust(left=.095,right=.965,bottom=.078,top=.885,hspace=.4)
day='2025-06-24'; d=datepos(day)
def z(j,k):return col(j,k,day)/1000
t=np.arange(145)/6;mid=t[1:]-.5/6
fig.text(.07,.953,'6 月 24 日    午间少发的电，怎样影响晚高峰？',size=19,weight='bold')
fig.text(.07,.916,'固定电价下的同日对照    |    第二问只执行零点合同，第三问在 6、12、18 点重新决策。',size=11,color='#48617a')
for i,(a,title) in enumerate(zip(ax,['小区负载与光伏发电','实际执行的合同购电','电池储电量','紧急购电'])):
    a.grid(axis='y',color='#dfebef',lw=.8)
    a.set_xlim(0,24); a.set_axisbelow(True)
    a.set_title(title,loc='left',size=12,fontweight='bold',pad=9)
    for tm in [6,12,18]:a.axvline(tm,color=soft,lw=1,ls='--',zorder=0)
    a.set_ylabel('MW' if i==0 else ('MWh' if i==2 else 'MWh / 10 分钟'))
ax[0].plot(mid,L[d]*.006,c=ink,lw=1.6,label='实测负载')
ax[0].plot(mid,hist[d,0]*.006,c=orange,lw=1.8,ls='--',label='第二问预测光伏')
ax[0].plot(mid,fused[d,0]*.006,c=teal,lw=1.7,ls=':',label='第三问零点预测光伏')
ax[0].fill_between(mid,V[d]*.006,color=gold,alpha=.37,label='实测光伏')
for j,color,label in [(0,orange,'第二问'),(1,teal,'第三问')]:
    ax[1].stairs(z(j,'最终合同kWh'),t,color=color,label=label,lw=1.3)
    ax[2].plot(t,np.r_[z(j,'期初储电kWh')[0],z(j,'期末储电kWh')],c=color,lw=2.,label=label)
    ax[3].bar(mid+(j-.5)*.07,z(j,'紧急购电kWh'),width=.069,color=color,label=label)
for y0 in [1.2,10.8]:ax[2].axhline(y0,c=soft,lw=1.,ls=':')
ax[2].set_yticks([1.2,6,10.8]);ax[2].set_ylim(.45,11.55)
ax[2].annotate('',xy=(18,10.72),xytext=(18,6.12),arrowprops={'arrowstyle':'<->','color':ink})
ax[2].text(17.75,8.4,'18 点相差 4.61 MWh',fontsize=9,color=ink,ha='right',va='center',bbox=dict(fc='white',ec='none',alpha=.9))
ax[-1].set_xticks(np.arange(0,25,2),['%02d:00'%h for h in range(0,25,2)])
for i,a in enumerate(ax):
    a.legend(frameon=False,ncol=4 if not i else 2,loc='lower right',bbox_to_anchor=(1.,1.),fontsize=9,borderaxespad=0.)
fig.text(.095,.02,'上图功率由每段电量换算。虚线为决策时点。电池可用区间为 1.2 至 10.8 MWh。',color='#48617a')
fig.savefig(root/'图1_六月二十四日.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11.5,5.0))
fig.subplots_adjust(left=.085,right=.965,top=.72,bottom=.19,wspace=.48)
fig.text(.07,.885,'一次重新决策能省多少钱，取决于它更新了什么',size=18,weight='bold')
fig.text(.07,.81,'按 6、12、18 点的顺序加入相应信息或决策机会，比较 334 天总费用的变化。',size=11,color='#48617a')
for k,a in enumerate(axs):
    a.set_title(['增加一次调整机会','允许使用一批更新的光伏预报'][k],fontweight='bold',fontsize=12,loc='left',pad=10)
    a.set_axisbelow(True);a.grid(axis='y',color='#dfebef')
    for i,co in enumerate([ink,teal]):
        r=R[1+2*i]
        seq=[['lock','stop6','stop12','main'],['fixed0','fixed6','fixed12','main']][k]
        v=-np.diff([r[q]['fee'] for q in seq])/10000
        x=np.arange(3)+(i-.5)*.38
        a.bar(x,v,.34,color=co,label=['固定价','波动价'][i])
        for xp,w in zip(x,v):
            a.text(xp,w+(.5 if k==0 else .16),f'{w:.2f}' if w>.02 else f'{w*10000:.0f}元',ha='center',fontsize=9,color=co)
    a.set_ylabel('节省费用（万元）');a.set_ylim(0,28 if not k else 11.6)
    a.set_xticks([0,1,2],['06:00','12:00','18:00'])
    a.legend(loc='upper right',frameon=False,fontsize=9,ncol=2)
fig.text(.07,.055,'左图逐步开放交易机会，保持同一零点规则。右图始终允许三次调整，只改变可用的最新光伏预报。两图收益不能相加。',fontsize=10,color='#48617a')
fig.savefig(root.parents[1]/'03_第三问/03_早期结果/图2_滚动调整的价值.png',dpi=160);plt.close(fig)
