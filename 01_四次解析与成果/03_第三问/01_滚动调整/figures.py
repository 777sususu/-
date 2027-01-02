from metrics import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
   'text.color':'#192f42','axes.labelcolor':'#405365','xtick.color':'#475f6f','ytick.color':'#475f6f','font.size':10,
   'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
blue='#214d76';teal='#00786d';orange='#b24b23';gold='#e3af57'; gray='#8ea4b8'
def frame(title,desc,h=9):
    fig,axs=plt.subplots(3,1,figsize=(11.7,h))
    fig.subplots_adjust(left=.092,right=.956,top=.825,bottom=.085,hspace=.66)
    fig.text(.064,.934,title,weight='bold',size=18)
    fig.text(.064,.888,desc,size=10.5,color='#456079')
    for a in axs:
        a.grid(axis='y',color='#dee8ef',lw=.8)
        a.set_axisbelow(True)
    return fig,axs
def panel(a,title,y,ticks=True):
    a.set_title(title,loc='left',fontsize=12,weight='bold',pad=11)
    a.set_ylabel(y)
    if ticks:
        a.set_xlim(0,24)
        a.set_xticks(np.arange(0,25,3),['%02d:00'%h for h in range(0,25,3)])
        for x in [6,12,18]:a.axvline(x,color='#b9ccd8',lw=.9,ls='--',zorder=0)
    a.legend(frameon=False,loc='lower right',bbox_to_anchor=(1,1.004),borderaxespad=0,ncol=4,fontsize=9)
def finish(fig,n,note):
    fig.text(.09,.022,note,color='#416079',size=9.5)
    fig.savefig((root.parents[1]/"04_第四问/01_波动电价" if n.startswith("图2_") else root)/n,dpi=125);plt.close(fig)
i=186; edges=np.arange(145)/6;mids=edges[1:]-1/12
fig,(a,b,c)=frame('7 月 6 日    新预报怎样改变晚高峰的可用电量？','第三问    |    虚线是可以改合同的时刻。每条预报曲线只从当次发布时刻开始显示。')
a.fill_between(mids,0,V[i]*.006,color=gold,alpha=.55,label='实测光伏')
for j,col in enumerate([orange,blue,teal]):
    a.plot(mids[j*36:],sun('multi')[i,j,j*36:]*.006,lw=1.85,ls=['--','-.','-'][j],color=col,label=f'{j*6} 点融合值')
panel(a,'光伏功率','MW')
z=rawx('3')
b.stairs(z['g'][i]/1000,edges,color=blue,lw=1.2,label='零点计划')
b.stairs(z['a'][i]/1000,edges,color=teal,lw=1.65,ls='--',label='最终合同')
b.fill_between(mids,z['g'][i]/1000,z['a'][i]/1000,color=gold,alpha=.60,step='mid',label='增购部分')
panel(b,'同一交付时段的合同变化','MWh / 10 分钟')
for t,col,lab in [('2',orange,'第二问'),('3',teal,'第三问')]:
    r=rawx(t);c.plot(edges,np.r_[r['E'][i-1,-1],r['E'][i]]/1000,lw=2.2,color=col,label=lab)
c.set_ylim(.5,11.4);c.set_yticks([1.2,3.6,6.,8.4,10.8]);panel(c,'电池库存','MWh')
c.annotate('18 点多存约 1.85 MWh',xy=(18,9.84),xytext=(11.5,5.65),fontsize=9,color=blue,
    arrowprops={'arrowstyle':'->','color':blue},bbox=dict(fc='white',ec='none',alpha=.88))
finish(fig,'图1_第三问滚动决策.png','采用 7 月切换方案。当天第三问紧急购电量 9.57 kWh，第二问为 1,340.96 kWh。两条路径的日初库存分别由前一天传入。')
fig,(a,b,c)=frame('7 月 6 日    电价和缺口在晚高峰一起上升','第四问    |    零点根据历史信息预测电价，按交付时段的实价付费。下面两种策略都面对相同的实际电价。')
a.plot(mids,FIX[i],lw=1.5,ls='--',color=gray,label='附件 1 固定价')
a.plot(mids,price_model('multi',3,'blend')[i,0],lw=1.8,color=teal,label='4（3）零点预测')
a.plot(mids,P[i],lw=1.7,color=orange,label='附件 4 实价')
panel(a,'每度电的交易价格','元 / kWh')
for t,col,label in [('42',blue,'4（2）零点签约'),('43',teal,'4（3）日内调整')]:
    r=rawx(t)
    b.stairs(r['a'][i]/1000,edges,label=label,color=col,lw=1.6,ls='--' if t=='43' else '-')
    c.plot(edges,np.r_[0,np.cumsum(r['fee'][i])]/1e4,lw=2.1,color=col,label=label)
panel(b,'最终合同购电量','MWh / 10 分钟');panel(c,'累计实付','万元')
c.fill_between(edges,np.r_[0,rawx('42')['fee'][i].cumsum()]/1e4,np.r_[0,rawx('43')['fee'][i].cumsum()]/1e4,color=gold,alpha=.36)
finish(fig,'图2_第四问波动价.png','20:30 至 20:40 实价 1.7731 元/kWh。当天 4（2）与 4（3）的总费用分别为 74,945.89 元和 66,459.54 元。')
fig,ax=plt.subplots(1,2,figsize=(11.7,5.35));fig.subplots_adjust(left=.075,right=.96,top=.72,bottom=.20,wspace=.35)
fig.text(.059,.897,'三次更新，各自值多少钱？',weight='bold',size=18)
fig.text(.059,.814,'按时间顺序增加一次交易机会，或在三次交易都开放时只更新一批光伏预报。两类节省不能相加。',color='#415a75',size=10.5)
for j,a in enumerate(ax):
    a.grid(axis='y',color='#dce6ed');a.set_axisbelow(True)
    keys=[['lock','until6','until12','G'],['freeze0','freeze6','freeze12','G']][j]
    for t,col,off,n in [('3',blue,-.19,'固定价'),('43',teal,.19,'波动价')]:
        val=-np.diff([res(t,k)['fee'] for k in keys])/1e4
        x=np.arange(3)+off;a.bar(x,val,width=.35,label=n,color=col)
        for k,(q,v) in enumerate(zip(x,val)):
            a.text(q,v+(.46 if not j else .15),f'{v:.2f}' if v>.02 else f'{v*10000:.0f}元',fontsize=9,ha='center',color=col)
    a.set_ylim(0,25 if not j else 8.25)
    a.set_xticks([0,1,2],['6 点','12 点','18 点']);a.set_ylabel('节省（万元）')
    a.set_title(['增加一次修改合同的机会','增加一批更新的光伏预报'][j],loc='left',weight='bold',pad=10)
    a.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
fig.text(.073,.049,'左图保持零点规则一致，依次开放调整。右图仍可读到最新电池状态和已发生的用电量。对照均采用 7 月切换口径。',color='#415a75',fontsize=9.5)
fig.savefig(root/'图3_决策和预报价值.png',dpi=125);plt.close(fig)
