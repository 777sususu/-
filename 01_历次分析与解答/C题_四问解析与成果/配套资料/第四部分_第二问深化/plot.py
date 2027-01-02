from audit import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
    'text.color':'#1a3449','axes.labelcolor':'#324d65','xtick.color':'#465e70','ytick.color':'#465e70',
    'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
navy='#204875'; teal='#007c75'; orange='#b54b23';soft='#cad7dd'
def frame(text,subtitle,h,heights):
    fig,ax=plt.subplots(len(heights),1,figsize=(11.2,h),gridspec_kw={'height_ratios':heights})
    fig.subplots_adjust(left=.092,right=.965,bottom=.11,top=.83,hspace=.62)
    fig.text(.07,.937,text,size=18,weight='bold')
    fig.text(.07,.885,subtitle,size=10.6,color='#40576c')
    for b in ax:
        b.grid(axis='y',color='#dfe9ef',lw=.85)
        b.set_axisbelow(True)
    return fig,ax
fig,(h,k)=frame('第二问   何时省钱，何时仍会缺电？','2025 年 2—12 月    |    使用同一固定分时电价、同一负载和光伏实测，比较两种零点计划。',7.3,[1.,1.])
month=np.arange(2,13)
y=np.array([(a['fee'][s]-e['fee'][s]).sum()/1.e4 for j in month for s in [np.char.startswith(dates,'2025-%02d'%j)]])
h.bar(month,y,width=.61,color=[teal if v>=0 else orange for v in y]);h.axhline(0,color='#90a8b8',lw=.75)
h.set_ylim(-.55,3.1);h.set_xticks(month,[str(j)+' 月' for j in month]);h.set_ylabel('节省费用（万元）')
h.set_title('旧方案费用减去改进方案费用',loc='left',fontweight='bold',pad=11)
h.axvline(6.5,color='#7796a6',ls='--',lw=1.0)
h.text(6.28,2.66,'方案选择期',ha='right');h.text(6.72,2.66,'后续比较期')
for xx,yy in zip(month,y):h.text(xx,yy+(.09 if yy>=0 else -.26),f'{yy:.2f}',ha='center',fontsize=9)
hr=np.arange(24)
for j,z in enumerate([a,e]):
    hourly=z['e'][31:].reshape(-1,24,6).sum((0,2))/1000.
    k.bar(hr+(.20 if j else -.20),hourly,.39,color=[navy,teal][j],label=['原方案','改进方案'][j])
k.set_xlim(0,23.6);k.set_xticks(hr[::2],[f'{j:02d}:00' for j in hr[::2]])
k.set_title('紧急购电量按发生时段汇总',loc='left',fontweight='bold',pad=9)
k.set_ylabel('紧急电量（MWh）');k.set_ylim(0,37)
k.legend(frameon=False,loc='upper left',ncol=2)
k.text(19.23,24.0,'20 至 21 点仍最集中\n32.96 降至 27.32 MWh',ha='right',fontsize=10,color=navy,bbox=dict(fc='white',ec='none'))
fig.text(.09,.022,'上图为同一改进规则回套全期的结果。下图横坐标为时段起点，每组柱合计该小时内的六个十分钟时段。',color='#425970',fontsize=9.5)
fig.savefig(root/'月度节省与缺电时段.png',dpi=134);plt.close(fig)
fig,(h,k)=frame('3 月 20 日   为什么 20:30 仍要紧急补购？','改进方案    |    零点合同已经锁定。电池能承担的缺口同时受功率上限和剩余电量约束。',7.2,[1.,1.])
s=78;u=np.arange(108,132);xt=np.arange(25)
h.bar(xt[:-1]+.5,e['a'][s,u],width=.84,color='#90abcd',label='零点合同')
h.bar(xt[:-1]+.5,e['u'][s,u],bottom=e['a'][s,u],width=.84,color=teal,label='放电')
h.bar(xt[:-1]+.5,e['e'][s,u],bottom=e['a'][s,u]+e['u'][s,u],width=.84,color=orange,label='紧急补购')
h.plot(xt[:-1]+.5,N[s,u],'o-',color=navy,ms=3,lw=1.3,label='实测净需求')
h.set_ylim(0,1800);h.legend(loc='upper left',ncol=4,frameon=False);h.set_ylabel('每段电量（kWh）')
h.annotate('补购 47.65 kWh',xy=(15.5,710),xytext=(13.6,1110),ha='center',color=orange,arrowprops={'arrowstyle':'->','color':orange})
k.plot(xt,e['E'][s,107:132],marker='o',ms=3.6,lw=2.,color=teal)
k.axhline(1200,color=orange,lw=1.,ls='--');k.set_ylim(0,11600);k.set_ylabel('电池库存（kWh）')
k.set_yticks([1200,3600,6000,8400,10800])
k.annotate('20:30 库存 1,935.25 kWh',xy=(15,1935.25),xytext=(12,6800),color=navy,arrowprops={'arrowstyle':'->','color':navy})
k.text(23.9,260,'安全下限 1,200 kWh',ha='right',color=orange)
for b0 in (h,k):
    b0.set_xlim(0,24);b0.set_xticks(xt[::3],[times[i] for i in range(108,133,3)])
    b0.axvspan(15,16,color='#f5dc9e',zorder=0,alpha=.45)
fig.text(.09,.03,'柱形高于净需求的部分可用于充电，未利用量另计。底图的点对应每个十分钟边界时刻。',size=9.5,color='#425970')
fig.savefig(root/'三月二十日实际调度.png',dpi=134);plt.close(fig)
