"""生成论文图3、案例图、指定日期明细。只依赖既有G路径和NumPy、Matplotlib。"""
from pathlib import Path
import numpy as np,csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
out=Path(__file__).resolve().parent
hist=out.parents[1]/'01_历次分析与解答'/'C题_四问解析与成果'/'配套资料'
if not hist.exists():hist=out.parent
fn=hist/'第四部分_第二问深化'/'结果'/'G七月切换'/'十分钟策略.csv'
picks=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']
days=np.arange('2025-02-01','2026-01-01',dtype='datetime64[D]').astype(str)
a=np.loadtxt(fn,skiprows=1,encoding='utf-8-sig',delimiter=',',usecols=range(3,21)).T.reshape(18,334,144)
l,v,lh,vh,p,g,c,u,e,w,S,T,reg,urg,fee,total,curt,untaken=a
n=l-v;nh=lh-vh;err=n-nh
def clock(t):return '%02d:%02d'%(t//6,t%6*10)
def matrix():
    for pick in picks:
        i=list(days).index(pick)
        for j in range(144):
            yield [pick,j+1,clock(j),clock(j+1),*[x[i,j] for x in (p,nh,n,err,g,S,c,u,e,T,w,reg,urg,fee)]]
with (out/'四个指定日逐段验算.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.writer(f);wr.writerow('日期,时段,起点,终点,固定价元每kWh,预测净需求,实际净需求,误差,零点计划,期初库存,充电量,放电量,紧急量,期末库存,未利用量,计划费元,紧急费元,实付元'.split(','))
    wr.writerows(matrix())
for name in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei']:
    if any(f.name==name for f in font_manager.fontManager.ttflist):break
plt.rcParams.update({'font.family':name,'axes.unicode_minus':False,'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
    'axes.spines.left':False,'axes.edgecolor':'#C0CAD2','xtick.color':'#384F66','ytick.color':'#384F66','text.color':'#162F44','axes.labelcolor':'#253E52'})
teal='#007F79';blue='#1D4D73';pale='#BDE5DE';red='#C44523'
def style(axs,xlim,ticks,labels):
    for ax in axs:
        ax.set_xlim(*xlim);ax.set_xticks(ticks,labels);ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.55,color='#DBE4EA');ax.tick_params(length=0,pad=4)
def save(fig,file):
    fig.savefig(out/(file+'.png'),dpi=320,facecolor='white');plt.close(fig)
fig,(ax,ay)=plt.subplots(2,1,figsize=(7.35,4.4),gridspec_kw=dict(height_ratios=[1,1]))
fig.subplots_adjust(left=.108,right=.97,top=.905,bottom=.11,hspace=.65)
style([ax,ay],(0,24),np.arange(0,25,3),['%02d:00'%j for j in range(0,25,3)])
x=np.arange(144)/6;lo,md,hi=np.quantile(err,[.1,.5,.9],axis=0)
ax.fill_between(x,lo,hi,color=pale,label='10% 至 90% 分位带')
ax.axhline(0,color='#506F81',lw=.8,ls='--');ax.plot(x,md,color=teal,lw=1.4,label='中位数')
ax.set_title('（a）净需求预测误差',loc='left',fontsize=10.5,fontweight='bold')
ax.legend(loc='lower right',bbox_to_anchor=(1,1.00),ncol=2,frameon=False,fontsize=8,borderaxespad=0)
ax.set_ylabel('千瓦时 / 10 分钟')
amt=e.reshape(334,24,6).sum((0,2))/1000
ay.bar(np.arange(24)+.5,amt,.76,color=[red if i==20 else blue for i in range(24)])
ay.set_title('（b）按发生时段累计的紧急购电量',loc='left',fontsize=10.5,fontweight='bold')
ay.set_ylabel('兆瓦时');ay.set_ylim(0,30);ay.set_yticks([0,10,20,30])
ay.annotate(f'20:00–21:00   {amt[20]:.2f} MWh  ·  占 {amt[20]/amt.sum():.2%}',(20.1,amt[20]),(7.1,24.5),
            arrowprops=dict(arrowstyle='-',color=red),color=red,fontsize=8.5)
ay.text(9.5,amt[9]+1.2,f'{amt[9]:.2f}',ha='center',fontsize=8.5,color=blue)
save(fig,'图3_净需求误差与紧急购电')
fig,(ax,ay)=plt.subplots(2,1,figsize=(7.35,4.7));fig.subplots_adjust(left=.11,right=.97,top=.905,bottom=.1,hspace=.63)
i=list(days).index(picks[0]);t=np.arange(114,132)
style([ax,ay],(114,132),t.tolist()[::3]+[132],[clock(s) for s in range(114,133,3)])
b=np.zeros(len(t))
for z,name,color in [(g,'零点计划',blue),(u,'放电',teal),(e,'紧急购电',red)]:
    ax.bar(t+.5,z[i,t],.78,bottom=b,label=name,color=color);b+=z[i,t]
ax.plot(t+.5,n[i,t],color='#182D3B',lw=1,marker='.',ms=4,label='实际净需求')
ax.set_ylim(0,1560);ax.set_ylabel('千瓦时 / 10 分钟')
ax.set_title('（a）3 月 20 日晚间供需',loc='left',fontsize=10.5,fontweight='bold')
ax.legend(loc='lower right',bbox_to_anchor=(1,1.00),frameon=False,fontsize=8,ncol=4,columnspacing=.9,borderaxespad=0)
ax.annotate('补购 439.51 kWh',(123.5,610),(121.5,1210),color=red,fontsize=9,arrowprops=dict(arrowstyle='->',color=red))
ay.set_title('（b）电池内部储电量',loc='left',fontsize=10.5,fontweight='bold')
y=np.r_[S[i,t],T[i,t[-1]]]
ay.plot(np.arange(114,133),y,'o-',color=teal,ms=3,lw=1.6);ay.set_ylim(650,8800)
ay.axhline(1200,color=red,ls='--',lw=.85);ay.text(114.2,1490,'安全下限 1,200',color=red,fontsize=8)
ay.set_ylabel('千瓦时');ay.set_yticks([1200,3000,5000,7000])
ay.annotate('20:30 仅余 1,491.77 kWh',(123,y[9]),(123.4,5450),color=blue,fontsize=9,arrowprops=dict(arrowstyle='->',color=blue))
save(fig,'案例_三月二十日晚峰')
if __name__=='__main__':
    print('总和',a.sum((1,2)))
    print('分解',np.maximum(n-g-5000/6,0).sum(),np.maximum(n-g-5000/6,0).max())
    print('晚间',amt[20]/amt.sum(),urg[:,120:126].sum()/urg.sum())
    print('最严重的日子',days[np.argsort(-urg.sum(1))[:10]],np.sort(-urg.sum(1))[:10])
    print('误差',np.abs(err).mean()*6,np.abs(err.sum(1)).mean(),np.corrcoef(err[:,:-1].ravel(),err[:,1:].ravel())[0,1])
    for date in picks+['2025-07-06']:
        i=list(days).index(date)
        print(date,'18点库存',S[i,108],'全天误差',err[i].sum(),'晚间误差',err[i,108:124].sum(),'20:30误差',err[i,123], '指定购电及全日补购',g[i,60:121:12],e[i].sum(),e[i,60:121:12])
    print('误差方向',((e>1e-7)&(err<=0)).sum(),e[err<=0].sum(),'日补购前十日费占比',np.sort(urg.sum(1))[-10:].sum()/urg.sum())
    print('max residue',abs(g+e+v+u-l-c-w).max(),abs(T-S-.9*c+u/.9).max())
