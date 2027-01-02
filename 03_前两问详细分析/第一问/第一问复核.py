"""C题第一问。Python 3.10+，NumPy 和 SciPy >=1.9。默认读取附件1的整理表或传入原始附件1路径，写入本目录的复核文本。
在本脚本所在目录执行 python -X utf8 第一问复核.py，也可传入附件1.xlsx的文件路径。
本题四位小数数据可由标准库直接提取，无需修改原工作簿。
"""
from pathlib import Path
from fractions import Fraction as Q
from zipfile import ZipFile
import xml.etree.ElementTree as et
from math import sqrt
import sys
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix, hstack, vstack, eye, csr_matrix

out=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else out.parent/'C题'/'附件'/'附件1.xlsx'
def clock(k):return f'{k//6:02d}:{k%6*10:02d}'
def read():
    with ZipFile(src) as z:
        table=et.fromstring(z.read('xl/worksheets/sheet1.xml'))
        ss=[''.join(x.itertext()) for x in et.fromstring(z.read('xl/sharedStrings.xml'))]
    raw={}
    for c in table.findall('.//{*}c'):
        v=c.findtext('{*}v')
        if v is not None:raw[c.get('r')]=ss[int(v)] if c.get('t')=='s' else float(v)
    assert [raw[a+'1'] for a in 'ABCD']==['时间','电价','小区负载','光伏发电预测功率']
    assert 'A146' not in raw
    seq=[]
    for t in range(1,145):
        i=str(t+1);a=raw['A'+i]
        if isinstance(a,float):assert abs(a*144-t)<1e-8
        elif a=='0:00+1':assert t==144
        else:
            h,m=map(int,a.split(':')[:2]);assert 60*h+m==10*t
        vals=[raw[k+i] for k in 'BCD']
        assert all(round(x,4)==x for x in vals) and min(vals)>=0 and vals[0]>0
        p,l,v=[Q(str(x)) for x in vals]
        seq.append((p,l/6,v/6))
    return seq
if len(sys.argv)>1 or src.exists():
    data=read()
else:
    import csv
    data=[]
    table=out.parents[1]/'01_历次分析与解答'/'C题_四问解析与成果'/'配套资料'/'第二部分'/'数据'/'02_第一问输入.csv'
    with table.open(encoding='utf-8-sig') as f:
        for i,row in enumerate(list(csv.reader(f))[1:],1):
            assert int(row[0])==i and row[1]==clock(i-1) and row[2]==clock(i)
            pp,ll,vv=map(Q,row[3:6])
            data.append((pp,ll/6,vv/6))
    assert len(data)==144
T=144; I=range(T)
price,load,solar=zip(*data)
net=[l-v for p,l,v in data]
p,L,V=np.array(data,dtype=float).T
N=L-V
# h_t 为电池内部能量变化，g_t 为外购量。将分段线性费用用若干个线性下界表示。
def reduced(P=5000,lo=1200,hi=10800,eta=.9,start=6000,finish=6000,
            net=N,price=p,pvonly=False,free_start=False,gridcap=None,minpeak=False):
    m=P/6
    # 变量 (g_1,...,g_T, E_0,...,E_T)
    A=lil_matrix((4*T,2*T+1));b=np.zeros(4*T)
    for t in I:
        for j,k in enumerate((eta,1/eta)):
            r=4*t+j
            A[r,[t,T+t,T+t+1]]=[-1,-k,k];b[r]=-net[t]
        A[4*t+2,[T+t,T+t+1]]=[-1,1]
        b[4*t+2]=eta*(min(m,max(0.,-net[t])) if pvonly else m)
        A[4*t+3,[T+t,T+t+1]]=[1,-1]
        b[4*t+3]=min(m,max(0.,net[t]))/eta
    bounds=[(0,gridcap/6 if gridcap is not None else None)]*T+[(lo,hi)]*(T+1)
    eq=None;rhs=None
    if free_start:
        eq=np.zeros((1,2*T+1));eq[0,T]=1;eq[0,-1]=-1;rhs=[0.]
    else:
        bounds[T]=(start,start)
        if finish is not None:bounds[-1]=(finish,finish)
    if minpeak:
        assert eq is None
        A2=vstack([hstack([A,csr_matrix((4*T,1))]),
                   hstack([eye(T),csr_matrix((T,T+1)),-np.ones((T,1))])])
        small=linprog(np.r_[np.zeros(2*T+1),1.],A2.tocsr(),np.r_[b,np.zeros(T)],
                      bounds=bounds+[(0,None)],method='highs')
        assert small.success
        return 6*small.fun
    r=linprog(np.r_[price,np.zeros(T+1)],A.tocsr(),b,eq,rhs,bounds=bounds,method='highs')
    assert r.success,r.message
    g=r.x[:T];e=r.x[T:];h=np.diff(e)
    c=h.clip(min=0)/eta;d=(-h).clip(min=0)*eta;w=g-net+d-c
    assert min(w)>-1e-6 and max(w-(-net).clip(min=0))<1e-6
    return (r.fun,g,c,d,w,e)
# 另一组变量为 g,c,d,w,E_0..E_T,z。整数问题和去掉整数约束的下界分别求解。
def physical(relax=False):
    m=5000/6
    n=6*T+1
    cost=np.zeros(n);cost[:T]=p
    lb=np.zeros(n);ub=np.full(n,np.inf)
    ub[T:3*T]=m;ub[3*T:4*T]=(-N).clip(min=0)
    lb[4*T:5*T+1]=1200;ub[4*T:5*T+1]=10800
    lb[[4*T,5*T]]=6000;ub[[4*T,5*T]]=6000
    ub[-T:]=1
    flag=np.zeros(n);flag[-T:]=int(not relax)
    A=lil_matrix((4*T,n));a=np.zeros(4*T);b=np.zeros(4*T)
    for t in I:
        g,c,d,w,e,z=t,T+t,2*T+t,3*T+t,4*T+t,5*T+1+t
        A[t,[g,c,d,w]]=[1,-1,1,-1];a[t]=b[t]=N[t]
        A[T+t,[e,e+1,c,d]]=[-1,1,-.9,1/.9]
        A[2*T+t,[c,z]]=[1,-m]
        A[3*T+t,[d,z]]=[1,m]
    a[2*T:]=-np.inf;b[3*T:]=m
    r=milp(cost,integrality=flag,bounds=Bounds(lb,ub),
           constraints=LinearConstraint(A.tocsr(),a,b),options={'mip_rel_gap':0})
    assert r.success,r.message
    return r.fun
# 用有理数构造附件1的分段边际价值证书。下列系数对本题数据成立，不通用于任意输入。
eta=Q(9,10);M=Q(5000,6)
segments=[(34,price[8]/eta),(87,price[69]/eta),(91,price[90]/eta),
          (97,Q('0.78')),(104,Q('0.91')),(107,Q(1)),(125,price[108]*eta),
          (130,Q('0.94')),(131,Q('0.80')),(144,price[141]/eta)]
lam=[next(v for end,v in segments if t<end) for t in I]
def buy(t,h):
    return max(Q(0),net[t]+eta*h,net[t]+h/eta)
def f(t,h):return price[t]*buy(t,h)
def certificate():
    left=[];right=[];mins=[]
    for t in I:
        a=-M/eta;b=M*eta
        cuts={a,Q(0),b}
        for u in (-net[t]/eta,-net[t]*eta):
            if a<=u<=b:cuts.add(u)
        v={u:f(t,u)-lam[t]*u for u in cuts}
        m=min(v.values());hs=[h for h in cuts if v[h]==m]
        left.append(min(hs));right.append(max(hs));mins.append(m)
    lb=sum(mins)+6000*(lam[-1]-lam[0])
    opt=list(left);start=0;e0=6000
    for end,_ in segments:
        if end==T:e1=6000
        else:
            k=lam[end-1]-lam[end]
            assert k!=0
            e1=10800 if k<0 else 1200
            lb+=e1*k
        need=e1-e0-sum(left[start:end])
        assert need>=0
        # 在同价时段优先把可平移部分放到最后，复现原有 23:30 充电的方案。
        for t in range(end-1,start-1,-1):
            u=min(need,right[t]-left[t]);opt[t]+=u;need-=u
        assert not need
        e0=e1;start=end
    def verify(h):
        E=Q(6000);traj=[]
        for t,v in enumerate(h):
            l=load[t];a=solar[t];g=buy(t,v)
            c=max(Q(0),v)/eta;d=max(Q(0),-v)*eta
            w=g+a+d-l-c
            assert 0<=w<=max(0,a-l) and 0<=c<=M and 0<=d<=M and c*d==0
            assert f(t,v)-lam[t]*v==mins[t]
            E+=v
            assert 1200<=E<=10800
            traj.append([g,c,d,w,E,f(t,v)])
        assert E==6000 and sum(y[-1] for y in traj)==lb
        return traj
    x=verify(opt)
    free=[i+1 for i in I if left[i]!=right[i]]
    assert free==[9,70,91,109,140,142],free
    quantity=x[139][1]+x[141][1]
    assert quantity==Q(1000,3)
    shift=(quantity+net[141]-net[139])/2
    alt=opt[:];alt[139]=shift*eta;alt[141]=(quantity-shift)*eta
    smooth=verify(alt)
    assert smooth[139][0]==smooth[141][0]
    opposite=opt[:];opposite[139]=quantity*eta;opposite[141]=Q(0)
    verify(opposite)
    print('exact lower bound and objective',lb,float(lb),'free slots',free)
    print('secondary',float(shift),float(quantity-shift),float(smooth[139][0]))
    return lb,x,smooth,mins
exact,X,Y,mins=certificate()
g,c,d,w,E,cost=np.array(X,dtype=float).T
E=np.r_[6000,E]
tests={'整数规划':physical(),'整数规划的线性松弛':physical(True),'等价线性规划':reduced()[0]}
assert max(abs(x-float(exact)) for x in tests.values())<1e-6
print(tests)

# 以十进制有理数结果为基准，比较载荷与价格条件变化时的重新优化费用。
def stat(z):
    fee,G,C,D,W,e=z
    return [fee,G.sum(),C.sum(),D.sum(),W.sum(),e[0],e[-1]]
base=float(exact)
cases=[
    ('不使用电池',dict(P=0)),
    ('只允许光伏净余电充电',dict(pvonly=True)),
    ('主方案',dict()),
    ('撤销日末恢复要求',dict(finish=None)),
    ('首末相等且初值可选',dict(free_start=True)),
    ('双向效率各 85%',dict(eta=.85)),
    ('双向效率各 95%',dict(eta=.95)),
    ('往返效率 90% 并对称分摊',dict(eta=sqrt(.9))),
    ('无损耗',dict(eta=1.)),
    ('充放电上限 2500 kW',dict(P=2500)),
    ('充放电上限 4000 kW',dict(P=4000)),
    ('充放电上限 6000 kW',dict(P=6000)),
    ('充放电上限 7500 kW',dict(P=7500)),
    ('库存范围 2400 至 9600 kWh',dict(lo=2400,hi=9600)),
    ('库存范围 1800 至 10200 kWh',dict(lo=1800,hi=10200)),
    ('库存范围 600 至 11400 kWh',dict(lo=600,hi=11400)),
    ('事先给定光伏曲线乘 95%',dict(net=L-.95*V)),
    ('事先给定光伏曲线乘 105%',dict(net=L-1.05*V)),
    ('全天统一使用算术均价',dict(price=np.full(T,p.mean()))),
]
variants=[(label,stat(reduced(**opt))) for label,opt in cases]
for label,A in variants:print(label,' '.join(f'{q:.6f}' for q in A))
print('价格统计',p.min(),p.mean(),p.max(),'平均购电价',(p@N.clip(min=0))/N.clip(min=0).sum(),cost.sum()/g.sum())
print('电池损耗',(1-.9)*c.sum(),(1/.9-1)*d.sum())
print('光伏直供',np.minimum(L,V).sum(),'电网充电',(c-(-N).clip(min=0)).sum())
print('替代电费',p@d,'购电充电费',p@(c-(-N).clip(min=0)),'节省',N.clip(min=0)@p-cost.sum())
print('分解下界',float(sum(mins)),float(6000*(lam[-1]-lam[0])),float(exact-sum(mins)-6000*(lam[-1]-lam[0])))
print('平滑前后', [(clock(t),g[t],float(Y[t][0])) for t in (139,141)])
print('固定价受限比较',reduced(price=np.full(T,p.mean()),pvonly=True)[0])
print('高峰放电',d[112:124].sum(),p[112:124].min(),p[109:112].max())
print('余电充入区间', c[57:87].sum(),g[57:87].sum(),E[57])
for t in [0,8,33,60,69,72,84,87,88,90,96,108,120,123,139,140,141]:
    print(clock(t),' '.join(f'{q:.5f}' for q in (p[t],N[t],g[t],c[t],d[t],E[t],E[t+1],cost[t])))
print('14时小循环收益',p[87:89]@d[87:89]-p[90]*c[90])
print('保留给晚高峰的价差示例',p[108]-p[96])
print('峰值外购功率',6*g.max(), '无储能峰值',6*N.max())
print('储能功率局部变化',[(k,reduced(P=k)[0]) for k in (4999,5000,5001)])
print('等成本下购电量方差变化',np.var(g),np.var([float(x[0]) for x in Y]))
# 附件中每个时点对应刚结束的十分钟。所有展示值在汇总后舍入。
def mdtable(headers,records):
    def row(r):return '| '+' | '.join(str(x) for x in r)+' |'
    return '\n'.join([row(headers),row(['---']+['---:']*(len(headers)-1)),*[row(r) for r in records]])
def fd(x,n=6):return f'{float(x):.{n}f}'
report=['# 第一问计算复核记录','数据取自附件 1 共 144 条记录。电量按 kWh、费用按元、电价按元/kWh 计。所有结果由同一原始输入重算。显示小数只用于查阅，求和采用未舍入值。',
        '## 最低费用与独立下界',mdtable(['算法或证书','费用（元）'],[[k,fd(v,10)] for k,v in tests.items()]+[['有理数下界与可行解',str(exact)]]),
        '## 参数变化与对照试验','除注明的变化外，其他条件均与主模型相同。光伏和均价试验是已知新输入后重新求最优计划。均价试验采用新的结算价，不能直接与原费用相减来衡量储能价值。',
        mdtable(['情形','总费用','购电量','充电量','放电量','弃光量','期初库存','期末库存'],[[label,*[fd(x,3) for x in vals]] for label,vals in variants]),
        '## 六个四小时区间','节省额为同一时间段的无储能费用减去本方案费用。负值可能来自为后续时段提前购电。',
        mdtable(['时段','总购电量','充电量','放电量','期初库存','期末库存','费用','节省额'],[
         [clock(t)+'–'+clock(t+24),*[fd(x,4) for x in (g[t:t+24].sum(),c[t:t+24].sum(),d[t:t+24].sum(),E[t],E[t+24],cost[t:t+24].sum(),p[t:t+24]@N[t:t+24].clip(min=0)-cost[t:t+24].sum())]] for t in range(0,T,24)]),
        '## 同费率两段的等价解','在 23:10 和 23:30 开始的两个时段之间改变合计 1000/3 kWh 的充电分配，其他充放电量保持不变。下表的均衡方案使两段购电量相等。两种方案全天费用完全相同。',
        mdtable(['时段','原购电','均衡购电','原充电','均衡充电','原期末量','均衡期末量'],[[clock(i)+'–'+clock(i+1),*[fd(x) for x in [g[i],Y[i][0],c[i],Y[i][1],E[i+1],Y[i][4]]]] for i in (139,140,141)]),
        '## 144 个时段的最优调度和下界核查','本表采用末段优先分配的原方案。每一行的库存边际价值与局部最小值用于复核解析文稿中的全局下界。程序在舍入前精确核对全部行的平衡、首末库存、互斥和最优条件。',
        mdtable(['编号','时段','电价','负载','光伏','净需求','购电','充电','放电','弃光','期初库存','期末库存','费用','库存边际价值','局部最小值'],[
         [t+1,clock(t)+'–'+clock(t+1),fd(p[t],4),*[fd(v) for v in (L[t],V[t],N[t],g[t],c[t],d[t],w[t],E[t],E[t+1],cost[t],lam[t],mins[t])]] for t in I])]
peak=reduced(minpeak=True)
series=[]
for bound in (peak,6*N.max(),5000,6000,7000,8000,6*g.max()):
    fee,G,C,D,W,e=reduced(gridcap=bound)
    assert abs(G.max()*6-bound)<1e-4
    series.append([fd(bound,4),fd(G.sum(),3),fd(fee,4),fd(fee-base,4),fd((fee/base-1)*100,4)])
    print('外网功率上限',series[-1])
report.insert(7,'## 扩展对照　限制外网峰值\n\n以下条件只用于扩展试验。第一行先最小化外网峰值，再保持该峰值并求最低费用。第二行把上限设为无储能时外购功率的最大值。功率按每段平均值计算。\n\n'+mdtable(
    ['外网购电上限（kW）','总购电（kWh）','最低费用（元）','比原最优多付（元）','增幅（%）'],series))
report.append('## 费用节省的直接分解\n\n无储能费用 '+fd(p@np.maximum(N,0))+' 元，放电替代的购电支出 '+fd(p@d)+' 元，外网给电池充电的电费 '+fd(p@(c-np.maximum(-N,0)))+' 元。')
report.append('## 下界各项\n\n逐时最小值之和 '+fd(sum(mins),10)+' 元，首末项 '+fd(6000*(lam[-1]-lam[0]),10)+' 元，内部边界项 '+fd(exact-sum(mins)-6000*(lam[-1]-lam[0]),10)+' 元。')
(out/'计算复核与144时段明细.md').write_text('\n\n'.join(report).replace(' -0.000 |',' 0.000 |')+'\n',encoding='utf-8')
