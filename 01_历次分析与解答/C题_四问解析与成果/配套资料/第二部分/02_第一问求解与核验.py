"""在 01 脚本后运行。Python 3.10+，需要 numpy 和 SciPy 1.9+。结果只写入本地的第一问目录。"""
import csv, numpy as np
from pathlib import Path
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
base=Path(__file__).resolve().parent
res=base/'第一问'
res.mkdir(exist_ok=True)
with (base/'数据/02_第一问输入.csv').open(encoding='utf-8-sig') as f:
 rows=list(csv.reader(f))[1:]
n=len(rows)
assert n==144
p,L,V=np.array([[float(r[i]) for i in (3,6,7)] for r in rows]).T
M=5000/6
eps=1e-6
B=np.maximum(L-V,0)
A=np.maximum(V-L,0)
def solve(eta=.9,start=6000,relax=False,power=M,grid=True):
 # 变量顺序 g,c,d,s,E(含初值),z
 v=6*n+1
 cost=np.zeros(v)
 cost[:n]=p
 lb=np.zeros(v)
 ub=np.full(v,np.inf)
 ub[n:3*n]=power
 ub[3*n:4*n]=A
 lb[4*n:5*n+1]=1200
 ub[4*n:5*n+1]=10800
 if start is not None:lb[4*n]=ub[4*n]=start
 ub[5*n+1:]=1
 if not grid:ub[n:2*n]=np.minimum(A,power)
 typ=np.zeros(v)
 if not relax:typ[5*n+1:]=1
 W=lil_matrix((4*n+1,v))
 a=np.zeros(4*n+1); b=a.copy()
 for i in range(n):
  g,c,d,s,E,z=i,n+i,2*n+i,3*n+i,4*n+i,5*n+1+i
  W[i,[g,c,d,s]]=[1,-1,1,-1]
  a[i]=b[i]=L[i]-V[i]
  W[n+i,[E,E+1,c,d]]=[-1,1,-eta,1/eta]
  W[2*n+i,[c,z]]=[1,-power]
  W[3*n+i,[d,z]]=[1,power]
  a[2*n+i]=a[3*n+i]=-np.inf
  b[3*n+i]=power
 W[4*n,[4*n,5*n]]=[1,-1]
 sol=milp(cost,integrality=typ,bounds=Bounds(lb,ub),constraints=LinearConstraint(W.tocsr(),a,b),options={'mip_rel_gap':0})
 assert sol.success,sol.message
 x=sol.x.copy();x[np.abs(x)<1e-8]=0
 g,c,d,s=x[:4*n].reshape(4,n)
 E=x[4*n:5*n+1]
 assert np.min(x)>-eps and min(E)>=1200-eps and max(E)<=10800+eps
 assert max(c)<=power+eps and max(d)<=power+eps and abs(E[0]-E[-1])<eps
 assert abs(g@p-sol.fun)<eps and max(abs(g+V+d-L-c-s))<eps
 assert max(abs(np.diff(E)-eta*c+d/eta))<eps
 assert abs(g.sum()-(L-V).sum()-(1-eta**2)*c.sum()-s.sum())<eps
 if not relax:assert np.minimum(c,d).max()<eps
 return g,c,d,s,E,sol.fun
g,c,d,s,E,cost=solve()
lp=solve(relax=True)
assert abs(lp[-1]-cost)<eps
def save(name,h,items):
 with (res/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(h.split())
  for r in items:w.writerow([round(float(x),10) if isinstance(x,(float,np.floating)) else x for x in r])
detail=[[i+1,*rows[i][1:3],p[i],L[i],V[i],L[i]-V[i],g[i],c[i],d[i],s[i],E[i],E[i+1],g[i]*p[i],B[i],B[i]*p[i]] for i in range(n)]
save('01_十分钟调度','时段 起点 终点 电价元每kWh 负载kWh 光伏kWh 净需求kWh 购电kWh 充电输入kWh 放电输出kWh 弃光kWh 期初储电kWh 期末储电kWh 费用元 无储能购电kWh 无储能费用元',detail)
check=[60,72,84,96,108,120]
save('02_表1指定区间','起点 终点 购电kWh 费用元',[[rows[i][1],rows[i][2],g[i],g[i]*p[i]] for i in check]+[['00:00','24:00',sum(g),cost]])
blocks=[]
for i in range(0,144,24):
 j=i+24
 blocks.append([rows[i][1],rows[j-1][2],c[i:j].sum(),d[i:j].sum(),E[i],E[j],g[i:j].sum(),g[i:j]@p[i:j],B[i:j]@p[i:j]-g[i:j]@p[i:j]])
save('03_表2四小时分组','起点 终点 充电输入kWh 放电输出kWh 期初储电kWh 期末储电kWh 购电kWh 费用元 相对无储能节省元',blocks)
tests=[['无储能',sum(B),B@p,0,0,A.sum(),6000,6000]]
for name,z in [('基准整数优化',(g,c,d,s,E,cost)),('线性松弛下界',lp),('只允许光伏余电充电',solve(grid=False)),('往返效率90%',solve(eta=np.sqrt(.9))),('首末相等初值可选',solve(start=None)),('充放功率上限减半',solve(power=M/2))]:
 gg,cc,dd,ss,ee,ff=z
 tests.append([name,gg.sum(),ff,cc.sum(),dd.sum(),ss.sum(),ee[0],ee[-1]])
save('04_基准与假设对照','方案 购电kWh 总费元 充电输入kWh 放电输出kWh 弃光kWh 初始kWh 最终kWh',tests)
for item in tests+blocks:print(' '.join(str(round(float(z),6)) if not isinstance(z,str) else z for z in item))
print('savings',B@p-cost,1-cost/(B@p),'loss',sum(c-d),'input energy',sum(L),sum(V),'balance',max(abs(g+V+d-L-c-s)),max(abs(np.diff(E)-.9*c+d/.9)))
for name,a in [('min price',-p),('max price',p),('max load',L),('max PV',V),('max surplus',A),('max buy',g),('max dis',d),('max charge',c)]:print(name,detail[np.argmax(a)])
for name,f in [('surplus',A>eps),('charge',c>eps),('discharge',d>eps),('full',E[1:]>10799.999),('empty',E[1:]<1200.001)]:
 ix=np.flatnonzero(f)
 print(name,len(ix),[(rows[r[0]][1],rows[r[-1]][2]) for r in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1) if len(r)])
for i in [0]+check:print(detail[i])
