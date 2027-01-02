from early_paths import routed
"""Independent linear programming relaxation to certify perfect-information benchmarks."""
from predict import *
from scipy.optimize import linprog
from scipy import sparse as sp
import json
def cert(n,p,cyclic):
    T=len(n); I=sp.eye(T,format='csr');Z=sp.csr_matrix((T,T))
    D=I-sp.diags(np.ones(T-1),-1,shape=(T,T))
    rhs=np.zeros(T);rhs[0]=4800.
    a=sp.hstack([-I,I,-I,Z],format='csr')
    h=sp.hstack([Z,-.90*I,I/.90,D],format='csr')
    bounds=[(0,None)]*T+[(0,5000/6)]*(2*T)+[(0,9600)]*T
    if cyclic:bounds[-1]=(4800,4800)
    r=linprog(np.r_[p,np.zeros(T*3)],A_ub=a,b_ub=-n,A_eq=h,b_eq=rhs,bounds=bounds,method='highs')
    assert r.success, r.message
    return float(r.fun)
if __name__=='__main__':
    out=root/'计算结果'
    n,p=np.loadtxt(data.parent/'第一问'/'01_十分钟调度.csv',delimiter=',',skiprows=1,usecols=(6,3),encoding='utf-8-sig').T
    f=[cert(n,p,True)]
    assert abs(f[0]-35126.94858929)<1.e-4
    for px,k in [(FIX,'第二问'),(P,'第四问之二')]:
        cost=cert(N[31:].ravel(),px[31:].ravel(),False)
        print(k,cost,flush=True)
        dp=json.loads((routed(out,k)/'各方案对照.json').read_text(encoding='utf8'))['floor']
        assert abs(cost-dp)<.01
        f.append(cost)
    (out/'理想下界核验.json').write_text(json.dumps(f),encoding='utf8')
