"""将含原件的 C题 文件夹放在仓库的同级。Python 3.10+，需要 openpyxl。仅从原文件读取。"""
from pathlib import Path
from datetime import datetime, timedelta, time
import math, csv, hashlib, openpyxl
from openpyxl.utils import get_column_letter
out=Path(__file__).resolve().parent/'数据'
out.mkdir(exist_ok=True)
src=out.parents[4]/'C题'/'附件'
def manifest():
 return {str(f.relative_to(src.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(src.parent.rglob('*')) if f.is_file() and f.suffix in ('.pdf','.xlsx') and not f.name.startswith('~')}
before=manifest()
def rows(name,n=0):
 w=openpyxl.load_workbook(src/(name+'.xlsx'),read_only=True,data_only=True)
 try:return list(w.worksheets[n].values)
 finally:w.close()
def save(name,labels,items):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  w.writerow(labels.split())
  w.writerows(items)
def clock(m):return f'{m//60:02}:{m%60:02}'
def tm(x):
 if isinstance(x,time):
  assert x.second==0 and x.microsecond==0
  return x.hour*60+x.minute
 if str(x).strip()=='0:00+1':return 1440
 a,b=str(x).strip().split(':')
 return int(a)*60+int(b)
def check(x):
 assert isinstance(x,(float,int)) and math.isfinite(x) and x>=0, x
 return x
def stamp(d):return d.isoformat(sep=' ',timespec='minutes')
step=timedelta(minutes=10)
D=datetime(2025,1,1)
ticks=list(range(10,1441,10))
one=rows('附件1')[1:]
assert [tm(r[0]) for r in one]==ticks
templates=[rows('附件5/result'+s) for s in ('1','2','3','4-2','4-3')]
labels=[[r[0] for r in templates[0][1:]]]+[list(t[0][1:145]) for t in templates[1:]]
for i,suffix in [(2,'3'),(4,'4-3')]:
 assert list(rows('附件5/result'+suffix,1)[0][1:145])==labels[i]
assert all(len(set(h))==144 for h in labels)
print('Templates identical except final?',all(h[:-1]==labels[0][:-1] for h in labels))
index=[]; data=[]
for k,(time0,p,l,v) in enumerate(one):
 t=k+1
 a,b=clock(10*k),clock(10*t)
 span=a+'–'+b
 match=[j+2 for j,h in enumerate(labels[0]) if h.replace('0:00+1','24:00')==f'{10*k//60}:{10*k%60:02}-{10*t//60}:{10*t%60:02}']
 index.append([t,a,b,span,k//24+1,t+1,str(time0),get_column_letter(t+1),labels[0][k],*([labels[h][k] for h in range(1,5)]),match[0] if match else '无同名区间'])
 for x in [p,l,v]:check(x)
 data.append([t,a,b,p,l,v,l/6,v/6,(l-v)/6,max(0,l-v)/6,max(0,v-l)/6])
save('01_时段对照','时段 起点 终点 自然日区间 四小时组 附件1行 原始时刻 附件2和4列 result1同序标签 result2同序标签 result3同序标签 result4-2同序标签 result4-3同序标签 result1按区间匹配的行',index)
save('02_第一问输入','时段 起点 终点 电价元每kWh 负载kW 光伏预测kW 负载kWh 光伏预测kWh 净需求kWh 无储能购电kWh 无储能余电kWh',data)
sheets=[rows('附件2'),rows('附件2',1),rows('附件4')]
for s in sheets:
 assert [tm(x) for x in s[0][1:]]==ticks
 assert [r[0] for r in s[1:]]==[D+timedelta(days=i) for i in range(365)]
annual=[]
for j in range(365):
 d=D+timedelta(days=j)
 for t in range(1,145):
  a=d+step*(t-1)
  l,v,p=[check(s[j+1][t]) for s in sheets]
  annual.append([d.date(),t,stamp(a),stamp(a+step),l,v,l/6,v/6,(l-v)/6,p,one[t-1][1]])
assert len(set(r[2] for r in annual))==52560 and all(x[3]==y[2] for x,y in zip(annual,annual[1:]))
save('03_全年实测与电价','归属日 时段 起始时间 结束时间 实测负载kW 实测光伏kW 实测负载kWh 实测光伏kWh 实测净需求kWh 附件4波动价元每kWh 附件1固定价元每kWh',annual)
f=rows('附件3')
assert list(f[0][2:])==[f'预报{i}小时' for i in range(1,25)]
fc=[]
for k,r in enumerate(f[1:]):
 if r[0]:dt=datetime.strptime(r[0],'%Y-%m-%d') if isinstance(r[0],str) else r[0]
 issue=dt+timedelta(minutes=tm(r[1]))
 assert issue==D+timedelta(hours=6*k),(k,issue)
 for h,val in enumerate(r[2:],1):
  target=issue+timedelta(hours=h)
  fc.append([k+2,stamp(issue),h,stamp(target),check(val),int(issue.date()!=target.date()),int(target>D+timedelta(days=365))])
assert len(fc)==len(set((r[1],r[3]) for r in fc))==35040
save('04_分批光伏预报','附件3行 发布时间 提前小时 预报目标时刻 预报功率kW 是否跨日 是否超过实测末端',fc)
assert before==manifest()
save('05_原件校验','文件 SHA256',list(before.items()))
print('Rows:',len(data),len(annual),len(fc),'beyond last point',sum(r[-1] for r in fc),'raw files unchanged',len(before))
print('index examples',index[0],index[60],index[-1])
