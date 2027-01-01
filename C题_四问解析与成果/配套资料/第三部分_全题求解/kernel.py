"""Fast local evaluation of the scenario objective. No network or external data."""
from pathlib import Path
import subprocess,os,ctypes as ct,numpy as np,shutil,sys,tempfile
root=Path(__file__).resolve().parent
def build():
    scratch=Path(tempfile.mkdtemp(prefix='microgrid_'))
    win=sys.platform=='win32'
    target=scratch/('scenario.dll' if win else 'scenario.so')
    src=root/'scenario.cpp'
    if shutil.which('g++'):
        cmd=['g++','-fPIC','-shared','-std=c++14','-O3',str(src),'-o',str(target)]
    elif win:
        dirs=sorted(Path('C:/Program Files/Microsoft Visual Studio').glob('*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe'))
        if not dirs:raise RuntimeError('Need an x64 C++ compiler, MSVC 2022 or g++')
        cl=dirs[-1]
        vc=cl.parents[3]
        sdk=sorted(Path('C:/Program Files (x86)/Windows Kits/10/Lib').glob('10.*'))[-1]
        cmd=[str(cl),'/nologo','/LD','/O2','/MT',str(src),'/link','/OUT:'+str(target),'/LIBPATH:'+str(vc/'lib/x64'),'/LIBPATH:'+str(sdk/'um/x64'),'/LIBPATH:'+str(sdk/'ucrt/x64')]
    else:
        cmd=['c++','-fPIC','-shared','-std=c++14','-O3',str(src),'-o',str(target)]
    subprocess.run(cmd,cwd=scratch,check=True)
    return target
lib=ct.CDLL(str(build()))
replay=lib.replay
arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
replay.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_double,arr,arr,arr,arr]
replay.restype=ct.c_double
if __name__=='__main__':
    rng=np.random.default_rng(2025)
    v=rng.normal(150,220,(29,144));p=rng.uniform(.4,1.4,v.shape);q=rng.uniform(0,260,144)
    gr=np.empty_like(q)
    def fn(z):return replay(144,29,4800.,.43,.35,v,p,z,gr)
    f=fn(q); grad=gr.copy();print('test',f)
    err=max(abs((fn(q+e*1e-4)-fn(q-e*1e-4))/2e-4-g) for e,g in zip(np.eye(144),grad))
    print('gradient abs error',err)
    assert err<1e-5
