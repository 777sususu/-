from pathlib import Path
def routed(out, name):
    here = Path(__file__).resolve().parent
    if out == here/'计算结果' and str(name).startswith('第四问'):
        return here.parents[1]/'04_第四问'/'01_波动电价'/'计算结果'/name
    return out/name
