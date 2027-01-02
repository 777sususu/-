from pathlib import Path
def routed(out, name):
    base = Path(__file__).resolve().parents[2]
    for index, number in ((1,'一'),(3,'三'),(4,'四')):
        if str(name).startswith('第'+number+'问'):
            return base/f'{index:02d}_第{number}问'/'03_早期结果'/name
    return out/name
