from pathlib import Path
from remotezip import RemoteZip
import re
from concurrent.futures import ThreadPoolExecutor
URL='https://ceal.cs.columbia.edu/static/materials/columbiagaze/columbia_gaze_data_set.zip'
out=Path(__file__).resolve().parent/'data'/'columbia'; out.mkdir(exist_ok=True)
with RemoteZip(URL) as z:
    all_names=z.namelist()
    eligible=[n for n in all_names if re.search(r'/\d+_2m_0P_(?:-10|0|10)V_0H\.jpg$',n)]
    ids=sorted({Path(n).name.split('_')[0] for n in eligible})[::3][:18]
    names=[n for n in eligible if Path(n).name.split('_')[0] in ids]
print('Downloading',len(names),'images for',len(ids),'subjects',flush=True)
def download(group):
    with RemoteZip(URL) as z:
        for n in group:
            p=out/Path(n).name
            if not p.exists(): p.write_bytes(z.read(n))
            print(p.name,flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download,[names[i::4] for i in range(4)]))
