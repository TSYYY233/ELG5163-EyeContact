"""Disjoint held-out Columbia subjects. V2 parameters remain unchanged."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re,json
from remotezip import RemoteZip
import paired_experiment as paired
import v2_experiment as v2
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'columbia_holdout'; DATA.mkdir(exist_ok=True)
OUT=ROOT/'results_holdout'; OUT.mkdir(exist_ok=True)
URL='https://ceal.cs.columbia.edu/static/materials/columbiagaze/columbia_gaze_data_set.zip'
def main():
    dev_ids={p.name.split('_')[0] for p in (ROOT/'data'/'columbia').glob('*.jpg')}
    with RemoteZip(URL) as z:
        eligible=[n for n in z.namelist() if re.search(r'/\d+_2m_0P_(?:-10|0|10)V_0H\.jpg$',n)]
        ids=[sid for sid in sorted({Path(n).name.split('_')[0] for n in eligible}) if sid not in dev_ids][::2][:18]
        names=[n for n in eligible if Path(n).name.split('_')[0] in ids]
    assert len(ids)==18 and len(names)==54 and not set(ids)&dev_ids
    def get(group):
        with RemoteZip(URL) as z:
            for n in group:
                p=DATA/Path(n).name
                if not p.exists(): p.write_bytes(z.read(n))
    print('Held-out subjects:',ids,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get,[names[i::4] for i in range(4)]))
    paired.DATA=DATA; paired.OUT=OUT; paired.main()
    v2.O=OUT; v2.main()
    (OUT/'protocol.json').write_text(json.dumps({'development_subjects':sorted(dev_ids),'heldout_subjects':ids,'selection':'Every second remaining sorted subject, first 18; fixed frontal and vertical angle protocol. No parameter tuning after evaluating held-out set.'},indent=2))
if __name__=='__main__': main()
