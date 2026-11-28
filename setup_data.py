"""Download public research data from original providers; use only under their terms."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
BASE = "https://ftp.fau.de/pub/facedb/"
for name, remote, dest in [
    ("bioid.zip", "BioID-FaceDatabase-V1.2.zip", "bioid"),
    ("eyes.zip", "BioID-FD-Eyepos-V1.2.zip", "labels"),
]:
    archive = DATA / name
    if not archive.exists():
        print("Downloading", remote, flush=True)
        urlretrieve(BASE + remote, archive)
    with ZipFile(archive) as z:
        z.extractall(DATA / dest)
subprocess.run([sys.executable, str(ROOT / "download_columbia.py")], check=True)
print("Development data prepared. Holdout data downloads during holdout_experiment.py.")
