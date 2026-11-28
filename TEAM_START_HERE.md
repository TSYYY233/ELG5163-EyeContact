# Team meeting — ELG 5163

Start here:
- [V1 / V2 / eyelid V3 comparison](V3_EYELID_QUICKSTART.md): three correction files together, comparison commands, webcam key 5, and measured limitations.
- [Latest presentation](ELG5163_Presentation.pptx) (download to open in PowerPoint).
- [Detailed research support](RESEARCH_SUPPORT.md): measured results, methodology, limitations and citations.
- [Presentation guide](PRESENTATION_GUIDE.md) and [quick start](V3_QUICKSTART.md).
- [V3 result tables and charts](results_v3/).

## Reproduction
Install Python 3.12 and run `py -3.12 -m pip install -r requirements.txt`.
Run `py -3.12 setup_data.py` from the repository root to download BioID and the development Columbia subset, then run `run_all.bat` on Windows. The holdout script downloads its own disjoint Columbia subset. For other platforms use the corresponding Python commands in the batch files.

The repository intentionally excludes raw face datasets, per-subject image output directories, webcam captures, annotation workspaces and backups. This public edition includes anonymized slides, aggregate JSON results and statistical charts. It omits participant photographs, individual CSV measurements and subject manifests. Download data from the original providers and follow their terms. Rerunning produces the omitted outputs locally.

## Meeting topics
Agree on the core research narrative, inspect failure cases, verify the actual contribution of each teammate, and discuss the remaining manual annotation and webcam experiment. RESEARCH_SUPPORT.md is a working reference, not the final paper.
