# data/ (not under version control)

This folder holds the released data and everything rebuilt or generated locally. Nothing here is
committed. Get the released data with:

```bash
scripts/fetch_data.sh                 # Hugging Face dataset → data/, verified against SHA256SUMS
```

The layout is described in docs/DATA_FORMATS.md ("Layout of the released data"). Files that are not
released and are rebuilt locally:

| Path | How |
|---|---|
| `wildtrack/raw/Wildtrack/` | download WildTrack from the EPFL CVLab page |
| `wildtrack/crops/` | `make crops WILDTRACK=data/wildtrack/raw/Wildtrack` |
| `wildtrack/emb/` | `cave_analysis embed --dir data/wildtrack` (optional dependencies) |
| `wildtrack/pack_all/`, `device_pack/` | `cave_analysis pack --dir data/wildtrack --cost-init data/profiles/cost_init.json` |
| `models/` | `scripts/download_models.sh`, `scripts/convert_lfm.sh`, `scripts/convert_fastvlm.sh` |
| `reproduced/` | `scripts/reproduce_paper.sh` |
| `synthetic/`, `results/smoke_*` | `make smoke` |

Every derived file has a sibling `<file>.meta.json` (producing step, commit, input hashes,
parameters). Paths in metadata are relative to the repository root.
