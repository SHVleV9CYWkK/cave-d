# CAVE-D data card

A datasheet for the CAVE-D data release, following the questions of "Datasheets for Datasets"
(Gebru et al.). The release is hosted on Hugging Face Datasets
(<https://huggingface.co/datasets/Huey-Bai/cave-d>) with a Zenodo snapshot
(all versions: <https://doi.org/10.5281/zenodo.25407813>). File formats are in docs/DATA_FORMATS.md; the per-file licence table is
`LICENSE_MAP.csv` in the data release.

## Motivation

**Purpose.** CAVE-D is a benchmark for cost-aware evidence acquisition: an agent on one personal
device must decide whom to ask among peer devices, where the vision-language inference runs, and when to
stop asking, when the cost of evidence depends on which device computes, its queue and its heat. The
data let others evaluate acquisition policies offline, in a simulator driven by measured device
behaviour and by the recorded answers of real on-device vision-language models, without owning the
devices.

**Creators.** Jiahui Bai, Hai Dong (corresponding author) and Pengkun Ren (School of Computer
Technologies, RMIT University, Melbourne, Australia) and A. K. Qin (School of Science, Computing and
Emerging Technologies, Swinburne University of Technology, Hawthorn, Australia). Code: Jiahui Bai.

## Composition

**Instances.** The unit is an *episode*: a text query about a person ("red upper body, backpack"),
asked at one frame of the WildTrack multi-camera dataset, whose answer is the ground zone where the
person stands, or "absent". There are 2 400 episodes (train 1 400, dev 400, test 600) grouped into 639
clusters (an identity within a time block); a quarter have an absent target.

**What the release contains.**

| Part | Files | Size |
|---|---|---|
| Episodes, queries, zones, world | `wildtrack/episodes.jsonl` (2 400), `queries.json`, `zones.json`, `world.json` | 1 MB |
| Candidates | `wildtrack/candidates.jsonl`: 41 499 person boxes from the WildTrack annotations, with frame, camera, zone, identity number, ground position, crop file name and size | 9 MB |
| Relevance | `wildtrack/relevance.jsonl`: per episode and camera, the ranked candidates and the per-zone probe scores (MobileCLIP-S2 similarities) | 6 MB |
| Identity labels | `wildtrack/labels/`: four appearance attributes for 313 identities from two annotators, their agreement, the disagreements and their adjudication, and the merged labels | 0.1 MB |
| Evidence Banks | `wildtrack/bank_<model>.jsonl`: yes/no answers and P(yes) of 8 vision-language models on the top-4 crops of every camera (Qwen3-VL 2B/4B/8B on all splits, 62 220 each; LFM2.5-VL 1.6B/3B and FastVLM 0.5B/1.5B on dev and test, 26 213 each; FastVLM-7B on test plus part of dev, 16 543) | 125 MB |
| Text baseline | `wildtrack/descriptions_{2,4,8}.jsonl` (4 678 crop descriptions each) and `synth_{2,4,8}.jsonl` (600 synthesised answers each) | 3 MB |
| Observation models and replay banks | `wildtrack/obs_model.json`, `replay_bank.jsonl`, and the Track C versions for q ∈ {0, 0.5, 0.75, 0.9, 0.95, 0.99, 1} in `track_c/`; sensitivity versions in `track_c_m2/` and `sens/` | 40 MB |
| Inputs of X3 and X4 | `wildtrack/x3_attr/`, `wildtrack/x4_rates/`: observation model and replay bank per judge (exploratory) | 26 MB |
| Scale-out worlds | `wildtrack/scale/world_n{5,6,7}.json` | < 0.1 MB |
| Device profiles | `profiles/cost_init.json`, `testbed.json`, `kappa.json` (fitted on E1), `profiles/sens/`, `profiles_fastvlm/` | 0.5 MB |
| Device logs | `runs/`: 28 E1 sessions and 24 E6 sessions, one JSONL log per device plus parsed tables | 176 MB |
| Summaries | `results/`: every table and figure of the paper, the exploratory analyses (`x_report/`), the E1, E6 and E7 reports, the simulated E6 sessions, run logs | 21 MB |
| Replay results | `archives/replay_results/*.tar.zst`: the 104 simulator runs (one row per query and λ, one per ask, one per device; X3 to X6 without the rows per ask); 26 GB uncompressed | 1.3 GB |
| Checksums | `wildtrack/checksums/`: SHA-256 of the 3 214 WildTrack files used and of all 41 499 crops; `SHA256SUMS` for every released file | 4 MB |

**What it does not contain.** No WildTrack or MultiviewX pixels (no frames, crops or annotation contact
sheets), no image embeddings, no MultiviewX-derived data, no model weights. The crops are rebuilt from
the original dataset with `scripts/rebuild_crops.py`, which verifies every file by checksum
(byte-identical on the authors' machine). Embeddings are recomputed with `cave_analysis embed`.

**Labels and splits.** Truth is the annotated ground position of the target. Splits are by cluster
(seed 0), so no identity-and-time block spans two splits. Identity attributes were labelled by two
annotators (Cohen's κ 0.70, 0.77, 0.71 and 0.40 for upper, lower, bag and hat; the low κ for hat
reflects that almost nobody wears one, with raw agreement 94.2 %).

**Known limitations.** The episodes come from one outdoor scene (7 cameras, 400 frames). Appearance labels have 5–26 `unknown` values per attribute. The judges' errors are large
(best false-positive rate at true-positive rate 0.8 is 0.42 on unique-or-absent episodes), which is a
finding of the benchmark, not a defect of the data. The device profiles describe four specific devices
at room temperature on one home Wi-Fi network.

**Confidentiality and personal data.** WildTrack shows real pedestrians. The release holds no pixels;
it holds boxes, anonymous identity numbers from the WildTrack annotations, ground positions, human
appearance labels (clothing colours, bag, hat) and model-generated text descriptions of appearance.
See docs/ETHICS.md.

## Collection

**Source data.** WildTrack (EPFL CVLab): 7 synchronised cameras, 400 annotated frames, ground-truth
boxes and positions. Candidates are the annotated boxes, not detector output (detector recall was 17.8 %).

**Model answers.** Generated on one Mac (M1 Pro) with mlx-swift-lm 3.32.3, 4-bit weights at pinned
Hugging Face revisions (scripts/download_models.sh, convert_lfm.sh, convert_fastvlm.sh), prompt `p1`,
at most 3 generated tokens per judgment; each bank line records the model hash and timings.

**Device measurements.** Four Apple devices on one Wi-Fi network: 0 Mac with M1 Pro (Qwen3-VL-8B),
1 iPad Air (4B), 2 iPhone Air (4B), 3 iPhone 13 mini (2B). E1 (27 Qwen3-VL sessions plus one FastVLM
session, 2026-11-24 to 2026-12-13) measured placement, load, herding and heat; E6 (24 sessions,
2026-12-18/19) ran four policies in closed loop to validate the simulator. Logs record build, OS
version, hardware model, thermal state and memory; they contain no device names, serial numbers,
UDIDs or user paths (checked field by field before release).

**Annotation.** Two annotators, both authors of the paper (Jiahui Bai and Pengkun Ren), one offline
browser tool, a fixed vocabulary (docs/ANNOTATION.md).
Annotators labelled identities, not individual crops; all labels were final before the first Evidence
Bank judgment on WildTrack was generated.

## Preprocessing

Crops: box enlarged by 10 %, letterboxed to 224 × 448, JPEG quality 85. Zones: K = 8 strips of the
ground plane, frozen before any episode. Relevance: MobileCLIP-S2 cosine similarity, quantised to 8 bits.
Observation models: count tables from train with add-η smoothing (η = 2) and a fusion temperature α fitted
on dev. Every derived file has a `.meta.json` sidecar with the producing step, commit and input hashes.

## Uses

**Intended.** Evaluating evidence-acquisition and offloading policies for multi-agent perception on
heterogeneous devices; studying how judge quality, device load and heat change the value of asking;
benchmarking small vision-language models as person-attribute judges on fixed crops.

**Not intended.** Identifying, re-identifying or tracking people; building surveillance systems; any
use that links WildTrack individuals across cameras or time beyond the benchmark task. See
docs/ETHICS.md.

**Impact of the collection on future uses.** The device profiles and logs reflect one testbed; results
that depend on a specific device's speed carry the caveat measured in E6 (device 3 ran about 1.4 times
faster than its E1 profile).

## Distribution

Hugging Face Datasets, not gated (no request needed), and a Zenodo snapshot with a DOI.
Licence: CC BY 4.0 for data derived by the authors; the FastVLM answer files are for non-commercial
research only under Apple's model licence; the LFM2.5-VL answer files carry a copy of the LFM Open
License v1.0; Qwen3-VL is Apache 2.0. Code: MIT.

## Maintenance

See docs/MAINTENANCE.md.
