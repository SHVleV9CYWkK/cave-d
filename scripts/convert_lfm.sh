#!/usr/bin/env bash
# Second model family, fallback (docs/records/deviations.md 2026-12-14): converts Liquid AI's released
# LFM2.5-VL checkpoints to 4-bit MLX with mlx-vlm (group size 64, as Qwen3-VL and FastVLM), at
# pinned revisions, into data/models/lfm2.5-vl-<size>-4bit.
#
#   scripts/convert_lfm.sh              # 1.6B and 3B (downloads ≈ 9.5 GB, writes ≈ 3 GB)
#   scripts/convert_lfm.sh 3B           # one size
#
# Device roles (registered): Mac, iPad Air, iPhone Air LFM2.5-VL-3B; iPhone 13 mini LFM2.5-VL-1.6B.
# Licence: LFM Open License v1.0; weights are not redistributed, only names, revisions and hashes.
#
# Metadata adaptation for mlx-swift-lm (weights untouched):
#   * preprocessor_config.json: mlx-vlm writes the image settings nested under "image_processor" in
#     processor_config.json; they are copied to the top level of preprocessor_config.json, which
#     mlx-swift-lm prefers.
#   * config.json: the 3B's text_config gives the feed-forward width only as intermediate_size
#     (transformers reads the older block_ff_dim as an alias of it); mlx-swift-lm reads only
#     block_ff_dim and otherwise uses hidden_size, so block_ff_dim is set to intermediate_size.
#     rope_theta is copied out of rope_parameters for the same reason (its default is the same value).
# SOURCE.json records the repository,
# revision, tool versions and hashes of the metadata files. Re-running on an existing folder skips
# the conversion and re-applies the adaptation.
# Model identity (as for the other families): the SHA-256 of SHA256SUMS, which lists the safetensors.
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -gt 0 ]] || set -- 1.6B 3B

MLX_VLM_VERSION=0.8.1
VENV=.venv-convert
revision_of() {
  case "$1" in
    1.6B) echo 919fde3d022e3f90a4716006f993938ee8c2eb97 ;;
    3B)   echo 35a118d938ce6d123ac2d371649f24a8efb69058 ;;
    *)    die "unknown size '$1' (1.6B, 3B)" ;;
  esac
}

if [[ ! -x "$VENV/bin/mlx_vlm.convert" ]]; then
  info "creating $VENV with mlx-vlm $MLX_VLM_VERSION"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q "mlx-vlm==$MLX_VLM_VERSION"
fi

for s in "$@"; do
  rev=$(revision_of "$s")
  dir="data/models/lfm2.5-vl-$(echo "$s" | tr '[:upper:]' '[:lower:]')-4bit"
  info "LiquidAI/LFM2.5-VL-$s @ ${rev:0:12} → $dir"
  if [[ -f "$dir/model.safetensors" || -f "$dir/model.safetensors.index.json" ]]; then
    info "already converted; re-applying the metadata adaptation"
  else
    [[ -e "$dir" ]] && die "$dir exists without weights; remove it to convert again"
    "$VENV/bin/mlx_vlm.convert" --hf-path "LiquidAI/LFM2.5-VL-$s" --revision "$rev" --mlx-path "$dir" \
      -q --q-bits 4 --q-group-size 64 2>&1 | grep -v -E "it/s\]|Fetching|unauthenticated" || true
  fi
  [[ -f "$dir/model.safetensors" || -f "$dir/model.safetensors.index.json" ]] || die "conversion of $s failed"
  "$VENV/bin/python" - "$dir" "LiquidAI/LFM2.5-VL-$s" "$rev" <<'EOF'
import hashlib, json, pathlib, struct, sys
from importlib.metadata import version
d, repo, rev = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = json.loads((d / "config.json").read_text())
assert cfg.get("model_type") == "lfm2_vl", f"model_type {cfg.get('model_type')}"

# adaptations made by an earlier run stay recorded (a re-run finds them already applied)
prev = d / "SOURCE.json"
adapted = json.loads(prev.read_text()).get("adapted_for_mlx_swift_lm", []) if prev.exists() else []
def note(a):
    if a not in adapted:
        adapted.append(a)

proc = json.loads((d / "processor_config.json").read_text()) if (d / "processor_config.json").exists() else {}
if "image_processor" in proc:
    flat = dict(proc["image_processor"])
    flat.setdefault("processor_class", proc.get("processor_class", "Lfm2VlProcessor"))
    (d / "preprocessor_config.json").write_text(json.dumps(flat, indent=2) + "\n")
    note("preprocessor_config.json (image_processor of processor_config.json at top level)")

tc = cfg.get("text_config") or {}
if "block_ff_dim" not in tc and "intermediate_size" in tc:
    tc["block_ff_dim"] = tc["intermediate_size"]
    note("config.json (text_config.block_ff_dim = intermediate_size)")
if tc.get("rope_theta") is None and "rope_theta" in (tc.get("rope_parameters") or {}):
    tc["rope_theta"] = tc["rope_parameters"]["rope_theta"]
    note("config.json (text_config.rope_theta from rope_parameters)")
cfg["text_config"] = tc
(d / "config.json").write_text(json.dumps(cfg, indent=4) + "\n")

keys = set()
for f in sorted(d.glob("*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        keys |= set(json.loads(fh.read(n))) - {"__metadata__"}
assert any("vision" in k for k in keys), "no vision tower in the weights"

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
meta = [p for p in ("config.json", "processor_config.json", "preprocessor_config.json", "chat_template.jinja",
                    "tokenizer.json", "tokenizer_config.json") if (d / p).exists()]
src = {"repository": repo, "revision": rev, "converter": f"mlx-vlm {version('mlx-vlm')}",
       "mlx": version("mlx"), "transformers": version("transformers"),
       "quantization": cfg.get("quantization"), "tensors": len(keys),
       "adapted_for_mlx_swift_lm": adapted, "sha256": {p: sha(d / p) for p in meta}}
(d / "SOURCE.json").write_text(json.dumps(src, indent=2) + "\n")
print(f"    {len(keys)} tensors, quantization {cfg.get('quantization')}, adapted: {adapted or 'nothing'}")
EOF
  (cd "$dir" && shasum -a 256 ./*.safetensors | sed 's#  \./#  #' > SHA256SUMS)
  du -sh "$dir" | awk '{print "    size " $1}'
  echo "    model identity (sha256 of SHA256SUMS): $(shasum -a 256 "$dir/SHA256SUMS" | cut -c1-16)…"
done
info "done; the HF cache under ~/.cache/huggingface keeps the original checkpoints (delete if space is needed)"
