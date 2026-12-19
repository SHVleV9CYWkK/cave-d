#!/usr/bin/env bash
# Second model family (docs/records/prereg.md): converts Apple's released FastVLM checkpoints to
# 4-bit MLX with mlx-vlm, at pinned revisions, into data/models/fastvlm-<size>-4bit.
#
#   scripts/convert_fastvlm.sh              # 0.5B, 1.5B and 7B (downloads ≈ 21 GB, writes ≈ 6 GB)
#   scripts/convert_fastvlm.sh 7B           # one size
#
# Apple's own MLX builds (apple/FastVLM-*-fp16/-int8/-int4) hold only the language model; the
# vision encoder ships as a Core ML package, so mlx-swift-lm cannot load them.
#
# After conversion three metadata files are adapted for mlx-swift-lm (weights are untouched):
#   * config.json: mlx-vlm leaves vision_config empty and builds FastViTHD from the defaults of its
#     VisionConfig; mlx-swift-lm needs them spelled out, so they are copied from that class.
#   * preprocessor_config.json: mlx-vlm writes processor_config.json with the image settings nested
#     under "image_processor"; mlx-swift-lm reads them at the top level of preprocessor_config.json.
#   * chat_template.jinja: Apple's template concatenates message['content'] as a string, while
#     mlx-swift-lm passes content as a list of parts; the replacement renders an image part as
#     "<image>\n" and is otherwise the same ChatML template (as in mlx-community/FastVLM-0.5B-bf16).
# SOURCE.json records the repository, revision, tool versions and hashes of these files.
# Re-running on an existing folder skips the conversion and re-applies the adaptation.
# Model identity (as for Qwen3-VL): the SHA-256 of SHA256SUMS, which lists the safetensors.
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -gt 0 ]] || set -- 0.5B 1.5B 7B

MLX_VLM_VERSION=0.8.1
VENV=.venv-convert
revision_of() {
  case "$1" in
    0.5B) echo 16375720c2d673fa583e57e9876afde27549c7d0 ;;
    1.5B) echo dd6608dfa0e17b050e1dde2856c3437fcba197ac ;;
    7B)   echo e6b907da2d6ef4218cdb9f6f9d721b3e55a0a8f8 ;;
    *)    die "unknown size '$1' (0.5B, 1.5B, 7B)" ;;
  esac
}

if [[ ! -x "$VENV/bin/mlx_vlm.convert" ]]; then
  info "creating $VENV with mlx-vlm $MLX_VLM_VERSION"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q "mlx-vlm==$MLX_VLM_VERSION"
fi

for s in "$@"; do
  rev=$(revision_of "$s")
  dir="data/models/fastvlm-$(echo "$s" | tr '[:upper:]' '[:lower:]')-4bit"
  info "apple/FastVLM-$s @ ${rev:0:12} → $dir"
  if [[ -f "$dir/model.safetensors" || -f "$dir/model.safetensors.index.json" ]]; then
    info "already converted; re-applying the metadata adaptation"
  else
    [[ -e "$dir" ]] && die "$dir exists without weights; remove it to convert again"
    "$VENV/bin/mlx_vlm.convert" --hf-path "apple/FastVLM-$s" --revision "$rev" --mlx-path "$dir" \
      -q --q-bits 4 --q-group-size 64 2>&1 | grep -v -E "it/s\]|Fetching|unauthenticated" || true
  fi
  [[ -f "$dir/model.safetensors" || -f "$dir/model.safetensors.index.json" ]] || die "conversion of $s failed"
  "$VENV/bin/python" - "$dir" "apple/FastVLM-$s" "$rev" <<'EOF'
import hashlib, json, pathlib, struct, sys
from importlib.metadata import version
d, repo, rev = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]

from mlx_vlm.models.fastvlm.config import VisionConfig
VISION_KEYS = ("cls_ratio", "down_patch_size", "down_stride", "downsamples", "embed_dims", "hidden_size",
               "image_size", "intermediate_size", "layers", "layer_scale_init_value", "mlp_ratios",
               "num_classes", "patch_size", "pos_embs_shapes", "projection_dim", "repmixer_kernel_size",
               "token_mixers")
listify = lambda v: [listify(x) for x in v] if isinstance(v, (list, tuple)) else v
cfg = json.loads((d / "config.json").read_text())
vc = cfg.get("vision_config") or {}
for k in VISION_KEYS:
    vc.setdefault(k, listify(getattr(VisionConfig, k)))
cfg["vision_config"] = vc
(d / "config.json").write_text(json.dumps(cfg, indent=4) + "\n")

proc = json.loads((d / "processor_config.json").read_text())
flat = dict(proc.get("image_processor", {}))
flat["processor_class"] = proc.get("processor_class", "FastVLMProcessor")
for k in ("image_mean", "image_std", "crop_size"):
    assert k in flat, f"processor config lacks {k}"
(d / "preprocessor_config.json").write_text(json.dumps(flat, indent=2) + "\n")

(d / "chat_template.jinja").write_text(
    "{%- for message in messages -%}"
    "{%- if loop.first and messages[0]['role'] != 'system' -%}"
    "{{- '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' -}}{%- endif -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' -}}"
    "{%- if message['content'] is string -%}{{- message['content'] -}}"
    "{%- else -%}{%- for item in message['content'] -%}"
    "{%- if item['type'] == 'image' -%}{{- '<image>\\n' -}}"
    "{%- elif item['type'] == 'text' -%}{{- item['text'] -}}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{{- '<|im_end|>' + '\\n' -}}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}\n")

keys = set()
for f in sorted(d.glob("*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        keys |= set(json.loads(fh.read(n))) - {"__metadata__"}
if not cfg.get("tie_word_embeddings", False):
    assert any("lm_head" in k for k in keys), "untied embeddings but no lm_head in the weights"
assert any(k.startswith("vision_tower") for k in keys), "no vision tower in the weights"

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
src = {"repository": repo, "revision": rev, "converter": f"mlx-vlm {version('mlx-vlm')}",
       "mlx": version("mlx"), "transformers": version("transformers"),
       "quantization": cfg.get("quantization"), "tensors": len(keys),
       "adapted_for_mlx_swift_lm": ["config.json (vision_config)", "preprocessor_config.json", "chat_template.jinja"],
       "sha256": {p: sha(d / p) for p in ("config.json", "preprocessor_config.json", "chat_template.jinja",
                                          "tokenizer.json", "tokenizer_config.json")}}
(d / "SOURCE.json").write_text(json.dumps(src, indent=2) + "\n")
print(f"    {len(keys)} tensors, quantization {cfg.get('quantization')}")
EOF
  (cd "$dir" && shasum -a 256 ./*.safetensors | sed 's#  \./#  #' > SHA256SUMS)
  du -sh "$dir" | awk '{print "    size " $1}'
  echo "    model identity (sha256 of SHA256SUMS): $(shasum -a 256 "$dir/SHA256SUMS" | cut -c1-16)…"
done
info "done; the HF cache under ~/.cache/huggingface keeps the original checkpoints (delete if space is needed)"
