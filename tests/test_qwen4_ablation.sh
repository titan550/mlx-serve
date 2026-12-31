#!/usr/bin/env bash
# test_qwen4_ablation.sh — directional ablation on a Flash Next (qwen4_exp) pack through an adapter package: strength 0
# answers with stock bytes, strength 1 changes them, both carry X-Ablation, the raw ablation field is refused, and the
# projection rode the two-launch hyper-connection read. QWEN4_MODEL=<pack dir> ./tests/test_qwen4_ablation.sh [port] (SKIPs without it).
source "$(dirname "$0")/_lib_models.sh"
source "$(dirname "$0")/lib/server.sh"

set -u
MODEL="${QWEN4_MODEL:-$(find_model ddalcu/Qwen3.8-Flash-Next-MLX-Serve-IQ-MLX-4.7bpw ddalcu/Qwen3.8-Flash-Next-MLX-Serve-4bit || echo "")}"
PORT="${1:-11412}"
BIN="${MLX_SERVE_BIN:-./zig-out/bin/mlx-serve}"
WORK=""
LOG=""
URL="http://127.0.0.1:$PORT"
[ -n "$MODEL" ] && [ -f "$MODEL/config.json" ] || { echo "SKIP: no Flash Next pack (QWEN4_MODEL)"; exit 0; }
# A fresh scratch dir per run: a fixed path lets two concurrent runs on one port delete each other's adapters.
mkdir -p "$HOME/claude-tmp"
WORK=$(mktemp -d "$HOME/claude-tmp/qwen4-ablation.XXXXXX")
LOG="$WORK/server.log"
pass=0; fail=0

python3 -I - "$MODEL" "$WORK" <<'EOF'
import hashlib, json, os, random, struct, sys
model, work = sys.argv[1], sys.argv[2]
cfg_bytes = open(os.path.join(model, "config.json"), "rb").read()
cfg = json.loads(cfg_bytes)
hidden = cfg.get("text_config", cfg)["hidden_size"]
rng = random.Random(7)
v = [rng.gauss(0, 1) for _ in range(hidden)]
n = sum(x * x for x in v) ** 0.5
data = struct.pack(f"<{hidden}f", *[x / n for x in v])
header = json.dumps({"direction": {"dtype": "F32", "shape": [hidden], "data_offsets": [0, len(data)]}}).encode()
header += b" " * (-len(header) % 8)
pkg = os.path.join(work, "adapters", "rand")
os.makedirs(pkg)
open(os.path.join(pkg, "direction.safetensors"), "wb").write(struct.pack("<Q", len(header)) + header + data)
pin = hashlib.sha256(b"mlx-serve-base-effective-v1\n" + cfg_bytes).hexdigest()
json.dump({"format": "adapter-package", "version": 1, "base": {"config_sha256": pin},
           "parts": {"ablation": {"dir": ".", "max_strength": 30, "defaults": {"strength": 1.0}}}},
          open(os.path.join(pkg, "manifest.json"), "w"))
EOF

MLX_SERVE_ADAPTERS_DIR="$WORK/adapters" HOME="$WORK" "$BIN" --model "$MODEL" --serve --port "$PORT" --log-level info >"$LOG" 2>&1 &
SRV=$!
trap 'srv_stop "$SRV"; rm -rf "$WORK"' EXIT
srv_wait_health "$URL" 900 1 "$SRV" || { echo "FAIL: server did not come up; see $LOG"; exit 1; }

# chat <strength|-> <name>: the body to <name>.json, the headers to <name>.h; prints the status.
chat() {
  local hdr=(-H 'content-type: application/json')
  python3 -I -c 'import json,sys
d={"model":"x","max_tokens":48,"temperature":0,"enable_thinking":False,"messages":[{"role":"user","content":"Name three uses of a paperclip, one line each."}]}
if sys.argv[1] != "-": d["adapters"]=[{"name":"rand","strength":float(sys.argv[1])}]
print(json.dumps(d))' "$1" |
    curl -s -m 600 -o "$WORK/$2.json" -D "$WORK/$2.h" -w '%{http_code}' "$URL/v1/chat/completions" "${hdr[@]}" -d @-
}
raw() {
  curl -s -m 60 -o "$WORK/raw.json" -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"x","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"ablation":{"profile":"rand","strength":1}}'
}
text() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"])' "$WORK/$1.json"; }
check() { if eval "$2"; then echo "  ok   $1"; pass=$((pass+1)); else echo "  FAIL $1"; fail=$((fail+1)); fi; }

check "stock request answers 200" '[ "$(chat - stock)" = 200 ]'
check "stock request carries no X-Ablation" '! grep -qi "^x-ablation" "$WORK/stock.h"'
check "strength 0 answers 200" '[ "$(chat 0 zero)" = 200 ]'
check "strength 1 answers 200" '[ "$(chat 1 one)" = 200 ]'
check "the raw ablation field is refused 400" '[ "$(raw)" = 400 ] && grep -q "raw ablation" "$WORK/raw.json"'
check "strength 0 carries X-Ablation at 0" 'grep -qi "^x-ablation: profile=rand; strength=0.000" "$WORK/zero.h"'
check "strength 1 carries X-Ablation at 1" 'grep -qi "^x-ablation: profile=rand; strength=1.000" "$WORK/one.h"'
check "strength 0 is the stock answer" '[ "$(text zero)" = "$(text stock)" ]'
check "strength 1 changes the answer" '[ "$(text one)" != "$(text stock)" ]'
check "the package ablation ran" 'grep -q "\\[ablation\\] profile=rand strength=1.000" "$LOG"'
check "the projection rode the hyper-connection read" 'grep -q "directional ablation folded into the hyper-connection read" "$LOG"'
check "the two-launch hyper-connection read engaged" 'grep -q "two-launch hyper-connection read engaged" "$LOG"'
echo "test_qwen4_ablation: $pass passed, $fail failed"
[ "$fail" = 0 ]
