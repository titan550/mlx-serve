#!/usr/bin/env bash
# Typed decisions on a TEXT trunk (a plugin declaring `decision_trunk`, e.g. a qwen4 pack with a joint head):
# /v1/decisions answers choice/score/noul from the trunk's own hidden, accepts JSON null for `max_length` and
# `truncate` as the defaults, honours request-level `adapters: []` (explicit base), and refuses the retired
# lora_path/lora_scale aliases.
#
#   ./tests/test_decisions_trunk.sh [url] [model]
#   DECISION_TRUNK_URL / DECISION_TRUNK_MODEL override; a model the server does not serve SKIPs.
set -euo pipefail
python3 - "${DECISION_TRUNK_URL:-http://127.0.0.1:8080}" "${1:-${DECISION_TRUNK_MODEL:-}}" <<'PY'
import json, sys, urllib.error, urllib.request

url, model = sys.argv[1], sys.argv[2]

def post(body):
    req = urllib.request.Request(url + "/v1/decisions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as reply:
        return json.loads(reply.read())

body = {"state": "The order arrived with a broken handle.",
        "questions": {"refund": {"type": "choice", "instructions": "Refund the order?",
                                  "criteria": {"yes": "refund it", "no": "keep it"}}}}
# The trunk capability must be named, never assumed: a model without a decision trunk refuses typed decisions.
if not model:
    print("SKIP DECISION_TRUNK_MODEL is not set: name the decision-trunk model")
    sys.exit(0)
body["model"] = model

try:
    answer = post(body)
except urllib.error.HTTPError as error:
    body_text = error.read().decode()
    if error.code == 404 or (error.code == 400 and "no decision head" in body_text.lower()):
        print("SKIP no decision-trunk model served")
        sys.exit(0)
    raise AssertionError(f"HTTP {error.code}: {body_text}")
assert answer["answers"]["refund"]["type"] == "choice", answer
assert answer["answers"]["refund"]["choice"] in ("yes", "no"), answer
assert answer["usage"]["output_tokens"] == 0, answer

# JSON null means the default for both fields.
assert post({**body, "max_length": None, "truncate": None})["answers"]["refund"]["type"] == "choice"

# The empty adapters list (explicit base trunk) is accepted: a model without `lora_per_request` takes it, and a
# per-request one normalizes it to adapter 0.
assert post({**body, "adapters": []})["answers"]["refund"]["type"] == "choice"

# The retired aliases are refused by name, never silently ignored.
for retired in ({"lora_path": ""}, {"adapters": [], "lora_scale": 0}):
    try:
        post({**body, **retired})
    except urllib.error.HTTPError as error:
        assert error.code == 400 and "not text-route fields" in error.read().decode(), error
    else:
        raise AssertionError(f"retired aliases must be refused: {retired}")
print("PASS decision trunk: typed answer, null defaults, explicit base, retired-alias refusal")
PY
