# Adapter traffic design

This is a design snapshot for mlx-serve maintainers, based on base commit `a2bd0e4a`. It covers the host-level adapter surface: adapter root and manifests, request grammar, cache identity, paired decision head, ablation/steering, and catalog. The package-only format is in place; compatibility aliases (`mlx-serve-adapter`, `clef`, `clef_joint`) remain, and the effective-digest tag still uses the server name. Proposed cache work is marked separately below.

Main ideas to borrow: the package manifest/parts/pin, paired-head resolution, per-request adapter/cache grammar, cache identity rules, and measurements.

## Summary

One loaded Qwen4 (`qwen4_exp`) base serves its own trunk, any number of LoRA adapters chosen per request, a joint-head decision model, and activation steering. Today each variant needs a loaded copy of the model; this design keeps one trunk resident and lets requests name an adapter, run a decision against the same base, or steer a slot's activations.

A decision adapter runs on the shared base: base + extracted LoRA adapter + joint head. Its own pack remains available as a reference. The Clef-2 worked example, packaging, measurements, and Decision Index sample live at [titan550/clef-2-qwen4-adapter](https://huggingface.co/titan550/clef-2-qwen4-adapter).

## Current behavior

- `qwen4_exp` serves Qwen4 and Qwen3.8-Flash-Next: a GDN + MoE hybrid in hyper-connection streams with n-gram PLE (MoE variants), QSA sparse attention, an in-checkpoint MTP head, and a Qwen3-VL tower. It supports batched decode, MTP and PLD speculation, a RAM + SSD prefix cache (including hybrid SSM checkpoints), and GLP steering.
- LoRA plumbing lives in `sdk/weights/lora.zig`: PEFT parsing, stacked adapters at forward time for media backends, launch `--lora`, repeatable `--lora-module ALIAS=SPEC` aliases for Inkling 2, dense `qwen3_5`, `bailing_hybrid`, and `gemma4`, plus `adapter_id` fields on `Forward`, capability bits, and the prefix cache's `adapter_id` filter.
- Typed decisions (`/v1/decisions`, `/v1/systemone`) exist through the `clef` plugin (Clef-2 joint schema decisions on its own pack) and `d1`.

What was missing: `qwen4_exp` had no LoRA support, and an adapter variant or decision model needed its own loaded model. The base holds about 56 GB resident (35 GB weights plus the 20 GB PLE table), and a decision pack has the same footprint; running both is uncomfortable on a 128 GB machine.

## Adapter surface

### Root and names

The adapter root is `MLX_SERVE_ADAPTERS_DIR` when set (registered env, absolute path), otherwise `$HOME/.mlx-serve/adapters`. A directory's name is its **adapter name**. A bare name matches `[A-Za-z0-9][A-Za-z0-9._-]*` (one path segment, no `/`, no leading `.`, at most 128 bytes) and resolves to `<root>/<name>`. Its realpath must stay inside the root; the server refuses an escaping symlink. An absolute path is a loopback-only escape hatch and uses the same manifest reader.

### Package manifest

A package is a directory with `manifest.json`:

```json
{
  "format": "adapter-package",
  "version": 1,
  "description": "Example adapter package",
  "base": { "config_sha256": "90f0e79deb113194a74934d759f0065560a017365fffc6b46bd36efc4ad29a33" },
  "parts": {
    "lora": { "dir": "lora", "defaults": { "scale": 2 } },
    "decision_head": { "dir": "decision_head", "prompt": "joint_schema", "max_length": 16384, "batch_window_us": 2000 }
  }
}
```

The discriminator is `format: "adapter-package"`; `mlx-serve-adapter` is accepted as a transition alias. `version` is the literal token `1`. `base.config_sha256` is the package-wide pin: the served model's **effective base digest** (`sha256("mlx-serve-base-effective-v1\n" ++ raw config.json bytes)` when there is no geometry override difference; otherwise the raw bytes plus the canonical reduced override map). A selected package whose pin does not match returns 400 `AdapterBaseMismatch` on every route that accepts the package, after route/part-kind acceptance. The effective-digest tag `mlx-serve-base-effective-v1` keeps the server name; a vendor-neutral tag is future work. `description` is optional (Cc/Zl/Zp + Cf except ZWJ/ZWNJ, at most 1024 bytes) and is excluded from identity. `metadata` is a free-form object the reader ignores, raw span at most 64 KiB; duplicate keys are rejected.

Parts:

- `lora`: `dir` (default `.`), optional `defaults.scale`. The directory holds the PEFT pair (`adapter_config.json` + `adapter_model.safetensors`), mlx-lm `adapters.safetensors`, or exactly one non-reserved `.safetensors` file. Tensors may be dense BF16/F16/F32 or packed MLX affine 8-bit (`U32` weights with `.scales`/`.biases` companions, dequantized once at load). `joint_head.safetensors` and `direction.safetensors` are reserved and excluded from the lora file set.
- `ablation`: `dir`, optional `defaults.strength` (default 1.0), optional `max_strength` (default 30); `direction.safetensors` is required; the resolved default strength must be in `[0, max_strength]`.
- `decision_head`: `dir`, optional `prompt` (`joint_schema`; `clef` is accepted as a compatibility alias), `max_length` (literal positive integer token, default 16384), `batch_window_us` (literal integer 0..60000, default 2000), optional `format` cross-check. `joint_head_config.json` and `joint_head.safetensors` are required. The config must declare a positive `hidden_size` and, for `joint_schema` (`clef_joint` alias), a positive `width`/`heads`/`feedforward`/`layers` with `width` divisible by `heads`; the format's numeric bounds are checked at attach time.

Valid combinations: any subset of `{lora, ablation, decision_head}` except `ablation` + `decision_head`. A `lora` + `ablation` package is chat/completions-only; a package carrying `decision_head` is decisions/systemone-only; a `decision_head`-only package runs the base trunk with that head.

Detection is package-only: a package manifest is required. A directory without one, or with a legacy `mlx-serve-lora`/`mlx-serve-ablation` manifest, is refused (`BadAdapterManifest`). The raw ablation profile surface (`--ablation-profiles`/`--ablation-key-file`, the raw `ablation` request field, `X-Ablation-Key`) is removed as well.

### Request interface

Text routes accept `adapters`: an array of names or `{name, scale|strength}` objects, at most one lora, one ablation, and one head; duplicates return `BadAdapters`. `adapters: []` forces the base trunk and drops the launch adapter and its paired head. `lora_path`/`lora_scale` are not text-route fields (`BadAdapters`); per-entry `scale` is the only lora scale override on text routes. The LoRA path fields (`lora_path`, `lora_paths`, `lora_scale`, `lora_scales`) are media-owned. `cache: {namespace: "isolated"|"shared", reuse_stale: bool}` is accepted on chat/completions/responses/messages/Ollama and refused on decisions/systemone (`CachePolicyNotServed`). Adapter selection and lossy cache values are loopback-only (`AdaptersLocalOnly`, `CachePolicyLocalOnly`, `LoraPathsLocalOnly`).

Route matrix:

| Route | `adapters` | `cache` |
|---|---|---|
| chat/completions | lora, ablation; head packages refused `UnsupportedAdapterKindOnRoute` | accepted |
| responses/messages/Ollama | lora; ablation refused; head packages refused `UnsupportedAdapterKindOnRoute` | accepted |
| decisions/systemone | lora, head; ablation refused; head-only accepted; text trunk requires `caps.decision_trunk` | refused `CachePolicyNotServed` |
| media endpoints | refused early `UnsupportedAdapterKindOnRoute` after the loopback gate; media `lora_path`/`lora_paths` unchanged | refused |
| media decision-plugin routes | refused at the route gate; the plugin's media grammar unchanged | refused |
| embeddings/other | refused | refused |

A `--lora-module` alias model id with a non-empty `adapters` list drops the alias adapter and its paired head; `adapters: []` drops it too. A launch adapter is selected by omitted `adapters` (the `/v1/decisions` default on `qwen4_exp`) or by the alias model id.

### Integration examples

Use neutral placeholders in normative examples (`example-lora`, `example-head`, `example-ablation`); OMP, OpenCode, and Clef are integration examples, not special cases. A package with `parts.lora` + `parts.decision_head` is selected on `/v1/decisions` with `adapters: ["example-head"]`; a lora-only package attaches on chat with `adapters: ["example-lora"]`; a lora + ablation package attaches on chat with `adapters: ["example-lora", {"name": "example-ablation", "strength": 2}]`. The Clef-2 adapter is the worked example at [titan550/clef-2-qwen4-adapter](https://huggingface.co/titan550/clef-2-qwen4-adapter).

### Catalog and API

`/props` projects packages as `{name, kind: "package", parts: [kind ...], settings: {<part>: <resolved settings>}, description?, pinned: true}`. Only packages are listed; an absolute-path adapter is not listed. `pinned: true` is emitted for every listed package because the catalog lists only pinned packages. `/v1/models` advertisement (`has_decision_engine`, `adapter_decision_heads`, including negative cases) is deferred (see Future work). Until it ships, `/v1/models` reports decisions only for media decision plugins while the internal media gate also treats decision-trunk models as decision-capable; unify both from one helper when advertisement ships.

## Runtime adapters on `qwen4_exp`

`src/plugins/qwen4_exp/lora.zig` attaches LoRA adapters to a Qwen4 trunk, chosen per request (`adapters`, behind `Caps.lora_per_request`) or at launch (`--lora`, which applies to `/v1/decisions`; chat requests name an adapter). Targets: attention `q/k/v/o` on full-attention layers, shared expert `gate/up/down`, routed experts `gate_up/down` (through `gather_mm`), GDN projections `qkv/z/out/a/b`, and `lm_head`. An adapter stores `A`/`B` pairs and applies them per token, `y = Wx + scale * (xA^T)B^T`; matrices are resident (~27 MB for an attention-only adapter).

A batched decode tick may carry one adapter id per row (`Forward.adapter_ids`, `Caps.adapter_rows`): attention, hybrid, and `lm_head` projections apply each row's own delta. An adapter whose targets include shared or routed experts is serial-only and does not join a mixed tick; a folded adapter is serial-only as well. A base row in a mixed tick is an explicit zero adapter. `FORCE_BASE_ID` (the explicit base-row marker) stays alone.

Speculative decoding: an adapter row drafts with the model's stock MTP head; PLD works unchanged. Shared MTP groups stay base-only, so an adapter row runs its own draft rounds. Auto-mode MTP output is not byte-reproducible; byte-level parity checks use a fixed draft depth.

## Cache identity

### Implemented behavior

Prefix-cache entries use the adapter's namespace, not the model's. Base namespace is 0. The committed adapter namespace combines the epoch-mixed adapter id, the content identity, and the fold epoch: `withFoldEpoch(mixAdapterEpoch(id, adapterCacheEpoch(id)), id)`. The epoch guards stale entries; the content identity guards weight and config changes. The content identity includes the weights content digest, the functional lora-part hash (including `adapter_config.json` bytes), and the effective scale except KV-neutral adapters. It changes only when the adapter's weights, lora part, KV-affecting scale, or fold epoch changes; eviction, re-registration, and relocation do not change it. Eviction, reload, or fold bumps that adapter's own epoch; the base epoch moves only for shared/`reuse_stale` identities.

A fold mixes the per-adapter fold epoch into the isolated namespace hash, so entries written under older weights never match while folded adapters keep prefix caching. Folding happens at most once per adapter and is opt-in. A nonzero `kv_variant` (ablation, GLP for isolated/`reuse_stale`; `module_variant` keys module-owned caches and is never normalized) keeps the KV prefix cache off for that request in isolated/`reuse_stale` mode.

KV-neutral adapters target only `lm_head`, leave every layer's K/V untouched, and share the base namespace. Any trunk target changes a layer's output and keeps its own namespace. Entries under a non-zero adapter namespace bypass the SSD tier; KV-neutral adapters use the base namespace. Shared/`reuse_stale` adapter requests currently use the base namespace and are SSD-eligible when the base epoch is 0; a base-epoch bump moves the base namespace off zero, so base SSD is disabled until restart.

Two opt-in lossy arms are off by default: `MLX_SERVE_ADAPTER_SHARED_KV` (operator shared default; hybrids ignore it) and `X-MLX-KV-Reuse-Stale: 1` (loopback only; a model setting `kv_reuse_stale` enables it for loopback requests only). The server refuses an explicit reuse-stale header for hybrids by name (`KvReuseStaleHybrid`); a model-scoped setting on a hybrid is ignored and the adapter rebuilds its K/V. The reuse-stale setting surfaces in `/props` (`settings.kv_reuse_stale`) and `/v1/models` (`meta.kv_reuse_stale`).

### Proposed shared bucket (blocked by gates)

The content-digest namespace and dedicated shared bucket are proposed, not implemented. Four pre-ship gates block them: operator shared-default confinement (including base-namespace-0 orphaning), shared-mode hybrid gate parity, catalog exposure, and the description category set.

Under the proposal, the namespace is `hash(cache_identity, fold_epoch)` remapped off zero, where `cache_identity` is content-derived (weights content digest + functional lora-part hash including `adapter_config.json` bytes + effective scale except KV-neutral). The fold epoch is not part of `cache_identity`; the namespace hash mixes it once. `cache.namespace: "shared"` uses the dedicated shared bucket: one constant nonzero namespace per loaded model, `kv_variant` 0 for shared requests (`module_variant` retained), separate from base namespace 0. With the operator default off, sharing requires the base side to request it too; the shared bucket is RAM-only. The dedicated shared bucket resolves the base-SSD and shared-namespace issues above.

## Folded variants

`MLX_SERVE_ADAPTER_FOLD=1` (lossy on quantized bases, off by default) merges a hot adapter's targets into requantized copies on the base's grid: attention `q/k/v/o` and the joined `q|k|v` GEMM, shared expert `gate/up/down` and the joined `gate|up` GEMM, and a GDN layer's `out_proj`. Decode then reads the merged triple instead of applying the delta. Routed experts would need 64 GB bf16 (32 GB 8-bit) of merged copies for one adapter, so they stay unfolded; `lm_head` is not folded, and the hybrid `in_proj_qkvz`/`ba` triple stays unfolded (only a linear layer's `out_proj` folds). For a full adapter the fold recovers about 5–8% of decode; for an attention-only adapter it recovers about 5–6% over the unfolded adapter (134–137 vs 126–131 tok/s) and about 5.5–7.9% over the 127 tok/s base.

## Decisions and the paired head

A package carrying a `decision_head` part is decisions/systemone-only. On `/v1/decisions` and `/v1/systemone` the head resolves in this order: the request-selected package's `decision_head` part → the selected launch adapter's head (the `/v1/decisions` default or a `--lora-module` alias with omitted `adapters`) → a head bundled in the model's own directory (`joint_head_config.json` + `joint_head.safetensors` beside the weights) → 400 "This model has no decision head." There is no model-level `decision_head` config override: the four `ModelConfig` decision fields (`decision_head`, `decision_prompt`, `decision_head_format`, `decision_batch_window_us`) are removed.

An adapter head supplies its own `prompt`, `max_length`, and `batch_window_us`. A bundled head uses the prompt flavor `joint_schema` (`clef` accepted as a compatibility alias), the head config's own format (`joint_schema` or `lm_prior`; `clef_joint` accepted as an alias), and the default `MAX_LENGTH` (16384). The effective budget is `min(manifest max_length, the format's limit if any, the served context)`. A manifest value above the served context is clamped with a logged warning; a request `max_length` above the budget returns 400 `BadMaxLength`. A hidden-size mismatch returns 400 `AdapterBaseMismatch`; a malformed package head config is `BadAdapterManifest` at parse; a malformed bundled head config is a pack fault.

A decision request runs one batched prefill of the state and schema prompt, then the joint head scores the options from the hidden states. There is no token decode loop, so MTP and PLD do not apply. Same-adapter decision requests merge into one prefill pass; the merge key is the exact composite (model fingerprint, adapter cache identity, head identity, format, stream context, prompt flavor, effective budget, batch window, folded flag), compared field-wise. A folded adapter never merges. The head cache's content-hash slot key is implemented (cached by stat including ctime); origin lifetime/refcounts and `HeadCacheBusy` pinning are deferred (see Future work).

## Activation steering (ablation and GLP)

`src/plugins/qwen4_exp/ablate.zig` implements directional ablation for `qwen4_exp`: per-slot f32 directions project each residual write, `x' = x - strength * (x . d) d`. The direction key is part of the cache variant, so an ablated request never reads base K/V in isolated mode. In shared mode, the proposal places it in the shared bucket's `kv_variant`-0 (`module_variant` retained). Ablation composes with an adapter on the same request and never folds. A joined batch refuses an ablated forward by name, so ablation runs one slot's rows at a time; GLP is the same activation-space axis with a compiled direction.

A package `ablation` part carries `dir`, `defaults.strength` (default 1.0), and `max_strength` (default 30). A request strength must be in `[0, max_strength]`; above it returns 400 `AblationStrengthAboveCeiling`; NaN/Inf returns 400. Ablation is chat/completions-only. The raw `ablation` request field, `--ablation-profiles`/`--ablation-key-file`, and the `X-Ablation-Key` gate are removed: a body carrying `ablation` is refused (`BadAdapters`), and ablation is selected only through `adapters`. The part kind stays `ablation` (mechanism-specific); a GLP/steering part would be a separate kind.

## Traffic detector and descriptor

The trunk tracks per-adapter cumulative `uses`, windowed `window_uses`, and resident bytes (`[adapter-traffic]` log lines). `foldIfHot` folds after 8 prompt-forward uses (`FOLD_AFTER_USES = 8`) when folding is enabled and the requesting slot is the adapter's only holder; the window log reports every 64 requests (`TRAFFIC_LOG_EVERY = 64`) and resets `window_uses`. `adapterSerialOnly` marks shared/routed/folded sets serial-only; `BatchVerdict` reads the resulting batching axis, and the fold planner reads the same set state.

## Measured scenarios

Conditions: Qwen4-35B-A3B 8-bit pack, M5 Max 128 GB, greedy, 3 samples, MTP on by default; decode varies about 10% run to run. Adapters used as examples: two attention-only LoRA adapters (27 MB each). Decision-adapter measurements for Clef-2 live at [titan550/clef-2-qwen4-adapter](https://huggingface.co/titan550/clef-2-qwen4-adapter); its Appendix C records the Decision Index 0.3 sample (2,000 stratified rows, seed 20261229; not the full suite).

Single stream, 128 tokens:

| Stream | tok/s |
|---|---|
| base | 127 |
| adapter | 126–131 |
| adapter, folded | 134–137 |

With MTP and folding enabled, the folded adapter runs at about 106–108% of the base rate (134–137 vs 127 tok/s). Folding recovers about 5–6% over the unfolded adapter.

Two concurrent chats, 64 tokens each (aggregate = 128 tokens / wall seconds):

| Pair | Serialized | Concurrent |
|---|---|---|
| base + adapter | 126 | 152–154 |
| adapter + adapter | — | 148–151 |

The adapter + adapter serialized baseline is omitted because it was not measured under the same single-stream conditions as the 126 tok/s row.

Chat and decisions on the shared base:

| Load | Result |
|---|---|
| base chat + decision | chat 128 tok/s, decision 172 ms |
| adapter chat + decision | chat 123 tok/s, decision 177 ms |

Memory:

- Base: ~56 GB resident (34.7 GB weights + 20.3 GB PLE table).
- Attention-only adapter: ~27 MB.
- Full decision adapter: ~4.2 GB plus a 0.2 GB joint head. An 8-bit adapter downloads at 2.3 GB but dequantizes to the same ~4.2 GB resident.
- Folded adapter: 518 MB (attention-only) or 8.5 GB (full).
- A decision pack has the same ~56 GB footprint; two processes together need ~112 GB and cannot co-reside cleanly on a 128 GB machine.

## Errors

| Name | Status | Meaning |
|---|---|---|
| `BadAdapters` | 400 | bad adapter selection, composition, scale, or strength |
| `AdapterNotFound` | 400 | name/path does not resolve |
| `AdapterPathEscape` | 400 | a bare name resolves outside the adapter root |
| `BadAdapterManifest` | 400 | malformed package manifest or head config |
| `UnsupportedAdapterKindOnRoute` | 400 | the route does not serve the selected part/kind |
| `AdapterBaseMismatch` | 400 | package pin or head geometry does not match the served trunk |
| `AblationStrengthAboveCeiling` | 400 | request strength above the profile ceiling |
| `BadMaxLength` | 400 | request max_length outside the effective budget |
| `CachePolicyNotServed` | 400 | route does not serve cache policy |
| `AdaptersLocalOnly` / `LoraPathsLocalOnly` / `CachePolicyLocalOnly` | 403 | non-loopback adapter/cache selection |
| `KvReuseStaleSharedConflict` / `KvReuseStaleHybrid` | 400 | lossy reuse-stale conflicts or refusal |
| `AdapterReloadRequired` / `AdapterStale` | 400 | launch adapter changed on disk |
| `TooManyAdapters` | 503 | runtime adapter registry full |
| `HeadCacheBusy` | 503 | deferred (head-cache pinning) |

## Implementation map and tests

Implementation:

- `src/sdk/weights/package_manifest.zig`: manifest reader and validation.
- `src/sdk/weights/base_pin.zig`: effective base digest.
- `src/sdk/weights/adapters.zig`: detection, resolution, and catalog.
- `src/host/http/adapters_request.zig`: request parsing.
- `src/host/http/router.zig`: route gates, pins, and registration.
- `src/host/media_jobs/http.zig`: decision jobs and head cache.
- `src/host/api/props.zig`: catalog projection.
- `src/host/api/ablation.zig`: ablation apply.
- `src/plugins/qwen4_exp/config.zig`: decision-trunk capability.

Tests:

- Hermetic suites: `adapter`, `package manifest`, `effective digest`, `props`, `models`, `host.http.router`, `host.media_jobs.http`, `engines.mlx.runtime`, `sdk.decision`. Run with `zig build test -Dtest-filter=<suite>`.
- Integration scripts: `tests/test_text_lora.sh`, `tests/test_decisions_trunk.sh`, `tests/test_qwen4_ablation.sh` (registered in `tests/CLAUDE.md`).

## Future work

- Batched-vs-unbatched bf16 affine `gather_qmm`/`gather_qmv` parity gate: 1-row vs N-row, with FP32 state/logit assertions.
- Metal live-buffer-count audit under sustained adapter churn: active/peak memory and lifetime checks; MLX exposes no live-buffer-count API.
- Head-cache origin lifetime/refcounts and `HeadCacheBusy` pinning.
- Strict decision advertisement (`has_decision_engine`, `adapter_decision_heads`, including negative cases).
- Decisions/systemone prefix-cache reuse.
- Streaming weights-content digest and digest memo; canonical serializer vectors/helper.
- Separate the base epoch from the adapter-scoped namespace and persist the epoch in SSD identity.
- Lone decision prefill decode yield; launch adapter pin enforcement at load/attach.
- Cold-stub decision seam vs composition ordering.
- Per-adapter trained MTP head; unified activation steering (GLP + ablation); decision backends on a shared trunk.
