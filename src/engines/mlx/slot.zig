//! A request slot: per-request state the inference thread drives and the connection thread drains.

const std = @import("std");
const abi = @import("../../abi/engine.zig");
const mlx = @import("../../mlx/ffi.zig");
const transformer_mod = @import("transformer.zig");
const lora = @import("../../sdk/weights/lora.zig");
const generate_mod = @import("generate.zig");
const rp_mod = @import("../../sdk/grammar/protocol.zig");
const drafter_mod = @import("../../plugins/gemma4/assistant_drafter.zig");
const model_mod = @import("../../sdk/config/model.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const os_mutex = @import("../../sdk/util/os_mutex.zig");

/// Adapter ids whose shared-KV engagement was already logged, so the line is a signal, not a trace.
/// Ids are unique per registered adapter; at most 8 are tracked, and a full ring evicts its oldest.
const SharedKvLogState = struct {
    mutex: os_mutex.Mutex = .{},
    ids: [8]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    count: usize = 0,
    next: usize = 0,
};
pub const shared_kv_log = @import("../../sdk/util/shared.zig").Shared(SharedKvLogState, "adapter_shared_kv_log", .{}, @This());

/// One-shot log for a model-scoped reuse-stale setting that the hybrid guard falls back to rebuild on.
var reuse_stale_fallback_logged = std.atomic.Value(bool).init(false);

/// `next == count % len` while the ring fills; once full, `next` rotates FIFO.
/// Takes no lock itself; the caller must hold `st.mutex` when `st` is the shared state.
fn ringInsert(st: *SharedKvLogState, id: u64) bool {
    for (st.ids[0..st.count]) |seen| if (seen == id) return false;
    st.ids[st.next] = id;
    st.next = (st.next + 1) % st.ids.len;
    if (st.count < st.ids.len) st.count += 1;
    return true;
}

fn logSharedKvOnce(id: u64) void {
    // The explicit-base sentinel names no adapter: it must not log as one.
    if (id == 0 or id == lora.FORCE_BASE_ID) return;
    const st = shared_kv_log.get();
    st.mutex.lock();
    const should_log = ringInsert(st, id);
    st.mutex.unlock();
    if (should_log) log.info("[cache] adapter shared-KV armed (adapter={d})\n", .{id});
}
const glp = @import("../../sdk/weights/glp.zig");
const metrics_mod = @import("../../host/metrics/metrics.zig");
const params_mod = @import("../../host/gpu_thread/params.zig");
const model_registry_mod = @import("../../host/registry/registry.zig");
const KVCache = transformer_mod.KVCache;
const SSMCacheEntry = transformer_mod.SSMCacheEntry;
const ForwardCtx = transformer_mod.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const Generator = generate_mod.Generator;
const SamplingParams = generate_mod.SamplingParams;
const DrafterModel = drafter_mod.DrafterModel;
const dflash_mod = @import("spec/dflash/dflash.zig");
const DflashModel = dflash_mod.DflashModel;

const SubmitParams = @import("scheduler/params.zig").SubmitParams;
const assistantSidecarEnabledForRequest = @import("spec/wiring.zig").assistantSidecarEnabledForRequest;

pub const SlotState = enum { pending_prefill, decoding, finished, errored };

/// Result of `Slot.waitNext`. Driven by the inference thread; consumed by
/// the connection thread.
pub const NextResult = union(enum) {
    /// Next decoded token id.
    token: u32,
    /// Generation completed (EOS, max_tokens, timeout, etc.). `finish_reason`
    /// is set on the slot at this point.
    done: void,
    /// Generation errored. `error_code` is set on the slot; the caller
    /// should surface it to the client and call `complete(slot)`.
    err: void,
};

/// Per-request state. Owned by the Scheduler from `submit` until `complete`.
fn adapterIdentity(path: []const u8, scale: ?f32, manifest_hash: u64) !u64 {
    var h = std.hash.Wyhash.init(0x6164_6170_7465_7221);
    if (!lora.hashAdapterWithManifest(&h, path, scale, manifest_hash)) return error.AdapterIdentityUnavailable;
    return h.final() | 1;
}

/// The adapter's cache identity — path, CLI scale, config digest and weights mtime — for the launch
/// adapter (`--lora`), the module whose alias hash is `adapter_id` (`--lora-module`) or a runtime
/// adapter id; 0 when none applies.
/// An adapter identity mixed with the fold epoch: a fold changes the weights, so its KV entries must not match.
fn withFoldEpoch(ident: u64, adapter_id: u64) u64 {
    if (ident == 0) return 0;
    const epoch = lora.foldEpoch(adapter_id);
    if (epoch == 0) return ident;
    var h = std.hash.Wyhash.init(ident);
    h.update(&std.mem.toBytes(epoch));
    const v = h.final();
    return if (v == 0) 1 else v;
}

fn adapterCacheIdentity(model_dir: []const u8, adapter_id: u64, per_request: bool) !u64 {
    const launch = lora.launchFor(model_dir);
    if (adapter_id == lora.FORCE_BASE_ID) return 0;
    // Adapter 0 is the base trunk: a folded launch adapter is part of the load, so it needs no variant.
    if (adapter_id == 0) return 0;
    if (launch.single) |single| {
        if (adapter_id == lora.launchAdapterId(model_dir)) return withFoldEpoch(if (launch.single_identity != 0) launch.single_identity else try adapterIdentity(single.path, single.scale, single.manifest_hash), adapter_id);
    }
    for (launch.modules) |mod| {
        if (mod.id == adapter_id) return withFoldEpoch(if (mod.identity != 0) mod.identity else try adapterIdentity(mod.path, mod.scale, mod.manifest_hash), adapter_id);
    }
    if (lora.runtimeIdentity(adapter_id)) |ident| {
        if (!per_request) return error.AdapterNotSupported;
        return withFoldEpoch(ident, adapter_id);
    }
    if (per_request) return error.AdapterIdentityUnavailable;
    return 0;
}

pub const Slot = struct {
    allocator: std.mem.Allocator,
    /// io reference for Stopwatch / async-eval (captured from Scheduler).
    io: std.Io,

    /// Plan 05 Phase D: target model for this request. Captured from
    /// `SubmitParams.model` and borrowed for the slot's lifetime; the conn
    /// thread holds a refcount (via `scheduler.ensureLoaded`) so the
    /// pointer stays valid until `complete()`. Prefill/decode route forward
    /// passes through `model.transformer.?` (and `model.vision_encoder`,
    /// `model.drafter`). Batched decode groups slots
    /// by this field so kernels never cross model boundaries.
    model: *model_registry_mod.LoadedModel,
    /// The prefix cache this request restores from and commits to: the model's, unless the request brought its own.
    prefix_cache: ?*prefix_cache_mod.HotPrefixCache,

    // ── Per-slot model state. Owned by the slot. ──
    cache: KVCache,
    moe_seq_offset: usize,
    ssm_entries: ?[]SSMCacheEntry,
    /// SSM stride checkpoints salvaged from a prefill the client cancelled:
    /// `Generator.initWithOptions` moves its captured checkpoints into this
    /// sink before returning `error.Cancelled` (they die with the failed
    /// construction otherwise). Consumed by `commitCancelledPrefillSlot`
    /// (ownership transfers into the hot-cache entry); freed by `deinit`
    /// when never consumed.
    cancelled_prefill: Generator.CancelledCheckpointSink = .{},
    vision_embeddings: ?mlx.mlx_array,
    /// Media items in `full_prompt` (owned): the prefix-cache key of their rows.
    media: []prefix_cache_mod.MediaSpan,
    cache_key: u64 = 0,
    session: u64 = 0,
    client: metrics_mod.Client = .other,
    request_id: u64 = 0,
    /// Hot-cache entry this request restored from (`LookupResult.entry_id`).
    restored_entry: u64 = 0,
    skip_prefix_cache: bool = false,
    /// Captured at init: the effective namespace policy (request override or operator default).
    adapter_shared_kv: bool = false,
    /// Captured at init: the effective reuse-stale policy, so its namespace is the base epoch.
    adapter_reuse_stale: bool = false,
    /// True when this request uses the base namespace (base, shared, reuse-stale, KV-neutral): its namespace follows
    /// the current base epoch so a later bump invalidates in-flight base/shared slots too.
    adapter_base_namespace: bool = false,
    /// Pre-fold adapter identity for an adapter slot; the fold epoch is applied dynamically in `adapterNamespace`.
    adapter_ident: u64 = 0,
    /// What the request changes about the model's state (`ModuleBinding.variant`; a directional ablation's key): a
    /// module-owned cache keys its entries by it, the KV prefix cache is neither read nor written.
    cache_variant: u64 = 0,
    /// Set while the slot is prefilled at another prefill's chunk boundary: the most uncached tokens it
    /// may forward there. A restore that covers less than the pre-filter peeked hands the request back.
    boundary_max_tail: ?usize = null,
    /// `X-MLX-Priority: high`: may be prefilled at another prefill's chunk boundary up to `PRIORITY_MAX_TAIL`.
    priority: bool = false,
    /// Qwen3-VL M-RoPE position-id table (flat [3 × mrope_total]) + decode delta.
    /// Owned by the slot; `mrope_pos` freed on deinit.
    mrope_pos: ?[]const i32,
    mrope_total: usize,
    mrope_delta: i32,
    /// Capture the full post-final-norm hidden for a decision request.
    capture_hidden: bool = false,
    /// Runtime registry id this slot pins until deinit (0 = none).
    pinned_adapter: u64 = 0,
    /// The post-mixer final hidden for a decision request.
    decision_final: mlx.mlx_array = .{ .ctx = null },

    /// Forward context backed by the fields above. Initialized in `init`
    /// and aliased by the Generator's own `ctx` field at prefill time.
    ctx: ForwardCtx,

    /// Generator (constructed on inference thread post-prefill).
    legacy_gen: ?Generator,

    /// True when this slot holds one of `model.session_claims` from `submit` (an engine session beside MLX);
    /// released in `complete()`.
    holds_session: bool = false,

    // ── Submission data. Owned by the slot, freed in deinit. ──
    prompt_ids: []u32,
    full_prompt: []u32,
    sampling: SamplingParams,
    eos_token_ids: []u32,
    max_tokens: u32,
    timeout_ns: u64,
    has_tools: bool,
    enable_thinking: bool,
    enable_pld: bool,
    recall_loopback: bool = false,
    enable_drafter: bool,
    drafter: ?*DrafterModel,
    dflash: ?*DflashModel,
    drafter_block_size: u32,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    mtp: ?generate_mod.MtpHeadRef,
    mtp_depth: u32,
    pld_draft_len: u32,
    pld_key_len: u32,
    /// Phase 2 (Plan ricky): see SubmitParams.kv_attn_fused.
    kv_attn_fused: bool,
    kv_attn_verify_fused: bool,
    cached_tokens: u32,
    /// The request's prefill-progress cell; null unless `return_progress` was set.
    progress: ?*params_mod.PrefillProgress = null,
    logprobs_n: u32,
    /// A spoken reply (`SubmitParams.speech`).
    speech: ?@import("../../sdk/request/speech.zig").Request = null,
    serial_reason_logged: bool = false,
    memory_hold_logged: bool = false,
    /// Since the first memory hold: past `HELD_DRAIN_AFTER_NS` nothing new prefills behind the slot.
    held_sw: ?@import("../../sdk/util/io_util.zig").Stopwatch = null,
    memory_promised: u64 = 0,
    /// This tick decodes plain (batched) although the slot's MTP head is armed: the
    /// batched forward captures its hidden so the next solo tick can resume speculating.
    mtp_plain_tick: bool = false,
    planner_plain_transition: bool = false,
    planner_price_transition: bool = false,
    planner_last_width: u8 = 255,
    planner_force_plain: bool = false,
    company_ticks: u8 = 0,
    mtp_publish_ns: u64 = 0,
    mtp_publish_gap_ms: f32 = 0,

    // ── State + output channel. ──
    state: SlotState,
    /// The host's stream (`SubmitParams.sink`): every token and the terminator also go out as `abi.Event`s.
    sink: ?abi.Sink = null,
    /// A constraint span published before the token that carries it rides that token's event.
    sink_constraint: ?[2]u32 = null,

    out_mu: std.Io.Mutex,
    out_cond: std.Io.Condition,
    /// Wake signal for `waitNextTimeout` — set alongside every `out_cond`
    /// broadcast. Events support timed waits (Io.Condition does not), which
    /// is what lets the conn thread poll the peer socket during long
    /// prefills instead of blocking until the first token.
    out_event: std.Io.Event,
    out_buf: std.ArrayList(u32),
    out_idx: usize,
    finished: bool,
    error_code: ?[]const u8,
    /// {needed, available} bytes the inference thread compared when it refused this prefill, so the
    /// client's `PrefillDoesNotFit` can quote them as the connection thread's refusal does.
    refused_bill: ?[2]u64 = null,
    finish_reason: []const u8,
    /// Set ONLY by the degenerate-tail guard. The wire reason is "stop" so a
    /// client does not mistake the guard for output/context exhaustion; this
    /// sibling signal preserves the specific cause. Static string, never freed.
    finish_details: ?[]const u8,
    /// Index into the emitted tokens where the degenerate span begins;
    /// everything from here on is the loop. Non-streaming responses are cut
    /// here so the client cannot round-trip the loop into the next prompt.
    loop_trim_start: ?usize,
    /// The output has opened a tool call (`loop_stop.toolCallHoldsCut`); sticky.
    tool_call_opened: bool = false,
    /// Generated tokens the loop guard has already seen.
    loop_guard_seen: usize = 0,
    cancelled: std.atomic.Value(bool),
    /// Inference thread only: the request's outcome has been counted in `Metrics`.
    metrics_recorded: bool = false,
    /// A kernel warm-up the server serves itself (`warm_requests`): its stats are no client's, so they stay out of the log.
    warm: bool = false,
    /// The request its model's load times a native drafter's rounds with (`warm_requests.timeRounds`).
    times_rounds: bool = false,
    /// Inference-thread passes (a prefill, a decode tick) holding this slot, taken
    /// under `queue_mu`. `complete` waits it out: the handler owns sampling state
    /// the pass reads (`think_bound`, `constraint`) and frees it once `complete` returns.
    in_pass: std.atomic.Value(u32) = .init(0),
    /// Reasoning-protocol payload boundary, published by the inference thread
    /// BEFORE the token that carries it is pushed (single-writer atomics, so
    /// the conn thread reading token i already sees its span). `token_index`
    /// is the index into the generated stream; `maxInt(u32)` = not started.
    constraint_payload_at: std.atomic.Value(u32),
    constraint_payload_offset: std.atomic.Value(u32),

    // ── Stats (filled by inference thread, safe to read after finish). ──
    prompt_tokens: u32,
    completion_tokens: u32,
    prefill_tps: f64,
    decode_tps: f64,
    /// Monotonic timestamp captured in `Slot.init`, BEFORE the queue wait.
    /// Anchors the exact time-to-first-token measurement.
    request_start_ts: std.Io.Timestamp,
    /// Wall-clock nanoseconds from `request_start_ts` (request arrival) to
    /// prefill completion = queue_wait + prefill = real time-to-first-token.
    /// Captured directly when prefill finishes (never derived by subtracting
    /// decode time), so it stays exact even if a slot finishes mid-tick. Used
    /// as `real_ttft_ns` for the metrics histogram; e2e = first_token_ns + decode_ns.
    first_token_ns: u64,
    /// Wall-clock nanoseconds spent in `runPrefill` for this slot. Includes
    /// hot-prefix-cache lookup/restore and the model forward over the
    /// uncached tail. Populated by the scheduler main loop.
    prefill_ns: u64,
    /// The prefill's sampled token, already published; its next push is swallowed.
    early_first: ?u32 = null,
    /// Wall-clock nanoseconds of interleaved decode ticks hosted INSIDE this
    /// slot's prefill (chunk-boundary yields). Charged to the decoding slots
    /// that received the tokens; subtracted from this slot's `prefill_ns` so
    /// prefill_tps stays a statement about the prefill forward.
    prefill_interleaved_ns: u64,
    /// Wall-clock nanoseconds the slot spent in decode ticks. For batched
    /// decode the full tick wall-clock is added to every participating slot,
    /// so this matches the per-slot throughput a user actually observes
    /// (`completion_tokens / decode_ns`).
    decode_ns: u64,
    /// Actual generated ids (from legacy_gen.generated_ids). Shallow copy at
    /// completion so the connection thread can read them without locking.
    generated_ids: ?[]u32,
    /// pad-only flag: set by inference thread when the entire generation was
    /// token id 0. Server-level cache invalidation reads this after complete.
    was_pad_only: bool,
    /// Phase A5: per-token logprobs accumulated by the inference thread when
    /// `logprobs_n > 0`. The conn thread takes ownership via
    /// `nonStreamingViaScheduler` (or equivalent) at completion; if the
    /// caller doesn't consume, `Slot.deinit` frees the contents.
    logprobs_buf: std.ArrayList(generate_mod.LogprobResult),
    /// Prompt-token logprobs for an echo request (`SubmitParams.prompt_logprobs`),
    /// filled by prefill; taken by the conn thread like `logprobs_buf`.
    prompt_logprobs: bool,
    prompt_logprobs_buf: std.ArrayList(generate_mod.LogprobResult),

    /// Initialize but do NOT take ownership of caches — those are allocated
    /// inside `init` from the slot's allocator.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        config: *const ModelConfig,
        params: SubmitParams,
        kv_quant_config: transformer_mod.KVQuantConfig,
    ) !*Slot {
        const slot = try allocator.create(Slot);
        errdefer allocator.destroy(slot);

        // A model on an engine beside MLX (llama.cpp, the Neural Engine): skip all MLX per-slot
        // allocations — the engine owns its own KV cache and forward. Build
        // sentinel-empty fields so `Slot.deinit` is well-defined on both paths.
        const is_embedded = params.model.engineBacked();

        // Per-slot KVCache, honoring the process-level kv-quant setting. For
        // embedded slots the engine owns its own cache — we initialize a
        // zero-layer shell so `Slot.deinit` is symmetric with the MLX path.
        const slot_kv_layers: u32 = if (is_embedded) 0 else config.num_hidden_layers;
        var cache = try KVCache.initWithConfig(allocator, slot_kv_layers, kv_quant_config);
        cache.split_prefix_enabled = !is_embedded and config.indexer_budget > 0;
        errdefer cache.deinit();

        // Per-slot SSM cache. Mirror the same predicate `Transformer.init`
        // uses to allocate `xfm.ssm_entries` (transformer.zig: `has_hybrid_layers`
        // OR `full_attention_interval > 0`). Without this branch the
        // slot's `ctx.ssm_entries` is null and `forwardMoeWith`'s
        // linear-attention layers crash on `ctx.ssm_entries.?` for Qwen 3.5/3.6
        // MoE (which carries GatedDeltaNet inside its MoE structure but does
        // NOT set `has_hybrid_layers`). Pure-attention MoE (qwen3_moe, Gemma 4
        // MoE — isMoe() but interval == 0) must NOT get entries: a non-null
        // slice makes the hot prefix cache treat the model as hybrid and
        // cold-prefill every request.
        var ssm_entries: ?[]SSMCacheEntry = null;
        if (!is_embedded and config.needsSsmEntries()) {
            const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
            for (entries) |*e| {
                e.* = .{
                    .conv_state = mlx.mlx_array_new(),
                    .ssm_state = mlx.mlx_array_new(),
                    .initialized = false,
                };
            }
            ssm_entries = entries;
        }
        errdefer if (ssm_entries) |entries| {
            for (entries) |*e| {
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                transformer_mod.ssmFreeQsaState(e);
            }
            allocator.free(entries);
        };

        // Dup owned slices.
        const prompt_owned = try allocator.dupe(u32, params.prompt_ids);
        errdefer allocator.free(prompt_owned);
        const full_prompt_src = params.full_prompt orelse params.prompt_ids;
        const full_prompt_owned = try allocator.dupe(u32, full_prompt_src);
        errdefer allocator.free(full_prompt_owned);
        const media_owned = try allocator.dupe(prefix_cache_mod.MediaSpan, params.media);
        errdefer allocator.free(media_owned);
        const eos_owned = try allocator.dupe(u32, params.eos_token_ids);
        errdefer allocator.free(eos_owned);

        // A `lora_per_request` plugin reads `Forward.adapter_id` (0 = base trunk); every other plugin
        // applies its launch `--lora` to every forward.
        const per_request = if (config.plugin) |b| b.parsed.caps.lora_per_request else false;

        const shared_requested = if (params.cache_shared) |v| v else env.on(.MLX_SERVE_ADAPTER_SHARED_KV);
        // Hybrid recurrent state compounds across steps: shared mode is ignored there (the dedicated bucket is proposed).
        const shared_kv = shared_requested and ssm_entries == null;
        if (shared_requested and ssm_entries != null and params.cache_shared != null) log.info("[kv] shared namespace ignored on this hybrid model\n", .{});
        const request_reuse_stale = params.kv_reuse_stale_request;
        const request_reuse_true = request_reuse_stale orelse false;
        const model_reuse_stale = if (request_reuse_stale == null) (params.model.config != null and (params.model.config.?.kv_reuse_stale_override orelse false)) else false;
        // Cache impact is classified once at registration. `.none` (no trunk target) may share the base namespace;
        // `.state` touches recurrent state and must not; anything else is KV-affecting.
        const real_adapter = params.adapter_id != 0 and params.adapter_id != lora.FORCE_BASE_ID;
        const impact = if (real_adapter) lora.runtimeCacheImpact(params.adapter_id) else .kv;
        const kv_neutral = real_adapter and impact == .none;
        const state_affecting = real_adapter and impact == .state;
        // A hybrid model's recurrent state compounds across steps, unlike plain attention KV: an explicit request value
        // is refused by name even without an adapter; a model-scoped default is ignored instead of failing every
        // request. A state-affecting adapter is blocked the same way.
        const reuse_stale_blocked = ssm_entries != null or (real_adapter and state_affecting);
        if (request_reuse_true and reuse_stale_blocked) {
            log.err("[kv] reuse-stale refused: this model's recurrent state compounds across steps\n", .{});
            return error.KvReuseStaleHybrid;
        }
        if (model_reuse_stale and reuse_stale_blocked and !reuse_stale_fallback_logged.swap(true, .monotonic)) {
            log.info("[kv] reuse-stale setting ignored on this hybrid model: adapters rebuild their K/V\n", .{});
        }
        const reuse_stale_active = (request_reuse_true or model_reuse_stale) and !reuse_stale_blocked;
        // Pin before resolving the identity: an LRU tick must not evict the adapter between the router's
        // registration and this slot.
        const pinned_adapter = lora.pinRuntimeAdapter(params.adapter_id);
        errdefer if (pinned_adapter) lora.unpinRuntimeAdapter(params.adapter_id);
        // The adapter digest keys its KV entries apart from the base model's.
        const cache_variant = blk: {
            // The host folds the strength into the key and forces it nonzero; a directly built slot
            // must not collapse to the base variant, so the low bit is set here too.
            const abl_v: u64 = if (params.ablation) |a| a.key | 1 else 0;
            const glp_v: u64 = if (params.glp) glp.cache_variant else 0;
            // The adapter identity keys on the request's adapter id, never on the ablation key: an ablation
            // plus a module adapter must not collapse to the ablation-only variant.
            // reuse-stale: the request opts into reusing K/V written under another adapter identity (opt-in, lossy),
            // so the adapter's variant collapses to the base's and the mismatch is logged. A head-only adapter (no
            // trunk target) is KV-neutral and shares the base namespace without the lossy opt-in.
            // Shared-namespace requests use the base variant key: adapter identity is excluded while ablation/GLP stay.
            const identity = if (reuse_stale_active or shared_kv or kv_neutral) 0 else try adapterCacheIdentity(params.model.path, params.adapter_id, per_request);
            // 0 stays the base model's sentinel; every other tuple is hashed (not XOR-ed, which collides) and
            // forced nonzero so an adapter request can never read the base model's entries.
            // reuse-stale collapses the adapter key too, so an adapter reuses K/V written under any adapter identity.
            const adapter_key: u64 = if (reuse_stale_active or shared_kv or kv_neutral or !real_adapter) 0 else
                lora.mixAdapterEpoch(params.adapter_id, lora.adapterCacheEpoch(params.adapter_id));
            if (abl_v == 0 and adapter_key == 0 and glp_v == 0 and identity == 0) break :blk 0;
            var h = std.hash.Wyhash.init(0x7661_7269_616e_7421);
            h.update(&std.mem.toBytes(abl_v));
            h.update(&std.mem.toBytes(adapter_key));
            h.update(&std.mem.toBytes(glp_v));
            h.update(&std.mem.toBytes(identity));
            const v = h.final();
            break :blk if (v == 0) 1 else v;
        };
        if (reuse_stale_active and real_adapter) {
            log.info("[kv] reuse-stale: adapter {d} reuses cached K/V written under another identity (opt-in, lossy)\n", .{params.adapter_id});
        }
        const base_namespace = params.adapter_id == 0 or params.adapter_id == lora.FORCE_BASE_ID or reuse_stale_active or shared_kv or kv_neutral;
        const adapter_ident = if (base_namespace) 0 else lora.mixAdapterEpoch(params.adapter_id, lora.adapterCacheEpoch(params.adapter_id));
        slot.* = .{
            .allocator = allocator,
            .io = io,
            .model = params.model,
            .prefix_cache = params.prefix_cache orelse params.model.prefix_cache,
            .cache = cache,
            .moe_seq_offset = 0,
            .ssm_entries = ssm_entries,
            .vision_embeddings = params.vision_embeddings,
            .media = media_owned,
            .cache_key = params.cache_key,
            .session = params.session,
            .client = params.client,
            .request_id = metrics_mod.nextRequestId(),
            .mrope_pos = params.mrope_pos,
            .mrope_total = params.mrope_total,
            .mrope_delta = params.mrope_delta,
            .ctx = undefined, // set after slot is in stable storage so pointers are valid
            .legacy_gen = null,
            .prompt_ids = prompt_owned,
            .full_prompt = full_prompt_owned,
            .sampling = params.sampling,
            .eos_token_ids = eos_owned,
            .max_tokens = params.max_tokens,
            .timeout_ns = params.timeout_ns,
            .has_tools = params.has_tools,
            .enable_thinking = params.enable_thinking,
            // A spoken reply forwards one row a slot: no speculative round.
            .enable_pld = params.enable_pld and params.speech == null,
            .recall_loopback = params.recall_loopback,
            // Muse and Nemotron RADIO DFlash consume vision-conditioned
            // trunk captures; Qwen's external drafter lacks M-RoPE positions.
            .enable_drafter = assistantSidecarEnabledForRequest(
                params.enable_drafter and params.speech == null,
                params.vision_embeddings != null,
                params.mrope_pos != null,
                params.dflash != null,
                config,
            ),
            .drafter = params.drafter,
            .dflash = params.dflash,
            .drafter_block_size = params.drafter_block_size,
            .enable_mtp = params.enable_mtp and params.speech == null,
            .speech = params.speech,
            .allow_batch_mtp = params.allow_batch_mtp,
            .mtp = if (params.mtp) |m| m.* else null,
            .mtp_depth = params.mtp_depth,
            .pld_draft_len = params.pld_draft_len,
            .pld_key_len = params.pld_key_len,
            .kv_attn_fused = params.kv_attn_fused,
            .kv_attn_verify_fused = params.kv_attn_verify_fused,
            .cached_tokens = params.cached_tokens,
            .progress = params.progress,
            .logprobs_n = params.logprobs_n,
            .state = .pending_prefill,
            .sink = params.sink,
            .out_mu = .init,
            .out_cond = .init,
            .out_event = .unset,
            .out_buf = std.ArrayList(u32).empty,
            .out_idx = 0,
            .finished = false,
            .error_code = null,
            .finish_reason = "length",
            .finish_details = null,
            .loop_trim_start = null,
            .cancelled = std.atomic.Value(bool).init(false),
            .constraint_payload_at = std.atomic.Value(u32).init(std.math.maxInt(u32)),
            .constraint_payload_offset = std.atomic.Value(u32).init(0),
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .prefill_tps = 0.0,
            .decode_tps = 0.0,
            .request_start_ts = std.Io.Timestamp.now(io, .boot),
            .first_token_ns = 0,
            .prefill_ns = 0,
            .prefill_interleaved_ns = 0,
            .decode_ns = 0,
            .generated_ids = null,
            .was_pad_only = true,
            .logprobs_buf = .empty,
            .prompt_logprobs = params.prompt_logprobs,
            .prompt_logprobs_buf = .empty,
            // An adapter keys its own cache namespace; sharing the base one is the opt-in lossy arm.
            .skip_prefix_cache = params.prompt_logprobs,
            .adapter_shared_kv = shared_kv,
            .adapter_reuse_stale = reuse_stale_active,
            .adapter_base_namespace = base_namespace,
            .adapter_ident = adapter_ident,
            .cache_variant = cache_variant,
            .priority = params.priority,
        };
        // The literal's default overwrites the field, so record the pin after it.
        slot.pinned_adapter = if (pinned_adapter) params.adapter_id else 0;

        // ForwardCtx points at fields owned by `slot` — must outlive the
        // Generator. The slot is heap-allocated so addresses are stable
        // until `complete` frees it.
        slot.ctx = .{
            .cache = &slot.cache,
            .moe_seq_offset = &slot.moe_seq_offset,
            .ssm_entries = slot.ssm_entries,
            .ssm_member_gen = transformer_mod.nextSsmMemberGen(),
            .vision_embeddings = slot.vision_embeddings,
            .mrope_pos = slot.mrope_pos,
            .mrope_total = slot.mrope_total,
            .mrope_delta = slot.mrope_delta,
            .capture_hidden = null,
            .kv_attn_fused = params.kv_attn_fused,
            .kv_attn_verify_fused = params.kv_attn_verify_fused,
            .ablation = params.ablation,
            .adapter_id = params.adapter_id,
            .glp = params.glp,
        };
        // Mark only once every fallible step succeeded, and only when this slot can commit prefix-cache entries:
        // a null cache or an ablation/GLP variant never reads or commits there, so marking would over-invalidate base.
        const cache_commits = slot.cache_variant == 0 or slot.isAdapterRequest();
        if (slot.prefix_cache != null and cache_commits and reuse_stale_active and real_adapter and !kv_neutral) lora.noteReuseStaleRequest(params.adapter_id);
        if (slot.prefix_cache != null and cache_commits and shared_kv and real_adapter and !kv_neutral and !reuse_stale_active) {
            lora.noteSharedKvRequest(params.adapter_id);
        }
        if (slot.adapter_shared_kv and slot.ctx.adapter_id != 0) logSharedKvOnce(slot.ctx.adapter_id);
        return slot;
    }

    /// Free everything the slot owns. Only safe to call when no thread can
    /// observe the slot anymore (i.e. after the inference thread has
    /// finished/errored it AND the connection thread has consumed the final
    /// `done`/`err` from `waitNext`).
    pub fn deinit(self: *Slot) void {
        // A slot freed before its terminator (a cancel pulled into cleanup) still tells its stream it is done.
        if (self.sink != null) self.emitFinished(.cancelled, null);
        if (self.model.transformer) |xfm| if (xfm.qwen4Trunk()) |t| t.markQsaPooledRopeStale();
        if (self.legacy_gen) |*gen| {
            gen.deinit(self.allocator);
        }
        // Salvaged-but-never-consumed cancelled-prefill checkpoints.
        self.cancelled_prefill.deinit();
        self.cache.deinit();
        if (self.ssm_entries) |entries| {
            if (self.model.transformer) |xfm| xfm.ssmGroupDrop(entries);
            for (entries) |*e| {
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                transformer_mod.ssmFreeQsaState(e);
            }
            self.allocator.free(entries);
        }
        if (self.vision_embeddings) |ve| _ = mlx.mlx_array_free(ve);
        if (self.mrope_pos) |mp| self.allocator.free(mp);
        if (self.decision_final.ctx != null) _ = mlx.mlx_array_free(self.decision_final);
        self.allocator.free(self.prompt_ids);
        self.allocator.free(self.full_prompt);
        self.allocator.free(self.media);
        self.allocator.free(self.eos_token_ids);
        if (self.error_code) |code| self.allocator.free(code);
        if (self.generated_ids) |g| self.allocator.free(g);
        // Free any logprobs the conn thread didn't claim. After
        // `nonStreamingViaScheduler` calls `toOwnedSlice`, items.len becomes
        // 0 so this is a no-op on the success path.
        for (self.logprobs_buf.items) |*lp| self.allocator.free(lp.top_logprobs);
        self.logprobs_buf.deinit(self.allocator);
        for (self.prompt_logprobs_buf.items) |*lp| self.allocator.free(lp.top_logprobs);
        self.prompt_logprobs_buf.deinit(self.allocator);
        self.out_buf.deinit(self.allocator);
        if (self.pinned_adapter != 0) lora.unpinRuntimeAdapter(self.pinned_adapter);
        self.allocator.destroy(self);
    }

    /// Inference thread: the echo sink, emptied first, since a retried prefill starts over.
    pub fn freshPromptLogprobs(self: *Slot) *std.ArrayList(generate_mod.LogprobResult) {
        for (self.prompt_logprobs_buf.items) |*lp| self.allocator.free(lp.top_logprobs);
        self.prompt_logprobs_buf.clearRetainingCapacity();
        return &self.prompt_logprobs_buf;
    }

    /// Inference thread: record the reasoning→payload boundary so it is
    /// visible to the conn thread no later than the token that carries it.
    pub fn publishConstraintSpan(self: *Slot, token_index: u32, byte_offset: u32) void {
        self.constraint_payload_offset.store(byte_offset, .release);
        self.constraint_payload_at.store(token_index, .release);
        if (self.sink != null) self.sink_constraint = .{ token_index, byte_offset };
    }

    /// Connection thread: where the constrained payload begins relative to
    /// the generated stream, or null while it has not begun. `token_index`
    /// matches the reader's own token count (token i carries the payload
    /// start when the returned index equals i).
    pub fn constraintPayloadStart(self: *const Slot) ?rp_mod.ConstraintSpan {
        const at = self.constraint_payload_at.load(.acquire);
        if (at == std.math.maxInt(u32)) return null;
        return .{ .token_index = at, .byte_offset = self.constraint_payload_offset.load(.acquire) };
    }

    /// Inference thread: enqueue a generated token for the consumer.
    pub fn pushToken(self: *Slot, t: u32) void {
        self.pushTokenWithLogprob(t, null);
    }

    /// Publish one token and, when the request asked for logprobs, the entry
    /// describing it — in ONE critical section.
    ///
    /// Both must move under `out_mu` together. The streaming path reads entry
    /// i as soon as it is handed token i, so an append outside the lock races
    /// the reader two ways: the entry may not be visible yet (a silently
    /// missing trailing logprob), and a concurrent grow reallocates the
    /// backing array under a reader mid-copy. Non-streaming consumes the whole
    /// buffer at completion and is blind to both, which is why the streaming
    /// gap survived: it is invisible to output-equality tests AND to llmprobe,
    /// which probes logprobs non-streaming only.
    pub fn pushTokenWithLogprob(self: *Slot, t: u32, lp: ?generate_mod.LogprobResult) void {
        // The prefill's token went out early (`publishFirstToken`): the decoder's own push of it is swallowed.
        if (self.early_first) |e| {
            self.early_first = null;
            if (e == t and lp == null) return;
        }
        // A request with a stream reads it there alone: the event carries the token and a copy of its logprob.
        if (self.sink != null) {
            self.emitToken(t, lp);
            if (lp) |entry| self.allocator.free(entry.top_logprobs);
            return;
        }
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        if (lp) |entry| {
            // Degrade to error like the token append below — and do NOT return:
            // the broadcast at the bottom is what wakes a reader blocked on the
            // condvar, so an early exit here trades an OOM for a hang.
            self.logprobs_buf.append(self.allocator, entry) catch |err| {
                self.error_code = self.allocator.dupe(u8, @errorName(err)) catch null;
                self.state = .errored;
            };
        }
        self.out_buf.append(self.allocator, t) catch |err| {
            // Allocation failure: degrade to error.
            self.error_code = self.allocator.dupe(u8, @errorName(err)) catch null;
            self.state = .errored;
        };
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    /// Connection thread: copy logprob entries produced since `cursor` into
    /// `out`, returning the new cursor. Under `out_mu`, so it cannot observe a
    /// half-written entry or a reallocating buffer.
    ///
    /// The COPY is shallow and that is deliberate: each entry's `top_logprobs`
    /// is its own allocation, stable for the life of the slot, and owned by
    /// the slot (`Slot.deinit` frees it). The caller borrows and must not free
    /// — only the ArrayList's backing array is at risk from a concurrent grow,
    /// and that is exactly what the lock covers.
    pub fn copyLogprobsFrom(
        self: *Slot,
        allocator: std.mem.Allocator,
        cursor: usize,
        out: *std.ArrayList(generate_mod.LogprobResult),
    ) !usize {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const items = self.logprobs_buf.items;
        if (cursor >= items.len) return cursor;
        try out.appendSlice(allocator, items[cursor..]);
        return items.len;
    }

    /// Inference thread: signal normal completion. Safe to call multiple
    /// times (idempotent on `finished`).
    pub fn markFinished(self: *Slot, reason: []const u8) void {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        if (self.finished) return;
        self.finished = true;
        self.state = .finished;
        self.finish_reason = reason;
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
        self.emitFinished(if (std.mem.eql(u8, reason, "length")) .length else if (std.mem.eql(u8, reason, "cancelled")) .cancelled else .stop, null);
    }

    /// Inference thread: signal error. `name` is borrowed; we dupe so the
    /// connection thread can read it after the inference loop drops the slot.
    /// Whether a slot error name names a memory failure (`OutOfMemory` from the MLX latch or Zig's allocator).
    pub fn errorNameIsMemory(name: []const u8) bool {
        return std.mem.eql(u8, name, "OutOfMemory") or
            std.mem.eql(u8, name, "InsufficientMemory");
    }

    /// Whether the slot's latched error name is exactly `name`.
    pub fn errorNameIs(self: *Slot, name: []const u8) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const have = self.error_code orelse return false;
        return std.mem.eql(u8, have, name);
    }

    pub fn errorIsMemory(self: *Slot) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const name = self.error_code orelse return false;
        return errorNameIsMemory(name);
    }

    pub fn markError(self: *Slot, name: []const u8) void {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        if (self.error_code != null or self.finished) return;
        self.error_code = self.allocator.dupe(u8, name) catch null;
        self.state = .errored;
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
        self.emitFinished(.failed, name);
    }

    /// The prefill is done: the prompt's counts and its logprobs go out before its first token.
    pub fn emitPrefilled(self: *Slot) void {
        const sk = self.sink orelse return;
        var lps: std.ArrayList(abi.Logprob) = .empty;
        defer lps.deinit(self.allocator);
        var tops: std.ArrayList(abi.Bias) = .empty;
        defer tops.deinit(self.allocator);
        for (self.prompt_logprobs_buf.items) |lp| tops.appendSlice(self.allocator, @ptrCast(lp.top_logprobs)) catch {};
        var at: usize = 0;
        for (self.prompt_logprobs_buf.items) |lp| {
            lps.append(self.allocator, .{ .token = 0, .logprob = lp.token_logprob, .top = abi.span(abi.Bias, tops.items[at..][0..lp.top_logprobs.len]) }) catch {};
            at += lp.top_logprobs.len;
        }
        const ev: abi.Event = .{ .kind = .prefilled, .cached = self.cached_tokens, .prompt_tokens = self.prompt_tokens, .prompt_logprobs = abi.span(abi.Logprob, lps.items) };
        if (sk.event(sk.ctx, @intFromPtr(self), &ev) == .stop) self.cancelled.store(true, .release);
    }

    fn emitToken(self: *Slot, t: u32, lp: ?generate_mod.LogprobResult) void {
        const sk = self.sink orelse return;
        const one = [1]u32{t};
        var entry: [1]abi.Logprob = undefined;
        if (lp) |e| entry[0] = .{ .token = t, .logprob = e.token_logprob, .top = abi.span(abi.Bias, @ptrCast(e.top_logprobs)) };
        const span = self.sink_constraint;
        self.sink_constraint = null;
        const ev: abi.Event = .{
            .kind = .tokens,
            .tokens = abi.span(u32, &one),
            .logprobs = if (lp != null) abi.span(abi.Logprob, &entry) else .{},
            .constraint_at = if (span) |c| c[0] else std.math.maxInt(u32),
            .constraint_offset = if (span) |c| c[1] else 0,
        };
        if (sk.event(sk.ctx, @intFromPtr(self), &ev) == .stop) self.cancelled.store(true, .release);
    }

    /// Spoken frames and the samples they made final (`.audio`); a request without a stream has no reader for them.
    pub fn emitAudio(self: *Slot, codes: []const u32, samples: []const f32, sample_rate: u32) void {
        const sk = self.sink orelse return;
        const ev: abi.Event = .{ .kind = .audio, .codes = abi.span(u32, codes), .samples = abi.span(f32, samples), .sample_rate = sample_rate };
        if (sk.event(sk.ctx, @intFromPtr(self), &ev) == .stop) self.cancelled.store(true, .release);
    }

    fn emitFinished(self: *Slot, reason: @FieldType(abi.Event, "reason"), failure: ?[]const u8) void {
        const sk = self.sink orelse return;
        self.sink = null;
        const st: abi.Stats = .{ .prefill_ns = self.prefill_ns, .decode_ns = self.decode_ns };
        const ev: abi.Event = .{
            .kind = .finished,
            .reason = reason,
            .stats = &st,
            .verdict = if (failure) |name| .{ .code = .failed, .why = abi.Str.of(name) } else .{},
            .finish_details = if (self.finish_details) |d| abi.Str.of(d) else .{},
            .loop_trim_start = if (self.loop_trim_start) |i| i else std.math.maxInt(u64),
            .refused_needed = if (self.refused_bill) |b| b[0] else 0,
            .refused_available = if (self.refused_bill) |b| b[1] else 0,
        };
        _ = sk.event(sk.ctx, @intFromPtr(self), &ev);
    }

    /// Connection thread: block until the next token, completion, or error.
    /// Returns `.token` for each generated id, then exactly one terminator
    /// (`.done` or `.err`).
    pub fn waitNext(self: *Slot) NextResult {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        while (true) {
            if (self.out_idx < self.out_buf.items.len) {
                const t = self.out_buf.items[self.out_idx];
                self.out_idx += 1;
                return .{ .token = t };
            }
            if (self.error_code != null) return .{ .err = {} };
            if (self.finished) return .{ .done = {} };
            // Cancellation (client disconnect or server shutdown) must unblock a
            // blocked reader — `cancel()` only broadcasts; without this the
            // reader would sleep until the inference thread happened to finish
            // the slot, so shutdown could never drain in-flight requests and
            // raced `Scheduler.deinit` into a use-after-free (SIGSEGV in
            // `complete`). Buffered tokens above still drain first.
            if (self.cancelled.load(.acquire)) return .{ .done = {} };
            self.out_cond.waitUncancelable(self.io, &self.out_mu);
        }
    }

    /// Connection thread: like `waitNext`, but wakes with `null` (idle)
    /// after `timeout_ms` with no token or terminator. Lets the caller poll
    /// the peer socket and emit SSE keepalives during long prefills —
    /// Claude Code disconnects after ~60s of stream silence, and pre-2026-06
    /// the handler sat blocked in `waitNext` for the whole multi-minute
    /// prefill, never noticed the disconnect, and abandoned giant prefills
    /// piled up serially behind every client retry (the server looked dead
    /// while the GPU ground ghosts; observed live with Claude Code + a
    /// 40K-token MCP prompt on gemma-4-12b).
    pub fn waitNextTimeout(self: *Slot, timeout_ms: i64) ?NextResult {
        while (true) {
            self.out_mu.lockUncancelable(self.io);
            if (self.out_idx < self.out_buf.items.len) {
                const t = self.out_buf.items[self.out_idx];
                self.out_idx += 1;
                self.out_mu.unlock(self.io);
                return .{ .token = t };
            }
            if (self.error_code != null) {
                self.out_mu.unlock(self.io);
                return .{ .err = {} };
            }
            if (self.finished) {
                self.out_mu.unlock(self.io);
                return .{ .done = {} };
            }
            // Cancellation unblocks the reader promptly (see waitNext) so a
            // disconnected/shutdown request stops instead of waiting out the
            // generation — the precondition for draining conn threads before
            // teardown.
            if (self.cancelled.load(.acquire)) {
                self.out_mu.unlock(self.io);
                return .{ .done = {} };
            }
            // Arm the event under the lock: producers mutate under this lock
            // and set() before releasing it, so a set racing our reset leaves
            // the event set and the wait below returns immediately — no lost
            // wakeups. A spurious wake just reads as an early idle (benign).
            self.out_event.reset();
            self.out_mu.unlock(self.io);
            self.out_event.waitTimeout(self.io, .{ .duration = .{
                .raw = .fromMilliseconds(timeout_ms),
                .clock = .awake,
            } }) catch return null;
        }
    }

    /// Whether this slot is a plain adapter request (an adapter id that is neither the base nor the explicit-base
    /// sentinel) with no ablation or GLP variant. Only these may use the prefix cache while carrying a nonzero
    /// `cache_variant`; an ablation/GLP variant never reads or commits K/V, whatever the base epoch is.
    pub fn isAdapterRequest(self: *const Slot) bool {
        const id = self.ctx.adapter_id;
        return id != 0 and id != lora.FORCE_BASE_ID and self.ctx.ablation == null and !self.ctx.glp;
    }

    /// The prefix-cache namespace: adapter slots apply the current fold epoch to the identity captured at
    /// admission; base-namespace slots (base, shared, reuse-stale, KV-neutral) follow the current base epoch.
    pub fn adapterNamespace(self: *const Slot) u64 {
        if (self.adapter_base_namespace) return lora.adapterCacheEpoch(0);
        return withFoldEpoch(self.adapter_ident, self.ctx.adapter_id);
    }

    /// Connection thread: signal cancellation. The inference thread will
    /// drop this slot at the next tick boundary.
    pub fn cancel(self: *Slot) void {
        self.cancelled.store(true, .release);
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }
};

// ── tests ──

test "a slot reads and writes its model's prefix cache, or the one its request brought" {
    const testing = std.testing;
    var of_model = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer of_model.deinit();
    var of_request = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer of_request.deinit();
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = &of_model;
    lm.config = null;
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    const params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1 };
    const plain = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer plain.deinit();
    try testing.expectEqual(&of_model, plain.prefix_cache.?);
    var with_own = params;
    with_own.prefix_cache = &of_request;
    const own = try Slot.init(testing.allocator, testing.io, &cfg, with_own, .dense);
    defer own.deinit();
    try testing.expectEqual(&of_request, own.prefix_cache.?);
    lm.prefix_cache = null;
    const none = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer none.deinit();
    try testing.expect(none.prefix_cache == null);
}

test "shared-KV log ring dedupes and evicts its oldest" {
    const testing = std.testing;
    var st: SharedKvLogState = .{};
    try testing.expect(ringInsert(&st, 1));
    try testing.expect(!ringInsert(&st, 1));
    for (2..10) |id| try testing.expect(ringInsert(&st, id));
    // Re-logging id 1 evicts id 2; id 10 evicts id 3; id 2 evicts id 4; id 9 stays retained.
    try testing.expect(ringInsert(&st, 1));
    try testing.expect(ringInsert(&st, 10));
    try testing.expect(ringInsert(&st, 2));
    try testing.expect(!ringInsert(&st, 9));
}

test "an adapter request keys its own cache namespace; prompt_logprobs still skips" {
    const testing = std.testing;
    const prev = env.override(.MLX_SERVE_ADAPTER_SHARED_KV, "0");
    defer prev.restore();
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var lm: model_registry_mod.LoadedModel = .{
        .allocator = testing.allocator,
        .id = "test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = &cache,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    const base: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1 };
    const plain = try Slot.init(testing.allocator, testing.io, &cfg, base, .dense);
    defer plain.deinit();
    try testing.expect(!plain.skip_prefix_cache);
    var adapter_params = base;
    adapter_params.adapter_id = 7;
    const adapter = try Slot.init(testing.allocator, testing.io, &cfg, adapter_params, .dense);
    defer adapter.deinit();
    try testing.expect(!adapter.skip_prefix_cache);
    try testing.expectEqual(lora.mixAdapterEpoch(7, lora.adapterCacheEpoch(7)), adapter.adapterNamespace());
    adapter_params.prompt_logprobs = true;
    const both = try Slot.init(testing.allocator, testing.io, &cfg, adapter_params, .dense);
    defer both.deinit();
    try testing.expect(both.skip_prefix_cache);
    // The arm is captured at init: flipping the env later does not change this slot.
    const on = env.override(.MLX_SERVE_ADAPTER_SHARED_KV, "1");
    defer on.restore();
    try testing.expectEqual(lora.mixAdapterEpoch(7, lora.adapterCacheEpoch(7)), adapter.adapterNamespace());
    // prompt_logprobs still isolates a slot built under the shared arm.
    const both_on = try Slot.init(testing.allocator, testing.io, &cfg, adapter_params, .dense);
    defer both_on.deinit();
    try testing.expect(both_on.skip_prefix_cache);
    try testing.expectEqual(lora.adapterCacheEpoch(0), both_on.adapterNamespace());
}

test "the opt-in shared-KV arm puts an adapter in the base namespace" {
    const testing = std.testing;
    const prev = env.override(.MLX_SERVE_ADAPTER_SHARED_KV, "1");
    defer prev.restore();
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var lm: model_registry_mod.LoadedModel = .{
        .allocator = testing.allocator,
        .id = "test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = &cache,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    const params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = 7 };
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    try testing.expect(!slot.skip_prefix_cache);
    try testing.expectEqual(lora.adapterCacheEpoch(0), slot.adapterNamespace());
    // Captured at init: flipping the env off later does not change this slot.
    const off = env.override(.MLX_SERVE_ADAPTER_SHARED_KV, "0");
    defer off.restore();
    try testing.expectEqual(lora.adapterCacheEpoch(0), slot.adapterNamespace());
}

test "reuse-stale: the adapter slot reads and commits the base namespace" {
    const testing = std.testing;
    const prev = env.override(.MLX_SERVE_ADAPTER_SHARED_KV, "0");
    defer prev.restore();
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var lm: model_registry_mod.LoadedModel = .{
        .allocator = testing.allocator,
        .id = "test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = &cache,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = 7 };
    const normal = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer normal.deinit();
    try testing.expect(normal.adapterNamespace() != lora.adapterCacheEpoch(0));
    params.kv_reuse_stale_request = true;
    const stale = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer stale.deinit();
    try testing.expect(stale.adapter_reuse_stale);
    try testing.expectEqual(lora.adapterCacheEpoch(0), stale.adapterNamespace());
}

test "a +glp request keys its own prefix-cache variant and asks its forwards to steer; a plain one does neither" {
    const testing = std.testing;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = null;
    lm.config = null;
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1 };
    const plain = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer plain.deinit();
    params.glp = true;
    const steered = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer steered.deinit();
    try testing.expect(!plain.ctx.glp and plain.cache_variant == 0);
    try testing.expect(steered.ctx.glp and steered.cache_variant != 0);
}

test "ablation, adapter, GLP and the base sentinel key their variants apart or together as designed" {
    const testing = std.testing;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = null;
    lm.path = "";
    // The stub reads no config: the slot's reuse-stale setting read must see null, not undefined memory.
    lm.config = null;
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    const dir = [_]f32{ 1, 0 };
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1 };
    const base = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer base.deinit();
    params.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    const abl = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer abl.deinit();
    params.ablation = null;
    params.adapter_id = 7;
    const ad = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer ad.deinit();
    params.adapter_id = 8;
    const ad8 = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer ad8.deinit();
    params.adapter_id = 7;
    params.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    const both = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer both.deinit();
    params.ablation = .{ .direction = &dir, .strength = 0.7, .key = 8 };
    const abl2 = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer abl2.deinit();
    params.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    params.adapter_id = lora.FORCE_BASE_ID;
    const forced = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer forced.deinit();
    params.adapter_id = 0;
    const zero_ad = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer zero_ad.deinit();
    params.ablation = null;
    params.adapter_id = 7;
    params.glp = true;
    const glp_ad = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer glp_ad.deinit();
    params.adapter_id = 0;
    params.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    const glp_abl = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer glp_abl.deinit();
    params.adapter_id = 7;
    const all3 = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer all3.deinit();
    params.glp = false;
    params.adapter_id = 7;
    params.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    const again = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer again.deinit();
    try testing.expectEqual(@as(u64, 0), base.cache_variant);
    try testing.expect(abl.cache_variant != 0 and ad.cache_variant != 0 and both.cache_variant != 0);
    try testing.expect(both.cache_variant != abl.cache_variant);
    try testing.expect(both.cache_variant != ad.cache_variant);
    try testing.expect(abl.cache_variant != ad.cache_variant);
    try testing.expect(ad.cache_variant != ad8.cache_variant);
    try testing.expect(abl.cache_variant != abl2.cache_variant);
    try testing.expectEqual(abl.cache_variant, forced.cache_variant);
    try testing.expectEqual(abl.cache_variant, zero_ad.cache_variant);
    try testing.expect(glp_ad.cache_variant != ad.cache_variant);
    try testing.expect(glp_abl.cache_variant != abl.cache_variant);
    try testing.expect(glp_abl.cache_variant != glp_ad.cache_variant);
    try testing.expect(all3.cache_variant != glp_ad.cache_variant);
    try testing.expect(all3.cache_variant != both.cache_variant);
    // The same request keys the same variant.
    try testing.expectEqual(both.cache_variant, again.cache_variant);
    // Shared-namespace requests use the base variant key: adapter identity excluded, ablation/GLP retained.
    params.cache_shared = true;
    params.glp = false;
    params.adapter_id = 7;
    params.ablation = null;
    const shared_ad = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer shared_ad.deinit();
    try testing.expectEqual(@as(u64, 0), shared_ad.cache_variant);
    params.adapter_id = 0;
    params.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    const shared_abl = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer shared_abl.deinit();
    try testing.expectEqual(abl.cache_variant, shared_abl.cache_variant);
    params.adapter_id = 7;
    const shared_both = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer shared_both.deinit();
    try testing.expectEqual(abl.cache_variant, shared_both.cache_variant);
    try testing.expect(shared_both.cache_variant != both.cache_variant);
}

test "explicit base sentinel keys the base cache variant and skips launch-head defaults" {
    const testing = std.testing;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = null;
    lm.path = "";
    // The stub reads no config: the slot's reuse-stale setting read must see null, not undefined memory.
    lm.config = null;
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    const params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = lora.FORCE_BASE_ID };
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    try testing.expectEqual(lora.FORCE_BASE_ID, slot.ctx.adapter_id);
    try testing.expectEqual(@as(u64, 0), slot.cache_variant);
}

test "isAdapterRequest: an ablation or GLP variant is never an adapter request" {
    const testing = std.testing;
    var slot: Slot = undefined;
    var moe_seq: usize = 0;
    slot.ctx = .{ .cache = &slot.cache, .moe_seq_offset = &moe_seq, .ssm_entries = &.{}, .capture_hidden = null, .vision_embeddings = null };
    slot.ctx.adapter_id = 7;
    try testing.expect(slot.isAdapterRequest());
    slot.ctx.adapter_id = 0;
    try testing.expect(!slot.isAdapterRequest());
    slot.ctx.adapter_id = lora.FORCE_BASE_ID;
    try testing.expect(!slot.isAdapterRequest());
    slot.ctx.adapter_id = 7;
    const dir = [_]f32{ 1, 0 };
    slot.ctx.ablation = .{ .direction = &dir, .strength = 0.5, .key = 7 };
    try testing.expect(!slot.isAdapterRequest());
    slot.ctx.ablation = null;
    slot.ctx.glp = true;
    try testing.expect(!slot.isAdapterRequest());
}

test "reuse-stale: a model-scoped setting rebuilds on a hybrid model; a header is refused by name" {
    const testing = std.testing;
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    cfg.full_attention_interval = 4; // needsSsmEntries -> hybrid slots
    cfg.kv_reuse_stale_override = true;
    var lm: model_registry_mod.LoadedModel = .{
        .allocator = testing.allocator,
        .id = "test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = &cfg,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = &cache,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = 7 };
    const fallback = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer fallback.deinit();
    try testing.expect(!fallback.adapter_reuse_stale);
    params.kv_reuse_stale_request = true;
    try testing.expectError(error.KvReuseStaleHybrid, Slot.init(testing.allocator, testing.io, &cfg, params, .dense));
    // The hybrid refusal applies to an explicit request policy even with no adapter selected.
    var base = params;
    base.adapter_id = 0;
    base.kv_reuse_stale_request = null;
    const base_fallback = try Slot.init(testing.allocator, testing.io, &cfg, base, .dense);
    defer base_fallback.deinit();
    try testing.expect(!base_fallback.adapter_reuse_stale);
    base.kv_reuse_stale_request = true;
    try testing.expectError(error.KvReuseStaleHybrid, Slot.init(testing.allocator, testing.io, &cfg, base, .dense));
}

test "slot: a request adapter keeps MTP armed" {
    const testing = std.testing;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = null;
    lm.config = null;
    lm.path = "";
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    const params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = 7, .enable_mtp = true };
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    try testing.expect(slot.enable_mtp);
}

test "slot: request cache policy beats env and model defaults, and base-namespace slots follow a later base bump" {
    const testing = std.testing;
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = &cache;
    lm.config = &cfg;
    lm.path = "";
    const shared_on = env.override(.MLX_SERVE_ADAPTER_SHARED_KV, "1");
    defer shared_on.restore();
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = 7 };
    params.cache_shared = false;
    const isolated = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer isolated.deinit();
    try testing.expect(!isolated.adapter_shared_kv);
    try testing.expectEqual(lora.mixAdapterEpoch(7, lora.adapterCacheEpoch(7)), isolated.adapterNamespace());
    try testing.expect(isolated.cache_variant != 0);
    const base_first = lora.adapterCacheEpoch(0);
    params.cache_shared = true;
    const shared = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer shared.deinit();
    try testing.expect(shared.adapter_shared_kv);
    try testing.expectEqual(base_first, shared.adapterNamespace());
    try testing.expectEqual(@as(u64, 0), shared.cache_variant);
    lora.evictAdapterEpoch(7);
    try testing.expectEqual(base_first + 1, lora.adapterCacheEpoch(0));
    // A base-namespace slot resolves the current base epoch, so a bump invalidates it too.
    try testing.expectEqual(base_first + 1, shared.adapterNamespace());
    cfg.kv_reuse_stale_override = true;
    params.cache_shared = false;
    params.kv_reuse_stale_request = false;
    const opted_out = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer opted_out.deinit();
    try testing.expect(!opted_out.adapter_reuse_stale);
    params.kv_reuse_stale_request = null;
    const defaulted = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer defaulted.deinit();
    try testing.expect(defaulted.adapter_reuse_stale);
}




test "slot: no prefix cache means no shared/reuse mark" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const weights = try std.fmt.allocPrint(testing.allocator, "{s}/attn.safetensors", .{dir});
    defer testing.allocator.free(weights);
    const tensor = [_]lora.TestTensor{.{ .key = "q_proj.lora_A.weight", .vals = &.{ 1, 2 }, .shape = &.{ 1, 2 } }};
    try lora.writeTestAdapter(testing.allocator, weights, &tensor);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"q_proj\"]}" });
    const id = try lora.registerRuntimeAdapter(weights, null, 0, weights);
    defer lora.releaseRuntimeRegistration(id);
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = null;
    lm.config = &cfg;
    lm.path = "";
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = id, .cache_shared = true };
    params.kv_reuse_stale_request = false;
    const base = lora.adapterCacheEpoch(0);
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    lora.evictAdapterEpoch(id);
    try testing.expectEqual(base, lora.adapterCacheEpoch(0));
}


test "slot: base-namespace slots follow a later base bump" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const weights = try std.fmt.allocPrint(testing.allocator, "{s}/attn.safetensors", .{dir});
    defer testing.allocator.free(weights);
    const tensor = [_]lora.TestTensor{.{ .key = "q_proj.lora_A.weight", .vals = &.{ 1, 2 }, .shape = &.{ 1, 2 } }};
    try lora.writeTestAdapter(testing.allocator, weights, &tensor);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"q_proj\"]}" });
    const id = try lora.registerRuntimeAdapter(weights, null, 0, weights);
    defer lora.releaseRuntimeRegistration(id);
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = &cache;
    lm.config = &cfg;
    lm.path = "";
    const captured = lora.adapterCacheEpoch(0);
    const params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = id, .cache_shared = true };
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    lora.bumpSharedAdapterEpoch();
    try testing.expectEqual(captured + 1, slot.adapterNamespace());
    lora.evictAdapterEpoch(id);
}
test "slot: shared+ablation request does not mark the base namespace" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const weights = try std.fmt.allocPrint(testing.allocator, "{s}/attn.safetensors", .{dir});
    defer testing.allocator.free(weights);
    const tensor = [_]lora.TestTensor{.{ .key = "q_proj.lora_A.weight", .vals = &.{ 1, 2 }, .shape = &.{ 1, 2 } }};
    try lora.writeTestAdapter(testing.allocator, weights, &tensor);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"q_proj\"]}" });
    const id = try lora.registerRuntimeAdapter(weights, null, 0, weights);
    defer lora.releaseRuntimeRegistration(id);
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = &cache;
    lm.config = &cfg;
    lm.path = "";
    const dir_f = [_]f32{ 1, 0, 0, 0 };
    const params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = id, .cache_shared = true, .ablation = .{ .direction = &dir_f, .strength = 0.5, .key = 7 } };
    const base = lora.adapterCacheEpoch(0);
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    lora.evictAdapterEpoch(id);
    try testing.expectEqual(base, lora.adapterCacheEpoch(0));
}
test "slot: shared-namespace mark applies with prompt_logprobs/glp active" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const weights = try std.fmt.allocPrint(testing.allocator, "{s}/attn.safetensors", .{dir});
    defer testing.allocator.free(weights);
    const tensor = [_]lora.TestTensor{.{ .key = "q_proj.lora_A.weight", .vals = &.{ 1, 2 }, .shape = &.{ 1, 2 } }};
    try lora.writeTestAdapter(testing.allocator, weights, &tensor);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"q_proj\"]}" });
    const id = try lora.registerRuntimeAdapter(weights, null, 0, weights);
    defer lora.releaseRuntimeRegistration(id);
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = &cache;
    lm.config = &cfg;
    lm.path = "";
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = id, .cache_shared = true };
    params.prompt_logprobs = true;
    const base = lora.adapterCacheEpoch(0);
    const slot = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer slot.deinit();
    lora.evictAdapterEpoch(id);
    try testing.expectEqual(base + 1, lora.adapterCacheEpoch(0));
}

test "slot: KV-neutral adapter stays on base namespace/variant and never bumps the base epoch" {
    const testing = std.testing;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const weights = try std.fmt.allocPrint(testing.allocator, "{s}/lm_head.safetensors", .{dir});
    defer testing.allocator.free(weights);
    const head = [_]lora.TestTensor{.{ .key = "lm_head.lora_A.weight", .vals = &.{ 1, 2 }, .shape = &.{ 1, 2 } }};
    try lora.writeTestAdapter(testing.allocator, weights, &head);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"lm_head\"]}" });
    const id = try lora.registerRuntimeAdapter(weights, null, 0, weights);
    defer lora.releaseRuntimeRegistration(id);
    var cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 1);
    defer cache.deinit();
    var cfg: ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.engine = null;
    lm.transformer = null;
    lm.prefix_cache = &cache;
    lm.config = &cfg;
    lm.path = "";
    const base_first = lora.adapterCacheEpoch(0);
    var params: SubmitParams = .{ .model = &lm, .prompt_ids = &.{ 5, 6, 7 }, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1, .adapter_id = id };
    const isolated = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer isolated.deinit();
    try testing.expect(!isolated.adapter_shared_kv);
    try testing.expectEqual(base_first, isolated.adapterNamespace());
    try testing.expectEqual(@as(u64, 0), isolated.cache_variant);
    params.kv_reuse_stale_request = true;
    const reused = try Slot.init(testing.allocator, testing.io, &cfg, params, .dense);
    defer reused.deinit();
    try testing.expect(reused.adapter_reuse_stale);
    try testing.expectEqual(base_first, reused.adapterNamespace());
    lora.evictAdapterEpoch(id);
    try testing.expectEqual(base_first, lora.adapterCacheEpoch(0));
}
