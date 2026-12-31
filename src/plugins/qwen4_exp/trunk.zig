//! The qwen4_exp trunk module: the loaded weights (layers with their hyper-connection and PLE blocks, the final
//! mixer, the MTP head), the n-gram state, and the per-model caches its forward keeps (QSA block constants and pooled
//! rope, the compiled closures, quant params, decode requant copies, angle rows, the persistent batched GDN group).
//! Its methods are the family's forward (`forward.zig`, `mtp.zig`, `ple.zig`, `hc.zig`, `qsa/`) and the trunk ops
//! (`trunk/`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const env = @import("../../env.zig");
const model = @import("../../sdk/config/model.zig");
const qwen4_mod = @import("qwen4_exp.zig");
const mtp = @import("mtp.zig");
const distributed_mod = @import("../../engines/mlx/cluster/distributed.zig");
const abi = @import("../../abi/plugin.zig");
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const MoeLayerWeights = @import("../../engines/mlx/layer_weights.zig").MoeLayerWeights;
const PersistentSsmGroup = @import("../../engines/mlx/ssm/group.zig").PersistentSsmGroup;
const VerifyLaps = @import("../../engines/mlx/batched/row_axis_verify.zig").VerifyLaps;
const HcWeights = @import("weights.zig").HcWeights;
const QsaPooledRope = @import("qsa/pooled.zig").QsaPooledRope;
const QsaBlockConsts = @import("qsa/pooled.zig").QsaBlockConsts;
const BitsCache = @import("../../sdk/quant/params.zig").BitsCache;
const QuantParams = @import("../../sdk/quant/params.zig").QuantParams;
const AttnDqCopy = @import("../../sdk/blocks/attention/decode_attn_quant.zig").AttnDqCopy;
const QkAngleSlot = @import("../../sdk/blocks/rope/qk_norm_rope.zig").QkAngleSlot;
const DtypeCastCache = @import("../../mlx/dtype.zig").DtypeCastCache;
const lane_qmm = @import("../../sdk/blocks/qmm/lane_qmm.zig");
const lora = @import("../../sdk/weights/lora.zig");
const Outside = @import("outside.zig").Outside;
const outside_quant = @import("../../sdk/quant/outside.zig");
const moe_block = @import("../../sdk/bases/blocks/moe.zig");
const MoeMlpWeights = @import("../../sdk/blocks/moe/weights.zig").MoeMlpWeights;
const routed_weights = @import("../../sdk/weights/routed.zig");
const streamed_weights = @import("../../sdk/weights/streamed.zig");

/// One adapter's LoRA refs for one layer: attention and the shared expert, null when the adapter names none.
pub const LayerLora = struct {
    q: ?lora.Ref = null,
    k: ?lora.Ref = null,
    v: ?lora.Ref = null,
    o: ?lora.Ref = null,
    shared_gate: ?lora.Ref = null,
    shared_up: ?lora.Ref = null,
    shared_down: ?lora.Ref = null,
    /// Stacked routed-expert refs in gather_mm orientation: `at` is [E, in, r], `bt` is [E, r, out].
    /// The fused gate_up delta: rows 0..half add to the gate, rows half..end to up.
    experts_gate_up: ?lora.Ref = null,
    experts_down: ?lora.Ref = null,
    /// Hybrid layers' linear-attention projections (GDN): the fused qkvz/ba deltas are concatenated at
    /// forward time from the qkv/z and a/b parts.
    lin_qkv: ?lora.Ref = null,
    lin_z: ?lora.Ref = null,
    lin_out: ?lora.Ref = null,
    lin_a: ?lora.Ref = null,
    lin_b: ?lora.Ref = null,
};

/// A requantized projection (packed weight, scales, biases) a folded adapter serves in place of the base's.
pub const QuantTriple = struct {
    w: mlx.mlx_array,
    s: mlx.mlx_array,
    b: mlx.mlx_array,
    /// A triple the trunk's fold cache owns: a deduplicated fold is referenced, never freed by its adapter.
    owned: bool = true,

    pub fn deinit(self: *QuantTriple) void {
        if (!self.owned) return;
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.s);
        _ = mlx.mlx_array_free(self.b);
    }
};

pub fn quantTripleBytes(t: QuantTriple) u64 {
    return @as(u64, mlx.mlx_array_size(t.w)) * @as(u64, mlx.mlx_array_itemsize(t.w)) +
        @as(u64, mlx.mlx_array_size(t.s)) * @as(u64, mlx.mlx_array_itemsize(t.s)) +
        @as(u64, mlx.mlx_array_size(t.b)) * @as(u64, mlx.mlx_array_itemsize(t.b));
}

/// A folded adapter's merged shared-expert projections, keyed by the layer's MoE weights.
pub const SharedFold = struct {
    gate: ?QuantTriple = null,
    up: ?QuantTriple = null,
    down: ?QuantTriple = null,
    /// The joined gate|up weight, so the fused shared GEMM re-enables once both parts are folded.
    gu: ?QuantTriple = null,

    pub fn deinit(self: *SharedFold) void {
        inline for (.{ "gate", "up", "down", "gu" }) |field| if (@field(self, field)) |*t| t.deinit();
    }
};

/// One folded adapter's merged attention projections, per layer; null where the adapter names none.
pub const Folded = struct {
    q: ?QuantTriple = null,
    k: ?QuantTriple = null,
    v: ?QuantTriple = null,
    o: ?QuantTriple = null,
    /// A hybrid layer's output projection; the fused qkv|z|a|b triple stays unfused.
    lin_out: ?QuantTriple = null,
    /// The joined q|k|v weight, so the fused attention GEMM re-enables once all three parts are folded.
    qkv: ?QuantTriple = null,

    pub fn deinit(self: *Folded) void {
        inline for (.{ "q", "k", "v", "o", "lin_out", "qkv" }) |field| if (@field(self, field)) |*t| t.deinit();
    }
};

/// How many runtime adapter sets stay resident at once, beside the pinned launch set.
pub const MAX_LOADED_ADAPTERS: usize = 8;
/// Resident bytes of idle runtime adapter sets: small adapters fit more, expert-heavy ones fewer.
pub const MAX_ADAPTER_BYTES: u64 = 8 << 30;

/// One loaded adapter on a trunk: its launch file (when it came from `--lora`), per-layer refs, the MoE refs keyed
/// by each layer's weights, and the split-B views the attach created.
pub const AdapterSet = struct {
    id: u64,
    last_use: u64 = 0,
    /// The launch adapter is never evicted (it has no runtime registry entry to reload from).
    pinned: bool = false,
    attach: ?lora.LaunchAttach = null,
    /// An output-projection delta when the adapter names `lm_head` (`lora.textRef`).
    lm_head: lora.Ref = lora.no_ref,
    refs: []LayerLora = &.{},
    by_mw: std.AutoHashMapUnmanaged(*const MoeMlpWeights, LayerLora) = .empty,
    owned: std.ArrayList(mlx.mlx_array) = .empty,
    /// Measured resident bytes of this set (file tensors, owned transposes, lm_head refs), refreshed at attach.
    bytes: u64 = 0,
    /// Prompt-forward spans this adapter served, the traffic detector's input: a hot adapter keeps its variant, a cold one evicts.
    uses: u64 = 0,
    /// The fold was refused once (ternary/dense base or a fold error): never retried on every activation.
    fold_refused: bool = false,
    /// Forward spans since the last traffic report: the windowed rate the log prints, reset at each report.
    window_uses: u64 = 0,
    /// Merged attention projections when `MLX_SERVE_ADAPTER_FOLD` merged them on hot activation; null = unfolded.
    folded: ?[]Folded = null,
    /// Merged shared-expert projections, keyed by the layer's MoE weights (a streamed pack stacks a copy).
    folded_shared: std.AutoHashMapUnmanaged(*const MoeMlpWeights, SharedFold) = .empty,
    /// The fold consumed shared-expert refs: the per-row path has no folded shared lookup, so this set stays out of
    /// mixed-adapter ticks (its refs are null after the fold).
    folded_shared_consumed: bool = false,

    pub fn measureBytes(self: *const AdapterSet) u64 {
        var total: u64 = 0;
        if (self.attach) |*at| {
            for (at.ad.file.entries) |e| total += arrayBytes(e.at) + arrayBytes(e.bt);
        }
        if (self.lm_head.at.ctx != null) total += arrayBytes(self.lm_head.at) + arrayBytes(self.lm_head.bt);
        for (self.owned.items) |a| total += arrayBytes(a);
        if (self.folded) |folded| for (folded) |row| {
            inline for (.{ "q", "k", "v", "o", "lin_out", "qkv" }) |field| {
                if (@field(row, field)) |t| {
                    if (t.owned) total += quantTripleBytes(t);
                }
            }
        };
        var shared_it = self.folded_shared.valueIterator();
        while (shared_it.next()) |f| {
            inline for (.{ "gate", "up", "down", "gu" }) |field| {
                if (@field(f, field)) |t| {
                    if (t.owned) total += quantTripleBytes(t);
                }
            }
        }
        return total;
    }

    fn arrayBytes(a: mlx.mlx_array) u64 {
        return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
    }

    pub fn deinit(self: *AdapterSet, allocator: std.mem.Allocator) void {
        if (self.lm_head.at.ctx != null) _ = mlx.mlx_array_free(self.lm_head.at);
        if (self.lm_head.bt.ctx != null) _ = mlx.mlx_array_free(self.lm_head.bt);
        if (self.attach) |*at| at.deinit();
        if (self.refs.len > 0) allocator.free(self.refs);
        if (self.folded) |folded| {
            for (folded) |*row| row.deinit();
            allocator.free(folded);
        }
        var shared_it = self.folded_shared.valueIterator();
        while (shared_it.next()) |f| f.deinit();
        self.folded_shared.deinit(allocator);
        self.by_mw.deinit(allocator);
        for (self.owned.items) |a| _ = mlx.mlx_array_free(a);
        self.owned.deinit(allocator);
    }
};
const Ablation = @import("ablate.zig").Ablation;

pub const Trunk = struct {
    /// Borrowed: its owner (the plugin's model, or the engine's legacy shell) frees it after the trunk.
    config: model.ModelConfig,
    s: mlx.mlx_stream,
    allocator: std.mem.Allocator,

    emb_w: mlx.mlx_array,
    emb_s: mlx.mlx_array,
    emb_b: mlx.mlx_array,
    lm_head_w: mlx.mlx_array,
    lm_head_s: mlx.mlx_array,
    lm_head_b: mlx.mlx_array,
    /// The active adapter's output-projection delta (or the launch adapter's default when none is active),
    /// applied at every head site so decode, joined verify and the MTP draft read the same adjusted logits.
    lm_head_lora: lora.Ref = lora.no_ref,
    /// The launch adapter's lm_head ref, kept as the default head delta (base chat included) when no
    /// request adapter is active.
    launch_lm_head: lora.Ref = lora.no_ref,
    /// A ternary 2-bit pack: its projections read the 2-bit kernels (`trunk/linear.zig` `qmatmul`).
    ternary_2bit: bool = false,
    moe_layers: []MoeLayerWeights,
    /// Arrays the loader built (transposed bf16, folded hyper-connection weights): freed with the trunk.
    moe_owned_bf16: []mlx.mlx_array = &.{},
    /// Request-level adapters by request id (`Forward.adapter_id`); 0 is the base trunk.
    adapters: std.AutoHashMapUnmanaged(u64, *AdapterSet) = .empty,
    /// Cached runtime-set bytes (launch set already counted in the load measure): host-thread safe.
    live_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// The launch adapter's set id: pinned and never counted toward the runtime cap.
    launch_id: u64 = 0,
    /// The adapter the current forward applies (set by `activateAdapter`).
    active_adapter: ?*AdapterSet = null,
    /// A batched forward's per-row adapter ids (`Forward.adapter_ids`), rows grouped by id; empty = one adapter.
    row_adapter_ids: []const u64 = &.{},
    /// A per-row delta's parts stay alive until the forward ends: the concatenated result is lazy over them, so
    /// freeing them at the helper's exit would leave a dangling graph.
    row_delta_parts: std.ArrayList(mlx.mlx_array) = .empty,
    /// Loads an adapter on demand (the plugin sets it); null refuses nonzero ids.
    adapter_loader: ?*const fn (*Trunk, u64) anyerror!void = null,
    adapter_clock: u64 = 0,

    /// The final hyper-connection read, in place of `model.norm`.
    qwen4_mixer: HcWeights,
    /// The n-gram hash and the mmapped table (plus its GPU arm).
    qwen4: ?*qwen4_mod.Qwen4State = null,
    /// The in-checkpoint MTP layer; null without one (or on a pipeline rank).
    qwen4_mtp: ?mtp.Qwen4Mtp = null,
    /// Whose per-request state the head holds (`qwen4MtpActivate`).
    qwen4_mtp_owner: ?*mtp.Qwen4MtpState = null,

    /// `[hidden]` ones for the weight-less RMS norms; 1.0 (bf16) for the dispatch probe; `rms_norm_eps` as f32.
    ones_hidden: mlx.mlx_array,
    one: mlx.mlx_array,
    rms_eps_arr: mlx.mlx_array,
    /// YaRN: the rope denominators, the mscale vector, the host inverse frequencies; null on an unscaled rope.
    rope_freqs_yarn: ?mlx.mlx_array = null,
    yarn_mscale: ?mlx.mlx_array = null,
    yarn_inv_freq: ?[]const f64 = null,
    yarn_mscale_cast: DtypeCastCache = .{},

    /// Run the residual streams in f32 (the fixture oracle's tighter bar).
    qwen4_stream_f32: bool = false,
    /// The launch's GLP vector, steered out of each layer's post-layer stream (`glp.zig`); null = none armed.
    glp: ?@import("glp.zig").Glp = null,
    /// The forward running now is a `+glp` request's (`abi.Forward.steered`): only then does `glp` steer.
    glp_on: bool = false,
    qsa_consts: QsaBlockConsts = .{},
    qsa_pooled_rope: QsaPooledRope = .{},
    /// Bumped by every forward entry that can reach QSA; keys the per-forward QSA scratch.
    fwd_gen: u64 = 0,
    /// Test meter: how many times `qsaScoreBank` built or extended its transposed operand.
    qsa_score_bank_builds: usize = 0,
    /// Pipeline rank 0: the worker holding the later layers.
    dist_peer: ?*distributed_mod.Peer = null,
    /// Tensor split, every rank: the group's sum of each MoE layer's partial, taken in the graph (`moeTensorParallel`).
    tp: ?abi.DistOps = null,

    compiled_moe_routing: ?mlx.mlx_closure = null,
    compiled_gdn_gate: ?mlx.mlx_closure = null,
    /// The hyper-connection elementwise tails, one kernel each: silu(down), mean(sigma(up)*normed), 2sigma(inject),
    /// stream + out*inj.
    compiled_hc_silu: ?mlx.mlx_closure = null,
    compiled_hc_mix: ?mlx.mlx_closure = null,
    compiled_hc_inj: ?mlx.mlx_closure = null,
    compiled_hc_write: ?mlx.mlx_closure = null,
    compiled_ple_gvn: ?mlx.mlx_closure = null,
    compiled_ple_tail: ?mlx.mlx_closure = null,
    compiled_moe_shared_tail: ?mlx.mlx_closure = null,
    gdn_ones_w: ?mlx.mlx_array = null,
    gdn_q_scale: ?mlx.mlx_array = null,
    gdn_k_scale: ?mlx.mlx_array = null,
    gdn_eps: ?mlx.mlx_array = null,
    /// A verify forward in flight: the recurrent layers keep each row's state for the partial-accept rollback.
    spec_capture_ssm: bool = false,
    /// Borrowed `[B]` int32 rollback index for the current batched forward when the previous
    /// verify round deferred its GDN `ssm_state` rollback into the next recurrence read.
    deferred_rollback_idx: mlx.mlx_array = .{ .ctx = null },
    /// Borrowed `[B]` int32 map from active batch row to persistent `ssm_group` row (`0..cap-1`)
    /// when tombstoned rows are retained in place to avoid tail-shrink Metal buffer-pool misses.
    ssm_row_map: mlx.mlx_array = .{ .ctx = null },
    ssm_state_cap: c_int = 0,
    solo_decode: bool = false,
    /// The forward in flight's directional ablation (`Forward.ablation`), set by the plugin around it; borrowed.
    ablation: ?*const Ablation = null,
    bits_cache: BitsCache = .{},
    /// Decode-only int8/nvfp4 copies of dense attention projections, by the weight's pointer (null = ineligible).
    attn_dq: std.AutoHashMapUnmanaged(usize, ?AttnDqCopy) = .empty,
    w8a8: @import("w8a8.zig").Bank = .{},
    qk_angle_cache: [2]QkAngleSlot = .{ .{}, .{} },
    /// Per-forward cached batched RoPE angles for `fusedQkNormRope256Batched` (keyed by `fwd_gen`).
    batched_qk_angles: struct {
        arr: mlx.mlx_array = .{ .ctx = null },
        fwd_gen: u64 = 0,
        offsets_ctx: ?*anyopaque = null,
        family: usize = 0,
        batch: c_int = 0,
        rows: c_int = 0,
        rd: c_int = 0,
        mscale: f32 = 0,
    } = .{},
    /// The round-cost tracer's per-forward arm bits.
    cost_trace_active: bool = false,
    cost_attention: u8 = 0,
    cost_moe: u8 = 0,
    cost_kernel_compiled: bool = false,
    verify_laps: VerifyLaps = .{},
    /// The joined `[1, sum(rows), V]` logits of the last grouped verify whose head ran once (released by the next).
    verify_joined_logits: mlx.mlx_array = .{ .ctx = null },
    /// Layer stride for the decode async-eval ladder (0 = off) and the batched tick's.
    decode_async_ladder: u32 = 0,
    decode_async_ladder_qwen4: u32 = @import("forward.zig").QWEN4_DECODE_ASYNC_LADDER_DEFAULT,
    ssm_group: PersistentSsmGroup = .{},
    /// Test seams (no env): `false` runs the per-tick merge/split and the per-slot KV append.
    persistent_group_state_override: ?bool = null,
    batched_kv_append_override: ?bool = null,
    /// The MTP cost profile's trunk fingerprints (homogeneous affine-4/gs-64; the oQ4e mixed layout).
    mtp_uniform_affine_trunk: bool = false,
    mtp_oqe_affine_trunk: bool = false,
    /// The outside quant plugin claiming the pack: the linears and routed banks it runs (null: none claims it).
    outside: ?*Outside = null,
    /// Routed MoE layers bound to `stream_experts`, indexed by trunk layer (`mw.streamed_layer`); empty when resident.
    streamed_moes: []?moe_block.Moe.Weights = &.{},
    /// Streamed expert source handle for settling slot pins at forward / multi-slot boundaries; null when resident.
    streamed_routed: ?routed_weights.Routed = null,

    pub var qwen4_trace: ?*mtp.Qwen4Trace = null;
    pub var qsa_engaged_logged: bool = false;

    // attention.zig
    pub const qwen4AttnProjected = @import("attention.zig").qwen4AttnProjected;
    pub const qwen4AttnWith = @import("attention.zig").qwen4AttnWith;
    // forward.zig
    pub const forwardQwen4Stream = @import("forward.zig").forwardQwen4Stream;
    pub const forwardQwen4VerifyRows = @import("forward.zig").forwardQwen4VerifyRows;
    pub const forwardQwen4PrefillRows = @import("forward.zig").forwardQwen4PrefillRows;
    pub const forwardQwen4With = @import("forward.zig").forwardQwen4With;
    pub const QWEN4_DECODE_ASYNC_LADDER_DEFAULT = @import("forward.zig").QWEN4_DECODE_ASYNC_LADDER_DEFAULT;
    pub const qwen4VerifyRowsEligible = @import("forward.zig").qwen4VerifyRowsEligible;
    // hc.zig
    pub const addVerifyPle = @import("hc.zig").addVerifyPle;
    pub const compileQwen4Hc = @import("hc.zig").compileQwen4Hc;
    pub const hcFlush = @import("hc.zig").hcFlush;
    pub const hcGroupNorm = @import("hc.zig").hcGroupNorm;
    pub const hcInjCallback = @import("hc.zig").hcInjCallback;
    pub const hcMixCallback = @import("hc.zig").hcMixCallback;
    pub const hcRead = @import("hc.zig").hcRead;
    pub const HcRead = @import("hc.zig").HcRead;
    pub const hcReadFusedFor = @import("hc.zig").hcReadFusedFor;
    pub const hcReadNormed = @import("hc.zig").hcReadNormed;
    pub const hcReadPending = @import("hc.zig").hcReadPending;
    pub const hcReadStandin = @import("hc.zig").hcReadStandin;
    pub const hcReadVerifyRows = @import("hc.zig").hcReadVerifyRows;
    pub const hcSiluCallback = @import("hc.zig").hcSiluCallback;
    pub const hcWrite = @import("hc.zig").hcWrite;
    pub const hcWriteCallback = @import("hc.zig").hcWriteCallback;
    pub const hcWriteAblated = @import("hc.zig").hcWriteAblated;
    pub const hcWriteOrDefer = @import("hc.zig").hcWriteOrDefer;
    // mtp.zig
    pub const HeadPlace = @import("mtp.zig").HeadPlace;
    pub const loadQwen4Mtp = @import("mtp.zig").loadQwen4Mtp;
    pub const mtpHeadForceBatched = @import("mtp.zig").mtpHeadForceBatched;
    pub const mtpMoeRows = @import("mtp.zig").mtpMoeRows;
    pub const qwen4BuildDraftRerank = @import("mtp.zig").qwen4BuildDraftRerank;
    pub const qwen4DraftRerankReady = @import("mtp.zig").qwen4DraftRerankReady;
    pub const qwen4DraftSelect = @import("mtp.zig").qwen4DraftSelect;
    pub const qwen4DraftSelectBatched = @import("mtp.zig").qwen4DraftSelectBatched;
    pub const qwen4DraftShortlist = @import("mtp.zig").qwen4DraftShortlist;
    pub const qwen4DraftShortlistsBatched = @import("mtp.zig").qwen4DraftShortlistsBatched;
    pub const qwen4MtpActivate = @import("mtp.zig").qwen4MtpActivate;
    pub const qwen4MtpAdopt = @import("mtp.zig").qwen4MtpAdopt;
    pub const qwen4MtpAdvance = @import("mtp.zig").qwen4MtpAdvance;
    pub const qwen4MtpApplyKvQuant = @import("mtp.zig").qwen4MtpApplyKvQuant;
    pub const Qwen4MtpBatchRow = @import("mtp.zig").Qwen4MtpBatchRow;
    pub const qwen4MtpForward = @import("mtp.zig").qwen4MtpForward;
    pub const qwen4MtpForwardBatched = @import("mtp.zig").qwen4MtpForwardBatched;
    pub const qwen4MtpForwardLive = @import("mtp.zig").qwen4MtpForwardLive;
    pub const qwen4MtpForwardOn = @import("mtp.zig").qwen4MtpForwardOn;
    pub const qwen4MtpForwardPlaced = @import("mtp.zig").qwen4MtpForwardPlaced;
    pub const qwen4MtpForwardPlacedOn = @import("mtp.zig").qwen4MtpForwardPlacedOn;
    pub const Qwen4MtpLive = @import("mtp.zig").Qwen4MtpLive;
    pub const qwen4MtpLiveModule = @import("mtp.zig").qwen4MtpLiveModule;
    pub const qwen4MtpLiveState = @import("mtp.zig").qwen4MtpLiveState;
    pub const qwen4MtpMarkQsaLeftover = @import("mtp.zig").qwen4MtpMarkQsaLeftover;
    pub const qwen4MtpMarks = @import("mtp.zig").qwen4MtpMarks;
    pub const Qwen4MtpOut = @import("mtp.zig").Qwen4MtpOut;
    pub const Qwen4MtpOutBuf = @import("mtp.zig").Qwen4MtpOutBuf;
    pub const Qwen4MtpProject = @import("mtp.zig").Qwen4MtpProject;
    pub const qwen4MtpRelease = @import("mtp.zig").qwen4MtpRelease;
    pub const qwen4MtpReset = @import("mtp.zig").qwen4MtpReset;
    pub const qwen4MtpResetOwned = @import("mtp.zig").qwen4MtpResetOwned;
    pub const Qwen4MtpState = @import("mtp.zig").Qwen4MtpState;
    pub const qwen4MtpStateNew = @import("mtp.zig").qwen4MtpStateNew;
    pub const qwen4MtpSwapState = @import("mtp.zig").qwen4MtpSwapState;
    pub const qwen4MtpTruncate = @import("mtp.zig").qwen4MtpTruncate;
    pub const qwen4MtpTruncateLive = @import("mtp.zig").qwen4MtpTruncateLive;
    pub const qwen4MtpTruncateOn = @import("mtp.zig").qwen4MtpTruncateOn;
    pub const qwen4MtpTruncateToMarkLive = @import("mtp.zig").qwen4MtpTruncateToMarkLive;
    pub const Qwen4Trace = @import("mtp.zig").Qwen4Trace;
    // ple.zig
    pub const advancePlePrev = @import("ple.zig").advancePlePrev;
    pub const pleAdvanceSerial = @import("ple.zig").pleAdvanceSerial;
    pub const pleClaimSpecCapture = @import("ple.zig").pleClaimSpecCapture;
    pub const pleEmbedding = @import("ple.zig").pleEmbedding;
    pub const pleEmbeddingGpu = @import("ple.zig").pleEmbeddingGpu;
    pub const pleEvalIds = @import("ple.zig").pleEvalIds;
    pub const pleFillFromIds = @import("ple.zig").pleFillFromIds;
    pub const pleForward = @import("ple.zig").pleForward;
    pub const pleGatherBf16 = @import("ple.zig").pleGatherBf16;
    pub const pleHostIds = @import("ple.zig").pleHostIds;
    pub const plePrepareIds = @import("ple.zig").plePrepareIds;
    pub const plePrevOf = @import("ple.zig").plePrevOf;
    pub const pleSettleFromArray = @import("ple.zig").pleSettleFromArray;
    pub const releasePlePending = @import("ple.zig").releasePlePending;
    // qsa/decode_gather.zig
    pub const qsaBatchedAttn = @import("qsa/decode_gather.zig").qsaBatchedAttn;
    // qsa/indexer.zig
    pub const qsaAppendKeys = @import("qsa/indexer.zig").qsaAppendKeys;
    pub const qsaAppendPooled = @import("qsa/indexer.zig").qsaAppendPooled;
    pub const qsaBlockVisibility = @import("qsa/indexer.zig").qsaBlockVisibility;
    pub const qsaChunkSelect = @import("qsa/indexer.zig").qsaChunkSelect;
    pub const qsaInstallRing = @import("qsa/indexer.zig").qsaInstallRing;
    pub const qsaMask = @import("qsa/indexer.zig").qsaMask;
    pub const qsaMaskBatched = @import("qsa/indexer.zig").qsaMaskBatched;
    pub const qsaMaskFromQk = @import("qsa/indexer.zig").qsaMaskFromQk;
    pub const qsaPooledCosSin = @import("qsa/indexer.zig").qsaPooledCosSin;
    pub const qsaPooledKeys = @import("qsa/indexer.zig").qsaPooledKeys;
    pub const qsaPooledKeysComposed = @import("qsa/indexer.zig").qsaPooledKeysComposed;
    pub const qsaPooledRopeComposed = @import("qsa/indexer.zig").qsaPooledRopeComposed;
    pub const qsaPoolNorm = @import("qsa/indexer.zig").qsaPoolNorm;
    pub const qsaScoreBank = @import("qsa/indexer.zig").qsaScoreBank;
    pub const qsaScoreCols = @import("qsa/indexer.zig").qsaScoreCols;
    pub const qsaScoreOperand = @import("qsa/indexer.zig").qsaScoreOperand;
    pub const qsaSelectBlocks = @import("qsa/indexer.zig").qsaSelectBlocks;
    pub const qsaSelectMaskOps = @import("qsa/indexer.zig").qsaSelectMaskOps;
    pub const qsaSlotEntry = @import("qsa/indexer.zig").qsaSlotEntry;
    // qsa/pooled.zig
    pub const markQsaPooledRopeStale = @import("qsa/pooled.zig").markQsaPooledRopeStale;
    pub const resetQsaPooledRope = @import("qsa/pooled.zig").resetQsaPooledRope;
    // trunk/linear.zig
    pub const qmatmul = @import("trunk/linear.zig").qmatmul;
    pub const lmHeadProject = @import("trunk/linear.zig").lmHeadProject;
    pub const quantParamsHinted = @import("trunk/linear.zig").quantParamsHinted;
    pub const mtpProjectionRows = @import("trunk/linear.zig").mtpProjectionRows;
    pub const verifyFeatureEnabled = @import("trunk/linear.zig").verifyFeatureEnabled;
    pub const rowGroupServes = @import("trunk/linear.zig").rowGroupServes;
    pub const attnProj = @import("trunk/linear.zig").attnProj;
    pub const addRowDeltas = @import("trunk/linear.zig").addRowDeltas;
    pub const attnProjRows = @import("trunk/linear.zig").attnProjRows;
    pub const addRowHeadDelta = @import("trunk/linear.zig").addRowHeadDelta;
    pub const refForRow = @import("trunk/linear.zig").refForRow;
    pub const refForRowMw = @import("trunk/linear.zig").refForRowMw;
    pub const foldedFor = @import("trunk/linear.zig").foldedFor;
    pub const projFor = @import("trunk/linear.zig").projFor;
    pub const loraRefFor = @import("trunk/linear.zig").loraRefFor;
    pub const attnDqFor = @import("trunk/linear.zig").attnDqFor;
    pub const rmsNorm = @import("trunk/linear.zig").rmsNorm;
    pub const silu = @import("trunk/linear.zig").silu;
    pub const computeGeglu = @import("trunk/linear.zig").computeGeglu;
    pub const denseMLP = @import("trunk/linear.zig").denseMLP;
    pub const embedding = @import("trunk/linear.zig").embedding;
    pub const applyVisionEmbeddingsWith = @import("trunk/linear.zig").applyVisionEmbeddingsWith;
    pub const lmHeadForeign = @import("trunk/linear.zig").lmHeadForeign;
    // trunk/attn.zig
    pub const gatedFullAttnWith = @import("trunk/attn.zig").gatedFullAttnWith;
    pub const gatedFullAttnProjected = @import("trunk/attn.zig").gatedFullAttnProjected;
    pub const gatedAttnTail = @import("trunk/attn.zig").gatedAttnTail;
    pub const qkAngleRowsFor = @import("trunk/attn.zig").qkAngleRowsFor;
    pub const batchedQkAngleRowsFor = @import("trunk/attn.zig").batchedQkAngleRowsFor;
    pub const qkAngleFor = @import("trunk/attn.zig").qkAngleFor;
    pub const ropeCosSinFromFreqs = @import("trunk/attn.zig").ropeCosSinFromFreqs;
    pub const ropeInvFreq = @import("trunk/attn.zig").ropeInvFreq;
    pub const ropeApplyCosSin = @import("trunk/attn.zig").ropeApplyCosSin;
    pub const ropeAtPositions = @import("trunk/attn.zig").ropeAtPositions;
    pub const applyMrope = @import("trunk/attn.zig").applyMrope;
    pub const beginMropeChunk = @import("trunk/attn.zig").beginMropeChunk;
    pub const mropeCosSinAt = @import("trunk/attn.zig").mropeCosSinAt;
    pub const yarnActive = @import("trunk/attn.zig").yarnActive;
    pub const yarnScaleRotated = @import("trunk/attn.zig").yarnScaleRotated;
    pub const yarnScaleQK = @import("trunk/attn.zig").yarnScaleQK;
    pub const stackedBatchedAttn = @import("trunk/attn.zig").stackedBatchedAttn;
    pub const buildBatchedDecodeMask = @import("trunk/attn.zig").buildBatchedDecodeMask;
    pub const padAndStackBatchedKV = @import("trunk/attn.zig").padAndStackBatchedKV;
    pub const perSlotBatchedAttn = @import("trunk/attn.zig").perSlotBatchedAttn;
    // trunk/gdn.zig
    pub const gatedDeltaNet = @import("trunk/gdn.zig").gatedDeltaNet;
    pub const gatedDeltaNetProjected = @import("trunk/gdn.zig").gatedDeltaNetProjected;
    pub const gdnCheckFused = @import("trunk/gdn.zig").gdnCheckFused;
    pub const gdnProjGpu = @import("trunk/gdn.zig").gdnProjGpu;
    pub const gdnProjArrays = @import("trunk/gdn.zig").gdnProjArrays;
    pub const conv1dWithCache = @import("trunk/gdn.zig").conv1dWithCache;
    pub const compileGdnGate = @import("trunk/gdn.zig").compileGdnGate;
    pub const computeGdnGate = @import("trunk/gdn.zig").computeGdnGate;
    // trunk/moe.zig
    pub const moeRouterLogits = @import("trunk/moe.zig").moeRouterLogits;
    pub const moeSharedDown = @import("trunk/moe.zig").moeSharedDown;
    pub const moeSharedProject = @import("trunk/moe.zig").moeSharedProject;
    pub const moeSharedGateTail = @import("trunk/moe.zig").moeSharedGateTail;
    pub const moeAddGatedShared = @import("trunk/moe.zig").moeAddGatedShared;
    pub const moeAddSharedDown = @import("trunk/moe.zig").moeAddSharedDown;
    pub const moeAddSharedGateRows = @import("trunk/moe.zig").moeAddSharedGateRows;
    pub const moeSharedDownRows = @import("trunk/moe.zig").moeSharedDownRows;
    pub const moeVerifyRowsSolo = @import("trunk/moe.zig").moeVerifyRowsSolo;
    pub const moeVerifyRows = @import("trunk/moe.zig").moeVerifyRows;
    pub const moeMLP = @import("trunk/moe.zig").moeMLP;
    pub const moeTensorParallel = @import("trunk/moe.zig").moeTensorParallel;
    pub const moeMLP2WithRouter = @import("trunk/moe.zig").moeMLP2WithRouter;
    pub const moeDecodeGatherQmv = @import("trunk/moe.zig").moeDecodeGatherQmv;
    pub const moeCudaDecode = @import("trunk/moe.zig").moeCudaDecode;
    pub const moeDecodeGatherQmvRows = @import("trunk/moe.zig").moeDecodeGatherQmvRows;
    pub const moeAffine4Decode = @import("trunk/moe.zig").moeAffine4Decode;
    pub const moeFp4Decode = @import("trunk/moe.zig").moeFp4Decode;
    pub const moeMLP2 = @import("trunk/moe.zig").moeMLP2;
    pub const useGatherQmvDecode = @import("trunk/moe.zig").useGatherQmvDecode;
    pub const ggufSwiGLU = @import("trunk/moe.zig").ggufSwiGLU;
    pub const scaleExperts = @import("trunk/moe.zig").scaleExperts;
    pub const computeMoeRouting = @import("trunk/moe.zig").computeMoeRouting;
    pub const moeRoutingUncompiled = @import("trunk/moe.zig").moeRoutingUncompiled;
    pub const compileMoeRouting = @import("trunk/moe.zig").compileMoeRouting;
    // trunk/verify.zig
    pub const verifyRowsJoined = @import("trunk/verify.zig").verifyRowsJoined;
    pub const attnVerifyRows = @import("trunk/verify.zig").attnVerifyRows;
    pub const gdnVerifyRows = @import("trunk/verify.zig").gdnVerifyRows;
    pub const forwardRowAxisVerify = @import("trunk/verify.zig").forwardRowAxisVerify;
    pub const takeJoinedVerifyLogits = @import("trunk/verify.zig").takeJoinedVerifyLogits;
    // trunk/batched.zig
    pub const forwardMoeBatchedDecode = @import("trunk/batched.zig").forwardMoeBatchedDecode;
    pub const forwardMoeBatchedVerify = @import("trunk/batched.zig").forwardMoeBatchedVerify;
    pub const forwardMoeBatchedRows = @import("trunk/batched.zig").forwardMoeBatchedRows;
    pub const batchedGdnReady = @import("trunk/batched.zig").batchedGdnReady;
    pub const ssmGroupRelease = @import("trunk/batched.zig").ssmGroupRelease;
    pub const ssmGroupDrop = @import("trunk/batched.zig").ssmGroupDrop;
    pub const flushDeferredPle = @import("ple.zig").flushDeferredPle;
    pub const flushDeferredPleGroup = @import("ple.zig").flushDeferredPleGroup;
    pub const settleDeferredPle = @import("ple.zig").settleDeferredPle;
    pub const discardDeferredPle = @import("ple.zig").discardDeferredPle;
    pub const mergeSsmAcrossSlots = @import("trunk/batched.zig").mergeSsmAcrossSlots;
    pub const splitSsmToSlots = @import("trunk/batched.zig").splitSsmToSlots;
    // glp.zig
    pub const armGlp = @import("glp.zig").armGlp;
    // trunk/warmup.zig
    pub const warmupSpecVerify = @import("trunk/warmup.zig").warmupSpecVerify;

    /// The serial forward: a slot that sat in a batched group gets its own entries back first.
    pub fn forwardWith(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
        if (ctx.batch_slots == null) try self.ssmGroupRelease(ctx);
        return self.forwardQwen4With(ctx, token_ids);
    }

    /// `forwardWith` publishing the pre-mixer stream's last row (`out_hidden`).
    pub fn forwardWithCapture(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, out_hidden: *mlx.mlx_array) !mlx.mlx_array {
        const saved = ctx.capture_hidden;
        ctx.capture_hidden = out_hidden;
        defer ctx.capture_hidden = saved;
        return self.forwardWith(ctx, token_ids);
    }

    /// `forwardWith` publishing the stream's last row and every row.
    pub fn forwardWithCaptureAll(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, out_hidden: *mlx.mlx_array, out_hidden_all: *mlx.mlx_array) !mlx.mlx_array {
        const saved = ctx.capture_hidden;
        const saved_all = ctx.capture_hidden_all;
        ctx.capture_hidden = out_hidden;
        ctx.capture_hidden_all = out_hidden_all;
        defer {
            ctx.capture_hidden = saved;
            ctx.capture_hidden_all = saved_all;
        }
        return self.forwardWith(ctx, token_ids);
    }

    /// The trunk over `weights` with `config` (both borrowed), the closures not compiled (`prepare`).
    pub fn init(io: std.Io, a: std.mem.Allocator, config: model.ModelConfig, weights: *model.Weights) !Trunk {
        return @import("trunk_load.zig").load(io, a, &config, weights, .{});
    }

    /// The outside quant plugin's weight bound as `w`; null for a linear the trunk runs itself.
    pub fn outsideLinear(self: *const Trunk, w: mlx.mlx_array) ?*const outside_quant.Weight {
        const o = self.outside orelse return null;
        return o.linearOf(w);
    }

    pub fn hasStreamedExperts(self: *const Trunk) bool {
        return self.streamed_moes.len > 0;
    }

    /// The streamed MoE block bound for `mw` (`stream_experts`); null when `mw` is resident (e.g. MTP head).
    /// Fails closed when `mw` names an out-of-range/unbound layer or carries detached resident expert handles.
    pub fn streamedMoeOf(self: *const Trunk, mw: *const MoeMlpWeights) !?*const moe_block.Moe.Weights {
        if (mw.streamed_layer) |layer_idx| {
            if (layer_idx >= self.streamed_moes.len) return error.StreamedLayerUnbound;
            const slot = &(self.streamed_moes[layer_idx] orelse return error.StreamedLayerUnbound);
            return slot;
        }
        if (self.hasStreamedExperts() and mw.switch_gate_w.ctx == null and self.outside == null) {
            return error.StreamedLayerUnbound;
        }
        return null;
    }

    /// Materializes every non-null array in `groups` and settles the streamed expert slot pool so the
    /// next `fetch()` cannot overwrite still-unevaluated slot buffers. No-op when routed experts stay resident.
    pub fn evalAndSettleStreamedGroups(self: *const Trunk, groups: []const []const mlx.mlx_array) !void {
        if (self.streamed_routed) |r| try streamed_weights.evalAndSettle(r, groups);
    }

    /// Materializes `arrays` and settles the streamed expert slot pool. No-op when routed experts stay resident.
    pub fn evalAndSettleStreamed(self: *const Trunk, arrays: []const mlx.mlx_array) !void {
        return self.evalAndSettleStreamedGroups(&.{arrays});
    }

    pub fn actDtype(self: *const Trunk) mlx.mlx_dtype {
        return self.config.actDtype();
    }

    pub fn ssmStateDtype(self: *const Trunk) mlx.mlx_dtype {
        return self.config.ssmStateDtype();
    }

    pub fn useCurrentThreadStream(self: *Trunk) void {
        self.s = mlx.gpuStream();
    }

    /// The compiled routing, GDN gate and hyper-connection closures the forward reads.
    pub fn prepare(self: *Trunk) void {
        if (mlx.noGpuBackend()) return;
        self.compileMoeRouting();
        if (self.config.linear_num_key_heads > 0) self.compileGdnGate();
        self.compileQwen4Hc();
    }

    /// The lm_head delta for request adapter `id`, or null for base/no-head adapters.
    pub fn adapterHeadFor(self: *const Trunk, id: u64) ?lora.Ref {
        if (id == 0 or id == lora.FORCE_BASE_ID) return null;
        const set = self.adapters.get(id) orelse return null;
        if (set.lm_head.at.ctx == null or set.lm_head.bt.ctx == null) return null;
        return set.lm_head;
    }

    /// Loaded adapter-set bytes beyond the load's measure; pure cached read for admission/registry.
    pub fn liveBytes(self: *const Trunk) u64 {
        return self.live_bytes.load(.acquire);
    }

    /// The module name without a tensor suffix, so a quantized entry still matches its projection.
    fn stripTensorSuffix(module: []const u8) []const u8 {
        const suffixes = [_][]const u8{ ".weight", ".bias", ".scales", ".biases", ".qweight", ".qzeros", ".g_idx" };
        for (suffixes) |s| if (std.mem.endsWith(u8, module, s)) return module[0 .. module.len - s.len];
        return module;
    }

    /// Whether a layer's refs carry any trunk projection: every Ref field, so a new one is never missed.
    fn layerLoraHasTrunk(row: LayerLora) bool {
        inline for (@typeInfo(LayerLora).@"struct".field_names) |name| {
            const T = @TypeOf(@field(row, name));
            if (@typeInfo(T) == .optional) {
                if (@typeInfo(T).optional.child != lora.Ref) continue;
                if (@field(row, name)) |r| if (r.at.ctx != null) return true;
            } else if (T == lora.Ref) {
                if (@field(row, name).at.ctx != null) return true;
            }
        }
        return false;
    }

    pub fn registerAdapter(self: *Trunk, set: *AdapterSet) !void {
        if (self.adapters.fetchRemove(set.id)) |old| {
            if (old.value == self.active_adapter) {
                self.active_adapter = null;
                self.lm_head_lora = self.launch_lm_head;
            }
            if (old.value.pinned) {
                // A head-only pinned adapter is the chat default; one naming any trunk projection stays decision-only.
                var has_trunk = false;
                if (set.attach) |*at| {
                    for (at.ad.file.entries) |e| {
                        const base = stripTensorSuffix(e.module);
                        if (std.mem.endsWith(u8, base, "lm_head") or
                            std.mem.endsWith(u8, base, "embed_tokens") or
                            std.mem.endsWith(u8, base, "norm")) continue;
                        has_trunk = true;
                        break;
                    }
                }
                if (!has_trunk) for (set.refs) |row| if (layerLoraHasTrunk(row)) {
                    has_trunk = true;
                    break;
                };
                // A mixed pinned adapter stays decision-only: chat runs the base trunk, so its head delta
                // would apply to an unadapted trunk. The decision path reads set.lm_head directly.
                self.launch_lm_head = if (!set.pinned) lora.no_ref else if (has_trunk) lora.no_ref else set.lm_head;
                // The clear above dropped the replaced set's delta; a base forward still serves the recomputed
                // launch head, so restore it while no adapter is active.
                if (self.active_adapter == null) self.lm_head_lora = self.launch_lm_head;
            }
            if (!old.value.pinned) _ = self.live_bytes.fetchSub(old.value.bytes, .acq_rel);
            old.value.deinit(self.allocator);
            self.allocator.destroy(old.value);
        }
        try self.adapters.put(self.allocator, set.id, set);
        if (!set.pinned) _ = self.live_bytes.fetchAdd(set.bytes, .acq_rel);
    }

    /// Make request adapter `id` active for the next forward, loading it on demand through the plugin's loader.
    /// Returns whether an adapter is active (0 = base trunk); an unknown or unloadable id fails the forward.
    pub fn activateAdapter(self: *Trunk, id: u64) !bool {
        if (id == lora.FORCE_BASE_ID) {
            self.active_adapter = null;
            self.lm_head_lora = lora.no_ref;
            return false;
        }
        if (id == 0) {
            self.deactivateAdapter();
            return false;
        }
        var set: *AdapterSet = undefined;
        var loaded_new = false;
        if (self.adapters.get(id)) |s| {
            set = s;
        } else {
            const loader = self.adapter_loader orelse return error.UnknownAdapter;
            try loader(self, id);
            set = self.adapters.get(id) orelse return error.UnknownAdapter;
            loaded_new = true;
        }
        self.adapter_clock += 1;
        set.last_use = self.adapter_clock;
        if (self.adapter_clock % TRAFFIC_LOG_EVERY == 0) self.logAdapterTraffic();
        self.active_adapter = set;
        self.lm_head_lora = set.lm_head;
        // Only a newly loaded set can cross a cap: an already-resident activation walks nothing.
        if (loaded_new) {
            self.evictAdapters() catch |e| {
                // A refused cap must not leave the adapter armed or the just-loaded set resident.
                if (self.adapters.fetchRemove(id)) |removed| {
                    if (!removed.value.pinned) _ = self.live_bytes.fetchSub(removed.value.bytes, .acq_rel);
                    removed.value.deinit(self.allocator);
                    self.allocator.destroy(removed.value);
                }
                self.active_adapter = null;
                self.lm_head_lora = self.launch_lm_head;
                return e;
            };
        }
        return true;
    }

    /// Free the per-row delta parts a forward kept alive.
    pub fn freeRowDeltaParts(self: *Trunk) void {
        for (self.row_delta_parts.items) |p| _ = mlx.mlx_array_free(p);
        self.row_delta_parts.clearRetainingCapacity();
    }

    /// Fold a hot adapter BETWEEN requests: the detector's decision, taken at a prompt forward. A fold re-rounds the
    /// base, so it must never run mid-forward, and a set a live slot is decoding must not change under it.
    /// `uses` and `window_uses` are incremented by the plugin's prompt-forward hook (`plugin.forward`), not here.
    pub fn foldIfHot(self: *Trunk, set: *AdapterSet) void {
        // Fold only when the requesting slot is the adapter's only holder: another slot decoding it would read stale KV.
        if (set.folded != null or set.fold_refused or set.pinned or lora.runtimeAdapterPinCount(set.id) > 1) return;
        // Launch modules are not in the runtime registry: another slot may decode one, so never fold them here.
        if (set.id == self.launch_id) return;
        for (lora.launchModules()) |m| if (m.id == set.id) return;
        if (set.uses < FOLD_AFTER_USES or !env.on(.MLX_SERVE_ADAPTER_FOLD)) return;
        const before = set.bytes;
        const folded_opt = @import("lora.zig").foldAttention(self, set) catch |e| switch (e) {
            // A transient allocation failure retries on the next request; any other error is permanent.
            error.OutOfMemory => return,
            else => null,
        };
        if (folded_opt) |folded| {
            set.folded = folded;
            set.bytes = set.measureBytes();
            // A fold that releases owned transposes can shrink the bill: guard the unsigned subtraction.
            if (set.bytes > before) _ = self.live_bytes.fetchAdd(set.bytes - before, .acq_rel) else if (set.bytes < before) _ = self.live_bytes.fetchSub(before - set.bytes, .acq_rel);
            // Folded bytes join the resident bill: the cap is enforced right after, not only on a new load.
            self.evictAdapters() catch |e| log.err("[adapter-traffic] fold eviction refused: {s}\n", .{@errorName(e)});
            // The adapter's KV entries from before the fold are stale: bump the epoch so they never match again.
            lora.bumpFoldEpoch(set.id);
            log.info("[adapter-traffic] adapter {d}: folded after {d} forward spans ({d} bytes)\n", .{ set.id, set.uses, set.bytes });
        } else set.fold_refused = true;
    }

    /// How often the detector reports: enough activations to show a hot adapter without a line per request.
    const TRAFFIC_LOG_EVERY: u64 = 64;
    /// Uses before an adapter's traffic justifies folding its targets into requantized copies.
    const FOLD_AFTER_USES: u64 = 8;

    /// Report per-adapter use over the requests so far: a hot adapter is the one worth folding or keeping resident,
    /// a cold one is the one worth evicting.
    fn logAdapterTraffic(self: *const Trunk) void {
        var best_id: u64 = 0;
        var best: u64 = 0;
        var total: u64 = 0;
        var it = self.adapters.valueIterator();
        while (it.next()) |s| {
            total += s.*.window_uses;
            if (s.*.window_uses > best) {
                best = s.*.window_uses;
                best_id = s.*.id;
            }
        }
        // The window is the requests since the last report; it resets here so a hot adapter shows a rate, not a lifetime sum.
        // The resident bill rides the line: a fold or an eviction decision has its budget beside the traffic.
        const live = self.live_bytes.load(.acquire);
        if (best == 0) {
            log.info("[adapter-traffic] window: {d} requests, hottest none, live={d}\n", .{ total, live });
        } else {
            log.info("[adapter-traffic] window: {d} requests, hottest {d} ({d}), live={d}\n", .{ total, best_id, best, live });
        }
        var reset = self.adapters.valueIterator();
        while (reset.next()) |s| s.*.window_uses = 0;
    }

    /// Clear the active adapter after a forward; an lm_head-only launch adapter stays the default head delta.
    pub fn deactivateAdapter(self: *Trunk) void {
        self.active_adapter = null;
        self.lm_head_lora = self.launch_lm_head;
    }

    /// Enforce the adapter count/byte caps after loading row sets outside activation.
    pub fn enforceAdapterCap(self: *Trunk) !void {
        try self.evictAdapters();
    }

    /// Keep at most `MAX_LOADED_ADAPTERS` runtime sets resident (launch adapters and modules are pinned); an
    /// evicted runtime adapter reloads from the registry on its next request.
    fn evictAdapters(self: *Trunk) !void {
        var runtime_sets: usize = 0;
        var runtime_bytes: u64 = 0;
        var count_it = self.adapters.valueIterator();
        while (count_it.next()) |s| {
            var launch_module = false;
            for (lora.launchModules()) |m| if (m.id == s.*.id) {
                launch_module = true;
                break;
            };
            // Runtime sets pinned by live slots count toward the cap but are never evicted; launch sets and modules are excluded.
            if (!launch_module and s.*.id != self.launch_id) {
                runtime_sets += 1;
                runtime_bytes += s.*.bytes;
            }
        }
        while (runtime_sets > MAX_LOADED_ADAPTERS or runtime_bytes > MAX_ADAPTER_BYTES) {
            var victim: ?u64 = null;
            var oldest: u64 = std.math.maxInt(u64);
            var it = self.adapters.iterator();
            while (it.next()) |e| {
                const s = e.value_ptr.*;
                // A launch module's alias is a model of its own: a live slot may decode with it, so never evict it.
                var launch_module = false;
                for (lora.launchModules()) |m| if (m.id == s.id) {
                    launch_module = true;
                    break;
                };
                if (launch_module or s.id == self.launch_id) continue;
                if (s == self.active_adapter or s.pinned or lora.runtimeAdapterPinned(s.id)) continue;
                if (s.last_use < oldest) {
                    oldest = s.last_use;
                    victim = e.key_ptr.*;
                }
            }
            const id = victim orelse return error.TooManyAdapters;
            const removed = self.adapters.fetchRemove(id) orelse return error.TooManyAdapters;
            const freed = removed.value.bytes;
            // Shared-KV entries belong to the base namespace and outlive the adapter's weights: the helper moves the
            // base epoch only when a shared or reuse-stale request could have put entries under it.
            lora.evictAdapterEpoch(id);
            _ = self.live_bytes.fetchSub(freed, .acq_rel);
            removed.value.deinit(self.allocator);
            self.allocator.destroy(removed.value);
            runtime_sets -= 1;
            runtime_bytes -= @min(runtime_bytes, freed);
        }
    }

    pub fn deinit(self: *Trunk) void {
        self.lm_head_lora = lora.no_ref;
        self.launch_lm_head = lora.no_ref;
        {
            var it = self.adapters.valueIterator();
            while (it.next()) |set| {
                // Unload/reload ends this identity's cache entries; a shared-written one also moves the base epoch.
                lora.evictAdapterEpoch(set.*.id);
                set.*.deinit(self.allocator);
                self.allocator.destroy(set.*);
            }
            self.adapters.deinit(self.allocator);
        }
        self.w8a8.deinit(self.allocator);
        if (self.verify_joined_logits.ctx != null) _ = mlx.mlx_array_free(self.verify_joined_logits);
        lane_qmm.release(@intFromPtr(self));
        inline for (.{ self.compiled_moe_routing, self.compiled_gdn_gate, self.compiled_hc_silu, self.compiled_hc_mix, self.compiled_hc_inj, self.compiled_hc_write, self.compiled_ple_gvn, self.compiled_ple_tail, self.compiled_moe_shared_tail }) |c| {
            if (c) |cl| _ = mlx.mlx_closure_free(cl);
        }
        inline for (.{ self.gdn_ones_w, self.gdn_q_scale, self.gdn_k_scale, self.gdn_eps, self.rope_freqs_yarn, self.yarn_mscale }) |a| {
            if (a) |arr| _ = mlx.mlx_array_free(arr);
        }
        if (self.yarn_inv_freq) |f| self.allocator.free(f);
        _ = mlx.mlx_array_free(self.ones_hidden);
        _ = mlx.mlx_array_free(self.one);
        _ = mlx.mlx_array_free(self.rms_eps_arr);
        if (self.glp) |*g| g.deinit();
        self.qsa_consts.deinit();
        self.qsa_pooled_rope.deinit();
        self.yarn_mscale_cast.deinit();
        {
            var it = self.attn_dq.valueIterator();
            while (it.next()) |maybe| if (maybe.*) |copy| {
                _ = mlx.mlx_array_free(copy.w);
                _ = mlx.mlx_array_free(copy.s);
                if (copy.b.ctx != null) _ = mlx.mlx_array_free(copy.b);
            };
            self.attn_dq.deinit(self.allocator);
        }
        for (&self.qk_angle_cache) |*slot| {
            if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
        }
        if (self.batched_qk_angles.arr.ctx != null) _ = mlx.mlx_array_free(self.batched_qk_angles.arr);
        self.ssm_group.deinit();
        self.allocator.free(self.moe_layers);
        if (self.qwen4_mtp) |*m| {
            m.deinit(self.allocator);
            self.qwen4_mtp = null;
        }
        if (self.qwen4) |st| {
            st.deinit();
            self.allocator.destroy(st);
            self.qwen4 = null;
        }
        for (self.moe_owned_bf16) |a| _ = mlx.mlx_array_free(a);
        self.allocator.free(self.moe_owned_bf16);
        if (self.outside) |o| o.destroy();
        self.outside = null;
        if (self.streamed_moes.len > 0) self.allocator.free(self.streamed_moes);
    }
};

test "qwen4_exp streamedMoeOf: explicit layer index resolves across value copies and fails closed" {
    // Bar: `streamed_layer` resolves across value copies and fails closed on unbound, out-of-range, or detached layers.
    const testing = std.testing;
    const none = mlx.mlx_array{ .ctx = null };
    var sentinel_val: f32 = 1.0;
    const resident_gate = mlx.mlx_array_new_data(&sentinel_val, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(resident_gate);

    const slots = try testing.allocator.alloc(?moe_block.Moe.Weights, 2);
    const qp: QuantParams = .{ .bits = 4, .group_size = 64 };
    slots[0] = .{
        .router = .{},
        .route = .softmax,
        .gate = .{ .w = none, .qp = qp },
        .up = .{ .w = none, .qp = qp },
        .down = .{ .w = none, .qp = qp },
        .top_k = 2,
        .experts = 4,
    };
    slots[1] = null;
    defer testing.allocator.free(slots);

    var t: Trunk = undefined;
    t.outside = null;
    t.streamed_moes = slots;
    t.streamed_routed = null;

    var mw = std.mem.zeroes(MoeMlpWeights);
    mw.streamed_layer = 0;
    const bound = (try t.streamedMoeOf(&mw)).?;
    try testing.expectEqual(@as(c_int, 4), bound.experts);

    var copy = mw;
    copy.shared_expert_gate_w = null;
    try testing.expectEqual(bound, (try t.streamedMoeOf(&copy)).?);

    mw.streamed_layer = 1;
    try testing.expectError(error.StreamedLayerUnbound, t.streamedMoeOf(&mw));
    mw.streamed_layer = 99;
    try testing.expectError(error.StreamedLayerUnbound, t.streamedMoeOf(&mw));

    var detached = std.mem.zeroes(MoeMlpWeights);
    try testing.expectError(error.StreamedLayerUnbound, t.streamedMoeOf(&detached));

    var mtp_mw = std.mem.zeroes(MoeMlpWeights);
    mtp_mw.switch_gate_w = resident_gate;
    try testing.expectEqual(@as(?*const moe_block.Moe.Weights, null), try t.streamedMoeOf(&mtp_mw));
}

test "qwen4_exp evalAndSettleStreamed: materializes lazy graph and invokes streamed settle" {
    // Bar: streamed settle evaluates lazy outputs before calling `settle()` and is a no-op on resident trunks.
    const testing = std.testing;
    const State = struct {
        var settled: usize = 0;
        fn fetch(_: *anyopaque, _: u32, _: []const u16, _: []const f32) routed_weights.Ret(routed_weights.Fetched) {
            unreachable;
        }
        fn settle(_: *anyopaque) routed_weights.Ret(void) {
            settled += 1;
            return .{};
        }
    };
    State.settled = 0;
    var dummy: u8 = 0;
    const slots = try testing.allocator.alloc(?moe_block.Moe.Weights, 1);
    slots[0] = null;
    defer testing.allocator.free(slots);

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);

    var t: Trunk = undefined;
    t.streamed_moes = slots;
    t.streamed_routed = .{
        .ctx = &dummy,
        .math = .{ .trunk = State.fetch },
        .settle_fn = State.settle,
    };

    var va: f32 = 3.5;
    var vb: f32 = 2.0;
    const a = mlx.mlx_array_new_data(&va, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = mlx.mlx_array_new_data(&vb, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(b);
    var lazy_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lazy_sum);
    try mlx.check(mlx.mlx_add(&lazy_sum, a, b, cpu));

    // Must materialize the lazy graph before returning AND invoke settle.
    try t.evalAndSettleStreamed(&.{ lazy_sum, .{ .ctx = null } });
    try testing.expectEqual(@as(usize, 1), State.settled);
    const data = mlx.mlx_array_data_float32(lazy_sum) orelse return error.NoData;
    try testing.expectApproxEqAbs(@as(f32, 5.5), data[0], 1e-6);

    // Resident trunk (`streamed_routed == null`) is a clean no-op.
    t.streamed_routed = null;
    try t.evalAndSettleStreamed(&.{lazy_sum});
    try testing.expectEqual(@as(usize, 1), State.settled);
}

test "trunk adapters: the runtime cap excludes launch modules, evicts the oldest unpinned, and refuses all-pinned" {
    const testing = std.testing;
    const a = testing.allocator;
    defer lora.setLaunch("", null, &.{});
    var t: Trunk = undefined;
    t.adapters = .empty;
    t.active_adapter = null;
    t.lm_head_lora = lora.no_ref;
    t.launch_lm_head = lora.no_ref;
    t.launch_id = 0;
    t.live_bytes = .init(0);
    t.allocator = a;
    defer {
        var it = t.adapters.valueIterator();
        while (it.next()) |s| {
            s.*.deinit(a);
            a.destroy(s.*);
        }
        t.adapters.deinit(a);
    }
    var sets: [9]*AdapterSet = undefined;
    for (&sets, 0..) |*sp, i| {
        sp.* = try a.create(AdapterSet);
        sp.*.* = .{ .id = i + 1, .last_use = i + 1, .bytes = 100 };
        try t.registerAdapter(sp.*);
    }
    // Nine unpinned runtime sets: the oldest is evicted down to the count cap.
    try t.evictAdapters();
    try testing.expectEqual(MAX_LOADED_ADAPTERS, t.adapters.count());
    try testing.expect(t.adapters.get(1) == null);
    try testing.expectEqual(@as(u64, MAX_LOADED_ADAPTERS * 100), t.liveBytes());
    // Sets pinned by live slots are in use: the registry bounds them, the count cap does not evict them.
    var it = t.adapters.valueIterator();
    while (it.next()) |s| s.*.pinned = true;
    const extra = try a.create(AdapterSet);
    extra.* = .{ .id = 10, .last_use = 10, .bytes = 100, .pinned = true };
    try t.registerAdapter(extra);
    try testing.expectError(error.TooManyAdapters, t.evictAdapters());
    try testing.expectEqual(MAX_LOADED_ADAPTERS + 1, t.adapters.count());
}

test "trunk adapters: the byte budget evicts the oldest expert-heavy set" {
    const testing = std.testing;
    const a = testing.allocator;
    defer lora.setLaunch("", null, &.{});
    var t: Trunk = undefined;
    t.adapters = .empty;
    t.active_adapter = null;
    t.lm_head_lora = lora.no_ref;
    t.launch_lm_head = lora.no_ref;
    t.launch_id = 0;
    t.live_bytes = .init(0);
    t.allocator = a;
    defer {
        var it = t.adapters.valueIterator();
        while (it.next()) |s| {
            s.*.deinit(a);
            a.destroy(s.*);
        }
        t.adapters.deinit(a);
    }
    var sets: [3]*AdapterSet = undefined;
    for (&sets, 0..) |*sp, i| {
        sp.* = try a.create(AdapterSet);
        sp.*.* = .{ .id = i + 1, .last_use = i + 1, .bytes = 4 << 30 };
        try t.registerAdapter(sp.*);
    }
    // Three 4 GiB sets exceed the 8 GiB budget: the oldest goes, leaving two.
    try t.evictAdapters();
    try testing.expectEqual(@as(usize, 2), t.adapters.count());
    try testing.expect(t.adapters.get(1) == null);
    try testing.expectEqual(MAX_ADAPTER_BYTES, t.liveBytes());
}

test "qwen4_exp bindRouted: refuses non-null gate/up expert projection scales" {
    // Bar: binding streamed routed experts refuses non-null gate/up projection scales by name.
    const testing = std.testing;
    const State = struct {
        fn fetch(_: *anyopaque, _: u32, _: []const u16, _: []const f32) routed_weights.Ret(routed_weights.Fetched) {
            unreachable;
        }
        fn settle(_: *anyopaque) routed_weights.Ret(void) {
            return .{};
        }
    };
    var dummy: u8 = 0;
    const r: routed_weights.Routed = .{
        .ctx = &dummy,
        .math = .{ .trunk = State.fetch },
        .settle_fn = State.settle,
    };
    var s_val: f32 = 1.0;
    const scale = mlx.mlx_array_new_data(&s_val, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scale);
    const none = mlx.mlx_array{ .ctx = null };
    const qp: QuantParams = .{ .bits = 4, .group_size = 64 };

    var sm_gate: moe_block.Moe.Weights = .{
        .router = .{},
        .route = .softmax,
        .gate = .{ .w = none, .qp = qp, .expert_scale = scale },
        .up = .{ .w = none, .qp = qp },
        .down = .{ .w = none, .qp = qp },
        .top_k = 2,
        .experts = 4,
    };
    try testing.expectError(error.StreamedExpertScales, moe_block.bindRouted(&sm_gate, r, 0));

    var sm_up: moe_block.Moe.Weights = .{
        .router = .{},
        .route = .softmax,
        .gate = .{ .w = none, .qp = qp },
        .up = .{ .w = none, .qp = qp, .expert_scale = scale },
        .down = .{ .w = none, .qp = qp },
        .top_k = 2,
        .experts = 4,
    };
    try testing.expectError(error.StreamedExpertScales, moe_block.bindRouted(&sm_up, r, 0));
}

test "stripTensorSuffix maps quantized entries to their module" {
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj", Trunk.stripTensorSuffix("model.layers.0.mlp.down_proj.qzeros"));
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj", Trunk.stripTensorSuffix("model.layers.0.mlp.down_proj.g_idx"));
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj", Trunk.stripTensorSuffix("model.layers.0.mlp.down_proj.qweight"));
    try std.testing.expectEqualStrings("model.layers.0.input_layernorm", Trunk.stripTensorSuffix("model.layers.0.input_layernorm.weight"));
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj", Trunk.stripTensorSuffix("model.layers.0.self_attn.q_proj"));
}
