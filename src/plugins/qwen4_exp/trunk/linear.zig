//! The trunk's projections, norms, activations and embedding: per-weight quant params, the lm_head, the decode-only
//! attention requant, the dense MLP, the token embedding and the vision splice.
//! copied_from: sdk/blocks/linear/qmatmul.zig, sdk/blocks/linear/verify_projection.zig, sdk/blocks/attention/proj.zig,
//! sdk/blocks/norms/rms.zig, sdk/blocks/mlp/{activations,dense}.zig, sdk/blocks/embedding.zig, sdk/vision/splice.zig
//! (the qwen4_exp arms: no Hadamard, ternary, row-exact, grouped-norm or Gemma activation paths).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const fp8_rows = @import("../../../sdk/quant/fp8_rows.zig");
const mlx_gguf = @import("../../../sdk/quant/gguf/root.zig");
const decode_attn_quant = @import("../../../sdk/blocks/attention/decode_attn_quant.zig");
const lora = @import("../../../sdk/weights/lora.zig");
const verify_projection = @import("../../../sdk/blocks/linear/verify_projection.zig");
const trunk_mod = @import("../trunk.zig");
const Trunk = trunk_mod.Trunk;
const MoeMlpWeights = @import("../../../sdk/blocks/moe/weights.zig").MoeMlpWeights;
const ForwardCtx = @import("../../../engines/mlx/forward_ctx.zig").ForwardCtx;
const DenseMlpWeights = @import("../../../sdk/blocks/mlp/dense.zig").DenseMlpWeights;
const MAX_BATCH_ROWS = @import("../../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const lastDim = @import("../../../engines/mlx/load/weights.zig").lastDim;
const transposeBf16Weight = @import("../../../engines/mlx/load/weights.zig").transposeBf16Weight;
const BITS_CACHE_CAP = @import("../../../sdk/quant/params.zig").BITS_CACHE_CAP;
const BitsCache = @import("../../../sdk/quant/params.zig").BitsCache;
const QuantParams = @import("../../../sdk/quant/params.zig").QuantParams;
const computeQuantParams = @import("../../../sdk/quant/params.zig").computeQuantParams;
const qmatmulBits = @import("../../../sdk/blocks/linear/qmatmul.zig").qmatmulBits;
const qmv2 = @import("../../../sdk/blocks/qmm/qmv2.zig");
const qmv_nax2 = @import("../../../sdk/blocks/qmm/qmv_nax2.zig");
const msvQmvRows = @import("../../../sdk/blocks/linear/qmv_rows.zig").msvQmvRows;
const FUSED_ROWS_MAX_M = @import("../../../sdk/blocks/linear/fused_rows.zig").FUSED_ROWS_MAX_M;
const AttnDqCopy = decode_attn_quant.AttnDqCopy;
const swigluJoined = @import("../../../sdk/blocks/mlp/fused_activations.zig").swigluJoined;
const fusedSwiGLU = @import("../../../sdk/blocks/mlp/fused_activations.zig").fusedSwiGLU;
const spliceVisionRows = @import("../../../sdk/vision/splice.zig").spliceVisionRows;

pub inline fn qmatmul(self: *const Trunk, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array) !mlx.mlx_array {
    if (self.outsideLinear(w)) |ext| return ext.matmul(x, self.s);
    if (self.w8a8.active != .off) if (try self.w8a8.project(x, w, self.s)) |y| return y;
    if (fp8_rows.isRowScaledFp8(w, sc)) return fp8_rows.fp8Linear(x, w, sc, self.s);
    const k = lastDim(x);
    const qp = self.quantParamsHinted(w, sc, k);
    // A ternary 2-bit pack (bias == -scale on every weight) reads the 2-bit kernels; they decline other shapes.
    if (self.ternary_2bit) {
        if (try qmv_nax2.qmm(x, w, sc, bi, qp.bits, qp.group_size, self.s)) |y| return y;
        if (try qmv2.qmm(x, w, sc, bi, qp.bits, qp.group_size, true, false, self.s)) |y| return y;
    }
    const qm = @import("../../../sdk/blocks/linear/qmatmul.zig");
    const solo = soloProjection(@import("../../../mlx/device.zig").device(), self.config.hidden_size, k orelse 0, mlx.mlx_array_size(x));
    return qm.qmatmulFor(x, w, sc, bi, qp.bits, qp.group_size, qp.mode, if (solo) .solo else if (self.solo_decode) .verify else .standard, self.s);
}

/// The logits projection: a dense bf16 head is `[vocab, hidden]`, projected through a transposed view.
pub inline fn lmHeadProject(self: *Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    const y = if (self.outsideLinear(self.lm_head_w)) |ext|
        try ext.matmul(x, self.s)
    else if (self.lm_head_s.ctx == null) blk: {
        const wt = try transposeBf16Weight(self.lm_head_w, self.s);
        defer _ = mlx.mlx_array_free(wt);
        var result = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_matmul(&result, x, wt, self.s));
        break :blk result;
    } else try self.qmatmul(x, self.lm_head_w, self.lm_head_s, self.lm_head_b);
    if (self.row_adapter_ids.len > 0) return self.addRowHeadDelta(y, x);
    if (self.lm_head_lora.at.ctx == null) return y;
    defer _ = mlx.mlx_array_free(y);
    return lora.addTo(y, x, &.{self.lm_head_lora}, self.s);
}

/// Each row's own `lm_head` delta, grouped by adapter id (the head projection's per-row path).
pub fn addRowHeadDelta(self: *Trunk, y: mlx.mlx_array, x: mlx.mlx_array) !mlx.mlx_array {
    return addRowDeltasImpl(self, y, x, 0, "", true);
}

/// Per-weight (bits, group_size, mode), cached by the scales array; `in_dim` pins an override's geometry.
pub inline fn quantParamsHinted(self: *const Trunk, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) QuantParams {
    const key_raw = sc.ctx orelse return .{
        .bits = self.config.quant_bits,
        .group_size = self.config.quant_group_size,
        .mode = self.config.quant_mode,
    };
    const cache = @constCast(&self.bits_cache);
    const start = BitsCache.slot(key_raw);
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        const idx = (start + i) & (BITS_CACHE_CAP - 1);
        const entry = cache.keys[idx];
        if (entry == key_raw) {
            return .{
                .bits = cache.vals_bits[idx],
                .group_size = @as(u32, cache.vals_gs_div8[idx]) * 8,
                .mode = @fromBackingInt(@intCast(cache.vals_mode[idx])),
            };
        }
        if (entry == null) {
            const detected = computeQuantParams(.of(&self.config), w, sc, in_dim);
            _ = cache.put(key_raw, detected);
            return detected;
        }
    }
    return computeQuantParams(.of(&self.config), w, sc, in_dim);
}

/// Every row of `x` `[N, …]` projected (`lm_head`: through the trunk's head): affine row kernel when eligible, else one batched matmul.
pub fn mtpProjectionRows(self: *Trunk, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, lm_head: bool) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    if (sh.len < 2 or sh.len > 8 or sh[0] < 1 or sh[0] > MAX_BATCH_ROWS) return error.MtpProjectionShape;
    var virtual_rows: c_int = 1;
    for (sh[1 .. sh.len - 1]) |d| virtual_rows *= d;
    // An outside plugin's weight has no affine rows for the row kernel.
    if (virtual_rows == 1 and self.outsideLinear(if (lm_head) self.lm_head_w else w) == null) {
        const qp = self.quantParamsHinted(w, sc, lastDim(x));
        if (qp.mode == .affine) {
            if (try msvQmvRows(self.s, x, w, sc, bi, qp.bits, qp.group_size)) |y| {
                if (lm_head and self.lm_head_lora.at.ctx != null) {
                    defer _ = mlx.mlx_array_free(y);
                    return lora.addTo(y, x, &.{self.lm_head_lora}, self.s);
                }
                return y;
            }
        }
    }
    return if (lm_head) self.lmHeadProject(x) else self.qmatmul(x, w, sc, bi);
}

/// A single verify's fused route packing and expert reduction: only while capturing for a spec verify, 2..6 rows.
pub fn verifyFeatureEnabled(self: *const Trunk, comptime feature: verify_projection.SingleVerifyFeature, grouped: bool, batch: c_int, width: c_int) bool {
    if (grouped) return true;
    if (@import("builtin").is_test and !verify_projection.single_verify_test_features[@backingInt(feature)]) return false;
    return self.spec_capture_ssm and batch == 1 and width >= 2 and width <= 6;
}

/// A joined row group serves one-row steps.
pub fn rowGroupServes(self: *const Trunk, rows: c_int) bool {
    _ = self;
    return rows <= FUSED_ROWS_MAX_M;
}

/// Attention projection with the decode-only requant (`batch == 1 and !is_prefill`: serial decode and verify).
pub inline fn attnProj(self: *Trunk, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, decode_shape: bool, layer: u32, ref: ?*const lora.Ref, comptime field: []const u8) !mlx.mlx_array {
    var y: mlx.mlx_array = undefined;
    if (decode_shape and sc.ctx == null and decode_attn_quant.decodeAttnQuantEnabled()) {
        if (self.attnDqFor(w, layer) catch null) |dq| {
            y = try qmatmulBits(x, dq.w, dq.s, dq.b, dq.bits, dq.group_size, dq.mode, self.s);
        } else {
            y = try self.qmatmul(x, w, sc, bi);
        }
    } else {
        y = try self.qmatmul(x, w, sc, bi);
    }
    // A batched group may mix adapters: a folded set's rows read its merged triple, the rest the base plus their ref.
    if (self.row_adapter_ids.len > 1) {
        // The whole-batch projection feeds the per-row path; it frees `y`.
        const out = try self.attnProjRows(x, y, decode_shape, layer, field);
        _ = mlx.mlx_array_free(y);
        return out;
    }
    if (self.row_adapter_ids.len > 0) return self.addRowDeltas(y, x, layer, field);
    if (ref) |r| {
        errdefer _ = mlx.mlx_array_free(y);
        const out = try lora.addTo(y, x, &.{r.*}, self.s);
        _ = mlx.mlx_array_free(y);
        return out;
    }
    return y;
}

/// The active adapter's merged projection for `field` (`q`, `k`, `v`, `o`) when `MLX_SERVE_ADAPTER_FOLD` merged it,
/// null when unfolded or the adapter names none.
pub inline fn foldedFor(self: *const Trunk, layer: u32, comptime field: []const u8) ?*const trunk_mod.QuantTriple {
    const ad = self.active_adapter orelse return null;
    const folded = ad.folded orelse return null;
    if (layer >= folded.len) return null;
    return if (@field(folded[layer], field)) |*t| t else null;
}

/// A batched projection whose rows carry different adapters: each run reads its own set's folded triple (a folded
/// adapter) or the base triple plus its ref, and the runs concatenate back.
pub fn attnProjRows(self: *Trunk, x: mlx.mlx_array, y: mlx.mlx_array, decode_shape: bool, layer: u32, comptime field: []const u8) !mlx.mlx_array {
    _ = decode_shape;
    const ids = self.row_adapter_ids;
    const xshape = mlx.getShape(x);
    const rows: c_int = @intCast(ids.len);
    const in_dim: c_int = xshape[xshape.len - 1];
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, in_dim }, 2, self.s));
    // The base projection is the whole-batch `y`: a base group slices its rows instead of projecting again.
    const oshape = mlx.getShape(y);
    const out_dim: c_int = oshape[oshape.len - 1];
    var y2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_reshape(&y2, y, &[_]c_int{ rows, out_dim }, 2, self.s));
    comptime std.debug.assert(MAX_BATCH_ROWS <= 64);
    var parts: [64]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (parts[0..n]) |p| {
        self.row_delta_parts.append(self.allocator, p) catch {
            _ = mlx.mlx_array_free(p);
        };
    };
    var i: usize = 0;
    while (i < ids.len) {
        var j = i + 1;
        while (j < ids.len and ids[j] == ids[i]) : (j += 1) {}
        var xs = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&xs, x2, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(j), in_dim }, 2, &[_]c_int{ 1, 1 }, 2, self.s));
        defer _ = mlx.mlx_array_free(xs);
        const folded = if (self.adapters.get(ids[i])) |ad| if (ad.folded) |f| if (layer < f.len) @field(f[layer], field) else null else null else null;
        if (folded) |t| {
            parts[n] = try self.qmatmul(xs, t.w, t.s, t.b);
        } else {
            var ys = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&ys, y2, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(j), out_dim }, 2, &[_]c_int{ 1, 1 }, 2, self.s));
            if (self.refForRow(ids[i], layer, field)) |ref| {
                const moved = try lora.addTo(ys, xs, &.{ref.*}, self.s);
                _ = mlx.mlx_array_free(ys);
                ys = moved;
            }
            parts[n] = ys;
        }
        n += 1;
        i = j;
    }
    const vec = mlx.mlx_vector_array_new_data(&parts, @intCast(n));
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, self.s));
    const yshape = mlx.getShape(cat);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, cat, &[_]c_int{ rows, 1, yshape[yshape.len - 1] }, 3, self.s));
    return out;
}

/// The adapter set `id`'s ref for `field`, null for the base row or an adapter that names none.
pub fn refForRow(self: *const Trunk, id: u64, layer: u32, comptime field: []const u8) ?*const lora.Ref {
    const ad = self.adapters.get(id) orelse return null;
    if (layer >= ad.refs.len) return null;
    return if (@field(ad.refs[layer], field)) |*r| r else null;
}

/// Apply each row's own adapter delta to a projection's output `y` (`[rows, 1, out]`): consecutive rows sharing an id
/// form one group (the tick sorts by id, but the KV pad-waste cap may interleave them), each group's delta comes from
/// its own refs, and the groups concatenate back. The caller owns the result; `y` is freed.
pub fn addRowDeltas(self: *Trunk, y: mlx.mlx_array, x: mlx.mlx_array, layer: u32, comptime field: []const u8) !mlx.mlx_array {
    return addRowDeltasImpl(self, y, x, layer, field, false);
}

fn addRowDeltasImpl(self: *Trunk, y: mlx.mlx_array, x: mlx.mlx_array, layer: u32, comptime field: []const u8, comptime head: bool) !mlx.mlx_array {
    errdefer _ = mlx.mlx_array_free(y);
    const ids = self.row_adapter_ids;
    const rows: c_int = @intCast(ids.len);
    const yshape = mlx.getShape(y);
    const out_dim: c_int = yshape[yshape.len - 1];
    // The projection's input width is the stream it reads (hyper-connections widen it past `hidden`).
    const xshape = mlx.getShape(x);
    const in_dim: c_int = xshape[xshape.len - 1];
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, in_dim }, 2, self.s));
    var y2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_reshape(&y2, y, &[_]c_int{ rows, out_dim }, 2, self.s));
    comptime std.debug.assert(MAX_BATCH_ROWS <= 64);
    var parts: [64]mlx.mlx_array = undefined;
    var n: usize = 0;
    // The parts outlive this call: the concatenated result is lazy over them until the forward ends.
    defer for (parts[0..n]) |p| {
        self.row_delta_parts.append(self.allocator, p) catch {
            _ = mlx.mlx_array_free(p);
        };
    };
    var i: usize = 0;
    while (i < ids.len) {
        var j = i + 1;
        while (j < ids.len and ids[j] == ids[i]) : (j += 1) {}
        var xs = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(xs);
        try mlx.check(mlx.mlx_slice(&xs, x2, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(j), in_dim }, 2, &[_]c_int{ 1, 1 }, 2, self.s));
        var ys = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ys);
        try mlx.check(mlx.mlx_slice(&ys, y2, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(j), out_dim }, 2, &[_]c_int{ 1, 1 }, 2, self.s));
        const ref: ?*const lora.Ref = if (head)
            (if (ids[i] == 0)
                (if (self.launch_lm_head.at.ctx != null) &self.launch_lm_head else null)
            else if (self.adapters.get(ids[i])) |ad| (if (ad.lm_head.at.ctx != null) &ad.lm_head else null) else null)
        else
            self.refForRow(ids[i], layer, field);
        if (ref) |r| {
            parts[n] = try lora.addTo(ys, xs, &.{r.*}, self.s);
            self.row_delta_parts.append(self.allocator, ys) catch {
                _ = mlx.mlx_array_free(ys);
            };
        } else parts[n] = ys;
        _ = mlx.mlx_array_free(xs);
        n += 1;
        i = j;
    }
    const vec = mlx.mlx_vector_array_new_data(&parts, @intCast(n));
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, self.s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, cat, &[_]c_int{ rows, 1, out_dim }, 3, self.s));
    _ = mlx.mlx_array_free(y);
    return out;
}

/// The adapter set `id`'s ref for a MoE layer's `field`, keyed by its weights (a streamed pack stacks a copy).
pub fn refForRowMw(self: *const Trunk, id: u64, mw: *const MoeMlpWeights, comptime field: []const u8) ?*const lora.Ref {
    const ad = self.adapters.get(id) orelse return null;
    const row = ad.by_mw.get(mw) orelse return null;
    return if (@field(row, field)) |*r| r else null;
}

/// What a projection reads: the folded triple with no ref, else the base triple with the adapter's ref.
pub inline fn projFor(self: *const Trunk, layer: u32, comptime field: []const u8, base_w: mlx.mlx_array, base_s: mlx.mlx_array, base_b: mlx.mlx_array) struct { w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, ref: ?*const lora.Ref } {
    if (self.foldedFor(layer, field)) |t| return .{ .w = t.w, .s = t.s, .b = t.b, .ref = null };
    return .{ .w = base_w, .s = base_s, .b = base_b, .ref = self.loraRefFor(layer, field) };
}

/// The active adapter's LoRA ref for `field` (`q`, `k`, `v`, `o`, `shared_gate`, `shared_up`, `shared_down`), null
/// when the adapter names none.
pub inline fn loraRefFor(self: *const Trunk, layer: u32, comptime field: []const u8) ?*const lora.Ref {
    const ad = self.active_adapter orelse return null;
    if (layer >= ad.refs.len) return null;
    const row = &ad.refs[layer];
    return if (@field(row, field)) |*r| r else null;
}

/// The decode side copy of a dense attention weight, cached by the weight's pointer with its
/// refusal; the tail layers take nvfp4-g16 (`attnDqUseNvfp4`).
pub fn attnDqFor(self: *Trunk, w: mlx.mlx_array, layer: u32) !?AttnDqCopy {
    const key = @intFromPtr(w.ctx orelse return null);
    if (self.attn_dq.get(key)) |slot| return slot;
    if (!decode_attn_quant.decodeAttnQuantEligible(mlx.getShape(w), mlx.mlx_array_dtype(w), false)) {
        try self.attn_dq.put(self.allocator, key, null);
        log.debug("[decode-attn-quant] declined a projection: shape/dtype ineligible\n", .{});
        return null;
    }
    const nvfp4 = decode_attn_quant.attnDqUseNvfp4(layer, @intCast(self.config.num_hidden_layers));
    const copy = (try decode_attn_quant.buildAttnDqCopy(self.s, w, nvfp4)) orelse {
        try self.attn_dq.put(self.allocator, key, null);
        return null;
    };
    try self.attn_dq.put(self.allocator, key, copy);
    if (!decode_attn_quant.attn_dq_engaged) {
        decode_attn_quant.attn_dq_engaged = true;
        log.info("[decode-attn-quant] engaged: dense attention projections -> int8 g32 side copies (decode-only, lossy; --no-decode-attn-quant restores dense)\n", .{});
    }
    if (nvfp4 and !decode_attn_quant.attn_dq_nvfp4_engaged) {
        decode_attn_quant.attn_dq_nvfp4_engaged = true;
        const nl: u32 = @intCast(self.config.num_hidden_layers);
        log.info("[decode-attn-quant] nvfp4-g16 tail engaged from layer {d}/{d}\n", .{ decode_attn_quant.attnDqNvfp4From(nl), nl });
    }
    return copy;
}

pub inline fn rmsNorm(self: *const Trunk, x: mlx.mlx_array, w: mlx.mlx_array) !mlx.mlx_array {
    var result = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rms_norm(&result, x, w, self.config.rms_norm_eps, self.s));
    return result;
}

pub fn silu(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, x, self.s));
    var result = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&result, x, sig, self.s));
    return result;
}

/// silu(gate) * up: the one fused kernel, else the two ops.
pub fn computeGeglu(self: *const Trunk, gate: mlx.mlx_array, up: mlx.mlx_array) !mlx.mlx_array {
    if (try fusedSwiGLU(self.s, gate, up)) |fused| return fused;
    const activated = try self.silu(gate);
    defer _ = mlx.mlx_array_free(activated);
    var result = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&result, activated, up, self.s));
    return result;
}

pub fn denseMLP(self: *Trunk, x: mlx.mlx_array, dw: *const DenseMlpWeights) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| rows *= d;
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    if (dw.gu.w.ctx != null and self.rowGroupServes(rows)) {
        const both = try self.qmatmul(x, dw.gu.w, dw.gu.s, dw.gu.b);
        defer _ = mlx.mlx_array_free(both);
        if (dw.gu.widths[0] == dw.gu.widths[1]) {
            if (try swigluJoined(self.s, both)) |act| {
                defer _ = mlx.mlx_array_free(act);
                return self.qmatmul(act, dw.down_w, dw.down_s, dw.down_b);
            }
        }
        try dw.gu.part(&gate, both, 0, self.s);
        try dw.gu.part(&up, both, 1, self.s);
    } else {
        gate = try self.qmatmul(x, dw.gate_w, dw.gate_s, dw.gate_b);
        up = try self.qmatmul(x, dw.up_w, dw.up_s, dw.up_b);
    }
    const activated = try self.computeGeglu(gate, up);
    defer _ = mlx.mlx_array_free(activated);
    return self.qmatmul(activated, dw.down_w, dw.down_s, dw.down_b);
}

/// The token rows `[B, L, hidden]` in the activation dtype (dense bf16 tables gathered as they are).
pub fn embedding(self: *const Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    if (self.emb_w.ctx == null) return error.MissingWeight;
    const id_shape = mlx.getShape(token_ids);
    const batch = id_shape[0];
    const seq_len = id_shape[1];
    var flat_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_ids);
    try mlx.check(mlx.mlx_reshape(&flat_ids, token_ids, &[_]c_int{batch * seq_len}, 1, self.s));
    var taken_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken_w);
    try mlx.check(mlx.mlx_take_axis(&taken_w, self.emb_w, flat_ids, 0, self.s));
    var emb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb);
    if (self.emb_s.ctx == null) {
        try mlx.check(mlx.mlx_astype(&emb, taken_w, .bfloat16, self.s));
    } else if (mlx_gguf.kernels.infoOf(self.emb_w, self.emb_s)) |info| {
        emb = try mlx_gguf.kernels.dequantize(info.ty, taken_w, self.actDtype(), self.s);
    } else {
        var taken_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken_s);
        try mlx.check(mlx.mlx_take_axis(&taken_s, self.emb_s, flat_ids, 0, self.s));
        // Bias-less modes (nvfp4/mxfp4/mxfp8) carry no biases to gather.
        var taken_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken_b);
        if (self.emb_b.ctx != null) try mlx.check(mlx.mlx_take_axis(&taken_b, self.emb_b, flat_ids, 0, self.s));
        const emb_qp = self.quantParamsHinted(self.emb_w, self.emb_s, self.config.hidden_size);
        try mlx.check(mlx.mlx_dequantize(
            &emb,
            taken_w,
            taken_s,
            taken_b,
            mlx.mlx_optional_int.some(@intCast(emb_qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(emb_qp.bits)),
            emb_qp.mode.cstr(),
            .{},
            .{ .value = self.actDtype(), .has_value = true },
            self.s,
        ));
    }
    var reshaped = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&reshaped, emb, &[_]c_int{ batch, seq_len, @intCast(self.config.hidden_size) }, 3, self.s));
    return reshaped;
}

/// A prefill chunk's media rows spliced at the placeholder ids (as encoded: no rescale), from `vision_splice_offset`.
pub fn applyVisionEmbeddingsWith(self: *Trunk, ctx: *ForwardCtx, h: mlx.mlx_array, token_ids: mlx.mlx_array) !mlx.mlx_array {
    const cfg = &self.config;
    if (mlx.getShape(h)[1] <= 1) return h;
    const ve = ctx.vision_embeddings orelse return h;
    if (cfg.image_token_id == 0 and cfg.audio_token_id == 0 and cfg.video_token_id == 0) return h;
    return spliceVisionRows(h, token_ids, ve, cfg.image_token_id, cfg.audio_token_id, cfg.video_token_id, ctx.vision_splice_offset, self.s);
}

/// The head over a hidden of another dtype (a draft's), cast to the trunk's activation dtype first.
pub fn lmHeadForeign(self: *Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(x) == self.actDtype()) return self.lmHeadProject(x);
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_astype(&xc, x, self.actDtype(), self.s));
    return self.lmHeadProject(xc);
}
test "trunk qmatmul: a ternary 2-bit pack routes through qmv2; without the flag it stays stock" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const n: c_int = 2048;
    const k: c_int = 512;
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    const codes = try std.testing.allocator.alloc(u32, @divExact(2048 * 512, 16));
    defer std.testing.allocator.free(codes);
    for (codes) |*wd| wd.* = rnd.int(u32);
    const scv = try std.testing.allocator.alloc(f32, @divExact(2048 * 512, 128));
    defer std.testing.allocator.free(scv);
    for (scv) |*e| e.* = 0.01 + 0.01 * rnd.float(f32);
    var xv: [2 * 512]f32 = undefined;
    for (&xv) |*e| e.* = rnd.floatNorm(f32);
    const w = mlx.mlx_array_new_data(codes.ptr, &[_]c_int{ n, @divExact(k, 16) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w);
    const sc32 = mlx.mlx_array_new_data(scv.ptr, &[_]c_int{ n, @divExact(k, 128) }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_astype(&sc, sc32, .bfloat16, s));
    // bias = +scale: the ternary kernel never reads biases, so it disagrees with stock by construction.
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_copy(&bi, sc, s));
    const x32 = mlx.mlx_array_new_data(&xv, &[_]c_int{ 1, 2, k }, 3, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));

    @import("../../../mlx/device.zig").device_gen_override = .{ .gen = 13, .phone = false };
    defer @import("../../../mlx/device.zig").device_gen_override = null;
    var xfm: Trunk = undefined;
    xfm.outside = null;
    xfm.w8a8 = .{};
    xfm.s = s;
    xfm.bits_cache = .{};
    xfm.config = std.mem.zeroes(@TypeOf(xfm.config));
    xfm.config.quant_mode = .affine;
    xfm.config.quant_bits = 2;
    xfm.config.quant_group_size = 128;

    const kernel = (try qmv2.qmm(x, w, sc, bi, 2, 128, true, false, s)).?;
    defer _ = mlx.mlx_array_free(kernel);
    const stock = try qmatmulBits(x, w, sc, bi, 2, 128, .affine, s);
    defer _ = mlx.mlx_array_free(stock);
    {
        // The two paths must be tellable apart, or the routing check below is vacuous.
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, kernel, stock, false, s));
        var same = true;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(!same);
    }
    for ([_]bool{ true, false }) |flag| {
        xfm.ternary_2bit = flag;
        const got = try xfm.qmatmul(x, w, sc, bi);
        defer _ = mlx.mlx_array_free(got);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, got, if (flag) kernel else stock, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
    }
}

test "addRowDeltas: base rows untouched, adapter rows take their own delta" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = std.testing.allocator;
    var t: Trunk = undefined;
    t.adapters = .empty;
    t.active_adapter = null;
    t.s = s;
    t.allocator = a;
    t.row_delta_parts = .empty;
    defer t.row_delta_parts.deinit(a);
    defer t.adapters.deinit(a);
    // Adapter 7's q delta: at [4, 1] all ones, bt [1, 4] all ones, scale 1 -- x @ at @ bt = row sum.
    var at_h = [_]f32{ 1, 1, 1, 1 };
    var bt_h = [_]f32{ 1, 1, 1, 1 };
    const at32 = mlx.mlx_array_new_data(&at_h, &[_]c_int{ 4, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(at32);
    const bt32 = mlx.mlx_array_new_data(&bt_h, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(bt32);
    var at = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(at);
    var bt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bt);
    try mlx.check(mlx.mlx_astype(&at, at32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&bt, bt32, .bfloat16, s));
    const set = try a.create(trunk_mod.AdapterSet);
    defer a.destroy(set);
    set.* = .{ .id = 7 };
    set.refs = try a.alloc(trunk_mod.LayerLora, 1);
    defer a.free(set.refs);
    set.refs[0] = .{ .q = .{ .at = at, .bt = bt, .scale = 1 } };
    try t.adapters.put(a, 7, set);
    // Two rows: row 0 is the base (id 0), row 1 adapter 7.
    var x_h = [_]f32{ 1, 2, 3, 4, 1, 1, 1, 1 };
    const x32 = mlx.mlx_array_new_data(&x_h, &[_]c_int{ 2, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));
    var y_h = [_]f32{ 10, 10, 10, 10, 20, 20, 20, 20 };
    const y32 = mlx.mlx_array_new_data(&y_h, &[_]c_int{ 2, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(y32);
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&y, y32, .bfloat16, s));
    t.row_adapter_ids = &.{ 0, 7 };
    const out = try t.addRowDeltas(y, x, 0, "q");
    defer _ = mlx.mlx_array_free(out);
    // The result is bf16: cast to f32 before reading its data.
    var outf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(outf);
    try mlx.check(mlx.mlx_astype(&outf, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(outf));
    const oh = mlx.mlx_array_data_float32(outf).?;
    // Row 0 keeps y; row 1 adds x's row sum (4) to every element.
    // bf16 storage rounds 10 to 10.0156: the bar is its own step, not exactness.
    for (oh[0..4], [_]f32{ 10, 10, 10, 10 }) |got, want| try std.testing.expectApproxEqAbs(want, got, 0.05);
    for (oh[4..8], [_]f32{ 24, 24, 24, 24 }) |got, want| try std.testing.expectApproxEqAbs(want, got, 0.05);
}

fn soloProjection(d: @import("../../../mlx/device.zig").Device, hidden: u32, k: u32, elems: usize) bool {
    return d.nax and d.dies == 2 and hidden == 2048 and elems == k and (k == 512 or k == 2048 or k == 4096);
}

test "qwen4 solo projection only narrows whole passes on the dual-die NAX GPU" {
    const d = @import("../../../mlx/device.zig").Device{ .nax = true, .dies = 2 };
    for ([_]u32{ 512, 2048, 4096 }) |k| try std.testing.expect(soloProjection(d, 2048, k, k));
    try std.testing.expect(!soloProjection(d, 2048, 2048, 4096));
    try std.testing.expect(!soloProjection(d, 2048, 1856, 1856));
    try std.testing.expect(!soloProjection(d, 4096, 4096, 4096));
    try std.testing.expect(!soloProjection(.{ .nax = true }, 2048, 2048, 2048));
    try std.testing.expect(!soloProjection(.{ .dies = 2 }, 2048, 2048, 2048));
}
