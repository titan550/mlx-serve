//! Runtime (unfolded) LoRA adapters on a qwen4_exp trunk: attention q/k/v/o, the shared expert's
//! gate/up/down, hybrid layers' linear projections, and routed-expert deltas. An adapter is
//! selected per forward by `Forward.adapter_id` (0 = base trunk) and loaded on demand either from
//! the launch's `--lora` or from the request-level adapter registry (`sdk/weights/lora.zig`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const lora = @import("../../sdk/weights/lora.zig");
const env = @import("../../env.zig");
const trunk_mod = @import("trunk.zig");
const Trunk = trunk_mod.Trunk;

/// Wire the trunk's on-demand loader and attach the launch's `--lora` adapter when the launch names one.
pub fn attach(trunk: *Trunk, model_dir: []const u8) !void {
    trunk.adapter_loader = &ensureRuntime;
    const launch = lora.launchFor(model_dir);
    if (!launch.any()) return;
    if (launch.single) |single| {
        const at = try lora.LaunchAttach.openSpec(single.path, single.scale, .qwen4_exp, .bfloat16, trunk.s);
        try addSet(trunk, lora.launchAdapterId(model_dir), at, model_dir);
    }
}

fn ensureRuntime(trunk: *Trunk, id: u64) anyerror!void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (lora.runtimeAdapter(id, &path_buf)) |spec| {
        try checkAdapterMemory(spec.path);
        const at = try lora.LaunchAttach.openSpec(spec.path, spec.scale, .qwen4_exp, .bfloat16, trunk.s);
        try addSet(trunk, id, at, null);
        return;
    }
    if (lora.runtimeIdExists(id)) return error.AdapterStale;
    for (lora.launchModules()) |m| {
        if (m.id != id) continue;
        const fresh = lora.packageAwareFingerprint(m.path, m.manifest_hash) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.BadAdapterManifest => return error.AdapterStale,
        };
        if (!m.fingerprint.eql(fresh)) return error.AdapterStale;
        try checkAdapterMemory(m.path);
        const at = try lora.LaunchAttach.openSpec(m.path, m.scale, .qwen4_exp, .bfloat16, trunk.s);
        try addSet(trunk, id, at, null);
        return;
    }
    return error.UnknownAdapter;
}

fn checkAdapterMemory(path: []const u8) !void {
    const file = lora.specFileBytes(path);
    if (file == 0) return;
    const avail = @import("../../sdk/util/system.zig").getLoadRoomBytes();
    // A stacked routed-expert attach holds transposed copies plus an f32 transient: bill three files;
    // an attention-only attach holds one transposed copy.
    const copies = lora.attachCopyCount(path);
    // The fold bills its requantized copies into `live_bytes` when it happens (`foldIfHot`); reserving them here too
    // would bill the same bytes twice for an adapter that never folds. The 64 MiB covers the attach's f32 transient
    // while the stacked routed-expert copies are built.
    if (avail > 0 and file * copies + (64 << 20) > avail) return error.InsufficientMemory;
}

fn addSet(trunk: *Trunk, id: u64, at: lora.LaunchAttach, launch_dir: ?[]const u8) !void {
    const set = try trunk.allocator.create(trunk_mod.AdapterSet);
    set.* = .{ .id = id, .attach = at, .pinned = launch_dir != null };
    errdefer {
        set.deinit(trunk.allocator);
        trunk.allocator.destroy(set);
    }
    const att = &set.attach.?;
    const refs = try trunk.allocator.alloc(trunk_mod.LayerLora, @intCast(trunk.config.num_hidden_layers));
    set.refs = refs;
    for (refs, 0..) |*row, i| {
        row.* = .{
            .q = try refAt(trunk, att, &set.owned, i, "self_attn.q_proj"),
            .k = try refAt(trunk, att, &set.owned, i, "self_attn.k_proj"),
            .v = try refAt(trunk, att, &set.owned, i, "self_attn.v_proj"),
            .o = try refAt(trunk, att, &set.owned, i, "self_attn.o_proj"),
            .shared_gate = try refAt(trunk, att, &set.owned, i, "mlp.shared_expert.gate_proj"),
            .shared_up = try refAt(trunk, att, &set.owned, i, "mlp.shared_expert.up_proj"),
            .shared_down = try refAt(trunk, att, &set.owned, i, "mlp.shared_expert.down_proj"),
            .experts_gate_up = try refAt(trunk, att, &set.owned, i, "mlp.experts.gate_up_proj"),
            .experts_down = try refAt(trunk, att, &set.owned, i, "mlp.experts.down_proj"),
            .lin_qkv = try refAt(trunk, att, &set.owned, i, "linear_attn.in_proj_qkv"),
            .lin_z = try refAt(trunk, att, &set.owned, i, "linear_attn.in_proj_z"),
            .lin_out = try refAt(trunk, att, &set.owned, i, "linear_attn.out_proj"),
            .lin_a = try refAt(trunk, att, &set.owned, i, "linear_attn.in_proj_a"),
            .lin_b = try refAt(trunk, att, &set.owned, i, "linear_attn.in_proj_b"),
        };
    }
    var has_trunk = false;
    for (refs) |row| {
        if (row.q != null or row.k != null or row.v != null or row.o != null or
            row.shared_gate != null or row.shared_up != null or row.shared_down != null or
            row.experts_gate_up != null or row.experts_down != null or
            row.lin_qkv != null or row.lin_z != null or row.lin_out != null or row.lin_a != null or row.lin_b != null)
        {
            has_trunk = true;
            break;
        }
    }
    if (att.ad.file.find("lm_head")) |e| {
        const sh_a = mlx.getShape(e.at);
        const sh_b = mlx.getShape(e.bt);
        const hidden: c_int = @intCast(trunk.config.hidden_size);
        const vocab: c_int = @intCast(trunk.config.vocab_size);
        if (sh_a.len != 2 or sh_b.len != 2 or sh_a[1] != sh_b[0] or sh_a[0] != hidden or sh_b[1] != vocab) {
            log.err("[lora] lm_head A {any} / B {any} do not fit [{d} -> {d}]\n", .{ sh_a, sh_b, hidden, vocab });
            return error.LoraShape;
        }
        set.lm_head = try lora.textRef(e.at, e.bt, null, 0, e.scale, .bfloat16, trunk.s);
        att.taken += 1;
        att.n += 1;
    }
    for (refs, 0..) |row, i| {
        const mlp = &trunk.moe_layers[i].mlp;
        switch (mlp.*) {
            .moe => |*mw| try set.by_mw.put(trunk.allocator, mw, row),
            .dense => {},
        }
    }
    // The fold is the traffic detector's decision, taken on a hot adapter's activation (`activateAdapter`), not at
    // attach: a cold adapter would pay for folded copies it may never serve.
    if (launch_dir) |dir| {
        try att.finish(dir);
    } else if (att.taken != att.ad.file.entries.len) return error.LoraUnmatched;
    set.bytes = set.measureBytes();
    try trunk.registerAdapter(set);
    if (launch_dir != null) trunk.launch_id = id;
    if (launch_dir != null and !has_trunk) {
        trunk.launch_lm_head = set.lm_head;
        trunk.lm_head_lora = set.lm_head;
    }
    // A launch adapter naming trunk projections applies to decisions only: chat runs adapter 0, base trunk.
    if (launch_dir != null and has_trunk) log.warn("[lora] launch adapter applies to /v1/decisions only; name it per request or use --lora-module for chat\n", .{});
}

/// Merge an adapter's attention targets into requantized copies: one dequantize, one delta, one requantize per
/// target at attach, so its decode reads merged weights instead of applying the delta per token.
pub fn foldAttention(trunk: *Trunk, set: *trunk_mod.AdapterSet) !?[]trunk_mod.Folded {
    const folded = try trunk.allocator.alloc(trunk_mod.Folded, @intCast(trunk.config.num_hidden_layers));
    var made: usize = 0;
    // Shared folds are staged here and committed with the attention rows only once the whole fold succeeds.
    const SharedMap = @TypeOf(@as(trunk_mod.AdapterSet, undefined).folded_shared);
    var pending_shared: SharedMap = .empty;
    defer pending_shared.deinit(trunk.allocator);

    errdefer {
        for (folded[0..made]) |*row| row.deinit();
        trunk.allocator.free(folded);
        var pit = pending_shared.valueIterator();
        while (pit.next()) |f| f.deinit();
    }
    var any = false;
    for (folded, 0..) |*row, i| {
        row.* = .{};
        made += 1;
        const ref = &set.refs[i];
        const attn = trunk.moe_layers[i].attn;
        if (attn == .full) {
            const fa = &attn.full;
            if (ref.q) |*r| if (try foldOne(trunk, fa.q_w, fa.q_s, fa.q_b, r)) |t| {
                row.q = t;
                any = true;
            };
            if (ref.k) |*r| if (try foldOne(trunk, fa.k_w, fa.k_s, fa.k_b, r)) |t| {
                row.k = t;
                any = true;
            };
            if (ref.v) |*r| if (try foldOne(trunk, fa.v_w, fa.v_s, fa.v_b, r)) |t| {
                row.v = t;
                any = true;
            };
            if (ref.o) |*r| if (try foldOne(trunk, fa.o_w, fa.o_s, fa.o_b, r)) |t| {
                row.o = t;
                any = true;
            };
            // The joined q|k|v GEMM serves one matmul; fold it when all three parts folded and clear their refs, so
            // the fused path re-enables instead of declining on ref presence.
            if (row.q != null and row.k != null and row.v != null and fa.qkv.w.ctx != null) {
                if (try foldJoined(trunk, fa.qkv.w, fa.qkv.s, fa.qkv.b, &.{ &ref.q.?, &ref.k.?, &ref.v.? })) |t| {
                    row.qkv = t;
                    any = true;
                }
            }
        } else if (attn == .linear) {
            const la = &attn.linear;
            if (ref.lin_out) |*r| if (try foldOne(trunk, la.out_w, la.out_s, la.out_b, r)) |t| {
                row.lin_out = t;
                any = true;
            };
        }
        switch (trunk.moe_layers[i].mlp) {
            .moe => |*mw| {
                if (ref.shared_gate != null or ref.shared_up != null or ref.shared_down != null) {
                    var f: trunk_mod.SharedFold = .{};
                    errdefer f.deinit();
                    if (ref.shared_gate) |*r| if (try foldOne(trunk, mw.shared_gate_w, mw.shared_gate_s, mw.shared_gate_b, r)) |t| {
                        f.gate = t;
                    };
                    if (ref.shared_up) |*r| if (try foldOne(trunk, mw.shared_up_w, mw.shared_up_s, mw.shared_up_b, r)) |t| {
                        f.up = t;
                    };
                    if (ref.shared_down) |*r| if (try foldOne(trunk, mw.shared_down_w, mw.shared_down_s, mw.shared_down_b, r)) |t| {
                        f.down = t;
                    };
                    // The joined gate|up GEMM re-enables once both parts fold: clear their refs with the merge.
                    if (f.gate != null and f.up != null and mw.shared_gu.w.ctx != null) {
                        if (try foldJoined(trunk, mw.shared_gu.w, mw.shared_gu.s, mw.shared_gu.b, &.{ &ref.shared_gate.?, &ref.shared_up.? })) |t| {
                            f.gu = t;
                        }
                    }
                    if (f.gate != null or f.up != null or f.down != null or f.gu != null) {
                        try pending_shared.put(trunk.allocator, mw, f);
                        any = true;
                    }
                }
            },
            .dense => {},
        }
    }
    if (!any) {
        for (folded) |*row| row.deinit();
        trunk.allocator.free(folded);
        var pit = pending_shared.valueIterator();
        while (pit.next()) |f| f.deinit();
        return null;
    }
    // Shared-KV entries written before the fold live in the base namespace: move its epoch BEFORE the weights change.
    lora.bumpSharedEpochIfWritten(set.id);
    // The whole fold succeeded: commit the shared folds with the attention rows.
    var sit = pending_shared.iterator();
    while (sit.next()) |entry| {
        set.folded_shared.put(trunk.allocator, entry.key_ptr.*, entry.value_ptr.*) catch |e| {
            log.warn("[fold] adapter {d}: shared fold commit failed: {s}\n", .{ set.id, @errorName(e) });
            entry.value_ptr.deinit();
        };
    }
    // Clear the parts' refs only after the whole fold succeeded: a failed fold must leave the unfolded path intact.
    for (folded, 0..) |row, i| {
        const ref = &set.refs[i];
        if (row.qkv != null) {
            ref.q = null;
            ref.k = null;
            ref.v = null;
        }
        if (row.o != null) ref.o = null;
        if (row.lin_out != null) ref.lin_out = null;
        switch (trunk.moe_layers[i].mlp) {
            .moe => |*mw| {
                if (set.folded_shared.get(mw)) |f| {
                    // The joined gu fold replaces both parts: clear them only then, so the unfolded path keeps serving
                    // the deltas when the joined fold declined (a dense joined scale).
                    if (f.gu != null) {
                        ref.shared_gate = null;
                        ref.shared_up = null;
                    }
                    if (f.down != null) ref.shared_down = null;
                    set.folded_shared_consumed = true;
                }
            },
            .dense => {},
        }
    }
    // The per-layer `by_mw` copies must drop the same shared refs the folded triples replace.
    var bit = set.by_mw.iterator();
    while (bit.next()) |entry| {
        if (set.folded_shared.get(entry.key_ptr.*)) |f| {
            if (f.gu != null) {
                entry.value_ptr.shared_gate = null;
                entry.value_ptr.shared_up = null;
            }
            if (f.down != null) entry.value_ptr.shared_down = null;
        }
    }
    return folded;
}

/// A zero delta leaves the base weight unchanged, so the fold is a no-op: skip the requantize.
fn isZeroDelta(s: mlx.mlx_stream, delta: mlx.mlx_array) !bool {
    var absd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(absd);
    try mlx.check(mlx.mlx_abs(&absd, delta, s));
    var mx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_max(&mx, absd, false, s));
    var mx32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx32);
    try mlx.check(mlx.mlx_astype(&mx32, mx, .float32, s));
    try mlx.check(mlx.mlx_array_eval(mx32));
    const ptr = mlx.mlx_array_data_float32(mx32) orelse return false;
    return ptr[0] == 0;
}

/// `base` + `scale * btᵀ @ atᵀ`, requantized on the base's own grid; the delta is rounded, so the fold is LOSSY.
fn foldOne(trunk: *Trunk, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, ref: *const lora.Ref) !?trunk_mod.QuantTriple {
    // A ternary pack's kernels never read biases, and a dense base has no quant grid to requantize on: both stay
    // unfolded rather than fold into a layout their kernels misread.
    if (trunk.ternary_2bit or sc.ctx == null) return null;
    const qp = trunk.quantParamsHinted(w, sc, @intCast(mlx.getShape(ref.at)[0]));
    // MLX's dequantize/quantize pair implements affine and fp4 only: a gguf-coded base keeps the unfolded path.
    if (qp.mode != .affine and !qp.mode.isFp4()) return null;
    const gs = mlx.mlx_optional_int.some(@intCast(qp.group_size));
    const bits = mlx.mlx_optional_int.some(@intCast(qp.bits));
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, w, sc, bi, gs, bits, qp.mode.cstr(), .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, trunk.s));
    const delta = try deltaOf(trunk.s, ref);
    defer _ = mlx.mlx_array_free(delta);
    if (try isZeroDelta(trunk.s, delta)) return null;
    var merged = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_add(&merged, dq, delta, trunk.s));
    var vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_quantize(&vec, merged, gs, bits, qp.mode.cstr(), .{ .ctx = null }, trunk.s));
    var qw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qw);
    var qs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qs);
    var qb = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qb);
    try mlx.check(mlx.mlx_vector_array_get(&qw, vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qs, vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&qb, vec, 2));
    return trunk_mod.QuantTriple{ .w = qw, .s = qs, .b = qb };
}

/// `scale * btᵀ @ atᵀ`, the weight delta in `[out, in]`; the caller frees it.
fn deltaOf(s: mlx.mlx_stream, ref: *const lora.Ref) !mlx.mlx_array {
    var bt_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bt_t);
    try mlx.check(mlx.mlx_transpose_axes(&bt_t, ref.bt, &[_]c_int{ 1, 0 }, 2, s));
    var at_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(at_t);
    try mlx.check(mlx.mlx_transpose_axes(&at_t, ref.at, &[_]c_int{ 1, 0 }, 2, s));
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_matmul(&delta, bt_t, at_t, s));
    // A bf16 scalar keeps the merged array bf16, so quantize returns the base pack's bf16 scales; an f32 scalar
    // promotes it and the scales land f32, which the quantized-matmul fast path declines.
    const scale_f32 = mlx.mlx_array_new_float(ref.scale);
    defer _ = mlx.mlx_array_free(scale_f32);
    var scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scale);
    try mlx.check(mlx.mlx_astype(&scale, scale_f32, .bfloat16, s));
    var scaled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, delta, scale, s));
    return scaled;
}

/// A joined projection (`q|k|v`, shared `gate|up`): the base weight plus every part's delta concatenated along the
/// output rows, requantized on the base's grid.
fn foldJoined(trunk: *Trunk, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, refs: []const *const lora.Ref) !?trunk_mod.QuantTriple {
    if (trunk.ternary_2bit or sc.ctx == null) return null;
    const qp = trunk.quantParamsHinted(w, sc, @intCast(mlx.getShape(refs[0].at)[0]));
    if (qp.mode != .affine and !qp.mode.isFp4()) return null;
    const gs = mlx.mlx_optional_int.some(@intCast(qp.group_size));
    const bits = mlx.mlx_optional_int.some(@intCast(qp.bits));
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, w, sc, bi, gs, bits, qp.mode.cstr(), .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, trunk.s));
    var parts: [4]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (parts[0..n]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    for (refs) |r| {
        parts[n] = try deltaOf(trunk.s, r);
        n += 1;
    }
    const vec = mlx.mlx_vector_array_new_data(&parts, @intCast(n));
    defer _ = mlx.mlx_vector_array_free(vec);
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_concatenate_axis(&delta, vec, 0, trunk.s));
    var merged = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_add(&merged, dq, delta, trunk.s));
    var qvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_quantize(&qvec, merged, gs, bits, qp.mode.cstr(), .{ .ctx = null }, trunk.s));
    var qw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qw);
    var qs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qs);
    var qb = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qb);
    try mlx.check(mlx.mlx_vector_array_get(&qw, qvec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qs, qvec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&qb, qvec, 2));
    return .{ .w = qw, .s = qs, .b = qb };
}

test "lora fold: a merged triple is base + scale*btᵀ@atᵀ on the base's grid" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = std.testing.allocator;
    const out: c_int = 8;
    const in: c_int = 32;
    const rank: c_int = 2;
    var prng = std.Random.DefaultPrng.init(0xF01D);
    const r = prng.random();
    const base_h = try a.alloc(f32, @intCast(out * in));
    defer a.free(base_h);
    for (base_h) |*v| v.* = r.float(f32) - 0.5;
    const base_f32 = mlx.mlx_array_new_data(base_h.ptr, &[_]c_int{ out, in }, 2, .float32);
    defer _ = mlx.mlx_array_free(base_f32);
    var base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(base);
    try mlx.check(mlx.mlx_astype(&base, base_f32, .bfloat16, s));
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, base, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&w, qv, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, qv, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, qv, 2));
    const at_h = try a.alloc(f32, @intCast(in * rank));
    defer a.free(at_h);
    const bt_h = try a.alloc(f32, @intCast(rank * out));
    defer a.free(bt_h);
    for (at_h) |*v| v.* = r.float(f32) - 0.5;
    for (bt_h) |*v| v.* = r.float(f32) - 0.5;
    const at_f32 = mlx.mlx_array_new_data(at_h.ptr, &[_]c_int{ in, rank }, 2, .float32);
    defer _ = mlx.mlx_array_free(at_f32);
    const bt_f32 = mlx.mlx_array_new_data(bt_h.ptr, &[_]c_int{ rank, out }, 2, .float32);
    defer _ = mlx.mlx_array_free(bt_f32);
    var at = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(at);
    var bt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bt);
    try mlx.check(mlx.mlx_astype(&at, at_f32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&bt, bt_f32, .bfloat16, s));
    const ref: lora.Ref = .{ .at = at, .bt = bt, .scale = 0.5 };
    // expected = dequant(base) + delta, in f32
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, w, sc, bi, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    const delta = try deltaOf(s, &ref);
    defer _ = mlx.mlx_array_free(delta);
    var expected = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(expected);
    try mlx.check(mlx.mlx_add(&expected, dq, delta, s));
    // folded = quantize(expected) then dequantize, the same chain foldOne runs
    var fv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(fv);
    try mlx.check(mlx.mlx_quantize(&fv, expected, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
    var fw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fw);
    var fs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fs);
    var fb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fb);
    try mlx.check(mlx.mlx_vector_array_get(&fw, fv, 0));
    try mlx.check(mlx.mlx_vector_array_get(&fs, fv, 1));
    try mlx.check(mlx.mlx_vector_array_get(&fb, fv, 2));
    var folded = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(folded);
    try mlx.check(mlx.mlx_dequantize(&folded, fw, fs, fb, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    try mlx.check(mlx.mlx_array_eval(expected));
    try mlx.check(mlx.mlx_array_eval(folded));
    const eh = mlx.mlx_array_data_float32(expected).?;
    const fh = mlx.mlx_array_data_float32(folded).?;
    var worst: f32 = 0;
    for (eh[0..@intCast(out * in)], fh[0..@intCast(out * in)]) |e, f| worst = @max(worst, @abs(e - f));
    // The requantize rounds the merged matrix to 8-bit: the bar is the merged matrix's own scale (an affine grid's
    // step is scale / 127), not exactness. A wrong orientation or scale would miss by ~1, far past a grid step.
    var sc32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc32);
    try mlx.check(mlx.mlx_astype(&sc32, fs, .float32, s));
    try mlx.check(mlx.mlx_array_eval(sc32));
    const sh = mlx.mlx_array_data_float32(sc32).?;
    var max_scale: f32 = 0;
    for (sh[0..@intCast(mlx.mlx_array_size(sc32))]) |v| max_scale = @max(max_scale, @abs(v));
    // The merged matrix is bf16 and requantized to 8-bit: the error is bounded by the largest group scale, while a
    // wrong orientation or scale misses by ~1.
    try std.testing.expect(worst <= max_scale);
}

fn refAt(trunk: *Trunk, at: *lora.LaunchAttach, owned: *std.ArrayList(mlx.mlx_array), i: usize, name: []const u8) !?lora.Ref {
    const cfg = &trunk.config;
    const hidden: c_int = @intCast(cfg.hidden_size);
    var mbuf: [std.fs.max_path_bytes]u8 = undefined;
    const module = try std.fmt.bufPrint(&mbuf, "layers.{d}.{s}", .{ i, name });
    // A module the adapter does not name is absent, not a kind mismatch: check the file before the layer kind.
    if (at.ad.file.find(module) == null) return null;
    // Shared/routed-expert modules exist only on a MoE layer; on a dense pack they are unmatched, not dropped.
    if (std.mem.startsWith(u8, name, "mlp.experts.") or std.mem.startsWith(u8, name, "mlp.shared_expert.")) {
        if (trunk.moe_layers[i].mlp != .moe) return error.UnknownAdapterModule;
    }
    if (std.mem.startsWith(u8, name, "mlp.experts.")) {
        const inter: c_int = @intCast(cfg.moe_intermediate_size);
        if (std.mem.endsWith(u8, name, "gate_up_proj")) {
            return at.refStacked(i, name, hidden, inter * 2, @intCast(cfg.num_experts), owned, trunk.allocator);
        }
        return at.refStacked(i, name, inter, hidden, @intCast(cfg.num_experts), owned, trunk.allocator);
    }
    // Mismatch policy: a module the adapter does not name is ABSENT (null); a module naming the other attention kind,
    // or a shared/expert module on a dense pack, is UNMATCHED (an error), so a wrong-target adapter fails by name.
    if (std.mem.startsWith(u8, name, "self_attn.")) {
        switch (trunk.moe_layers[i].attn) {
            .full => {},
            .linear => return error.UnknownAdapterModule,
        }
    }
    if (std.mem.startsWith(u8, name, "linear_attn.")) {
        switch (trunk.moe_layers[i].attn) {
            .linear => {},
            .full => return error.UnknownAdapterModule,
        }
    }
    // q_proj carries the output gate: its rows are queries + gate (2x the head width).
    const attn_out: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
    const q_out: c_int = if (cfg.attn_output_gate) attn_out * 2 else attn_out;
    const kv_out: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
    // The shared expert's width is its own when the pack declares one.
    const inter: c_int = @intCast(if (cfg.shared_expert_intermediate_size > 0) cfg.shared_expert_intermediate_size else cfg.moe_intermediate_size);
    const v_out: c_int = @intCast(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    const qkv_out: c_int = @intCast(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    const dims: struct { in: c_int, out: c_int } = if (std.mem.endsWith(u8, name, "self_attn.q_proj"))
        .{ .in = hidden, .out = q_out }
    else if (std.mem.endsWith(u8, name, "self_attn.k_proj") or std.mem.endsWith(u8, name, "self_attn.v_proj"))
        .{ .in = hidden, .out = kv_out }
    else if (std.mem.endsWith(u8, name, "self_attn.o_proj"))
        .{ .in = attn_out, .out = hidden }
    else if (std.mem.endsWith(u8, name, "shared_expert.gate_proj") or std.mem.endsWith(u8, name, "shared_expert.up_proj"))
        .{ .in = hidden, .out = inter }
    else if (std.mem.endsWith(u8, name, "shared_expert.down_proj"))
        .{ .in = inter, .out = hidden }
    else if (std.mem.endsWith(u8, name, "linear_attn.in_proj_qkv"))
        .{ .in = hidden, .out = qkv_out }
    else if (std.mem.endsWith(u8, name, "linear_attn.in_proj_z"))
        .{ .in = hidden, .out = v_out }
    else if (std.mem.endsWith(u8, name, "linear_attn.out_proj"))
        .{ .in = v_out, .out = hidden }
    else if (std.mem.endsWith(u8, name, "linear_attn.in_proj_a") or std.mem.endsWith(u8, name, "linear_attn.in_proj_b"))
        .{ .in = hidden, .out = @intCast(cfg.linear_num_value_heads) }
    else
        return null;
    return at.refRaw(i, name, dims.in, dims.out, null, 0, owned, trunk.allocator);
}
