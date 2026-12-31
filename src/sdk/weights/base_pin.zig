//! Effective base digest for package pins (docs/adapter-traffic-design.md §Adapter surface): raw `config.json` bytes
//! plus the canonical semantic-diff override map over the geometry/quant/rope allowlist.

const std = @import("std");
const json_text = @import("../util/json_text.zig");

pub const tag = "mlx-serve-base-effective-v1\n";

const allowlist = [_][]const u8{
    "model_type", "architectures", "hidden_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "intermediate_size", "moe_intermediate_size",
    "shared_expert_intermediate_size", "num_experts", "num_experts_per_tok", "vocab_size",
    "max_position_embeddings", "rope_theta", "rope_scaling", "partial_rotary_factor", "rms_norm_eps",
    "sliding_window", "layer_types", "attention_bias", "tie_word_embeddings", "qk_norm", "hidden_act",
    "quantization", "quantization_config", "torch_dtype", "dtype", "text_config",
};

fn inAllow(k: []const u8) bool {
    for (allowlist) |a| if (std.mem.eql(u8, a, k)) return true;
    return false;
}

fn toF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

fn deepEqual(a: std.json.Value, b: std.json.Value) bool {
    const an = toF64(a);
    const bn = toF64(b);
    if (an != null and bn != null) return an.? == bn.?;
    if (@as(std.meta.Tag(std.json.Value), a) != @as(std.meta.Tag(std.json.Value), b)) return false;
    return switch (a) {
        .null => true,
        .bool => |x| x == b.bool,
        .string => |x| std.mem.eql(u8, x, b.string),
        .array => |x| blk: {
            if (x.items.len != b.array.items.len) break :blk false;
            for (x.items, b.array.items) |xi, yi| if (!deepEqual(xi, yi)) break :blk false;
            break :blk true;
        },
        .object => |x| blk: {
            if (x.count() != b.object.count()) break :blk false;
            var it = x.iterator();
            while (it.next()) |kv| {
                const bv = b.object.get(kv.key_ptr.*) orelse break :blk false;
                if (!deepEqual(kv.value_ptr.*, bv)) break :blk false;
            }
            break :blk true;
        },
        else => false,
    };
}

fn filterAllow(a: std.mem.Allocator, obj: std.json.ObjectMap, top: bool) !std.json.ObjectMap {
    var out: std.json.ObjectMap = .empty;
    var it = obj.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        if (!inAllow(k)) continue;
        if (std.mem.eql(u8, k, "text_config")) {
            if (!top) continue;
            if (kv.value_ptr.* == .object) try out.put(a, k, .{ .object = try filterAllow(a, kv.value_ptr.*.object, false) }) else try out.put(a, k, kv.value_ptr.*);
        } else {
            try out.put(a, k, kv.value_ptr.*);
        }
    }
    return out;
}

fn cloneValue(a: std.mem.Allocator, v: std.json.Value) !std.json.Value {
    return switch (v) {
        .object => |o| blk: {
            var out: std.json.ObjectMap = .empty;
            var it = o.iterator();
            while (it.next()) |kv| try out.put(a, kv.key_ptr.*, try cloneValue(a, kv.value_ptr.*));
            break :blk .{ .object = out };
        },
        .array => |arr| blk: {
            var out = std.json.Array.init(a);
            for (arr.items) |item| try out.append(try cloneValue(a, item));
            break :blk .{ .array = out };
        },
        else => v,
    };
}

fn mergeObjects(a: std.mem.Allocator, dst: *std.json.ObjectMap, src: std.json.ObjectMap) !void {
    var it = src.iterator();
    while (it.next()) |kv| {
        if (dst.getPtr(kv.key_ptr.*)) |p| {
            if (p.* == .object and kv.value_ptr.* == .object) {
                var child = p.object;
                try mergeObjects(a, &child, kv.value_ptr.object);
                p.* = .{ .object = child };
                continue;
            }
        }
        try dst.put(a, kv.key_ptr.*, try cloneValue(a, kv.value_ptr.*));
    }
}

/// The loader's merge site (`sdk/config/merge.zig`) deep-merges nested objects, so the digest mirrors it:
/// a nested override keeps the raw siblings it passes through. A `null` value is stored like any other value.
/// Parse like the loader does: bare `Infinity`/`NaN` are quoted first (`json_text`), duplicates rejected.
fn parseDoc(a: std.mem.Allocator, bytes: []const u8) !std.json.Value {
    const clean = json_text.quoteNonFiniteIfNeeded(a, bytes) catch return error.BadConfig;
    return std.json.parseFromSliceLeaky(std.json.Value, a, clean, .{ .duplicate_field_behavior = .@"error" }) catch return error.BadConfig;
}

fn applyOverrides(a: std.mem.Allocator, eff: *std.json.ObjectMap, raw: []const u8) !void {
    if (raw.len == 0) return;
    const v = parseDoc(a, raw) catch return error.BadOverride;
    if (v != .object) return error.BadOverride;
    try mergeObjects(a, eff, v.object);
}

/// ECMAScript-style shortest round-trip float text: integers up to 2^53 as digits, otherwise Ryu digits
/// in fixed notation iff the decimal exponent is in [-6, 21).
fn formatNumber(a: std.mem.Allocator, out: *std.ArrayList(u8), f_in: f64) !void {
    if (!std.math.isFinite(f_in)) return error.BadValue;
    if (f_in == 0) {
        try out.append(a, '0');
        return;
    }
    if (@floor(f_in) == f_in and @abs(f_in) <= 9007199254740992.0) {
        const iv: i64 = @intFromFloat(f_in);
        try out.print(a, "{d}", .{iv});
        return;
    }
    var buf: [64]u8 = undefined;
    const sci = std.fmt.bufPrint(&buf, "{e}", .{f_in}) catch return error.BadValue;
    var s = sci;
    var neg = false;
    if (s.len > 0 and s[0] == '-') {
        neg = true;
        s = s[1..];
    }
    const epos = std.mem.indexOfScalar(u8, s, 'e') orelse return error.BadValue;
    const mant = s[0..epos];
    const exp = std.fmt.parseInt(i32, s[epos + 1 ..], 10) catch return error.BadValue;
    var digits_buf: [64]u8 = undefined;
    var dlen: usize = 0;
    for (mant) |c| {
        if (c == '.') continue;
        if (dlen >= digits_buf.len) return error.BadValue;
        digits_buf[dlen] = c;
        dlen += 1;
    }
    while (dlen > 1 and digits_buf[dlen - 1] == '0') dlen -= 1;
    const digits = digits_buf[0..dlen];
    if (neg) try out.append(a, '-');
    if (exp >= -6 and exp < 21) {
        if (exp >= 0) {
            const int_len: usize = @intCast(exp + 1);
            if (digits.len <= int_len) {
                try out.appendSlice(a, digits);
                var i: usize = digits.len;
                while (i < int_len) : (i += 1) try out.append(a, '0');
            } else {
                try out.appendSlice(a, digits[0..int_len]);
                try out.append(a, '.');
                try out.appendSlice(a, digits[int_len..]);
            }
        } else {
            try out.appendSlice(a, "0.");
            var z: i32 = -exp - 1;
            while (z > 0) : (z -= 1) try out.append(a, '0');
            try out.appendSlice(a, digits);
        }
    } else {
        try out.append(a, digits[0]);
        if (digits.len > 1) {
            try out.append(a, '.');
            try out.appendSlice(a, digits[1..]);
        }
        try out.append(a, 'e');
        if (exp < 0) try out.append(a, '-');
        try out.print(a, "{d}", .{@as(u32, @intCast(if (exp < 0) -exp else exp))});
    }
}

fn canonicalValue(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer, .float, .number_string => {
            const f = toF64(v) orelse return error.BadValue;
            try formatNumber(a, out, f);
        },
        .string => |s| {
            try out.append(a, '"');
            for (s) |c| switch (c) {
                '"' => try out.appendSlice(a, "\\\""),
                '\\' => try out.appendSlice(a, "\\\\"),
                8 => try out.appendSlice(a, "\\b"),
                12 => try out.appendSlice(a, "\\f"),
                '\n' => try out.appendSlice(a, "\\n"),
                '\r' => try out.appendSlice(a, "\\r"),
                '\t' => try out.appendSlice(a, "\\t"),
                0...7, 11, 14...0x1f => try out.print(a, "\\u00{x:0>2}", .{c}),
                else => try out.append(a, c),
            };
            try out.append(a, '"');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(a, ',');
                try canonicalValue(a, out, item);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            var keys: std.ArrayList([]const u8) = .empty;
            defer keys.deinit(a);
            var it = obj.iterator();
            while (it.next()) |kv| try keys.append(a, kv.key_ptr.*);
            std.mem.sort([]const u8, keys.items, {}, struct {
                fn lt(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lt);
            try out.append(a, '{');
            for (keys.items, 0..) |k, i| {
                if (i > 0) try out.append(a, ',');
                try canonicalValue(a, out, .{ .string = k });
                try out.append(a, ':');
                try canonicalValue(a, out, obj.get(k).?);
            }
            try out.append(a, '}');
        },
    }
}

/// Canonical JSON of a value (tests / helper).
pub fn canonicalString(a: std.mem.Allocator, v: std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try canonicalValue(a, &out, v);
    return out.toOwnedSlice(a);
}

/// Reduced override map: semantic diff of the pre-default merged config against raw over the allowlist.
pub fn reducedOverrides(a: std.mem.Allocator, raw_bytes: []const u8, per_model: ?[]const u8, launch: ?[]const u8) !std.json.Value {
    const raw_value = parseDoc(a, raw_bytes) catch return error.BadConfig;
    if (raw_value != .object) return error.BadConfig;
    const raw_obj = raw_value.object;
    // The effective map is a DEEP CLONE of raw: the merge mutates nested maps in place, and the diff must
    // still compare against the pristine raw document.
    var eff: std.json.ObjectMap = .empty;
    var rit = raw_obj.iterator();
    while (rit.next()) |kv| try eff.put(a, kv.key_ptr.*, try cloneValue(a, kv.value_ptr.*));
    if (per_model) |ov| applyOverrides(a, &eff, ov) catch return error.BadOverride;
    if (launch) |ov| applyOverrides(a, &eff, ov) catch return error.BadOverride;
    var reduced: std.json.ObjectMap = .empty;
    for (allowlist) |k| {
        if (std.mem.eql(u8, k, "text_config")) {
            const rv = raw_obj.get(k);
            const ev = eff.get(k);
            if (rv == null and ev == null) continue;
            var r_cmp: ?std.json.Value = if (rv) |x| if (x == .object) .{ .object = try filterAllow(a, x.object, false) } else x else null;
            var e_cmp: ?std.json.Value = if (ev) |x| if (x == .object) .{ .object = try filterAllow(a, x.object, false) } else x else null;
            if (r_cmp) |x| if (x == .object and x.object.count() == 0) {
                r_cmp = null;
            };
            if (e_cmp) |x| if (x == .object and x.object.count() == 0) {
                e_cmp = null;
            };
            if (r_cmp == null) {
                if (e_cmp) |x| try reduced.put(a, k, x);
            } else if (e_cmp == null) {
                try reduced.put(a, k, .null);
            } else if (!deepEqual(r_cmp.?, e_cmp.?)) {
                try reduced.put(a, k, e_cmp.?);
            }
            continue;
        }
        const rv = raw_obj.get(k);
        const ev = eff.get(k);
        if (rv == null and ev == null) continue;
        if (ev == null) {
            try reduced.put(a, k, .null);
        } else if (rv == null) {
            try reduced.put(a, k, ev.?);
        } else if (!deepEqual(rv.?, ev.?)) {
            try reduced.put(a, k, ev.?);
        }
    }
    return .{ .object = reduced };
}

/// Effective digest for a loaded model: raw config bytes + the canonical reduced override map built from the
/// per-model and launch override layers. Null when config.json is unreadable or an override document is invalid.
pub fn effectiveDigestForModel(io: std.Io, a: std.mem.Allocator, model_path: []const u8, per_model: ?[]const u8, launch: ?[]const u8) ?[64]u8 {
    const path = std.fs.path.join(a, &.{ model_path, "config.json" }) catch return null;
    defer a.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return null;
    defer a.free(raw);
    var tree = std.heap.ArenaAllocator.init(a);
    defer tree.deinit();
    const ta = tree.allocator();
    const reduced = reducedOverrides(ta, raw, per_model, launch) catch return null;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(tag);
    h.update(raw);
    if (reduced.object.count() > 0) {
        const canon = canonicalString(ta, reduced) catch return null;
        h.update("\n--overrides--\n");
        h.update(canon);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}

pub fn effectiveDigest(io: std.Io, a: std.mem.Allocator, model_path: []const u8, overrides: ?[]const u8) ?[64]u8 {
    return effectiveDigestForModel(io, a, model_path, overrides, null);
}

// ── tests ──
const testing = std.testing;

test "effective digest: no override equals tag + raw; non-allowlisted override ignored" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":2048}" });
    const base = effectiveDigestForModel(testing.io, a, root, null, null).?;
    // decision_head is not on the allowlist: the digest must not change.
    const with_head = effectiveDigestForModel(testing.io, a, root, "{\"decision_head\":\"/x\"}", null).?;
    try testing.expectEqualStrings(&base, &with_head);
    // equal-to-raw override is dropped, same digest.
    const with_equal = effectiveDigestForModel(testing.io, a, root, "{\"hidden_size\":2048}", null).?;
    try testing.expectEqualStrings(&base, &with_equal);
    // geometry override changes the digest; launch layer is included.
    const with_geo = effectiveDigestForModel(testing.io, a, root, null, "{\"hidden_size\":4096}").?;
    try testing.expect(!std.mem.eql(u8, &base, &with_geo));
    // launch replaces model top-level keys wholesale.
    const both = effectiveDigestForModel(testing.io, a, root, "{\"hidden_size\":4096}", "{\"hidden_size\":8192}").?;
    const launch_only = effectiveDigestForModel(testing.io, a, root, null, "{\"hidden_size\":8192}").?;
    try testing.expectEqualStrings(&launch_only, &both);
}

test "canonical numbers follow ECMAScript thresholds and -0" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expectEqualStrings("1e-7", try canonicalString(a, .{ .float = 1e-7 }));
    try testing.expectEqualStrings("0.000001", try canonicalString(a, .{ .float = 1e-6 }));
    try testing.expectEqualStrings("100000000000000000000", try canonicalString(a, .{ .float = 1e20 }));
    try testing.expectEqualStrings("1e21", try canonicalString(a, .{ .float = 1e21 }));
    try testing.expectEqualStrings("0", try canonicalString(a, .{ .float = -0.0 }));
    try testing.expectEqualStrings("1", try canonicalString(a, .{ .float = 1.0 }));
    try testing.expectEqualStrings("1.5", try canonicalString(a, .{ .float = 1.5 }));
    try testing.expectEqualStrings("9007199254740992", try canonicalString(a, .{ .float = 9007199254740993.0 }));
}

test "reduced map: text_config filtered, containers full, null stored like the loader" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "{\"model_type\":\"qwen4_exp\",\"rope_scaling\":{\"factor\":2},\"text_config\":{\"hidden_size\":2048,\"quantization_config\":{\"bits\":4},\"junk\":1}}";
    const ov = "{\"text_config\":{\"hidden_size\":4096,\"quantization_config\":{\"bits\":8}},\"rope_scaling\":{\"factor\":4}}";
    const r = try reducedOverrides(a, raw, ov, null);
    const obj = r.object;
    try testing.expect(obj.get("rope_scaling") != null);
    try testing.expect(obj.get("text_config") != null);
    // The nested override is merged (raw siblings kept), and the pristine raw document is untouched.
    const canon = try canonicalString(a, r);
    try testing.expect(std.mem.indexOf(u8, canon, "\"hidden_size\":4096") != null);
    try testing.expect(std.mem.indexOf(u8, canon, "\"bits\":8") != null);
    try testing.expect(std.mem.indexOf(u8, canon, "junk") == null);
    const raw_again = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    try testing.expectEqual(@as(i64, 2048), raw_again.value.object.get("text_config").?.object.get("hidden_size").?.integer);
    // A null override is stored like the loader's merge (no deletion); a nested null stores null at that key.
    const rn = try reducedOverrides(a, raw, "{\"model_type\":null,\"text_config\":{\"quantization_config\":{\"bits\":null}}}", null);
    try testing.expect(rn.object.get("model_type") != null and rn.object.get("model_type").? == .null);
    const tc = rn.object.get("text_config").?.object;
    try testing.expect(tc.get("quantization_config").?.object.get("bits") != null and tc.get("quantization_config").?.object.get("bits").? == .null);
}
