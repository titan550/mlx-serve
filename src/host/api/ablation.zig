//! Adapter-selected directional ablation (Arditi et al. 2024): a package's `ablation` part (`direction.safetensors`
//! plus the manifest's pin, ceiling and default strength) validated against the served model, yielding the
//! request's `Forward.ablation` direction and the `X-Ablation` response header.

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const Request = @import("../../sdk/request/ablation.zig").Request;
const field_mod = @import("../../sdk/request/ablation.zig");
const Conn = @import("../http/conn.zig").Conn;
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const base_pin = @import("../../sdk/weights/base_pin.zig");

const max_hidden = 1 << 16;

pub const Profile = struct {
    name: []const u8,
    /// Unit direction `[hidden]`; empty when the profile was refused.
    direction: []const f32 = &.{},
    /// Lowercase hex sha256 of the pack's effective config (raw `config.json` plus overrides) the profile was computed on.
    config_sha256: [64]u8 = @splat('0'),
    /// The strength a request that names none runs: the one the profile was measured at.
    strength: f32 = 1,
    /// The strongest strength the profile's author found safe on its model; a request above it is refused by name.
    max_strength: f32 = field_mod.max_strength,
    /// Content hash of the tensor bytes.
    hash: u64 = 0,
};


const TensorError = error{ Malformed, ShapeMismatch, UnsupportedDtype, ZeroDirection, OutOfMemory };

/// The tensor `direction` of a safetensors file as a unit f32 vector of `hidden` values (`[hidden]` or `[1, hidden]`).
fn readDirection(a: std.mem.Allocator, bytes: []const u8, hidden: u32) TensorError![]f32 {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return error.Malformed;
    defer parsed.deinit();
    if (parsed.value != .object) return error.Malformed;
    const t = parsed.value.object.get("direction") orelse return error.Malformed;
    if (t != .object) return error.Malformed;
    const dtype = t.object.get("dtype") orelse return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    const offs = t.object.get("data_offsets") orelse return error.Malformed;
    if (dtype != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.Malformed;
    var n: u64 = 1;
    for (shape.array.items) |d| {
        if (d != .integer or d.integer < 0) return error.Malformed;
        n = std.math.mul(u64, n, @intCast(d.integer)) catch return error.Malformed;
    }
    const dims = shape.array.items;
    const shaped = (dims.len == 1 or (dims.len == 2 and dims[0].integer == 1)) and n == hidden;
    if (!shaped) return error.ShapeMismatch;
    const width: usize = if (std.mem.eql(u8, dtype.string, "F32")) 4 else if (std.mem.eql(u8, dtype.string, "F16") or std.mem.eql(u8, dtype.string, "BF16")) 2 else return error.UnsupportedDtype;
    const lo = offs.array.items[0];
    const hi = offs.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer > data.len) return error.Malformed;
    const raw = data[@intCast(lo.integer)..@intCast(hi.integer)];
    if (raw.len != hidden * width) return error.ShapeMismatch;
    const out = try a.alloc(f32, hidden);
    var norm: f64 = 0;
    for (out, 0..) |*o, i| {
        o.* = switch (width) {
            4 => @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)),
            else => if (dtype.string[0] == 'B')
                @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16)
            else
                @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)))),
        };
        if (!std.math.isFinite(o.*)) return error.Malformed;
        norm += @as(f64, o.*) * o.*;
    }
    if (norm < 1e-12) return error.ZeroDirection;
    const inv: f32 = @floatCast(1.0 / @sqrt(norm));
    for (out) |*o| o.* *= inv;
    return out;
}

/// The model a request runs on, as far as a profile cares.
pub const Served = struct {
    hidden: u32,
    /// The served plugin declares `Caps.ablation`.
    serves: bool,
    /// Lowercase hex sha256 of the pack's effective config; null when it could not be read.
    config_sha256: ?[64]u8,
};

/// A refusal: the HTTP status line and a message that never holds the key.
pub const Refusal = struct { status: []const u8, code: u16, msg: []const u8, reason: ?[]const u8 = null };

pub const Selected = struct {
    profile: *const Profile,
    strength: f32,

    pub fn request(self: Selected) Request {
        var h = std.hash.Wyhash.init(self.profile.hash);
        h.update(std.mem.asBytes(&self.strength));
        return .{ .direction = self.profile.direction, .strength = self.strength, .key = h.final() | 1 };
    }
};


/// The model-side checks for a selected profile: supported, same hidden size, same config digest. Null when
/// the profile can run on this model; otherwise the refusal message written into `msg_buf`.
pub fn profileRefusal(p: *const Profile, served: Served, msg_buf: []u8) ?[]const u8 {
    if (!served.serves) return "this model does not serve ablation";
    if (p.direction.len != served.hidden) return std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (hidden size {d}, the model's is {d})", .{ p.name, p.direction.len, served.hidden }) catch "ablation profile is for another model";
    const sha = served.config_sha256 orelse return "ablation: the model's config.json could not be read to check the profile";
    if (!std.mem.eql(u8, &sha, &p.config_sha256)) return std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (config.json digest differs)", .{p.name}) catch "ablation profile is for another model";
    return null;
}


fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 64)];
}

/// Lowercase hex sha256 of `lm`'s effective config (raw config + overrides), taken once per load.
pub fn effectiveModelDigest(io: std.Io, a: std.mem.Allocator, lm: *LoadedModel) ?[64]u8 {
    if (lm.effective_config_digest_state.load(.acquire) == 2) return lm.effective_config_digest;
    const config = lm.config orelse return null;
    const d = base_pin.effectiveDigestForModel(io, a, lm.path, config.config_overrides_applied, @import("../../sdk/config/model.zig").getConfigOverrides()) orelse return null;
    if (lm.effective_config_digest_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        lm.effective_config_digest = d;
        lm.effective_config_digest_state.store(2, .release);
    }
    return d;
}

/// Lowercase hex sha256 of `lm`'s `config.json`, read and hashed once per load; a request racing the first one hashes
/// its own copy.
pub fn modelDigest(io: std.Io, lm: *LoadedModel) ?[64]u8 {
    if (lm.config_digest_state.load(.acquire) == 2) return lm.config_digest;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = std.fs.path.join(a, &.{ lm.path, "config.json" }) catch return null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return null;
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    const d = std.fmt.bytesToHex(h, .lower);
    if (lm.config_digest_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        lm.config_digest = d;
        lm.config_digest_state.store(2, .release);
    }
    return d;
}

fn adapterRefusal(a: std.mem.Allocator, status: u16, reason: ?[]const u8, comptime fmt: []const u8, args: anytype) Refusal {
    return .{
        .status = if (status == 401) "401 Unauthorized" else "400 Bad Request",
        .code = status,
        .reason = reason,
        .msg = std.fmt.allocPrint(a, fmt, args) catch "adapter ablation refused",
    };
}


fn directionHidden(a: std.mem.Allocator, bytes: []const u8) TensorError!u32 {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return error.Malformed;
    defer parsed.deinit();
    if (parsed.value != .object) return error.Malformed;
    const t = parsed.value.object.get("direction") orelse return error.Malformed;
    if (t != .object) return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    if (shape != .array) return error.Malformed;
    var n: u64 = 1;
    for (shape.array.items) |d| {
        if (d != .integer or d.integer < 0) return error.Malformed;
        n = std.math.mul(u64, n, @intCast(d.integer)) catch return error.Malformed;
    }
    const dims = shape.array.items;
    if (!(dims.len == 1 or (dims.len == 2 and dims[0].integer == 1))) return error.ShapeMismatch;
    if (n == 0 or n > max_hidden) return error.ShapeMismatch;
    return @intCast(n);
}

/// Apply an adapter-selected ablation profile to `conn` from a package part: the direction tensor comes from the
/// part directory, the pin, ceiling and default strength from the package manifest.
pub fn applyPackageAdapter(conn: *Conn, lm: *LoadedModel, part_dir: []const u8, pin_hex: []const u8, max_strength: f32, default_strength: f32, strength_in: f32, name: []const u8, a: std.mem.Allocator) error{OutOfMemory}!?Refusal {
    const config = lm.config orelse return adapterRefusal(a, 400, "UnsupportedAdapterKindOnRoute", "this model does not serve ablation", .{});
    if (config.plugin == null or !config.plugin.?.parsed.caps.ablation) return adapterRefusal(a, 400, "UnsupportedAdapterKindOnRoute", "this model does not serve ablation", .{});
    const io = std.Io.Threaded.global_single_threaded.io();
    if (pin_hex.len != 64) return adapterRefusal(a, 400, "BadAdapterManifest", "ablation adapter '{s}': package pin is invalid", .{name});
    // Pin check precedes opening the part's tensor file.
    const eff = effectiveModelDigest(io, a, lm) orelse return adapterRefusal(a, 400, "AdapterBaseMismatch", "this model has no config.json digest for the package pin", .{});
    if (!std.mem.eql(u8, &eff, pin_hex)) return adapterRefusal(a, 400, "AdapterBaseMismatch", "adapter package base pin does not match the served model", .{});
    const tensor_path = std.fs.path.join(a, &.{ part_dir, "direction.safetensors" }) catch return error.OutOfMemory;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, tensor_path, a, .limited(64 << 20)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return adapterRefusal(a, 400, "BadAdapterManifest", "ablation adapter '{s}': direction.safetensors is unreadable", .{name}),
    };
    const hidden = directionHidden(a, bytes) catch return adapterRefusal(a, 400, "BadAdapterManifest", "ablation adapter '{s}': direction.safetensors is malformed", .{name});
    const owned = a.create(Profile) catch return error.OutOfMemory;
    owned.* = .{ .name = name, .max_strength = max_strength, .strength = default_strength };
    for (&owned.config_sha256, pin_hex) |*o, c| o.* = std.ascii.toLower(c);
    owned.direction = readDirection(a, bytes, hidden) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return adapterRefusal(a, 400, "BadAdapterManifest", "ablation adapter '{s}': direction.safetensors is malformed", .{name}),
    };
    var h = std.hash.Wyhash.init(0);
    h.update(bytes);
    owned.hash = h.final();
    const msg_buf = a.alloc(u8, 512) catch return error.OutOfMemory;
    const served: Served = .{ .hidden = config.hidden_size, .serves = true, .config_sha256 = eff };
    if (profileRefusal(owned, served, msg_buf)) |msg| return adapterRefusal(a, 400, "AdapterBaseMismatch", "{s}", .{msg});
    if (!(strength_in >= 0)) return adapterRefusal(a, 400, "BadAdapters", "ablation strength must be a number in [0, 30]", .{});
    if (strength_in > owned.max_strength) return adapterRefusal(a, 400, "AblationStrengthAboveCeiling", "ablation strength {d:.3} is above the ceiling of profile '{s}' ({d:.3})", .{ strength_in, owned.name, owned.max_strength });
    const sel: Selected = .{ .profile = owned, .strength = strength_in };
    if (strength_in > 0) conn.ablation = sel.request() else conn.ablation = null;
    conn.ablation_header_len = headerLine(&conn.ablation_header, sel).len;
    log.info("[ablation] profile={s} strength={d:.3} hash={x}{s}\n", .{ owned.name, strength_in, owned.hash, if (strength_in == 0) " (standard run)" else "" });
    return null;
}


/// The `X-Ablation` response header line (CRLF-terminated) for `sel`; the profile name is a directory name the
/// operator chose, kept to header-safe bytes.
pub fn headerLine(buf: []u8, sel: Selected) []const u8 {
    var name_buf: [64]u8 = undefined;
    const name = clip(sel.profile.name);
    for (name, 0..) |c, i| name_buf[i] = if (c > 0x20 and c < 0x7f and c != ';') c else '_';
    return std.fmt.bufPrint(buf, "X-Ablation: profile={s}; strength={d:.3}; hash={x:0>16}\r\n", .{ name_buf[0..name.len], sel.strength, sel.profile.hash }) catch "";
}

/// The raw `ablation` request field is retired: ablation is selected through `adapters`. A body that still carries
/// the field is refused by name rather than silently run unablated.
pub fn refuseOnSurface(root: std.json.ObjectMap) ?Refusal {
    if (root.get("ablation")) |v| {
        if (v == .null) return null;
    } else return null;
    return .{ .status = "400 Bad Request", .code = 400, .msg = "the raw ablation request field was removed; select an ablation package with adapters" };
}

/// Whether a raw JSON body carries the field (the Ollama routes, which translate the body and would drop it).
pub fn bodyNamesAblation(a: std.mem.Allocator, body: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object and (parsed.value.object.get("ablation") orelse return false) != .null;
}


// ── tests ──

const testing = std.testing;

fn safetensors(a: std.mem.Allocator, dtype: []const u8, shape: []const u8, data: []const u8) ![]u8 {
    const header = try std.fmt.allocPrint(a, "{{\"direction\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[0,{d}]}}}}", .{ dtype, shape, data.len });
    defer a.free(header);
    const out = try a.alloc(u8, 8 + header.len + data.len);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    @memcpy(out[8 + header.len ..], data);
    return out;
}

fn f32Bytes(comptime v: [4]f32) [16]u8 {
    var out: [16]u8 = undefined;
    for (v, 0..) |x, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(x), .little);
    return out;
}

test "readDirection: a valid tensor gives a unit direction; malformed, zero and wrong-shape refuse" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 3, 0, 4, 0 }));
    const dir = try readDirection(a, ok, 4);
    try testing.expectApproxEqAbs(@as(f32, 0.6), dir[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), dir[2], 1e-6);
    try testing.expectEqual(@as(u32, 4), try directionHidden(a, ok));
    const zero = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 0, 0, 0, 0 }));
    try testing.expectError(error.ZeroDirection, readDirection(a, zero, 4));
    const short = try safetensors(a, "F32", "[2]", &f32Bytes(.{ 1, 0, 0, 0 }));
    try testing.expectError(error.ShapeMismatch, readDirection(a, short, 4));
    const bad = try safetensors(a, "I32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 }));
    try testing.expectError(error.UnsupportedDtype, readDirection(a, bad, 4));
}

test "profileRefusal: refused, unsupported, wrong hidden size and wrong config digest" {
    const dir = [_]f32{ 1, 0, 0, 0 };
    var profile: Profile = .{ .name = "p", .direction = &dir, .config_sha256 = @splat('a') };
    const good_sha: [64]u8 = @splat('a');
    var buf: [256]u8 = undefined;
    try testing.expect(profileRefusal(&profile, .{ .hidden = 4, .serves = true, .config_sha256 = good_sha }, &buf) == null);
    try testing.expect(std.mem.indexOf(u8, profileRefusal(&profile, .{ .hidden = 4, .serves = false, .config_sha256 = good_sha }, &buf).?, "does not serve") != null);
    try testing.expect(std.mem.indexOf(u8, profileRefusal(&profile, .{ .hidden = 8, .serves = true, .config_sha256 = good_sha }, &buf).?, "hidden size") != null);
    const other_sha: [64]u8 = @splat('b');
    try testing.expect(std.mem.indexOf(u8, profileRefusal(&profile, .{ .hidden = 4, .serves = true, .config_sha256 = other_sha }, &buf).?, "digest") != null);
}

test "ablation model digest: hashed once per load, the cached value served after" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"a\":1}" });
    var lm: LoadedModel = undefined;
    lm.path = root;
    lm.config_digest_state = .init(0);
    const first = modelDigest(testing.io, &lm).?;
    // The file changes on disk; the load's digest does not.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"a\":2}" });
    try testing.expectEqualSlices(u8, &first, &modelDigest(testing.io, &lm).?);
}

test "ablation header: names the profile and strength, header-safe" {
    const dir = [_]f32{ 1, 0, 0, 0 };
    const profile: Profile = .{ .name = "good", .direction = &dir, .hash = 0xaa };
    var buf: [256]u8 = undefined;
    const line = headerLine(&buf, .{ .profile = &profile, .strength = 0.5 });
    try testing.expect(std.mem.startsWith(u8, line, "X-Ablation: profile=good; strength=0.500; hash="));
    try testing.expect(std.mem.endsWith(u8, line, "\r\n"));
}

test "applyPackageAdapter: pin, capability, direction, ceiling, strength 0 and header" {
    const model_mod = @import("../../sdk/config/model.zig");
    const plugin_config = @import("../../engines/mlx/plugin/config.zig");
    const plugin_abi = @import("../../abi/plugin.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{}" });
    const tensor = try safetensors(testing.allocator, "F32", "[4]", &f32Bytes(.{ 3, 0, 4, 0 }));
    defer testing.allocator.free(tensor);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "direction.safetensors", .data = tensor });
    const eff = base_pin.effectiveDigestForModel(testing.io, a, root, null, model_mod.getConfigOverrides()).?;
    var table: plugin_abi.ModelTable = undefined;
    var binding: plugin_config.Binding = .{ .table = &table };
    binding.parsed.caps.ablation = false;
    var cfg = model_mod.ModelConfig{ .hidden_size = 4, .plugin = &binding };
    var lm: LoadedModel = undefined;
    lm.path = root;
    lm.config = &cfg;
    lm.config_digest_state = .init(0);
    lm.effective_config_digest_state = .init(0);
    var conn: Conn = undefined;
    conn.ablation = null;
    conn.ablation_header_len = 0;
    const caps = (try applyPackageAdapter(&conn, &lm, root, &eff, 30, 1, 0.5, "example-ablation", a)).?;
    try testing.expectEqual(@as(u16, 400), caps.code);
    try testing.expect(std.mem.indexOf(u8, caps.msg, "does not serve ablation") != null);
    binding.parsed.caps.ablation = true;
    const wrong_pin: [64]u8 = @splat('0');
    const pin_bad = (try applyPackageAdapter(&conn, &lm, root, &wrong_pin, 30, 1, 0.5, "example-ablation", a)).?;
    try testing.expectEqual(@as(u16, 400), pin_bad.code);
    try testing.expectEqualStrings("AdapterBaseMismatch", pin_bad.reason.?);
    try testing.expect((try applyPackageAdapter(&conn, &lm, root, &eff, 30, 1, 0.5, "example-ablation", a)) == null);
    try testing.expect(conn.ablation != null);
    try testing.expect(std.mem.startsWith(u8, conn.ablationHeader(), "X-Ablation: profile=example-ablation; strength=0.500; hash="));
    try testing.expect((try applyPackageAdapter(&conn, &lm, root, &eff, 30, 1, 2.0, "example-ablation", a)) == null);
    try testing.expect(conn.ablation != null and conn.ablation.?.strength == 2.0);
    const over = (try applyPackageAdapter(&conn, &lm, root, &eff, 1.5, 1, 2.0, "example-ablation", a)).?;
    try testing.expectEqualStrings("AblationStrengthAboveCeiling", over.reason.?);
    try testing.expect((try applyPackageAdapter(&conn, &lm, root, &eff, 30, 1, 0, "example-ablation", a)) == null);
    try testing.expect(conn.ablation == null);
    try testing.expect(std.mem.startsWith(u8, conn.ablationHeader(), "X-Ablation: profile=example-ablation; strength=0.000; hash="));
    // A direction tensor for another hidden size is refused by the model-side check.
    cfg.hidden_size = 8;
    const size = (try applyPackageAdapter(&conn, &lm, root, &eff, 30, 1, 0.5, "example-ablation", a)).?;
    try testing.expectEqualStrings("AdapterBaseMismatch", size.reason.?);
}
