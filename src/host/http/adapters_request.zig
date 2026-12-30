//! Request parsing for the text-route adapter surface: `adapters` and `cache`. Adapter resolution goes through
//! `sdk/weights/adapters.zig`; nothing here touches a model, so every schema/local-only refusal fires before a load.

const std = @import("std");
const adapters = @import("../../sdk/weights/adapters.zig");
const ablation_field = @import("../../sdk/request/ablation.zig");

pub const Entry = struct {
    resolved: adapters.Resolved,
    /// Effective scale for a lora entry (request override, else manifest default, else null = file default).
    scale: ?f32 = null,
    /// Effective strength for an ablation entry (request override, else manifest default, else 1.0).
    strength: f32 = 1.0,

    /// The selected weights directory of the package's lora part.
    pub fn loraPath(self: *const Entry) []const u8 {
        return self.resolved.package.?.lora.?.weights;
    }

    pub fn ablationPath(self: *const Entry) []const u8 {
        return self.resolved.package.?.ablation.?.dir;
    }

    pub fn hasLora(self: *const Entry) bool {
        return entryHasLora(self);
    }

    pub fn hasAblation(self: *const Entry) bool {
        return entryHasAblation(self);
    }
};

fn entryHasLora(e: *const Entry) bool {
    return e.resolved.package != null and e.resolved.package.?.lora != null;
}

fn entryHasAblation(e: *const Entry) bool {
    return e.resolved.package != null and e.resolved.package.?.ablation != null;
}

fn entryHasHead(e: *const Entry) bool {
    return e.resolved.package != null and e.resolved.package.?.decision_head != null;
}

pub const CacheRequest = struct {
    present: bool = false,
    /// true = shared base namespace, false = isolated, null = operator default.
    namespace: ?bool = null,
    /// true/false = explicit request value, null = model setting default.
    reuse_stale: ?bool = null,
};

pub const Request = struct {
    /// The request named adapters, including `[]`.
    present: bool = false,
    /// Explicitly asks for the base trunk (`adapters: []`).
    explicit_base: bool = false,
    entries: [3]Entry = undefined,
    count: usize = 0,
    cache: CacheRequest = .{},

    pub fn lora(self: *const Request) ?*const Entry {
        for (self.entries[0..self.count]) |*e| if (entryHasLora(e)) return e;
        return null;
    }

    pub fn ablation(self: *const Request) ?*const Entry {
        for (self.entries[0..self.count]) |*e| if (entryHasAblation(e)) return e;
        return null;
    }
};

pub const Refusal = struct {
    status: u16,
    name: []const u8,
    message: []const u8,
};

pub const Outcome = union(enum) { ok: Request, refused: Refusal };

pub const Options = struct {
    loopback: bool,
    allow_adapters: bool,
    allow_ablation: bool,
    allow_cache: bool,
    /// Decisions/systemone: a head-only package is accepted (base trunk + head).
    allow_decision_head: bool = false,
    /// False when the host already knows the model lacks the decision seam/media decision plugin.
    decision_seam_ok: bool = true,
};

pub const Keys = struct {
    adapters: bool = false,
    cache: bool = false,
    lora: bool = false,
    lora_plural: bool = false,
    ablation: bool = false,

    pub fn anyAdapterField(self: Keys) bool {
        return self.adapters or self.lora;
    }
};

/// Top-level keys this request uses, found without parsing the body. Inside strings never match.
pub fn topLevelKeys(body: []const u8) Keys {
    var out: Keys = .{};
    var i: usize = 0;
    while (i < body.len and std.ascii.isWhitespace(body[i])) i += 1;
    if (i >= body.len or body[i] != '{') return out;
    i += 1;
    var depth: usize = 1;
    while (i < body.len and depth > 0) {
        while (i < body.len and std.ascii.isWhitespace(body[i])) i += 1;
        if (i >= body.len) break;
        if (body[i] == '}') {
            depth -= 1;
            i += 1;
            continue;
        }
        if (body[i] == ']') {
            if (depth > 1) depth -= 1;
            i += 1;
            continue;
        }
        if (body[i] == ',') {
            i += 1;
            continue;
        }
        if (body[i] == '"') {
            const start = i + 1;
            i = skipString(body, i);
            if (i > body.len) break;
            const key = body[start .. i - 1];
            while (i < body.len and std.ascii.isWhitespace(body[i])) i += 1;
            if (i < body.len and body[i] == ':') {
                i += 1;
                while (i < body.len and std.ascii.isWhitespace(body[i])) i += 1;
                const is_null = i + 4 <= body.len and std.mem.eql(u8, body[i .. i + 4], "null");
                // A null value is the same as an omitted field; do not mark its key.
                if (depth == 1 and !is_null) {
                    if (keyEquals(key, "adapters")) out.adapters = true else if (keyEquals(key, "cache")) out.cache = true else if (keyEquals(key, "ablation")) out.ablation = true else if (keyEquals(key, "lora_path") or keyEquals(key, "lora_scale") or keyEquals(key, "lora_paths") or keyEquals(key, "lora_scales")) {
                        out.lora = true;
                        if (keyEquals(key, "lora_paths") or keyEquals(key, "lora_scales")) out.lora_plural = true;
                    }
                }
                continue;
            }
            continue;
        }
        switch (body[i]) {
            '{' => depth += 1,
            '[' => {
                // A container inside a member value: skip the whole value so its strings are not keys.
                i = skipValue(body, i);
                continue;
            },
            ']', '}', ':' => {},
            else => {},
        }
        i += 1;
    }
    return out;
}

/// Compare a raw JSON string body (escapes undecoded) with an ASCII reserved key.
fn keyEquals(raw: []const u8, target: []const u8) bool {
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return std.mem.eql(u8, raw, target);
    var ri: usize = 0;
    var ti: usize = 0;
    while (ri < raw.len) {
        var b: u8 = undefined;
        if (raw[ri] == '\\') {
            ri += 1;
            if (ri >= raw.len) return false;
            switch (raw[ri]) {
                '"' => {
                    b = '"';
                    ri += 1;
                },
                '\\' => {
                    b = '\\';
                    ri += 1;
                },
                '/' => {
                    b = '/';
                    ri += 1;
                },
                'b' => {
                    b = 8;
                    ri += 1;
                },
                'f' => {
                    b = 12;
                    ri += 1;
                },
                'n' => {
                    b = '\n';
                    ri += 1;
                },
                'r' => {
                    b = '\r';
                    ri += 1;
                },
                't' => {
                    b = '\t';
                    ri += 1;
                },
                'u' => {
                    if (ri + 4 >= raw.len) return false;
                    const cp = std.fmt.parseInt(u16, raw[ri + 1 .. ri + 5], 16) catch return false;
                    if (cp > 0x7f) return false;
                    b = @intCast(cp);
                    ri += 5;
                },
                else => return false,
            }
        } else {
            b = raw[ri];
            ri += 1;
        }
        if (ti >= target.len or target[ti] != b) return false;
        ti += 1;
    }
    return ti == target.len;
}

fn skipString(body: []const u8, quote: usize) usize {
    var i = quote + 1;
    while (i < body.len) : (i += 1) {
        if (body[i] == '\\') {
            i += 1;
            continue;
        }
        if (body[i] == '"') return i + 1;
    }
    return body.len + 1;
}

/// Skip a `{` or `[` value to its matching close, returning the index past it.
fn skipValue(body: []const u8, start: usize) usize {
    var depth: usize = 0;
    var i = start;
    while (i < body.len) {
        const c = body[i];
        if (c == '"') {
            i = skipString(body, i);
            continue;
        }
        if (c == '{' or c == '[') depth += 1 else if (c == '}' or c == ']') {
            depth -= 1;
            i += 1;
            if (depth == 0) return i;
            continue;
        }
        i += 1;
    }
    return body.len;
}

fn refuse(a: std.mem.Allocator, status: u16, name: []const u8, message: []const u8) Outcome {
    _ = a;
    return .{ .refused = .{ .status = status, .name = name, .message = message } };
}

fn refuseFmt(a: std.mem.Allocator, status: u16, name: []const u8, comptime fmt: []const u8, args: anytype) Outcome {
    return refuse(a, status, name, std.fmt.allocPrint(a, fmt, args) catch messageFor(name));
}

fn refusalFmt(a: std.mem.Allocator, status: u16, name: []const u8, comptime fmt: []const u8, args: anytype) Refusal {
    return .{ .status = status, .name = name, .message = std.fmt.allocPrint(a, fmt, args) catch messageFor(name) };
}

fn messageFor(name: []const u8) []const u8 {
    if (std.mem.eql(u8, name, "BadAdapters")) return "invalid adapter request";
    if (std.mem.eql(u8, name, "AdapterNotFound")) return "adapter not found";
    if (std.mem.eql(u8, name, "AdapterPathEscape")) return "adapter resolves outside the adapter root";
    if (std.mem.eql(u8, name, "AblationStrengthAboveCeiling")) return "ablation strength is above the adapter's max_strength";
    if (std.mem.eql(u8, name, "BadAdapterManifest")) return "invalid adapter manifest";
    if (std.mem.eql(u8, name, "UnsupportedAdapterKindOnRoute")) return "adapter kind is not served on this route";
    if (std.mem.eql(u8, name, "BadCachePolicy")) return "invalid cache policy";
    if (std.mem.eql(u8, name, "CachePolicyNotServed")) return "cache policy is not served on this route";
    if (std.mem.eql(u8, name, "AdaptersLocalOnly")) return "adapters are selectable only from this machine";
    if (std.mem.eql(u8, name, "CachePolicyLocalOnly")) return "lossy cache policies are served only to this machine";
    return "invalid request";
}

fn isNum(v: std.json.Value) ?f32 {
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    if (!std.math.isFinite(f)) return null;
    const out: f32 = @floatCast(f);
    if (!std.math.isFinite(out)) return null;
    return out;
}

fn resolveEntry(a: std.mem.Allocator, io: std.Io, ref: []const u8) error{OutOfMemory}!union(enum) { ok: adapters.Resolved, refused: Refusal } {
    const res = adapters.resolve(a, io, ref) catch |e| switch (e) {
        error.BadAdapterName => return .{ .refused = .{ .status = 400, .name = "BadAdapters", .message = "invalid adapter name or reference" } },
        error.AdapterNotFound => return .{ .refused = refusalFmt(a, 400, "AdapterNotFound", "adapter '{s}' was not found", .{ref}) },
        error.AdapterOutsideRoot => return .{ .refused = refusalFmt(a, 400, "AdapterPathEscape", "adapter '{s}' resolves outside the adapter root", .{ref}) },
        error.BadAdapterManifest => return .{ .refused = refusalFmt(a, 400, "BadAdapterManifest", "adapter '{s}' has an invalid or unreadable manifest", .{ref}) },
        error.InvalidAdapterRoot => return .{ .refused = .{ .status = 400, .name = "BadAdapters", .message = "MLX_SERVE_ADAPTERS_DIR must be an absolute path" } },
        error.OutOfMemory => return error.OutOfMemory,
    };
    return .{ .ok = res };
}

/// Parse and resolve a text-route request. All allocations come from `a` (an arena the caller keeps through the
/// request).
pub fn parse(a: std.mem.Allocator, io: std.Io, body: []const u8, opts: Options) error{OutOfMemory}!Outcome {
    const keys = topLevelKeys(body);
    if (!keys.anyAdapterField() and !keys.cache and !keys.ablation) return .{ .ok = .{} };

    const root_val = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        if (keys.anyAdapterField()) {
            if (!opts.loopback) return refuse(a, 403, "AdaptersLocalOnly", messageFor("AdaptersLocalOnly"));
            return refuse(a, 400, "BadAdapters", "malformed request body with adapter fields");
        }
        if (keys.ablation) return refuse(a, 400, "BadAdapters", "the raw ablation request field was removed; select an ablation package with adapters");
        if (keys.cache) return refuse(a, 400, "BadCachePolicy", "malformed request body with a cache field");
        return .{ .ok = .{} };
    };
    if (root_val != .object) return .{ .ok = .{} };
    const root = root_val.object;

    // The whole adapter mechanism (bare names included) and the LoRA path fields are loopback-only on every route.
    if (!opts.loopback) {
        if (root.get("adapters")) |av| if (av != .null) return refuse(a, 403, "AdaptersLocalOnly", messageFor("AdaptersLocalOnly"));
        for ([_][]const u8{ "lora_path", "lora_scale" }) |k| {
            if (nonNull(root, k)) return refuse(a, 403, "AdaptersLocalOnly", messageFor("AdaptersLocalOnly"));
        }
        if (nonNull(root, "lora_paths") or nonNull(root, "lora_scales")) return refuse(a, 403, "LoraPathsLocalOnly", "LoRA paths are served only to this machine");
    }

    // The raw `ablation` request field is retired: ablation is selected through `adapters`.
    if (nonNull(root, "ablation")) return refuse(a, 400, "BadAdapters", "the raw ablation request field was removed; select an ablation package with adapters");

    var req: Request = .{};
    // Cache policy validation runs before adapter resolution on every route.
    var cache_refusal: ?Outcome = null;
    var cache_out: CacheRequest = .{};
    if (root.get("cache")) |cv| {
        if (cv == .null) {
            // null is the same as omitted
        } else if (!opts.allow_cache) {
            cache_refusal = refuse(a, 400, "CachePolicyNotServed", messageFor("CachePolicyNotServed"));
        } else if (cv != .object) {
            cache_refusal = refuse(a, 400, "BadCachePolicy", "cache must be an object");
        } else {
            cache_out.present = true;
            var it = cv.object.iterator();
            while (it.next()) |kv| {
                if (std.mem.eql(u8, kv.key_ptr.*, "namespace")) {
                    if (kv.value_ptr.* != .string) {
                        cache_refusal = refuse(a, 400, "BadCachePolicy", "cache.namespace must be \"isolated\" or \"shared\"");
                        break;
                    }
                    if (std.mem.eql(u8, kv.value_ptr.*.string, "isolated")) cache_out.namespace = false else if (std.mem.eql(u8, kv.value_ptr.*.string, "shared")) cache_out.namespace = true else {
                        cache_refusal = refuse(a, 400, "BadCachePolicy", "cache.namespace must be \"isolated\" or \"shared\"");
                        break;
                    }
                } else if (std.mem.eql(u8, kv.key_ptr.*, "reuse_stale")) {
                    if (kv.value_ptr.* != .bool) {
                        cache_refusal = refuse(a, 400, "BadCachePolicy", "cache.reuse_stale must be a boolean");
                        break;
                    }
                    cache_out.reuse_stale = kv.value_ptr.*.bool;
                } else {
                    cache_refusal = refuse(a, 400, "BadCachePolicy", "unknown cache policy field");
                    break;
                }
            }
            if (cache_refusal == null and !opts.loopback and (cache_out.namespace == true or cache_out.reuse_stale == true)) cache_refusal = refuse(a, 403, "CachePolicyLocalOnly", messageFor("CachePolicyLocalOnly"));
        }
    }
    req.cache = cache_out;
    // Cache policy validation precedes adapter name resolution/manifest validation (ordered gate).
    if (cache_refusal) |r| return r;

    // Text routes accept only `adapters`; the LoRA path fields are media-owned and the old alias is gone.
    if (nonNull(root, "lora_path") or nonNull(root, "lora_scale")) return refuse(a, 400, "BadAdapters", "lora_path/lora_scale are not text-route fields; use adapters");
    if (nonNull(root, "lora_paths") or nonNull(root, "lora_scales")) return refuse(a, 400, "BadAdapters", "lora_paths/lora_scales are media-only; use adapters on text routes");
    const av = root.get("adapters") orelse return .{ .ok = req };
    if (av == .null) return .{ .ok = req };
    if (av != .array) return refuse(a, 400, "BadAdapters", "adapters must be an array");
    if (!opts.allow_adapters) return refuse(a, 400, "UnsupportedAdapterKindOnRoute", "this route does not apply adapters");
    req.present = true;
    if (av.array.items.len == 0) {
        req.explicit_base = true;
    } else if (av.array.items.len > 3) {
        return refuse(a, 400, "BadAdapters", "a request accepts at most one lora, one ablation and one decision_head adapter");
    } else for (av.array.items) |item| {
        var ref: []const u8 = undefined;
        var scale_override: ?f32 = null;
        var strength_override: ?f32 = null;
        switch (item) {
            .string => |s| ref = s,
            .object => |o| {
                var nit = o.iterator();
                var name_v: ?[]const u8 = null;
                while (nit.next()) |kv| {
                    const k = kv.key_ptr.*;
                    if (std.mem.eql(u8, k, "name")) {
                        if (kv.value_ptr.* != .string) return refuse(a, 400, "BadAdapters", "adapter entry name must be a string");
                        name_v = kv.value_ptr.*.string;
                    } else if (std.mem.eql(u8, k, "scale")) {
                        const s = isNum(kv.value_ptr.*) orelse return refuse(a, 400, "BadAdapters", "adapter scale must be a finite number");
                        if (!(s > 0)) return refuse(a, 400, "BadAdapters", "adapter scale must be a positive finite number");
                        scale_override = s;
                    } else if (std.mem.eql(u8, k, "strength")) {
                        const s = isNum(kv.value_ptr.*) orelse return refuse(a, 400, "BadAdapters", "adapter strength must be a finite number");
                        if (!(s >= 0 and s <= ablation_field.max_strength)) return refuse(a, 400, "BadAdapters", "adapter strength must be in [0, 30]");
                        strength_override = s;
                    } else return refuse(a, 400, "BadAdapters", "unknown adapter entry field");
                }
                ref = name_v orelse return refuse(a, 400, "BadAdapters", "adapter entry needs a name");
            },
            else => return refuse(a, 400, "BadAdapters", "adapter entry must be a string or an object"),
        }
        const res = switch (try resolveEntry(a, io, ref)) {
            .ok => |r| r,
            .refused => |r| return .{ .refused = r },
        };
        if (opts.allow_decision_head and !opts.decision_seam_ok) return refuse(a, 400, "UnsupportedAdapterKindOnRoute", "this model has no decision trunk for adapter selection");
        const pkg = res.package;
        const has_lora = pkg != null and pkg.?.lora != null;
        const has_ablation = pkg != null and pkg.?.ablation != null;
        const has_head = pkg != null and pkg.?.decision_head != null;
        const effective_scale_override: ?f32 = if (has_lora) scale_override else null;
        if (!has_lora and scale_override != null) return refuse(a, 400, "BadAdapters", "scale requires a lora part");
        if (!has_ablation and strength_override != null) return refuse(a, 400, "BadAdapters", "strength requires an ablation part");
        if (has_ablation and !opts.allow_ablation) return refuse(a, 400, "UnsupportedAdapterKindOnRoute", "ablation adapters are served on /v1/chat/completions and /v1/completions only");
        if (has_lora and !opts.allow_adapters) return refuse(a, 400, "UnsupportedAdapterKindOnRoute", "this route does not apply adapters");
        // A decision_head package is decisions/systemone-only: never on chat/completions, even when it also carries a lora part.
        if (has_head and !opts.allow_decision_head) return refuse(a, 400, "UnsupportedAdapterKindOnRoute", "a package carrying a decision_head part is served on /v1/decisions and /v1/systemone only");
        if (has_ablation) {
            const ceiling = pkg.?.ablation.?.max_strength;
            if (strength_override) |s| if (s > ceiling) return refuse(a, 400, "AblationStrengthAboveCeiling", "adapter strength is above the adapter's max_strength");
        }
        for (req.entries[0..req.count]) |e| {
            if (has_lora and e.hasLora()) return refuse(a, 400, "BadAdapters", "a request accepts at most one lora part");
            if (has_ablation and e.hasAblation()) return refuse(a, 400, "BadAdapters", "a request accepts at most one ablation part");
            if (has_head and entryHasHead(&e)) return refuse(a, 400, "BadAdapters", "a request accepts at most one decision_head part");
        }
        const lora_default_scale = if (has_lora) pkg.?.lora.?.scale else null;
        const ablation_default_strength = if (has_ablation) pkg.?.ablation.?.strength else 1.0;
        req.entries[req.count] = .{
            .resolved = res,
            .scale = if (has_lora) (effective_scale_override orelse lora_default_scale) else null,
            .strength = if (has_ablation) (strength_override orelse ablation_default_strength) else 1.0,
        };
        req.count += 1;
    }
    return .{ .ok = req };
}

fn nonNull(root: std.json.ObjectMap, key: []const u8) bool {
    return if (root.get(key)) |v| v != .null else false;
}


/// True when the body carries any non-null top-level LoRA field, plural media fields included.
pub fn hasNonNullLoraFields(a: std.mem.Allocator, body: []const u8) bool {
    const root_val = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return false;
    if (root_val != .object) return false;
    for ([_][]const u8{ "lora_path", "lora_scale", "lora_paths", "lora_scales" }) |k| {
        if (nonNull(root_val.object, k)) return true;
    }
    return false;
}

pub const Policy = struct {
    shared: bool,
    reuse_stale: bool,
    /// What the request passes down as the explicit reuse-stale request value (null lets the model setting apply).
    request_reuse_stale: ?bool,
    /// True when only operator/model defaults conflicted and the operator shared default won.
    defaults_conflict: bool,
};

/// Resolve the effective cache policy: request `cache` > model setting `kv_reuse_stale` > off, and request
/// `cache.namespace` > operator shared default > isolated. An explicit request value in a shared + reuse-stale
/// conflict is a 400; a defaults-only conflict lets the operator shared default win and ignores the model default.
pub fn resolveCachePolicy(cache: CacheRequest, header_reuse_stale: bool, env_shared: bool, model_reuse_stale: bool) union(enum) { ok: Policy, refused: Refusal } {
    const explicit_ns = cache.namespace;
    const header: ?bool = if (header_reuse_stale) true else null;
    const explicit_reuse: ?bool = cache.reuse_stale orelse header;
    const shared = explicit_ns orelse env_shared;
    var reuse = explicit_reuse orelse model_reuse_stale;
    var stream_reuse = explicit_reuse;
    var defaults_conflict = false;
    if (shared and reuse) {
        const explicit_conflict = (explicit_ns != null and explicit_ns.? == true) or explicit_reuse == true;
        if (explicit_conflict) return .{ .refused = .{ .status = 400, .name = "KvReuseStaleSharedConflict", .message = "cache.reuse_stale and cache.namespace=shared cannot both be enabled" } };
        reuse = false;
        stream_reuse = false;
        defaults_conflict = true;
    }
    return .{ .ok = .{ .shared = shared, .reuse_stale = reuse, .request_reuse_stale = stream_reuse, .defaults_conflict = defaults_conflict } };
}

// ── tests ──

const testing = std.testing;
const env = @import("../../env.zig");

fn withRoot(base: []const u8) !struct { buf: [:0]u8, over: env.Override(.MLX_SERVE_ADAPTERS_DIR) } {
    const z = try testing.allocator.dupeSentinel(u8, base, 0);
    return .{ .buf = z, .over = env.override(.MLX_SERVE_ADAPTERS_DIR, z.ptr) };
}

fn low() Options {
    return .{ .loopback = true, .allow_adapters = true, .allow_ablation = true, .allow_cache = true };
}

test "topLevelKeys sees only top-level member names" {
    const k = topLevelKeys("{\"model\":\"m\",\"messages\":[{\"content\":\"adapters cache\"}],\"adapters\":[\"omp\"],\"cache\":{}}");
    try testing.expect(k.adapters and k.cache and !k.lora);
    const none = topLevelKeys("{\"prompt\":\"adapters: [x], cache: {}\"}");
    try testing.expect(!none.adapters and !none.cache and !none.lora);
    const legacy = topLevelKeys("{\"lora_path\":\"x\"}");
    try testing.expect(legacy.lora and !legacy.adapters);
    // Escaped reserved keys decode to the same fields.
    const escaped_adapters = topLevelKeys("{\"ada\\u0070ters\":[\"omp\"]}");
    try testing.expect(escaped_adapters.adapters);
    const escaped_lora = topLevelKeys("{\"lora\\u005fpath\":\"/abs/x\"}");
    try testing.expect(escaped_lora.lora and !escaped_lora.lora_plural);
    const escaped_cache = topLevelKeys("{\"cach\\u0065\":{}}");
    try testing.expect(escaped_cache.cache);
}

test "parse: adapters resolve by name, defaults and overrides, limits and route rules" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var root = try withRoot(base);
    defer {
        root.over.restore();
        testing.allocator.free(root.buf);
    }
    const d = try std.fs.path.join(testing.allocator, &.{ base, "omp" });
    defer testing.allocator.free(d);
    try std.Io.Dir.cwd().createDirPath(testing.io, d);
    try adapters.writeTestLoraDir(testing.allocator, d, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ adapters.test_pin ++ "\"},\"parts\":{\"lora\":{\"dir\":\".\",\"defaults\":{\"scale\":0.5}}}}");

    const ok = switch (try parse(a, testing.io, "{\"adapters\":[\"omp\"]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(usize, 1), ok.count);
    try testing.expectEqual(@as(?f32, 0.5), ok.entries[0].scale);
    try testing.expect(ok.entries[0].resolved.package != null);

    const overridden = switch (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"omp\",\"scale\":2}]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(?f32, 2), overridden.entries[0].scale);

    const base_req = switch (try parse(a, testing.io, "{\"adapters\":[]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expect(base_req.present and base_req.explicit_base and base_req.count == 0);

    const dup = try parse(a, testing.io, "{\"adapters\":[\"omp\",\"omp\"]}", low());
    try testing.expectEqualStrings("BadAdapters", dup.refused.name);
    const missing = try parse(a, testing.io, "{\"adapters\":[\"nope\"]}", low());
    try testing.expectEqualStrings("AdapterNotFound", missing.refused.name);
    var no_abl = low();
    no_abl.allow_ablation = false;
    no_abl.allow_adapters = false;
    const bad_route = try parse(a, testing.io, "{\"adapters\":[\"omp\"]}", no_abl);
    try testing.expectEqualStrings("UnsupportedAdapterKindOnRoute", bad_route.refused.name);
    const remote = try parse(a, testing.io, "{\"adapters\":[\"omp\"]}", .{ .loopback = false, .allow_adapters = true, .allow_ablation = true, .allow_cache = true });
    try testing.expectEqual(@as(u16, 403), remote.refused.status);
    try testing.expectEqualStrings("AdaptersLocalOnly", remote.refused.name);
}

test "parse: lora_path/lora_scale are refused on text routes; adapters is the only selector" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var root = try withRoot(base);
    defer {
        root.over.restore();
        testing.allocator.free(root.buf);
    }
    const d = try std.fs.path.join(testing.allocator, &.{ base, "omp" });
    defer testing.allocator.free(d);
    try std.Io.Dir.cwd().createDirPath(testing.io, d);
    try adapters.writeTestLoraDir(testing.allocator, d, null);

    // The deprecated text-route aliases are gone: the selector is `adapters`.
    for ([_][]const u8{
        "{\"lora_path\":\"omp\"}",
        "{\"lora_path\":\"omp\",\"lora_scale\":0.75}",
        "{\"lora_scale\":0.5}",
        "{\"adapters\":[\"omp\"],\"lora_path\":\"omp\"}",
        "{\"adapters\":[\"omp\"],\"lora_scale\":0.5}",
    }) |body| {
        try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, body, low())).refused.name);
    }
    // A null alias behaves as omitted.
    const nullv = switch (try parse(a, testing.io, "{\"lora_path\":null}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expect(!nullv.present);
    const null_with_adapters = switch (try parse(a, testing.io, "{\"adapters\":[\"omp\"],\"lora_path\":null}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(usize, 1), null_with_adapters.count);
    const plural = try parse(a, testing.io, "{\"lora_paths\":[\"omp\"]}", low());
    try testing.expectEqualStrings("BadAdapters", plural.refused.name);
}

test "parse: cache schema, loopback-lossy rule, route refusal, ablation conflict" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var root = try withRoot(base);
    defer {
        root.over.restore();
        testing.allocator.free(root.buf);
    }
    const d = try std.fs.path.join(testing.allocator, &.{ base, "example-ablation" });
    defer testing.allocator.free(d);
    try std.Io.Dir.cwd().createDirPath(testing.io, d);
    try adapters.writeTestAblationDir(testing.allocator, d, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ adapters.test_pin ++ "\"},\"parts\":{\"ablation\":{\"dir\":\".\",\"defaults\":{\"strength\":0.6}}}}");

    const ok = switch (try parse(a, testing.io, "{\"cache\":{\"namespace\":\"shared\",\"reuse_stale\":false}}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expect(ok.cache.present and ok.cache.namespace == true and ok.cache.reuse_stale == false);
    const bad = try parse(a, testing.io, "{\"cache\":{\"bogus\":true}}", low());
    try testing.expectEqualStrings("BadCachePolicy", bad.refused.name);
    const remote_lossy = try parse(a, testing.io, "{\"cache\":{\"reuse_stale\":true}}", .{ .loopback = false, .allow_adapters = true, .allow_ablation = true, .allow_cache = true });
    try testing.expectEqual(@as(u16, 403), remote_lossy.refused.status);
    try testing.expectEqualStrings("CachePolicyLocalOnly", remote_lossy.refused.name);
    var no_cache = low();
    no_cache.allow_cache = false;
    const not_served = try parse(a, testing.io, "{\"cache\":{}}", no_cache);
    try testing.expectEqualStrings("CachePolicyNotServed", not_served.refused.name);

    const abl = switch (try parse(a, testing.io, "{\"adapters\":[\"example-ablation\"]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(f32, 0.6), abl.entries[0].strength);
    const conflict = try parse(a, testing.io, "{\"adapters\":[\"example-ablation\"],\"ablation\":{\"profile\":\"x\"}}", low());
    try testing.expectEqualStrings("BadAdapters", conflict.refused.name);
    // Strength above 1 is allowed up to the adapter's ceiling (30 when the manifest names none).
    const strong = switch (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"example-ablation\",\"strength\":2}]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(f32, 2), strong.entries[0].strength);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"example-ablation\",\"strength\":31}]}", low())).refused.name);
    try adapters.writeTestAblationDir(testing.allocator, d, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ adapters.test_pin ++ "\"},\"parts\":{\"ablation\":{\"dir\":\".\",\"max_strength\":1.5,\"defaults\":{\"strength\":0.6}}}}");
    try testing.expectEqualStrings("AblationStrengthAboveCeiling", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"example-ablation\",\"strength\":2}]}", low())).refused.name);
    const at_cap = switch (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"example-ablation\",\"strength\":1.5}]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(f32, 1.5), at_cap.entries[0].strength);
}

test "parse: limits, override validation, route refusal and malformed bodies" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var root = try withRoot(base);
    defer {
        root.over.restore();
        testing.allocator.free(root.buf);
    }
    const lora = try std.fs.path.join(testing.allocator, &.{ base, "omp" });
    defer testing.allocator.free(lora);
    try std.Io.Dir.cwd().createDirPath(testing.io, lora);
    try adapters.writeTestLoraDir(testing.allocator, lora, null);
    const abl = try std.fs.path.join(testing.allocator, &.{ base, "example-ablation" });
    defer testing.allocator.free(abl);
    try std.Io.Dir.cwd().createDirPath(testing.io, abl);
    try adapters.writeTestAblationDir(testing.allocator, abl, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ adapters.test_pin ++ "\"},\"parts\":{\"ablation\":{\"dir\":\".\"}}}");
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[\"omp\",\"omp\",\"omp\"]}", low())).refused.name);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"omp\",\"bogus\":1}]}", low())).refused.name);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"scale\":1}]}", low())).refused.name);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"omp\",\"strength\":0.5}]}", low())).refused.name);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"example-ablation\",\"scale\":1}]}", low())).refused.name);
    var no_abl = low();
    no_abl.allow_ablation = false;
    try testing.expectEqualStrings("UnsupportedAdapterKindOnRoute", (try parse(a, testing.io, "{\"adapters\":[\"example-ablation\"]}", no_abl)).refused.name);
    var decisions = low();
    decisions.allow_ablation = false;
    decisions.allow_cache = false;
    try testing.expectEqualStrings("CachePolicyNotServed", (try parse(a, testing.io, "{\"cache\":{}}", decisions)).refused.name);
    try testing.expectEqualStrings("UnsupportedAdapterKindOnRoute", (try parse(a, testing.io, "{\"adapters\":[\"example-ablation\"]}", decisions)).refused.name);
    try testing.expect((try parse(a, testing.io, "{\"adapters\":[\"omp\"]}", decisions)) == .ok);
    try testing.expectEqualStrings("BadCachePolicy", (try parse(a, testing.io, "{\"cache\":\"x\"}", low())).refused.name);
    try testing.expectEqualStrings("BadCachePolicy", (try parse(a, testing.io, "{\"cache\":{\"namespace\":1}}", low())).refused.name);
    try testing.expectEqualStrings("BadCachePolicy", (try parse(a, testing.io, "{\"cache\":{\"reuse_stale\":\"yes\"}}", low())).refused.name);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[", low())).refused.name);
    try testing.expectEqualStrings("BadCachePolicy", (try parse(a, testing.io, "{\"cache\":[", low())).refused.name);
    const remote_bad = try parse(a, testing.io, "{\"adapters\":[", .{ .loopback = false, .allow_adapters = true, .allow_ablation = true, .allow_cache = true });
    try testing.expectEqual(@as(u16, 403), remote_bad.refused.status);
    try testing.expectEqualStrings("AdaptersLocalOnly", remote_bad.refused.name);
    const remote_opts = Options{ .loopback = false, .allow_adapters = true, .allow_ablation = true, .allow_cache = true };
    const remote_singular = try parse(a, testing.io, "{\"lora_path\":\"omp\"}", remote_opts);
    try testing.expectEqualStrings("AdaptersLocalOnly", remote_singular.refused.name);
    const remote_plural = try parse(a, testing.io, "{\"lora_paths\":[\"omp\"]}", remote_opts);
    try testing.expectEqual(@as(u16, 403), remote_plural.refused.status);
    try testing.expectEqualStrings("LoraPathsLocalOnly", remote_plural.refused.name);
    const remote_null = try parse(a, testing.io, "{\"lora_path\":null}", remote_opts);
    try testing.expect(remote_null == .ok);
    try testing.expect((try parse(a, testing.io, "{\"adapters\":null}", remote_opts)) == .ok);
    try testing.expect((try parse(a, testing.io, "{\"adapters\":null,\"ablation\":null}", low())) == .ok);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"omp\",\"scale\":0}]}", low())).refused.name);
    try testing.expectEqualStrings("BadAdapters", (try parse(a, testing.io, "{\"adapters\":[{\"name\":\"omp\",\"scale\":-1}]}", low())).refused.name);
}

test "parse: the raw ablation request field is refused on text routes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try parse(a, testing.io, "{\"ablation\":{\"profile\":\"x\",\"strength\":0.5}}", low());
    try testing.expectEqualStrings("BadAdapters", r.refused.name);
    try testing.expect(std.mem.indexOf(u8, r.refused.message, "raw ablation") != null);
}

test "hasNonNullLoraFields treats null fields as omitted; plural fields count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expect(!hasNonNullLoraFields(a, "{\"lora_path\":null,\"lora_scale\":null}"));
    try testing.expect(hasNonNullLoraFields(a, "{\"lora_paths\":[\"omp\"]}"));
    try testing.expect(hasNonNullLoraFields(a, "{\"lora_path\":\"omp\"}"));
    try testing.expect(!hasNonNullLoraFields(a, "{\"lora_path\":null,\"lora_paths\":null}"));
}

test "cache policy: request beats operator and model defaults; explicit conflicts are 400, defaults-only resolves" {
    const off = resolveCachePolicy(.{ .present = true, .reuse_stale = false }, false, false, true);
    try testing.expect(off == .ok and !off.ok.reuse_stale and !off.ok.shared and !off.ok.defaults_conflict);
    // The header is an explicit request true value, so it conflicts with the operator shared default.
    const header_conflict = resolveCachePolicy(.{}, true, true, false);
    try testing.expect(header_conflict == .refused and std.mem.eql(u8, header_conflict.refused.name, "KvReuseStaleSharedConflict"));
    const ns_conflict = resolveCachePolicy(.{ .present = true, .namespace = true }, false, false, true);
    try testing.expect(ns_conflict == .refused);
    // Defaults-only conflict: operator shared default wins and the model reuse default is ignored.
    const defaults = resolveCachePolicy(.{}, false, true, true);
    try testing.expect(defaults == .ok and defaults.ok.shared and !defaults.ok.reuse_stale);
    try testing.expect(defaults.ok.defaults_conflict and defaults.ok.request_reuse_stale == false);
    // Isolated request overrides the operator shared default and allows reuse-stale.
    const isolated = resolveCachePolicy(.{ .present = true, .namespace = false, .reuse_stale = true }, false, true, false);
    try testing.expect(isolated == .ok and !isolated.ok.shared and isolated.ok.reuse_stale and !isolated.ok.defaults_conflict);
    // An explicit shared request opts into shared; an explicit reuse false opts out of reuse.
    const shared = resolveCachePolicy(.{ .present = true, .namespace = true, .reuse_stale = false }, false, false, true);
    try testing.expect(shared == .ok and shared.ok.shared and !shared.ok.reuse_stale);
}

test "parse: package parts (lora-only, ablation-only, head-only) do not unwrap absent parts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var root = try withRoot(base);
    defer {
        root.over.restore();
        testing.allocator.free(root.buf);
    }
    const sha = "e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123";
    // lora-only package (no ablation part -> ablation default must not be unwrapped)
    try tmp.dir.createDirPath(testing.io, "pkg-lora/lora");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora/lora/adapter_config.json", .data = "{}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora/lora/adapter_model.safetensors", .data = "x" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora/manifest.json", .data = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ sha ++ "\"},\"parts\":{\"lora\":{\"dir\":\"lora\",\"defaults\":{\"scale\":0.5}}}}" });
    const lora_pkg = switch (try parse(a, testing.io, "{\"adapters\":[\"pkg-lora\"]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(usize, 1), lora_pkg.count);
    try testing.expectEqual(@as(?f32, 0.5), lora_pkg.entries[0].scale);
    try testing.expect(lora_pkg.lora() != null and lora_pkg.ablation() == null);
    // ablation-only package (no lora part -> lora default must not be unwrapped)
    try tmp.dir.createDirPath(testing.io, "pkg-abl/abl");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-abl/abl/direction.safetensors", .data = "x" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-abl/manifest.json", .data = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ sha ++ "\"},\"parts\":{\"ablation\":{\"dir\":\"abl\",\"defaults\":{\"strength\":0.7}}}}" });
    const abl_pkg = switch (try parse(a, testing.io, "{\"adapters\":[\"pkg-abl\"]}", low())) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(f32, 0.7), abl_pkg.entries[0].strength);
    try testing.expect(abl_pkg.ablation() != null and abl_pkg.lora() == null);
    // head-only package: refused on chat, accepted on decisions with allow_decision_head
    try tmp.dir.createDirPath(testing.io, "pkg-head/head");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-head/head/joint_head_config.json", .data = "{\"format\":\"joint_schema\",\"hidden_size\":4096,\"width\":2048,\"heads\":8,\"feedforward\":4096,\"layers\":1}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-head/head/joint_head.safetensors", .data = "x" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-head/manifest.json", .data = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ sha ++ "\"},\"parts\":{\"decision_head\":{\"dir\":\"head\"}}}" });
    try testing.expectEqualStrings("UnsupportedAdapterKindOnRoute", (try parse(a, testing.io, "{\"adapters\":[\"pkg-head\"]}", low())).refused.name);
    var decisions = low();
    decisions.allow_ablation = false;
    decisions.allow_cache = false;
    decisions.allow_decision_head = true;
    const head_pkg = switch (try parse(a, testing.io, "{\"adapters\":[\"pkg-head\"]}", decisions)) {
        .ok => |r| r,
        .refused => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(usize, 1), head_pkg.count);
    try testing.expect(head_pkg.lora() == null and head_pkg.ablation() == null);
    // A package carrying both lora and decision_head is decisions/systemone-only, never chat.
    try tmp.dir.createDirPath(testing.io, "pkg-lora-head/lora");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora-head/lora/adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[\"q_proj\"]}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora-head/lora/adapter_model.safetensors", .data = "stub" });
    try tmp.dir.createDirPath(testing.io, "pkg-lora-head/head");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora-head/head/joint_head_config.json", .data = "{\"format\":\"joint_schema\",\"hidden_size\":4096,\"width\":2048,\"heads\":8,\"feedforward\":4096,\"layers\":1}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora-head/head/joint_head.safetensors", .data = "x" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg-lora-head/manifest.json", .data = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ sha ++ "\"},\"parts\":{\"lora\":{\"dir\":\"lora\"},\"decision_head\":{\"dir\":\"head\"}}}" });
    try testing.expectEqualStrings("UnsupportedAdapterKindOnRoute", (try parse(a, testing.io, "{\"adapters\":[\"pkg-lora-head\"]}", low())).refused.name);
}
