//! Named adapters under the mlx-serve config root: name grammar, containment and package resolution.
//!
//! An adapter is a package directory under the adapter root (or an explicit absolute path): a `manifest.json`
//! with one base pin and `parts` (`lora`, `ablation`, `decision_head`). A directory without a package manifest
//! is not an adapter.

const std = @import("std");
const env = @import("../../env.zig");
const log = @import("../util/log.zig");
const lora_mod = @import("lora.zig");
const ablation_field = @import("../request/ablation.zig");
const package_manifest = @import("package_manifest.zig");

pub const Resolved = struct {
    /// Canonical adapter path: the lora part's weights file when the package carries one, else the package dir.
    path: []u8,
    /// The bare name, or the basename of an absolute path (header/log label; never a host path).
    name: []u8,
    /// The logical reference requested (bare name, or the absolute path as written): reload detection
    /// compares this across registrations so a retargeted bare-name symlink bumps its old identity.
    reference: []u8,
    /// True when the request named the adapter by bare name.
    under_root: bool,
    /// Functional fingerprint of the package's parts (part-scoped config/weights metadata), not raw manifest bytes.
    manifest_hash: u64 = 0,
    /// File/manifest fingerprint of a lora adapter at resolution time (launch reuse compares it).
    fingerprint: lora_mod.AdapterFingerprint = .{},
    /// The parsed package (parts, pin and description).
    package: ?package_manifest.Package = null,

    pub fn deinit(self: *Resolved, a: std.mem.Allocator) void {
        if (self.package) |*p| p.deinit(a);
        a.free(self.path);
        a.free(self.name);
        a.free(self.reference);
        self.* = undefined;
    }
};

pub const CatalogEntry = struct {
    name: []u8,
    description: ?[]u8 = null,
    has_lora: bool = false,
    has_ablation: bool = false,
    has_decision_head: bool = false,
    lora_scale: ?f32 = null,
    ablation_strength: ?f32 = null,
    ablation_max_strength: ?f32 = null,
    head_prompt: ?[]const u8 = null,
    head_max_length: ?u32 = null,
    head_batch_window_us: ?u32 = null,
    head_format: ?[]const u8 = null,
};

pub const Error = error{
    BadAdapterName,
    AdapterNotFound,
    AdapterOutsideRoot,
    BadAdapterManifest,
    InvalidAdapterRoot,
    OutOfMemory,
};

const max_name = 128;
pub const max_manifest_bytes = package_manifest.max_file_bytes;

/// The adapter root: `MLX_SERVE_ADAPTERS_DIR` when set, else `$HOME/.mlx-serve/adapters`. Caller owns the bytes.
pub fn rootPath(a: std.mem.Allocator) Error![]u8 {
    if (env.span(.MLX_SERVE_ADAPTERS_DIR)) |v| {
        if (v.len > 0) {
            if (!std.fs.path.isAbsolute(v)) return error.InvalidAdapterRoot;
            return a.dupe(u8, v) catch error.OutOfMemory;
        }
    }
    const home = env.span(.HOME) orelse return error.InvalidAdapterRoot;
    return std.fs.path.join(a, &.{ home, ".mlx-serve", "adapters" }) catch error.OutOfMemory;
}

/// `[A-Za-z0-9][A-Za-z0-9._-]*`, at most 128 bytes: one path segment, no slash, no leading dot.
pub fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > max_name) return false;
    if (!std.ascii.isAlphanumeric(name[0])) return false;
    for (name[1..]) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_' and c != '-') return false;
    }
    return true;
}

fn realPathDir(io: std.Io, path: []const u8, buf: []u8) ![]const u8 {
    var d = try std.Io.Dir.openDirAbsolute(io, path, .{});
    defer d.close(io);
    const n = try d.realPath(io, buf);
    return buf[0..n];
}

/// Resolve a bare adapter name or an absolute path to its package, canonical path and manifest hash.
pub fn resolve(a: std.mem.Allocator, io: std.Io, reference: []const u8) Error!Resolved {
    if (reference.len == 0) return error.BadAdapterName;
    if (std.fs.path.isAbsolute(reference)) return resolvePath(a, io, reference);
    if (!validName(reference)) return error.BadAdapterName;

    const root = rootPath(a) catch |e| return e;
    defer a.free(root);
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_real = realPathDir(io, root, &root_buf) catch return error.AdapterNotFound;

    const candidate = std.fs.path.join(a, &.{ root, reference }) catch return error.OutOfMemory;
    defer a.free(candidate);
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_real = realPathDir(io, candidate, &dir_buf) catch return error.AdapterNotFound;
    if (!package_manifest.contained(root_real, dir_real)) return error.AdapterOutsideRoot;

    return resolveDir(a, io, dir_real, reference, reference, true);
}

/// Resolve a package directory to its canonical `Resolved` (shared by bare names and absolute paths).
fn resolveDir(a: std.mem.Allocator, io: std.Io, dir_real: []const u8, reference: []const u8, name: []const u8, under_root: bool) Error!Resolved {
    var info = detectDir(a, io, dir_real) catch |e| return e;
    errdefer info.package.deinit(a);
    const out_path = if (info.package.lora) |lp| a.dupe(u8, lp.weights) catch return error.OutOfMemory else a.dupe(u8, dir_real) catch return error.OutOfMemory;
    errdefer a.free(out_path);
    const out_name = a.dupe(u8, name) catch return error.OutOfMemory;
    errdefer a.free(out_name);
    const out_ref = a.dupe(u8, reference) catch return error.OutOfMemory;
    errdefer a.free(out_ref);
    return .{
        .path = out_path,
        .name = out_name,
        .reference = out_ref,
        .under_root = under_root,
        .manifest_hash = info.manifest_hash,
        .fingerprint = packageFingerprint(&info.package, info.manifest_hash),
        .package = info.package,
    };
}

fn resolvePath(a: std.mem.Allocator, io: std.Io, reference: []const u8) Error!Resolved {
    const st = std.Io.Dir.cwd().statFile(io, reference, .{}) catch return error.AdapterNotFound;
    if (st.kind == .file) {
        if (!std.mem.endsWith(u8, reference, ".safetensors")) return error.BadAdapterManifest;
        var abs_buf: [std.fs.max_path_bytes]u8 = undefined;
        const abs_n = std.Io.Dir.cwd().realPathFile(io, reference, &abs_buf) catch return error.AdapterNotFound;
        const abs_path = abs_buf[0..abs_n];
        // Walk up to the package root (the directory holding manifest.json); arbitrary part depth is allowed.
        var dir_name = std.fs.path.dirname(abs_path) orelse return error.BadAdapterManifest;
        while (true) {
            const manifest_present = package_manifest.manifestContained(io, dir_name) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.BadAdapterManifest => return error.BadAdapterManifest,
            };
            if (manifest_present) break;
            dir_name = std.fs.path.dirname(dir_name) orelse return error.BadAdapterManifest;
        }
        const manifest_path = std.fs.path.join(a, &.{ dir_name, "manifest.json" }) catch return error.OutOfMemory;
        defer a.free(manifest_path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, manifest_path, a, .limited(max_manifest_bytes)) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.BadAdapterManifest,
        };
        defer a.free(bytes);
        var info = detectFromManifest(a, io, dir_name, bytes) catch |e| return e;
        errdefer info.package.deinit(a);
        // The referenced file must belong to one of the package's parts.
        if (!packageOwnsFile(io, a, &info.package, abs_path)) return error.BadAdapterManifest;
        const out_path = if (info.package.lora) |lp| a.dupe(u8, lp.weights) catch return error.OutOfMemory else a.dupe(u8, dir_name) catch return error.OutOfMemory;
        errdefer a.free(out_path);
        const out_name = a.dupe(u8, std.fs.path.basename(dir_name)) catch return error.OutOfMemory;
        errdefer a.free(out_name);
        const out_ref = a.dupe(u8, reference) catch return error.OutOfMemory;
        errdefer a.free(out_ref);
        return .{
            .path = out_path,
            .name = out_name,
            .reference = out_ref,
            .under_root = false,
            .manifest_hash = info.manifest_hash,
            .fingerprint = packageFingerprint(&info.package, info.manifest_hash),
            .package = info.package,
        };
    }
    if (st.kind != .directory) return error.AdapterNotFound;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_real = realPathDir(io, reference, &dir_buf) catch return error.AdapterNotFound;
    return resolveDir(a, io, dir_real, reference, std.fs.path.basename(dir_real), false);
}

/// True when `abs_path` is one of the package's recognized files (lora weights, ablation direction, or a
/// decision-head file).
fn sameRealFile(io: std.Io, candidate: []const u8, abs_path: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = std.Io.Dir.cwd().realPathFile(io, candidate, &buf) catch return false;
    return std.mem.eql(u8, buf[0..n], abs_path);
}

fn packageOwnsFile(io: std.Io, a: std.mem.Allocator, pkg: *const package_manifest.Package, abs_path: []const u8) bool {
    if (pkg.lora) |lp| if (sameRealFile(io, lp.weights, abs_path)) return true;
    if (pkg.ablation) |ap| {
        const p = std.fs.path.join(a, &.{ ap.dir, "direction.safetensors" }) catch return false;
        defer a.free(p);
        if (sameRealFile(io, p, abs_path)) return true;
    }
    if (pkg.decision_head) |hp| {
        const p = std.fs.path.join(a, &.{ hp.dir, "joint_head.safetensors" }) catch return false;
        defer a.free(p);
        if (sameRealFile(io, p, abs_path)) return true;
    }
    return false;
}

const DirInfo = struct {
    manifest_hash: u64 = 0,
    package: package_manifest.Package,
};

fn packageFingerprint(pkg: *const package_manifest.Package, fh: u64) lora_mod.AdapterFingerprint {
    if (pkg.lora) |lp| {
        var fp = lora_mod.currentAdapterFingerprint(lp.weights, fh);
        if (fp.digest != 0) {
            // The functional hash already covers every package part; avoid re-parsing the manifest here.
            fp.manifest_file_hash = fh;
            return fp;
        }
    }
    return .{ .digest = 0, .mtime = 0, .manifest_hash = fh };
}
/// Resolve the package manifest of a directory: package-only, so a directory without a package manifest or
/// with a legacy manifest (`mlx-serve-lora`, `mlx-serve-ablation`, kind-only) is refused.
fn detectDir(a: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!DirInfo {
    // Containment of manifest.json is proven before any stat/parse.
    const has_manifest = package_manifest.manifestContained(io, dir_path) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadAdapterManifest => return error.BadAdapterManifest,
    };
    if (!has_manifest) return error.BadAdapterManifest;
    const manifest_path = std.fs.path.join(a, &.{ dir_path, "manifest.json" }) catch return error.OutOfMemory;
    defer a.free(manifest_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, manifest_path, a, .limited(max_manifest_bytes)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadAdapterManifest,
    };
    defer a.free(bytes);
    return detectFromManifest(a, io, dir_path, bytes);
}

fn detectFromManifest(a: std.mem.Allocator, io: std.Io, dir_path: []const u8, bytes: []const u8) Error!DirInfo {
    var pkg = package_manifest.parse(a, io, dir_path, bytes) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadAdapterManifest => return error.BadAdapterManifest,
    };
    errdefer pkg.deinit(a);
    // The manifest default stays nullable: the loader derives the file's own scale when no default is declared.
    return .{ .manifest_hash = try lora_mod.packageFunctionalHash(a, io, &pkg), .package = pkg };
}

/// Readable entries under the adapter root (invalid entries skipped), sorted by name. Caller frees with `freeCatalog`.
pub fn catalog(a: std.mem.Allocator, io: std.Io) Error![]CatalogEntry {
    const root = rootPath(a) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return &[_]CatalogEntry{},
    };
    defer a.free(root);
    var dir = std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true }) catch return &[_]CatalogEntry{};
    defer dir.close(io);
    var out: std.ArrayList(CatalogEntry) = .empty;
    errdefer {
        for (out.items) |e| {
            if (e.description) |d| a.free(d);
            a.free(e.name);
        }
        out.deinit(a);
    }
    var it = dir.iterate();
    var malformed: usize = 0;
    while (true) {
        const maybe = it.next(io) catch {
            log.warn("[adapters] catalog iteration stopped early\n", .{});
            break;
        };
        const entry = maybe orelse break;
        if (!validName(entry.name)) continue;
        var res = resolve(a, io, entry.name) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                malformed += 1;
                continue;
            },
        };
        defer res.deinit(a);
        const name = a.dupe(u8, entry.name) catch return error.OutOfMemory;
        var description: ?[]u8 = null;
        var has_lora = false;
        var has_ablation = false;
        var has_decision_head = false;
        var lora_scale: ?f32 = null;
        var ablation_strength: ?f32 = null;
        var ablation_max_strength: ?f32 = null;
        var head_prompt: ?[]const u8 = null;
        var head_max_length: ?u32 = null;
        var head_batch_window_us: ?u32 = null;
        var head_format: ?[]const u8 = null;
        const p = res.package.?;
        if (p.description) |d| {
            description = a.dupe(u8, d) catch {
                a.free(name);
                return error.OutOfMemory;
            };
        }
        has_lora = p.lora != null;
        has_ablation = p.ablation != null;
        has_decision_head = p.decision_head != null;
        if (p.lora) |lp| lora_scale = lp.scale;
        if (p.ablation) |ap| {
            ablation_strength = ap.strength;
            ablation_max_strength = ap.max_strength;
        }
        if (p.decision_head) |hp| {
            head_prompt = @tagName(hp.prompt);
            head_max_length = hp.max_length;
            head_batch_window_us = hp.batch_window_us;
            head_format = @tagName(hp.format);
        }
        out.append(a, .{ .name = name, .description = description, .has_lora = has_lora, .has_ablation = has_ablation, .has_decision_head = has_decision_head, .lora_scale = lora_scale, .ablation_strength = ablation_strength, .ablation_max_strength = ablation_max_strength, .head_prompt = head_prompt, .head_max_length = head_max_length, .head_batch_window_us = head_batch_window_us, .head_format = head_format }) catch {
            a.free(name);
            if (description) |d| a.free(d);
            return error.OutOfMemory;
        };
    }
    if (malformed > 0) log.warn("[adapters] skipped {d} malformed adapter(s)\n", .{malformed});
    const items = out.toOwnedSlice(a) catch return error.OutOfMemory;
    std.mem.sort(CatalogEntry, items, {}, struct {
        fn lt(_: void, x: CatalogEntry, y: CatalogEntry) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.lt);
    return items;
}

pub fn freeCatalog(a: std.mem.Allocator, entries: []const CatalogEntry) void {
    for (entries) |e| {
        if (e.description) |d| a.free(d);
        a.free(e.name);
    }
    a.free(entries);
}

fn hashLiteral(text: []const u8) u64 {
    var h = std.hash.Wyhash.init(0x6c69_7465_7261_6c);
    h.update(text);
    return h.final();
}

fn hashTree(io: std.Io, a: std.mem.Allocator, root_real: []const u8, path: []const u8, depth: usize, visited: *std.StringHashMap(void)) u64 {
    if (depth > 32) return hashLiteral("deep");
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real = realPathDir(io, path, &real_buf) catch return hashLiteral("unreadable");
    if (!package_manifest.contained(root_real, real) and !std.mem.eql(u8, root_real, real)) return hashLiteral("outside");
    const key = a.dupe(u8, real) catch return hashLiteral("oom");
    if (visited.contains(real)) {
        a.free(key);
        return hashLiteral("visited");
    }
    visited.put(key, {}) catch {
        a.free(key);
        return hashLiteral("oom");
    };
    defer {
        _ = visited.remove(real);
        a.free(key);
    }
    var dir = std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true }) catch return hashLiteral("unreadable");
    defer dir.close(io);
    var acc: u64 = 0;
    var count: usize = 0;
    var it = dir.iterate();
    while (true) {
        const maybe = it.next(io) catch break;
        const entry = maybe orelse break;
        acc ^= hashEntry(io, a, root_real, path, entry.name, depth, visited);
        count += 1;
    }
    var out = std.hash.Wyhash.init(0x6469_7268_6173_68);
    out.update(&std.mem.toBytes(acc));
    out.update(&std.mem.toBytes(count));
    return out.final();
}

fn hashEntry(io: std.Io, a: std.mem.Allocator, root_real: []const u8, path: []const u8, name: []const u8, depth: usize, visited: *std.StringHashMap(void)) u64 {
    var h = std.hash.Wyhash.init(0x656e_7472_7921);
    h.update(name);
    const child = std.fs.path.join(a, &.{ path, name }) catch return h.final();
    defer a.free(child);
    const st = std.Io.Dir.cwd().statFile(io, child, .{ .follow_symlinks = false }) catch {
        h.update("missing");
        return h.final();
    };
    h.update(@tagName(st.kind));
    h.update(&std.mem.toBytes(st.size));
    h.update(&std.mem.toBytes(st.mtime.nanoseconds));
    h.update(&std.mem.toBytes(st.ctime.nanoseconds));
    if (st.kind == .sym_link) {
        var target_buf: [std.fs.max_path_bytes]u8 = undefined;
        const target_n = std.Io.Dir.cwd().realPathFile(io, child, &target_buf) catch {
            h.update("dangling");
            return h.final();
        };
        const target = target_buf[0..target_n];
        h.update(target);
        if (!package_manifest.contained(root_real, target) and !std.mem.eql(u8, root_real, target)) {
            h.update("outside");
            return h.final();
        }
        const target_st = std.Io.Dir.cwd().statFile(io, target, .{}) catch {
            h.update("dangling");
            return h.final();
        };
        h.update(@tagName(target_st.kind));
        h.update(&std.mem.toBytes(target_st.size));
        h.update(&std.mem.toBytes(target_st.mtime.nanoseconds));
        h.update(&std.mem.toBytes(target_st.ctime.nanoseconds));
        if (target_st.kind == .directory) {
            const sub = hashTree(io, a, root_real, target, depth + 1, visited);
            h.update(&std.mem.toBytes(sub));
        }
    } else if (st.kind == .directory) {
        const sub = hashTree(io, a, root_real, child, depth + 1, visited);
        h.update(&std.mem.toBytes(sub));
    }
    return h.final();
}

/// A deterministic, order-independent stamp of the adapter root and every entry tree, for catalog memoization.
pub fn catalogStamp(io: std.Io) u64 {
    const a = std.heap.c_allocator;
    const root = rootPath(a) catch return 0;
    defer a.free(root);
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_real = realPathDir(io, root, &root_buf) catch return 0;
    var h = std.hash.Wyhash.init(0x6361_7461_6c6f_6731);
    h.update(root_real);
    const root_st = std.Io.Dir.cwd().statFile(io, root_real, .{}) catch return 0;
    h.update(&std.mem.toBytes(root_st.mtime.nanoseconds));
    h.update(&std.mem.toBytes(root_st.size));
    var visited = std.StringHashMap(void).init(a);
    defer {
        var kit = visited.keyIterator();
        while (kit.next()) |key| a.free(key.*);
        visited.deinit();
    }
    var dir = std.Io.Dir.openDirAbsolute(io, root_real, .{ .iterate = true }) catch return h.final();
    defer dir.close(io);
    var acc: u64 = 0;
    var count: usize = 0;
    var it = dir.iterate();
    while (true) {
        const maybe = it.next(io) catch break;
        const entry = maybe orelse break;
        if (!validName(entry.name)) continue;
        acc ^= hashEntry(io, a, root_real, root_real, entry.name, 1, &visited);
        count += 1;
    }
    h.update(&std.mem.toBytes(acc));
    h.update(&std.mem.toBytes(count));
    return h.final();
}

// ── tests ──

const testing = std.testing;

fn makeDir(base: []const u8, sub: []const u8) ![]u8 {
    const p = try std.fs.path.join(testing.allocator, &.{ base, sub });
    try std.Io.Dir.cwd().createDirPath(testing.io, p);
    return p;
}

fn writeFile(dir: []const u8, name: []const u8, data: []const u8) !void {
    const p = try std.fs.path.join(testing.allocator, &.{ dir, name });
    defer testing.allocator.free(p);
    const f = try std.Io.Dir.cwd().createFile(testing.io, p, .{});
    defer f.close(testing.io);
    try f.writeStreamingAll(testing.io, data);
}

const peft_cfg = \\{"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["q_proj"]}
;

/// The fixed base pin used by test packages.
pub const test_pin = "e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123";

/// A package manifest with the fixed test pin and the given `parts` JSON object body.
pub fn testPackageManifest(a: std.mem.Allocator, parts: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"format\":\"adapter-package\",\"version\":1,\"base\":{{\"config_sha256\":\"{s}\"}},\"parts\":{{{s}}}}}", .{ test_pin, parts });
}

/// A PEFT lora package at `dir` (`parts.lora` with `dir: "."`); `manifest` replaces the default manifest.
pub fn writeTestLoraDir(a: std.mem.Allocator, dir: []const u8, manifest: ?[]const u8) !void {
    try writeFile(dir, "adapter_config.json", peft_cfg);
    try writeFile(dir, "adapter_model.safetensors", "stub");
    if (manifest) |m| {
        try writeFile(dir, "manifest.json", m);
    } else {
        const m = try testPackageManifest(a, "\"lora\":{\"dir\":\".\"}");
        defer a.free(m);
        try writeFile(dir, "manifest.json", m);
    }
}

/// An ablation package at `dir` (`parts.ablation` with `dir: "."`); `manifest` is the package manifest.
pub fn writeTestAblationDir(a: std.mem.Allocator, dir: []const u8, manifest: []const u8) !void {
    _ = a;
    try writeFile(dir, "manifest.json", manifest);
    try writeFile(dir, "direction.safetensors", "stub");
}

test "adapter name grammar: one path segment, no leading dot" {
    try testing.expect(validName("omp"));
    try testing.expect(validName("example2"));
    try testing.expect(validName("a.b_c-1"));
    try testing.expect(!validName(""));
    try testing.expect(!validName("../x"));
    try testing.expect(!validName(".hidden"));
    try testing.expect(!validName("a/b"));
    try testing.expect(!validName("a\nb"));
    var long: [129]u8 = undefined;
    @memset(&long, 'a');
    try testing.expect(!validName(&long));
}

test "adapter root: env override must be absolute; default sits under HOME" {
    const prev = env.override(.HOME, "/tmp/home");
    defer prev.restore();
    const unset = env.override(.MLX_SERVE_ADAPTERS_DIR, null);
    defer unset.restore();
    const root = try rootPath(testing.allocator);
    defer testing.allocator.free(root);
    try testing.expectEqualStrings("/tmp/home/.mlx-serve/adapters", root);
    const abs = env.override(.MLX_SERVE_ADAPTERS_DIR, "/srv/adapters");
    defer abs.restore();
    const custom = try rootPath(testing.allocator);
    defer testing.allocator.free(custom);
    try testing.expectEqualStrings("/srv/adapters", custom);
    const bad = env.override(.MLX_SERVE_ADAPTERS_DIR, "relative/adapters");
    defer bad.restore();
    try testing.expectError(error.InvalidAdapterRoot, rootPath(testing.allocator));
}

test "adapter resolve: package lora defaults and bare or legacy dirs refused" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();

    // Package-only: a bare PEFT/mlx-lm directory without a manifest is not an adapter.
    const d0 = try makeDir(base, "bare");
    defer testing.allocator.free(d0);
    try writeFile(d0, "adapter_config.json", peft_cfg);
    try writeFile(d0, "adapter_model.safetensors", "stub");
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "bare"));

    // A package whose lora part omits defaults.scale keeps the manifest field null; the loader derives the file scale.
    const d1 = try makeDir(base, "plain");
    defer testing.allocator.free(d1);
    try writeTestLoraDir(testing.allocator, d1, null);
    var r1 = try resolve(testing.allocator, testing.io, "plain");
    defer r1.deinit(testing.allocator);
    try testing.expect(r1.under_root);
    try testing.expect(r1.package != null and r1.package.?.lora != null);
    try testing.expect(r1.package.?.lora.?.scale == null);
    try testing.expect(r1.manifest_hash != 0);

    const d2 = try makeDir(base, "scaled");
    defer testing.allocator.free(d2);
    const m2 = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\",\"defaults\":{\"scale\":0.5}}");
    defer testing.allocator.free(m2);
    try writeTestLoraDir(testing.allocator, d2, m2);
    var r2 = try resolve(testing.allocator, testing.io, "scaled");
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(@as(?f32, 0.5), r2.package.?.lora.?.scale);
    // Editing the manifest changes the content hash, so the next resolution is a new identity.
    const m2b = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\",\"defaults\":{\"scale\":0.25}}");
    defer testing.allocator.free(m2b);
    try writeFile(d2, "manifest.json", m2b);
    var r2b = try resolve(testing.allocator, testing.io, "scaled");
    defer r2b.deinit(testing.allocator);
    try testing.expectEqual(@as(?f32, 0.25), r2b.package.?.lora.?.scale);
    try testing.expect(r2b.manifest_hash != r2.manifest_hash);

    // A legacy non-package manifest is refused.
    const d3 = try makeDir(base, "legacy");
    defer testing.allocator.free(d3);
    try writeTestLoraDir(testing.allocator, d3, "{\"kind\":\"lora\",\"defaults\":{\"scale\":0.5}}");
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "legacy"));

    const d4 = try makeDir(base, "neither");
    defer testing.allocator.free(d4);
    try writeFile(d4, "manifest.json", "{}");
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "neither"));

    // A package lora part with an unknown defaults key is refused.
    const d5 = try makeDir(base, "scaledbad");
    defer testing.allocator.free(d5);
    try writeTestLoraDir(testing.allocator, d5, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"" ++ test_pin ++ "\"},\"parts\":{\"lora\":{\"dir\":\".\",\"defaults\":{\"strength\":0.5}}}}");
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "scaledbad"));
}

test "adapter resolve: ablation package defaults strength validated" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const d = try makeDir(base, "example-ablation");
    defer testing.allocator.free(d);
    const manifest = try testPackageManifest(testing.allocator, "\"ablation\":{\"dir\":\".\",\"defaults\":{\"strength\":0.75}}");
    defer testing.allocator.free(manifest);
    try writeTestAblationDir(testing.allocator, d, manifest);
    try writeFile(d, "adapter_config.json", peft_cfg); // stray PEFT files do not change the parts
    var r = try resolve(testing.allocator, testing.io, "example-ablation");
    defer r.deinit(testing.allocator);
    try testing.expect(r.package != null and r.package.?.ablation != null and r.package.?.lora == null);
    try testing.expectEqual(@as(f32, 0.75), r.package.?.ablation.?.strength);

    const capped = try testPackageManifest(testing.allocator, "\"ablation\":{\"dir\":\".\",\"max_strength\":2,\"defaults\":{\"strength\":1.5}}");
    defer testing.allocator.free(capped);
    try writeTestAblationDir(testing.allocator, d, capped);
    var rc = try resolve(testing.allocator, testing.io, "example-ablation");
    defer rc.deinit(testing.allocator);
    try testing.expectEqual(@as(f32, 1.5), rc.package.?.ablation.?.strength);
    try testing.expectEqual(@as(f32, 2), rc.package.?.ablation.?.max_strength);
    // Above the declared ceiling, or below the default strength, is a bad manifest.
    const over_ceiling = try testPackageManifest(testing.allocator, "\"ablation\":{\"dir\":\".\",\"max_strength\":1,\"defaults\":{\"strength\":1.5}}");
    defer testing.allocator.free(over_ceiling);
    try writeTestAblationDir(testing.allocator, d, over_ceiling);
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "example-ablation"));
    const bad_manifest = try testPackageManifest(testing.allocator, "\"ablation\":{\"dir\":\".\",\"defaults\":{\"strength\":31}}");
    defer testing.allocator.free(bad_manifest);
    try writeTestAblationDir(testing.allocator, d, bad_manifest);
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "example-ablation"));
    const lora_dir = try makeDir(base, "capped_lora");
    defer testing.allocator.free(lora_dir);
    try writeTestLoraDir(testing.allocator, lora_dir, "{\"kind\":\"lora\",\"max_strength\":2}");
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "capped_lora"));
    // An unknown part key is refused.
    const wrong_part = try testPackageManifest(testing.allocator, "\"ablation\":{\"dir\":\".\"},\"bogus\":{}");
    defer testing.allocator.free(wrong_part);
    try writeTestAblationDir(testing.allocator, d, wrong_part);
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "example-ablation"));
}

test "adapter resolve: missing, bad, absolute and symlink escape" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    try testing.expectError(error.AdapterNotFound, resolve(testing.allocator, testing.io, "missing"));
    try testing.expectError(error.BadAdapterName, resolve(testing.allocator, testing.io, "../x"));
    try testing.expectError(error.BadAdapterName, resolve(testing.allocator, testing.io, "relative/path"));

    const d = try makeDir(base, "real");
    defer testing.allocator.free(d);
    try writeTestLoraDir(testing.allocator, d, null);
    var tmp2 = testing.tmpDir(.{});
    defer tmp2.cleanup();
    var buf2: [std.fs.max_path_bytes]u8 = undefined;
    const base2 = buf2[0..try tmp2.dir.realPath(testing.io, &buf2)];
    const outside = try makeDir(base2, "outside");
    defer testing.allocator.free(outside);
    try writeTestLoraDir(testing.allocator, outside, null);
    const link = try std.fs.path.join(testing.allocator, &.{ base, "escape" });
    defer testing.allocator.free(link);
    try std.Io.Dir.cwd().symLink(testing.io, outside, link, .{});
    try testing.expectError(error.AdapterOutsideRoot, resolve(testing.allocator, testing.io, "escape"));

    // An absolute path is accepted as an explicit local reference.
    var r = try resolve(testing.allocator, testing.io, d);
    defer r.deinit(testing.allocator);
    try testing.expect(r.package != null);
    try testing.expect(!r.under_root);

    const inside = try std.fs.path.join(testing.allocator, &.{ base, "inside" });
    defer testing.allocator.free(inside);
    try std.Io.Dir.cwd().symLink(testing.io, d, inside, .{});
    var ri = try resolve(testing.allocator, testing.io, "inside");
    defer ri.deinit(testing.allocator);
    try testing.expectEqualStrings(d, ri.path);
}

test "adapter catalog lists valid root entries only, sorted" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const a = try makeDir(base, "alpha");
    defer testing.allocator.free(a);
    try writeTestLoraDir(testing.allocator, a, null);
    const b = try makeDir(base, "beta");
    defer testing.allocator.free(b);
    try writeFile(b, "junk.txt", "x");
    const link = try std.fs.path.join(testing.allocator, &.{ base, "alias" });
    defer testing.allocator.free(link);
    try std.Io.Dir.cwd().symLink(testing.io, a, link, .{});
    var tmp2 = testing.tmpDir(.{});
    defer tmp2.cleanup();
    var buf2: [std.fs.max_path_bytes]u8 = undefined;
    const base2 = buf2[0..try tmp2.dir.realPath(testing.io, &buf2)];
    const outside = try makeDir(base2, "outside");
    defer testing.allocator.free(outside);
    try writeTestLoraDir(testing.allocator, outside, null);
    const escape = try std.fs.path.join(testing.allocator, &.{ base, "escape" });
    defer testing.allocator.free(escape);
    try std.Io.Dir.cwd().symLink(testing.io, outside, escape, .{});
    const cat = try catalog(testing.allocator, testing.io);
    defer freeCatalog(testing.allocator, cat);
    try testing.expectEqual(@as(usize, 2), cat.len);
    try testing.expectEqualStrings("alias", cat[0].name);
    try testing.expectEqualStrings("alpha", cat[1].name);
    try testing.expect(cat[0].has_lora);
}

test "adapter containment accepts a filesystem root that ends in the separator" {
    try testing.expect(package_manifest.contained("/", "/omp"));
    try testing.expect(package_manifest.contained("/tmp/", "/tmp/x"));
    try testing.expect(!package_manifest.contained("/", "/"));
    try testing.expect(!package_manifest.contained("/tmp/", "/tmpx"));
}


test "absolute safetensors paths resolve through the parent package manifest" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const lora_dir = try makeDir(base, "omp");
    defer testing.allocator.free(lora_dir);
    const m_lora = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\",\"defaults\":{\"scale\":2.5}}");
    defer testing.allocator.free(m_lora);
    try writeTestLoraDir(testing.allocator, lora_dir, m_lora);
    const lora_file = try std.fs.path.join(testing.allocator, &.{ lora_dir, "adapter_model.safetensors" });
    defer testing.allocator.free(lora_file);
    var by_name = try resolve(testing.allocator, testing.io, "omp");
    defer by_name.deinit(testing.allocator);
    var by_file = try resolve(testing.allocator, testing.io, lora_file);
    defer by_file.deinit(testing.allocator);
    try testing.expect(by_file.package != null);
    try testing.expectEqual(@as(?f32, 2.5), by_file.package.?.lora.?.scale);
    try testing.expectEqual(by_name.manifest_hash, by_file.manifest_hash);
    try testing.expect(by_name.fingerprint.eql(by_file.fingerprint));
    try testing.expect(by_name.fingerprint.eql(try lora_mod.packageAwareFingerprint(lora_file, by_name.manifest_hash)));
    try testing.expect(!by_file.under_root);
    const m_edited = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\",\"defaults\":{\"scale\":1.25}}");
    defer testing.allocator.free(m_edited);
    try writeFile(lora_dir, "manifest.json", m_edited);
    var edited = try resolve(testing.allocator, testing.io, lora_file);
    defer edited.deinit(testing.allocator);
    try testing.expectEqual(@as(?f32, 1.25), edited.package.?.lora.?.scale);
    try testing.expect(edited.manifest_hash != by_file.manifest_hash);
    try testing.expect(!edited.fingerprint.eql(by_file.fingerprint));
    const abl_dir = try makeDir(base, "example-ablation");
    defer testing.allocator.free(abl_dir);
    const m_abl = try testPackageManifest(testing.allocator, "\"ablation\":{\"dir\":\".\",\"defaults\":{\"strength\":0.25}}");
    defer testing.allocator.free(m_abl);
    try writeTestAblationDir(testing.allocator, abl_dir, m_abl);
    const dir_file = try std.fs.path.join(testing.allocator, &.{ abl_dir, "direction.safetensors" });
    defer testing.allocator.free(dir_file);
    var abl_file = try resolve(testing.allocator, testing.io, dir_file);
    defer abl_file.deinit(testing.allocator);
    try testing.expect(abl_file.package != null and abl_file.package.?.ablation != null);
    try testing.expectEqualStrings(abl_dir, abl_file.path);
    try testing.expectEqualStrings("example-ablation", abl_file.name);
    try testing.expectEqual(@as(f32, 0.25), abl_file.package.?.ablation.?.strength);
    try testing.expect(!abl_file.under_root);
}
test "adapter packages only: a bare directory refuses; the lora file layouts resolve inside a package" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const adapters_dir = try makeDir(base, "adapters_only");
    defer testing.allocator.free(adapters_dir);
    try writeFile(adapters_dir, "adapters.safetensors", "stub");
    // No manifest: a bare mlx-lm directory is not an adapter.
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "adapters_only"));
    const m1 = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\"}");
    defer testing.allocator.free(m1);
    try writeFile(adapters_dir, "manifest.json", m1);
    var r1 = try resolve(testing.allocator, testing.io, "adapters_only");
    defer r1.deinit(testing.allocator);
    try testing.expect(r1.package != null and r1.package.?.lora.?.form == .adapters);
    const id1 = try lora_mod.registerRuntimeAdapter(adapters_dir, null, 0, "adapters_only");
    lora_mod.releaseRuntimeRegistration(id1);
    const single_dir = try makeDir(base, "single_file");
    defer testing.allocator.free(single_dir);
    try writeFile(single_dir, "weights.safetensors", "stub");
    const m2 = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\"}");
    defer testing.allocator.free(m2);
    try writeFile(single_dir, "manifest.json", m2);
    var r2 = try resolve(testing.allocator, testing.io, "single_file");
    defer r2.deinit(testing.allocator);
    try testing.expect(r2.package != null and r2.package.?.lora.?.form == .single);
    const id2 = try lora_mod.registerRuntimeAdapter(single_dir, null, 0, "single_file");
    lora_mod.releaseRuntimeRegistration(id2);
    const two_dir = try makeDir(base, "two_files");
    defer testing.allocator.free(two_dir);
    try writeFile(two_dir, "adapter_config.json", peft_cfg);
    try writeFile(two_dir, "a.safetensors", "stub");
    try writeFile(two_dir, "b.safetensors", "stub");
    const m3 = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\"}");
    defer testing.allocator.free(m3);
    try writeFile(two_dir, "manifest.json", m3);
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, "two_files"));
    const two_file = try std.fs.path.join(testing.allocator, &.{ two_dir, "a.safetensors" });
    defer testing.allocator.free(two_file);
    try testing.expectError(error.BadAdapterManifest, resolve(testing.allocator, testing.io, two_file));
}

test "adapter resolve: symlinked part file resolves by name and absolute path" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const pkg = try makeDir(base, "symlink_pkg");
    defer testing.allocator.free(pkg);
    const lora_dir = try makeDir(pkg, "lora");
    defer testing.allocator.free(lora_dir);
    try writeFile(lora_dir, "adapter_config.json", peft_cfg);
    try writeFile(lora_dir, "real.safetensors", "stub");
    try tmp.dir.symLink(testing.io, "real.safetensors", "symlink_pkg/lora/adapter_model.safetensors", .{});
    const m = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\"lora\"}");
    defer testing.allocator.free(m);
    try writeFile(pkg, "manifest.json", m);
    var by_name = try resolve(testing.allocator, testing.io, "symlink_pkg");
    defer by_name.deinit(testing.allocator);
    const link_file = try std.fs.path.join(testing.allocator, &.{ lora_dir, "adapter_model.safetensors" });
    defer testing.allocator.free(link_file);
    var by_file = try resolve(testing.allocator, testing.io, link_file);
    defer by_file.deinit(testing.allocator);
    try testing.expectEqual(by_name.manifest_hash, by_file.manifest_hash);
    try testing.expect(by_name.fingerprint.eql(by_file.fingerprint));
}

test "adapter resolve: in-package symlinked manifest resolves and registers" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const pkg = try makeDir(base, "symlink_manifest");
    defer testing.allocator.free(pkg);
    try writeFile(pkg, "adapter_config.json", peft_cfg);
    try writeFile(pkg, "adapter_model.safetensors", "stub");
    const m = try testPackageManifest(testing.allocator, "\"lora\":{\"dir\":\".\"}");
    defer testing.allocator.free(m);
    try writeFile(pkg, "real_manifest.json", m);
    try tmp.dir.symLink(testing.io, "real_manifest.json", "symlink_manifest/manifest.json", .{});
    var r = try resolve(testing.allocator, testing.io, "symlink_manifest");
    defer r.deinit(testing.allocator);
    try testing.expect(r.package != null);
    const id = try lora_mod.registerRuntimeAdapter(pkg, null, r.manifest_hash, "symlink_manifest");
    lora_mod.releaseRuntimeRegistration(id);
}

test "adapter catalog stamp terminates on symlink cycles" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const alpha = try makeDir(base, "alpha");
    defer testing.allocator.free(alpha);
    try writeTestLoraDir(testing.allocator, alpha, null);
    try tmp.dir.symLink(testing.io, ".", "alpha/loop", .{});
    try tmp.dir.symLink(testing.io, ".", "alpha/loop2", .{});
    const s1 = catalogStamp(testing.io);
    const s2 = catalogStamp(testing.io);
    try testing.expect(s1 != 0);
    try testing.expectEqual(s1, s2);
}

test "adapter catalog stamp is deterministic with shared symlink targets" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const base_z = try testing.allocator.dupeSentinel(u8, base, 0);
    defer testing.allocator.free(base_z);
    const over = env.override(.MLX_SERVE_ADAPTERS_DIR, base_z.ptr);
    defer over.restore();
    const alpha = try makeDir(base, "alpha");
    defer testing.allocator.free(alpha);
    try writeTestLoraDir(testing.allocator, alpha, null);
    const sub = try makeDir(alpha, "sub");
    defer testing.allocator.free(sub);
    try writeFile(sub, "x.txt", "a");
    try tmp.dir.symLink(testing.io, "sub", "alpha/link1", .{});
    try tmp.dir.symLink(testing.io, "sub", "alpha/link2", .{});
    const s1 = catalogStamp(testing.io);
    const s2 = catalogStamp(testing.io);
    try testing.expectEqual(s1, s2);
    try writeFile(sub, "x.txt", "bb");
    const s3 = catalogStamp(testing.io);
    try testing.expect(s3 != s1);
}
