//! Package manifests (`format: "adapter-package"`, `mlx-serve-adapter` accepted as a transition alias): token-preserving JSON reader, part schema and
//! containment, per docs/adapter-traffic-design.md §Adapter surface.
//!
//! The reader is deliberately self-contained: a small recursive-descent JSON parser keeps raw number
//! tokens and value spans, rejects duplicate keys and caps nesting depth, so literal-token checks
//! (`version`, `max_length`, `batch_window_us`) and the `metadata` raw-span limit are exact.

const std = @import("std");
const formats = @import("../decision/formats.zig");

pub const max_file_bytes: usize = 256 * 1024;
pub const max_metadata_bytes: usize = 64 * 1024;
pub const max_description_bytes: usize = 1024;
pub const max_dir_bytes: usize = 1024;
pub const max_depth: usize = 32;
pub const max_length_default: u32 = 16384;
pub const batch_window_default_us: u32 = 2000;
pub const max_strength_default: f32 = 30;
pub const package_format = "adapter-package";
pub const package_format_alias = "mlx-serve-adapter";

pub const Error = error{ BadAdapterManifest, OutOfMemory };

pub const PartKind = enum { lora, ablation, decision_head };
pub const HeadFormat = enum { joint_schema, lm_prior };
pub const Prompt = enum { joint_schema };

pub const LoraForm = enum { peft, adapters, single };

pub const LoraPart = struct {
    dir: []u8,
    /// The recognized weights file inside `dir` (the form the validator chose; never a legacy vllm subpath).
    weights: []u8,
    form: LoraForm,
    scale: ?f32 = null,
};

pub const AblationPart = struct {
    dir: []u8,
    strength: f32 = 1.0,
    max_strength: f32 = max_strength_default,
};

pub const HeadPart = struct {
    dir: []u8,
    prompt: Prompt = .joint_schema,
    max_length: u32 = max_length_default,
    batch_window_us: u32 = batch_window_default_us,
    format: HeadFormat = .joint_schema,
};

pub const Package = struct {
    /// Lowercase hex of `base.config_sha256` (64 chars).
    pin: [64]u8,
    description: ?[]u8 = null,
    lora: ?LoraPart = null,
    ablation: ?AblationPart = null,
    decision_head: ?HeadPart = null,

    pub fn hasKind(self: *const Package, kind: PartKind) bool {
        return switch (kind) {
            .lora => self.lora != null,
            .ablation => self.ablation != null,
            .decision_head => self.decision_head != null,
        };
    }

    pub fn deinit(self: *Package, a: std.mem.Allocator) void {
        if (self.description) |d| a.free(d);
        if (self.lora) |*p| {
            a.free(p.dir);
            a.free(p.weights);
        }
        if (self.ablation) |*p| a.free(p.dir);
        if (self.decision_head) |*p| a.free(p.dir);
        self.* = undefined;
    }
};

const ValueKind = enum { object, array, string, number, boolean, null };

const Member = struct {
    key: []const u8,
    value: Value,
};

const Value = struct {
    kind: ValueKind,
    string: []const u8 = "",
    number: []const u8 = "",
    boolean: bool = false,
    members: []Member = &.{},
    items: []Value = &.{},
    span_start: usize = 0,
    span_end: usize = 0,

    fn get(self: *const Value, key: []const u8) ?*const Value {
        for (self.members) |*m| if (std.mem.eql(u8, m.key, key)) return &m.value;
        return null;
    }
};

const Parser = struct {
    a: std.mem.Allocator,
    src: []const u8,
    i: usize = 0,
    depth: usize = 0,

    fn skipWs(self: *Parser) void {
        while (self.i < self.src.len and switch (self.src[self.i]) {
            ' ', '\t', '\n', '\r' => true,
            else => false,
        }) self.i += 1;
    }

    fn expect(self: *Parser, text: []const u8) Error!void {
        if (self.i + text.len > self.src.len or !std.mem.eql(u8, self.src[self.i .. self.i + text.len], text)) return error.BadAdapterManifest;
        self.i += text.len;
    }

    fn parseValue(self: *Parser) Error!Value {
        self.skipWs();
        if (self.i >= self.src.len) return error.BadAdapterManifest;
        const start = self.i;
        var v: Value = switch (self.src[self.i]) {
            '{' => try self.parseObject(),
            '[' => try self.parseArray(),
            '"' => .{ .kind = .string, .string = try self.parseString() },
            't' => blk: {
                try self.expect("true");
                break :blk .{ .kind = .boolean, .boolean = true };
            },
            'f' => blk: {
                try self.expect("false");
                break :blk .{ .kind = .boolean, .boolean = false };
            },
            'n' => blk: {
                try self.expect("null");
                break :blk .{ .kind = .null };
            },
            '-', '0'...'9' => .{ .kind = .number, .number = try self.parseNumber() },
            else => return error.BadAdapterManifest,
        };
        v.span_start = start;
        v.span_end = self.i;
        return v;
    }

    fn parseObject(self: *Parser) Error!Value {
        self.depth += 1;
        if (self.depth > max_depth) return error.BadAdapterManifest;
        defer self.depth -= 1;
        self.i += 1; // '{'
        var members: std.ArrayList(Member) = .empty;
        self.skipWs();
        if (self.i < self.src.len and self.src[self.i] == '}') {
            self.i += 1;
            return .{ .kind = .object, .members = &.{} };
        }
        while (true) {
            self.skipWs();
            if (self.i >= self.src.len or self.src[self.i] != '"') return error.BadAdapterManifest;
            const key = try self.parseString();
            for (members.items) |m| if (std.mem.eql(u8, m.key, key)) return error.BadAdapterManifest;
            self.skipWs();
            if (self.i >= self.src.len or self.src[self.i] != ':') return error.BadAdapterManifest;
            self.i += 1;
            const val = try self.parseValue();
            members.append(self.a, .{ .key = key, .value = val }) catch return error.OutOfMemory;
            self.skipWs();
            if (self.i >= self.src.len) return error.BadAdapterManifest;
            switch (self.src[self.i]) {
                ',' => self.i += 1,
                '}' => {
                    self.i += 1;
                    break;
                },
                else => return error.BadAdapterManifest,
            }
        }
        return .{ .kind = .object, .members = members.toOwnedSlice(self.a) catch return error.OutOfMemory };
    }

    fn parseArray(self: *Parser) Error!Value {
        self.depth += 1;
        if (self.depth > max_depth) return error.BadAdapterManifest;
        defer self.depth -= 1;
        self.i += 1; // '['
        var items: std.ArrayList(Value) = .empty;
        self.skipWs();
        if (self.i < self.src.len and self.src[self.i] == ']') {
            self.i += 1;
            return .{ .kind = .array, .items = &.{} };
        }
        while (true) {
            const val = try self.parseValue();
            items.append(self.a, val) catch return error.OutOfMemory;
            self.skipWs();
            if (self.i >= self.src.len) return error.BadAdapterManifest;
            switch (self.src[self.i]) {
                ',' => self.i += 1,
                ']' => {
                    self.i += 1;
                    break;
                },
                else => return error.BadAdapterManifest,
            }
        }
        return .{ .kind = .array, .items = items.toOwnedSlice(self.a) catch return error.OutOfMemory };
    }

    fn parseString(self: *Parser) Error![]const u8 {
        self.i += 1; // opening quote
        var out: std.ArrayList(u8) = .empty;
        while (true) {
            if (self.i >= self.src.len) return error.BadAdapterManifest;
            const b = self.src[self.i];
            if (b == '"') {
                self.i += 1;
                return out.toOwnedSlice(self.a) catch return error.OutOfMemory;
            }
            if (b < 0x20) return error.BadAdapterManifest;
            if (b != '\\') {
                out.append(self.a, b) catch return error.OutOfMemory;
                self.i += 1;
                continue;
            }
            self.i += 1;
            if (self.i >= self.src.len) return error.BadAdapterManifest;
            const e = self.src[self.i];
            self.i += 1;
            if (e == 'u') {
                var cp: u21 = try self.readHex4();
                if (cp >= 0xD800 and cp <= 0xDBFF) {
                    if (self.i + 6 > self.src.len or self.src[self.i] != '\\' or self.src[self.i + 1] != 'u') return error.BadAdapterManifest;
                    self.i += 2;
                    const lo: u21 = try self.readHex4();
                    if (lo < 0xDC00 or lo > 0xDFFF) return error.BadAdapterManifest;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if (cp >= 0xDC00 and cp <= 0xDFFF) {
                    return error.BadAdapterManifest;
                }
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &buf) catch return error.BadAdapterManifest;
                out.appendSlice(self.a, buf[0..n]) catch return error.OutOfMemory;
                continue;
            }
            const simple: u8 = switch (e) {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => 8,
                'f' => 12,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                else => return error.BadAdapterManifest,
            };
            out.append(self.a, simple) catch return error.OutOfMemory;
        }
    }

    fn readHex4(self: *Parser) Error!u21 {
        if (self.i + 4 > self.src.len) return error.BadAdapterManifest;
        var cp: u21 = 0;
        for (self.src[self.i .. self.i + 4]) |c| {
            if (!std.ascii.isHex(c)) return error.BadAdapterManifest;
            cp = cp * 16 + (std.fmt.charToDigit(c, 16) catch return error.BadAdapterManifest);
        }
        self.i += 4;
        return cp;
    }

    fn parseNumber(self: *Parser) Error![]const u8 {
        const start = self.i;
        if (self.src[self.i] == '-') self.i += 1;
        if (self.i >= self.src.len) return error.BadAdapterManifest;
        if (self.src[self.i] == '0') {
            self.i += 1;
        } else if (self.src[self.i] >= '1' and self.src[self.i] <= '9') {
            while (self.i < self.src.len and self.src[self.i] >= '0' and self.src[self.i] <= '9') self.i += 1;
        } else return error.BadAdapterManifest;
        if (self.i < self.src.len and self.src[self.i] == '.') {
            self.i += 1;
            if (self.i >= self.src.len or self.src[self.i] < '0' or self.src[self.i] > '9') return error.BadAdapterManifest;
            while (self.i < self.src.len and self.src[self.i] >= '0' and self.src[self.i] <= '9') self.i += 1;
        }
        if (self.i < self.src.len and (self.src[self.i] == 'e' or self.src[self.i] == 'E')) {
            self.i += 1;
            if (self.i < self.src.len and (self.src[self.i] == '+' or self.src[self.i] == '-')) self.i += 1;
            if (self.i >= self.src.len or self.src[self.i] < '0' or self.src[self.i] > '9') return error.BadAdapterManifest;
            while (self.i < self.src.len and self.src[self.i] >= '0' and self.src[self.i] <= '9') self.i += 1;
        }
        return self.src[start..self.i];
    }
};

fn parseRoot(a: std.mem.Allocator, bytes: []const u8) Error!Value {
    if (!std.unicode.utf8ValidateSlice(bytes)) return error.BadAdapterManifest;
    var p = Parser{ .a = a, .src = bytes };
    const v = try p.parseValue();
    p.skipWs();
    if (p.i != bytes.len) return error.BadAdapterManifest;
    return v;
}

fn isPlainIntegerToken(raw: []const u8) bool {
    if (raw.len == 0) return false;
    for (raw) |c| if (c < '0' or c > '9') return false;
    return true;
}

fn parseIntToken(raw: []const u8) Error!u32 {
    if (!isPlainIntegerToken(raw)) return error.BadAdapterManifest;
    return std.fmt.parseInt(u32, raw, 10) catch return error.BadAdapterManifest;
}

fn parseF32Token(raw: []const u8) Error!f32 {
    const f = std.fmt.parseFloat(f64, raw) catch return error.BadAdapterManifest;
    if (!std.math.isFinite(f)) return error.BadAdapterManifest;
    const out: f32 = @floatCast(f);
    if (!std.math.isFinite(out)) return error.BadAdapterManifest;
    return out;
}

/// Cc, Zl, Zp, and Cf except ZWJ (U+200D) / ZWNJ (U+200C).
fn descriptionCodepointAllowed(cp: u21) bool {
    if (cp < 0x20 or (cp >= 0x7F and cp <= 0x9F)) return false;
    if (cp == 0x2028 or cp == 0x2029) return false;
    if (cp == 0x200C or cp == 0x200D) return true;
    return !isCf(cp);
}

fn isCf(cp: u21) bool {
    const ranges = [_][2]u21{
        .{ 0x00AD, 0x00AD }, .{ 0x0600, 0x0605 }, .{ 0x061C, 0x061C }, .{ 0x06DD, 0x06DD }, .{ 0x070F, 0x070F },
        .{ 0x0890, 0x0891 }, .{ 0x08E2, 0x08E2 }, .{ 0x180E, 0x180E }, .{ 0x200B, 0x200F }, .{ 0x202A, 0x202E },
        .{ 0x2060, 0x2064 }, .{ 0x2066, 0x206F }, .{ 0xFEFF, 0xFEFF }, .{ 0xFFF9, 0xFFFB }, .{ 0x110BD, 0x110BD },
        .{ 0x110CD, 0x110CD }, .{ 0x13430, 0x1343F }, .{ 0x1BCA0, 0x1BCA3 }, .{ 0x1D173, 0x1D17A }, .{ 0xE0001, 0xE0001 },
        .{ 0xE0020, 0xE007F },
    };
    for (ranges) |r| if (cp >= r[0] and cp <= r[1]) return true;
    return false;
}

fn validateDescription(s: []const u8) Error!void {
    if (s.len > max_description_bytes) return error.BadAdapterManifest;
    if (!std.unicode.utf8ValidateSlice(s)) return error.BadAdapterManifest;
    var view = std.unicode.Utf8View.init(s) catch return error.BadAdapterManifest;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (!descriptionCodepointAllowed(cp)) return error.BadAdapterManifest;
}

/// A file or directory strictly inside `root_real` (both real paths).
pub fn contained(root_real: []const u8, child_real: []const u8) bool {
    const sep = std.fs.path.sep;
    if (root_real.len == 0 or child_real.len <= root_real.len) return false;
    if (!std.mem.startsWith(u8, child_real, root_real)) return false;
    if (root_real[root_real.len - 1] == sep) return true;
    return child_real[root_real.len] == sep;
}

fn containedOrEqual(root_real: []const u8, child_real: []const u8) bool {
    return std.mem.eql(u8, root_real, child_real) or contained(root_real, child_real);
}

fn joinPath(a: std.mem.Allocator, parts: []const []const u8) Error![]u8 {
    return std.fs.path.join(a, parts) catch error.OutOfMemory;
}

/// True when `manifest.json` exists and its real path is inside the package directory.
/// A missing/unreadable package directory -> `BadAdapterManifest`; an absent manifest -> false; an escaping or unreadable manifest -> `BadAdapterManifest`.
pub fn manifestContained(io: std.Io, dir_real: []const u8) Error!bool {
    // Presence is decided by directory entry (never by following the link), so a dangling or escaping
    // manifest symlink is present-but-unreadable (BadAdapterManifest), not "no manifest".
    var dir = std.Io.Dir.openDirAbsolute(io, dir_real, .{ .iterate = true }) catch return error.BadAdapterManifest;
    defer dir.close(io);
    var present = false;
    var it = dir.iterate();
    while (it.next(io) catch return error.BadAdapterManifest) |entry| {
        if (std.mem.eql(u8, entry.name, "manifest.json")) {
            present = true;
            break;
        }
    }
    if (!present) return false;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}{c}manifest.json", .{ dir_real, std.fs.path.sep }) catch return error.BadAdapterManifest;
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real_n = std.Io.Dir.cwd().realPathFile(io, path, &real_buf) catch return error.BadAdapterManifest;
    const real = real_buf[0..real_n];
    if (!contained(dir_real, real)) return error.BadAdapterManifest;
    const st = std.Io.Dir.cwd().statFile(io, real, .{}) catch return error.BadAdapterManifest;
    if (st.kind != .file) return error.BadAdapterManifest;
    if (st.size > max_file_bytes) return error.BadAdapterManifest;
    return true;
}

fn partDir(a: std.mem.Allocator, io: std.Io, pkg_dir_real: []const u8, dir_raw: []const u8) Error![]u8 {
    if (dir_raw.len == 0 or dir_raw.len > max_dir_bytes) return error.BadAdapterManifest;
    for (dir_raw) |c| if (c < 0x20 or c == 0x7f) return error.BadAdapterManifest;
    if (std.fs.path.isAbsolute(dir_raw)) return error.BadAdapterManifest;
    var segs = std.mem.splitScalar(u8, dir_raw, '/');
    while (segs.next()) |s| if (std.mem.eql(u8, s, "..")) return error.BadAdapterManifest;
    const candidate = try joinPath(a, &.{ pkg_dir_real, dir_raw });
    defer a.free(candidate);
    var d = std.Io.Dir.openDirAbsolute(io, candidate, .{}) catch return error.BadAdapterManifest;
    defer d.close(io);
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = d.realPath(io, &real_buf) catch return error.BadAdapterManifest;
    const real = real_buf[0..n];
    if (!containedOrEqual(pkg_dir_real, real)) return error.BadAdapterManifest;
    return a.dupe(u8, real) catch error.OutOfMemory;
}

fn rejectStrayManifest(io: std.Io, root_real: []const u8, dir_real: []const u8) Error!void {
    if (std.mem.eql(u8, root_real, dir_real)) return;
    var cur = dir_real;
    while (!std.mem.eql(u8, cur, root_real)) {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}{c}manifest.json", .{ cur, std.fs.path.sep }) catch return error.BadAdapterManifest;
        if (std.Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = false })) |_| return error.BadAdapterManifest else |_| {}
        cur = std.fs.path.dirname(cur) orelse return error.BadAdapterManifest;
    }
}

fn requireFile(a: std.mem.Allocator, io: std.Io, root_real: []const u8, dir_real: []const u8, name: []const u8) Error!void {
    const path = try joinPath(a, &.{ dir_real, name });
    defer a.free(path);
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real_n = std.Io.Dir.cwd().realPathFile(io, path, &real_buf) catch return error.BadAdapterManifest;
    const real = real_buf[0..real_n];
    if (!contained(root_real, real)) return error.BadAdapterManifest;
    const st = std.Io.Dir.cwd().statFile(io, real, .{}) catch return error.BadAdapterManifest;
    if (st.kind != .file) return error.BadAdapterManifest;
}

const LoraFiles = struct { form: LoraForm, weights_name: []u8 };

fn validateLoraFiles(a: std.mem.Allocator, io: std.Io, root_real: []const u8, dir_real: []const u8) Error!LoraFiles {
    try rejectStrayManifest(io, root_real, dir_real);
    var dir = std.Io.Dir.openDirAbsolute(io, dir_real, .{ .iterate = true }) catch return error.BadAdapterManifest;
    defer dir.close(io);
    var has_config = false;
    var has_adapter_model = false;
    var has_adapters = false;
    var single_name: ?[]u8 = null;
    var non_reserved: usize = 0;
    var it = dir.iterate();
    while (it.next(io) catch return error.BadAdapterManifest) |entry| {
        if (std.mem.eql(u8, entry.name, "manifest.json") and !std.mem.eql(u8, dir_real, root_real)) return error.BadAdapterManifest;
        if (entry.kind == .directory) continue;
        if (std.mem.eql(u8, entry.name, "adapter_config.json")) {
            has_config = true;
        } else if (std.mem.eql(u8, entry.name, "adapter_model.safetensors")) {
            has_adapter_model = true;
        } else if (std.mem.eql(u8, entry.name, "adapters.safetensors")) {
            has_adapters = true;
        } else if (std.mem.endsWith(u8, entry.name, ".safetensors")) {
            if (std.mem.eql(u8, entry.name, "direction.safetensors") or std.mem.eql(u8, entry.name, "joint_head.safetensors")) continue;
            non_reserved += 1;
            if (single_name) |s| {
                a.free(s);
                single_name = null;
            }
            single_name = a.dupe(u8, entry.name) catch return error.OutOfMemory;
        }
    }
    defer if (single_name) |s| a.free(s);

    if (has_adapter_model and !has_config) return error.BadAdapterManifest;
    if (has_config and has_adapter_model and has_adapters) return error.BadAdapterManifest;
    if (has_config and has_adapter_model) {
        try requireFile(a, io, root_real, dir_real, "adapter_config.json");
        try requireFile(a, io, root_real, dir_real, "adapter_model.safetensors");
        return .{ .form = .peft, .weights_name = a.dupe(u8, "adapter_model.safetensors") catch return error.OutOfMemory };
    }
    if (has_adapters) {
        try requireFile(a, io, root_real, dir_real, "adapters.safetensors");
        return .{ .form = .adapters, .weights_name = a.dupe(u8, "adapters.safetensors") catch return error.OutOfMemory };
    }
    // The single-file fallback applies only when neither PEFT config nor adapters.safetensors exists.
    if (has_config) return error.BadAdapterManifest;
    if (non_reserved == 1) {
        try requireFile(a, io, root_real, dir_real, single_name.?);
        return .{ .form = .single, .weights_name = a.dupe(u8, single_name.?) catch return error.OutOfMemory };
    }
    return error.BadAdapterManifest;
}

fn numberField(v: *const Value) Error!f32 {
    if (v.kind != .number) return error.BadAdapterManifest;
    return parseF32Token(v.number);
}

fn stringField(v: *const Value) Error![]const u8 {
    if (v.kind != .string) return error.BadAdapterManifest;
    return v.string;
}

fn rejectUnknown(v: *const Value, allowed: []const []const u8) Error!void {
    for (v.members) |m| {
        var ok = false;
        for (allowed) |name| if (std.mem.eql(u8, m.key, name)) {
            ok = true;
            break;
        };
        if (!ok) return error.BadAdapterManifest;
    }
}

fn headFormatFromName(name: []const u8) Error!HeadFormat {
    if (std.mem.eql(u8, name, formats.head_format_default) or std.mem.eql(u8, name, formats.head_format_alias)) return .joint_schema;
    if (std.mem.eql(u8, name, formats.lm_prior)) return .lm_prior;
    return error.BadAdapterManifest;
}

fn parseHeadConfig(a: std.mem.Allocator, io: std.Io, root_real: []const u8, head_dir_real: []const u8) Error!HeadFormat {
    const path = try joinPath(a, &.{ head_dir_real, "joint_head_config.json" });
    defer a.free(path);
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real_n = std.Io.Dir.cwd().realPathFile(io, path, &real_buf) catch return error.BadAdapterManifest;
    const real = real_buf[0..real_n];
    if (!contained(root_real, real)) return error.BadAdapterManifest;
    const st = std.Io.Dir.cwd().statFile(io, real, .{}) catch return error.BadAdapterManifest;
    if (st.kind != .file or st.size > max_file_bytes) return error.BadAdapterManifest;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, real, a, .limited(max_file_bytes)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadAdapterManifest,
    };
    defer a.free(bytes);
    var tree = std.heap.ArenaAllocator.init(a);
    defer tree.deinit();
    const root = try parseRoot(tree.allocator(), bytes);
    if (root.kind != .object) return error.BadAdapterManifest;
    var format: HeadFormat = .joint_schema;
    if (root.get("format")) |fv| format = try headFormatFromName(try stringField(fv));
    // `hidden_size` is the TRUNK hidden size and `width` the head's own transformer width: independent
    // fields, never aliases (the reference joint head is hidden_size 2048 / width 1024).
    const hidden_v = root.get("hidden_size") orelse return error.BadAdapterManifest;
    if (hidden_v.kind != .number) return error.BadAdapterManifest;
    if (try parseIntToken(hidden_v.number) == 0) return error.BadAdapterManifest;
    var width: ?u32 = null;
    if (root.get("width")) |wv| {
        if (wv.kind != .number) return error.BadAdapterManifest;
        const n = try parseIntToken(wv.number);
        if (n == 0) return error.BadAdapterManifest;
        width = n;
    }
    if (format == .lm_prior) {
        // The parameter-free head's own temperature must be valid at parse (design doc §Adapter surface).
        if (root.get("prior_scale")) |pv| {
            if (pv.kind != .number) return error.BadAdapterManifest;
            const ps = try parseF32Token(pv.number);
            if (!(ps > 0 and ps <= 100)) return error.BadAdapterManifest;
        }
        return format;
    }
    // joint_schema: the head's own transformer shape must be well-formed before attach.
    // Presence and positivity are manifest validation; the format's numeric bounds (width <= 8192,
    // feedforward <= 65536, layers/routing_layers <= 32) are attach geometry (AdapterBaseMismatch).
    const w = width orelse return error.BadAdapterManifest;
    const heads_v = root.get("heads") orelse return error.BadAdapterManifest;
    if (heads_v.kind != .number) return error.BadAdapterManifest;
    const heads = try parseIntToken(heads_v.number);
    if (heads == 0 or @rem(w, heads) != 0) return error.BadAdapterManifest;
    const ff_v = root.get("feedforward") orelse return error.BadAdapterManifest;
    if (ff_v.kind != .number) return error.BadAdapterManifest;
    if (try parseIntToken(ff_v.number) == 0) return error.BadAdapterManifest;
    const layers_v = root.get("layers") orelse return error.BadAdapterManifest;
    if (layers_v.kind != .number) return error.BadAdapterManifest;
    if (try parseIntToken(layers_v.number) == 0) return error.BadAdapterManifest;
    if (root.get("routing_layers")) |rlv| {
        if (rlv.kind != .number) return error.BadAdapterManifest;
        if (try parseIntToken(rlv.number) == 0) return error.BadAdapterManifest;
    }
    return format;
}

fn checkLoraSchema(v: *const Value) Error!void {
    const allowed = [_][]const u8{ "dir", "defaults" };
    try rejectUnknown(v, &allowed);
    if (v.get("dir")) |dv| _ = try stringField(dv);
    if (v.get("defaults")) |dv| {
        if (dv.kind != .object or dv.members.len == 0) return error.BadAdapterManifest;
        const dallowed = [_][]const u8{"scale"};
        try rejectUnknown(dv, &dallowed);
        if (dv.get("scale")) |sv| {
            const s = try numberField(sv);
            if (!(s > 0)) return error.BadAdapterManifest;
        }
    }
}

fn checkAblationSchema(v: *const Value) Error!void {
    const allowed = [_][]const u8{ "dir", "defaults", "max_strength" };
    try rejectUnknown(v, &allowed);
    if (v.get("dir")) |dv| _ = try stringField(dv);
    if (v.get("max_strength")) |mv| {
        const ms = try numberField(mv);
        if (!(ms >= 0 and ms <= 30)) return error.BadAdapterManifest;
    }
    if (v.get("defaults")) |dv| {
        if (dv.kind != .object or dv.members.len == 0) return error.BadAdapterManifest;
        const dallowed = [_][]const u8{"strength"};
        try rejectUnknown(dv, &dallowed);
        if (dv.get("strength")) |sv| _ = try numberField(sv);
    }
}

fn checkHeadSchema(v: *const Value) Error!void {
    const allowed = [_][]const u8{ "dir", "prompt", "max_length", "batch_window_us", "format" };
    try rejectUnknown(v, &allowed);
    if (v.get("dir")) |dv| _ = try stringField(dv);
    if (v.get("prompt")) |pv| {
        const s = try stringField(pv);
        if (!std.mem.eql(u8, s, formats.prompt_default) and !std.mem.eql(u8, s, formats.prompt_alias)) return error.BadAdapterManifest;
    }
    if (v.get("max_length")) |mv| {
        if (mv.kind != .number) return error.BadAdapterManifest;
        if (try parseIntToken(mv.number) == 0) return error.BadAdapterManifest;
    }
    if (v.get("batch_window_us")) |bv| {
        if (bv.kind != .number) return error.BadAdapterManifest;
        if (try parseIntToken(bv.number) > 60000) return error.BadAdapterManifest;
    }
    if (v.get("format")) |fv| _ = try headFormatFromName(try stringField(fv));
}

fn parseLoraPart(a: std.mem.Allocator, io: std.Io, pkg_real: []const u8, v: *const Value) Error!LoraPart {
    const allowed = [_][]const u8{ "dir", "defaults" };
    try rejectUnknown(v, &allowed);
    var dir_raw: []const u8 = ".";
    if (v.get("dir")) |dv| dir_raw = try stringField(dv);
    const dir = try partDir(a, io, pkg_real, dir_raw);
    errdefer a.free(dir);
    var scale: ?f32 = null;
    if (v.get("defaults")) |dv| {
        if (dv.kind != .object or dv.members.len == 0) return error.BadAdapterManifest;
        const dallowed = [_][]const u8{"scale"};
        try rejectUnknown(dv, &dallowed);
        if (dv.get("scale")) |sv| {
            const s = try numberField(sv);
            if (!(s > 0)) return error.BadAdapterManifest;
            scale = s;
        }
    }
    const files = try validateLoraFiles(a, io, pkg_real, dir);
    defer a.free(files.weights_name);
    const weights = try joinPath(a, &.{ dir, files.weights_name });
    errdefer a.free(weights);
    return .{ .dir = dir, .weights = weights, .form = files.form, .scale = scale };
}

fn parseAblationPart(a: std.mem.Allocator, io: std.Io, pkg_real: []const u8, v: *const Value) Error!AblationPart {
    const allowed = [_][]const u8{ "dir", "defaults", "max_strength" };
    try rejectUnknown(v, &allowed);
    var dir_raw: []const u8 = ".";
    if (v.get("dir")) |dv| dir_raw = try stringField(dv);
    const dir = try partDir(a, io, pkg_real, dir_raw);
    errdefer a.free(dir);
    try rejectStrayManifest(io, pkg_real, dir);
    var max_strength: f32 = max_strength_default;
    if (v.get("max_strength")) |mv| {
        const ms = try numberField(mv);
        if (!(ms >= 0 and ms <= 30)) return error.BadAdapterManifest;
        max_strength = ms;
    }
    var strength: f32 = 1.0;
    if (v.get("defaults")) |dv| {
        if (dv.kind != .object or dv.members.len == 0) return error.BadAdapterManifest;
        const dallowed = [_][]const u8{"strength"};
        try rejectUnknown(dv, &dallowed);
        if (dv.get("strength")) |sv| strength = try numberField(sv);
    }
    if (!(strength >= 0 and strength <= max_strength)) return error.BadAdapterManifest;
    try requireFile(a, io, pkg_real, dir, "direction.safetensors");
    return .{ .dir = dir, .strength = strength, .max_strength = max_strength };
}

fn parseHeadPart(a: std.mem.Allocator, io: std.Io, pkg_real: []const u8, v: *const Value) Error!HeadPart {
    const allowed = [_][]const u8{ "dir", "prompt", "max_length", "batch_window_us", "format" };
    try rejectUnknown(v, &allowed);
    var dir_raw: []const u8 = ".";
    if (v.get("dir")) |dv| dir_raw = try stringField(dv);
    const dir = try partDir(a, io, pkg_real, dir_raw);
    errdefer a.free(dir);
    try rejectStrayManifest(io, pkg_real, dir);
    var prompt: Prompt = .joint_schema;
    if (v.get("prompt")) |pv| {
        const s = try stringField(pv);
        if (!std.mem.eql(u8, s, formats.prompt_default) and !std.mem.eql(u8, s, formats.prompt_alias)) return error.BadAdapterManifest;
        prompt = .joint_schema;
    }
    var max_length: u32 = max_length_default;
    if (v.get("max_length")) |mv| {
        if (mv.kind != .number) return error.BadAdapterManifest;
        max_length = try parseIntToken(mv.number);
        if (max_length == 0) return error.BadAdapterManifest;
    }
    var batch_window_us: u32 = batch_window_default_us;
    if (v.get("batch_window_us")) |bv| {
        if (bv.kind != .number) return error.BadAdapterManifest;
        batch_window_us = try parseIntToken(bv.number);
        if (batch_window_us > 60000) return error.BadAdapterManifest;
    }
    try requireFile(a, io, pkg_real, dir, "joint_head_config.json");
    try requireFile(a, io, pkg_real, dir, "joint_head.safetensors");
    const cfg_format = try parseHeadConfig(a, io, pkg_real, dir);
    if (v.get("format")) |fv| {
        const declared = try headFormatFromName(try stringField(fv));
        if (declared != cfg_format) return error.BadAdapterManifest;
    }
    return .{ .dir = dir, .prompt = prompt, .max_length = max_length, .batch_window_us = batch_window_us, .format = cfg_format };
}

fn parsePin(root: *const Value) Error![64]u8 {
    const base = root.get("base") orelse return error.BadAdapterManifest;
    if (base.kind != .object) return error.BadAdapterManifest;
    const allowed = [_][]const u8{"config_sha256"};
    try rejectUnknown(base, &allowed);
    const sha = base.get("config_sha256") orelse return error.BadAdapterManifest;
    if (sha.kind != .string or sha.string.len != 64) return error.BadAdapterManifest;
    var out: [64]u8 = undefined;
    for (sha.string, 0..) |c, i| {
        if (!std.ascii.isHex(c)) return error.BadAdapterManifest;
        out[i] = std.ascii.toLower(c);
    }
    return out;
}

/// Parse and validate a package manifest against the package directory's real path.
pub fn parse(a: std.mem.Allocator, io: std.Io, pkg_dir_real: []const u8, bytes: []const u8) Error!Package {
    if (bytes.len > max_file_bytes) return error.BadAdapterManifest;
    var tree = std.heap.ArenaAllocator.init(a);
    defer tree.deinit();
    const root = try parseRoot(tree.allocator(), bytes);
    if (root.kind != .object) return error.BadAdapterManifest;

    // Deterministic order: metadata raw-span cap before top-level key validation.
    if (root.get("metadata")) |mv| {
        if (mv.kind != .object) return error.BadAdapterManifest;
        if (mv.span_end - mv.span_start > max_metadata_bytes) return error.BadAdapterManifest;
    }
    const allowed = [_][]const u8{ "format", "version", "parts", "description", "base", "metadata" };
    try rejectUnknown(&root, &allowed);

    const format = try stringField(root.get("format") orelse return error.BadAdapterManifest);
    if (!std.mem.eql(u8, format, package_format) and !std.mem.eql(u8, format, package_format_alias)) return error.BadAdapterManifest;

    const version = root.get("version") orelse return error.BadAdapterManifest;
    if (version.kind != .number or !std.mem.eql(u8, version.number, "1")) return error.BadAdapterManifest;

    // Deterministic order: base before description (top-level keys -> base -> parts).
    const pin = try parsePin(&root);

    var description: ?[]u8 = null;
    errdefer if (description) |d| a.free(d);
    if (root.get("description")) |dv| {
        const s = try stringField(dv);
        try validateDescription(s);
        description = a.dupe(u8, s) catch return error.OutOfMemory;
    }
    const parts = root.get("parts") orelse return error.BadAdapterManifest;
    if (parts.kind != .object or parts.members.len == 0) return error.BadAdapterManifest;

    var pkg: Package = .{ .pin = pin, .description = description };
    description = null; // ownership moved into pkg; its errdefer is the only free
    errdefer pkg.deinit(a);
    // Pass 1: part keys, object shape and per-part key/defaults schema -- no filesystem touched, so a later
    // unknown part or bad schema is refused before any dir/file-set error from an earlier part.
    var lora_v: ?*const Value = null;
    var ablation_v: ?*const Value = null;
    var head_v: ?*const Value = null;
    for (parts.members) |*m| {
        if (m.value.kind != .object or m.value.members.len == 0) return error.BadAdapterManifest;
        if (std.mem.eql(u8, m.key, "lora")) {
            try checkLoraSchema(&m.value);
            lora_v = &m.value;
        } else if (std.mem.eql(u8, m.key, "ablation")) {
            try checkAblationSchema(&m.value);
            ablation_v = &m.value;
        } else if (std.mem.eql(u8, m.key, "decision_head")) {
            try checkHeadSchema(&m.value);
            head_v = &m.value;
        } else return error.BadAdapterManifest;
    }
    if (ablation_v != null and head_v != null) return error.BadAdapterManifest;
    // Pass 2: dir containment, file sets and head config, in a fixed part order.
    if (lora_v) |v| pkg.lora = try parseLoraPart(a, io, pkg_dir_real, v);
    if (ablation_v) |v| pkg.ablation = try parseAblationPart(a, io, pkg_dir_real, v);
    if (head_v) |v| pkg.decision_head = try parseHeadPart(a, io, pkg_dir_real, v);
    return pkg;
}

// ── tests ─────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

const Fixture = struct {
    tmp: std.testing.TmpDir,
    dir: []u8,

    fn init(entries: []const Entry) !Fixture {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        for (entries) |e| {
            if (e.kind == .dir) {
                try tmp.dir.createDirPath(testing.io, e.path);
            } else {
                if (std.fs.path.dirname(e.path)) |d| try tmp.dir.createDirPath(testing.io, d);
                try tmp.dir.writeFile(testing.io, .{ .sub_path = e.path, .data = e.data orelse "" });
            }
        }
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(testing.io, &buf);
        return .{ .tmp = tmp, .dir = try testing.allocator.dupe(u8, buf[0..n]) };
    }

    fn deinit(self: *Fixture) void {
        testing.allocator.free(self.dir);
        self.tmp.cleanup();
    }
};

const Entry = struct {
    path: []const u8,
    kind: enum { file, dir } = .file,
    data: ?[]const u8 = null,
};

fn fixture(const_manifest: []const u8) !Fixture {
    const entries = [_]Entry{
        .{ .path = "lora/adapter_config.json", .data = "{}" },
        .{ .path = "lora/adapter_model.safetensors", .data = "x" },
        .{ .path = "head/joint_head_config.json", .data = "{\"format\":\"joint_schema\",\"hidden_size\":4096,\"width\":2048,\"heads\":8,\"feedforward\":4096,\"layers\":1}" },
        .{ .path = "head/joint_head.safetensors", .data = "x" },
        .{ .path = "abl/direction.safetensors", .data = "x" },
        .{ .path = "manifest.json", .data = const_manifest },
    };
    return Fixture.init(&entries);
}

fn parseIn(f: *Fixture, manifest: []const u8) !Package {
    return parse(testing.allocator, testing.io, f.dir, manifest);
}

const good_manifest =
    \\{"format":"mlx-serve-adapter","version":1,"description":"Example adapter",
    \\"base":{"config_sha256":"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123"},
    \\"parts":{"lora":{"dir":"lora"},"decision_head":{"dir":"head"}}}
;

test "package manifest parses parts, pin and description" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pkg = try parse(arena.allocator(), testing.io, f.dir, good_manifest);
    defer pkg.deinit(arena.allocator());
    try testing.expectEqualStrings("Example adapter", pkg.description.?);
    try testing.expect(pkg.hasKind(.lora));
    try testing.expect(pkg.hasKind(.decision_head));
    try testing.expect(!pkg.hasKind(.ablation));
    try testing.expectEqualStrings("e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123", &pkg.pin);
    try testing.expectEqual(HeadFormat.joint_schema, pkg.decision_head.?.format);
    try testing.expectEqual(@as(u32, 16384), pkg.decision_head.?.max_length);
    try testing.expectEqual(@as(u32, 2000), pkg.decision_head.?.batch_window_us);
}

test "package manifest rejects non-literal version and bad pin" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1.0,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"zz\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
}

test "package manifest rejects duplicate keys and unknown top-level keys" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"extra\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
}

test "package manifest metadata span cap and description restrictions" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    var big: std.ArrayList(u8) = .empty;
    defer big.deinit(testing.allocator);
    try big.appendSlice(testing.allocator, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"metadata\":{\"x\":\"");
    try big.appendNTimes(testing.allocator, 'a', max_metadata_bytes);
    try big.appendSlice(testing.allocator, "\"},\"parts\":{\"ablation\":{\"dir\":\"abl\"}}}");
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, big.items));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"description\":\"a\u{2028}b\",\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"description\":\"a\\nb\",\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"description\":\"a\u{00AD}b\",\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}"));
    var ok = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"description\":\"a\u{200D}b\",\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"lora\"}}}");
    ok.deinit(testing.allocator);
}

test "package manifest lora file sets: half PEFT, both forms, stray config" {
    const entries = [_]Entry{
        .{ .path = "a/adapter_model.safetensors", .data = "x" },
        .{ .path = "b/adapter_model.safetensors", .data = "x" },
        .{ .path = "b/adapters.safetensors", .data = "x" },
        .{ .path = "b/adapter_config.json", .data = "{}" },
        .{ .path = "c/adapters.safetensors", .data = "x" },
        .{ .path = "c/adapter_config.json", .data = "{}" },
        .{ .path = "d/foo.safetensors", .data = "x" },
        .{ .path = "d/adapter_model.safetensors", .data = "x" },
    };
    var f = try Fixture.init(&entries);
    defer f.deinit();
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"a\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"b\"}}}"));
    var ok = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"c\"}}}");
    ok.deinit(testing.allocator);
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"d\"}}}"));
}

test "package manifest rejects dir escape and absolute dir" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"ablation\":{\"dir\":\"../x\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"ablation\":{\"dir\":\"/tmp\"}}}"));
}

test "package manifest ablation and head combo, strength order, head config checks" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    const sha = "\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"}";
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"ablation\":{\"dir\":\"abl\"},\"decision_head\":{\"dir\":\"head\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"ablation\":{\"dir\":\"abl\",\"max_strength\":0.5,\"defaults\":{\"strength\":0.8}}}}"));
    var ok = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"ablation\":{\"dir\":\"abl\",\"max_strength\":0,\"defaults\":{\"strength\":0}}}}");
    ok.deinit(testing.allocator);
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"head\",\"max_length\":16384.0}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"head\",\"batch_window_us\":60001}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"head\",\"format\":\"lm_prior\"}}}"));
    var okh = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"head\",\"max_length\":4096,\"batch_window_us\":0}}}");
    okh.deinit(testing.allocator);
}

test "package manifest head config: hidden_size is the trunk size, width the head's own" {
    const entries = [_]Entry{
        .{ .path = "h1/joint_head_config.json", .data = "{\"format\":\"joint_schema\"}" },
        .{ .path = "h1/joint_head.safetensors", .data = "x" },
        .{ .path = "h2/joint_head_config.json", .data = "{\"hidden_size\":4096,\"width\":2048}" },
        .{ .path = "h2/joint_head.safetensors", .data = "x" },
        .{ .path = "h3/joint_head_config.json", .data = "{\"width\":4096}" },
        .{ .path = "h3/joint_head.safetensors", .data = "x" },
        // A joint-schema head: hidden_size (trunk) and width (head) are independent.
        .{ .path = "h4/joint_head_config.json", .data = "{\"hidden_size\":2048,\"width\":1024,\"heads\":16,\"feedforward\":4096,\"layers\":4,\"routing_layers\":2}" },
        .{ .path = "h4/joint_head.safetensors", .data = "x" },
        .{ .path = "h5/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":2048}" },
        .{ .path = "h5/joint_head.safetensors", .data = "x" },
        .{ .path = "h6/joint_head_config.json", .data = "{\"hidden_size\":2048,\"width\":1024,\"heads\":16,\"feedforward\":4096,\"layers\":0}" },
        .{ .path = "h6/joint_head.safetensors", .data = "x" },
    };
    var f = try Fixture.init(&entries);
    defer f.deinit();
    const sha = "\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"}";
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"h1\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"h2\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"h3\"}}}"));
    var joint = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"h4\"}}}");
    defer joint.deinit(testing.allocator);
    try testing.expectEqual(HeadFormat.joint_schema, joint.decision_head.?.format);
    var prior = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"h5\"}}}");
    defer prior.deinit(testing.allocator);
    try testing.expectEqual(HeadFormat.lm_prior, prior.decision_head.?.format);
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"h6\"}}}"));
}

test "package manifest lm_prior prior_scale is validated at parse" {
    const entries = [_]Entry{
        .{ .path = "p1/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":2048,\"prior_scale\":0}" },
        .{ .path = "p1/joint_head.safetensors", .data = "x" },
        .{ .path = "p2/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":2048,\"prior_scale\":101}" },
        .{ .path = "p2/joint_head.safetensors", .data = "x" },
        .{ .path = "p3/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":2048,\"prior_scale\":8}" },
        .{ .path = "p3/joint_head.safetensors", .data = "x" },
    };
    var f = try Fixture.init(&entries);
    defer f.deinit();
    const sha = "\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"}";
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"p1\"}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"p2\"}}}"));
    var ok = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"p3\"}}}");
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(HeadFormat.lm_prior, ok.decision_head.?.format);
}

test "package manifest lora scale must be positive" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    const sha = "\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"}";
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"lora\":{\"dir\":\"lora\",\"defaults\":{\"scale\":0}}}}"));
    try testing.expectError(error.BadAdapterManifest, parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"lora\":{\"dir\":\"lora\",\"defaults\":{\"scale\":-1}}}}"));
    var ok = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"lora\":{\"dir\":\"lora\",\"defaults\":{\"scale\":0.5}}}}");
    defer ok.deinit(testing.allocator);
    try testing.expectApproxEqAbs(@as(f32, 0.5), ok.lora.?.scale.?, 1e-6);
}

test "package manifest accepts clef prompt and clef_joint format aliases" {
    var f = try fixture(good_manifest);
    defer f.deinit();
    const sha = "\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"}";
    var pkg = try parseIn(&f, "{\"format\":\"adapter-package\",\"version\":1," ++ sha ++ ",\"parts\":{\"decision_head\":{\"dir\":\"head\",\"prompt\":\"clef\",\"format\":\"clef_joint\"}}}");
    defer pkg.deinit(testing.allocator);
    try testing.expectEqual(Prompt.joint_schema, pkg.decision_head.?.prompt);
    try testing.expectEqual(HeadFormat.joint_schema, pkg.decision_head.?.format);
}

test "manifestContained refuses an escaping manifest symlink before parse" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(testing.io, "pkg");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "outside.json", .data = good_manifest });
    try tmp.dir.symLink(testing.io, "../outside.json", "pkg/manifest.json", .{});
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &dir_buf);
    var pkg_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pkg_dir = try std.fmt.bufPrint(&pkg_buf, "{s}/pkg", .{dir_buf[0..n]});
    try testing.expectError(error.BadAdapterManifest, manifestContained(testing.io, pkg_dir));
}

test "package manifest rejects stray manifests in nested and intermediate part dirs" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(testing.io, "pkg/a/b");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg/a/b/adapter_config.json", .data = "{}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg/a/b/adapter_model.safetensors", .data = "x" });
    const manifest = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"lora\":{\"dir\":\"a/b\"}}}";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg/manifest.json", .data = manifest });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var pkg_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pkg_dir = try std.fmt.bufPrint(&pkg_buf, "{s}/pkg", .{base});
    var ok = try parse(testing.allocator, testing.io, pkg_dir, manifest);
    ok.deinit(testing.allocator);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg/a/manifest.json", .data = "{}" });
    try testing.expectError(error.BadAdapterManifest, parse(testing.allocator, testing.io, pkg_dir, manifest));
    try tmp.dir.deleteFile(testing.io, "pkg/a/manifest.json");
    try tmp.dir.symLink(testing.io, "../missing.json", "pkg/a/manifest.json", .{});
    try testing.expectError(error.BadAdapterManifest, parse(testing.allocator, testing.io, pkg_dir, manifest));
    try tmp.dir.deleteFile(testing.io, "pkg/a/manifest.json");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pkg/a/b/manifest.json", .data = "{}" });
    try testing.expectError(error.BadAdapterManifest, parse(testing.allocator, testing.io, pkg_dir, manifest));
}


