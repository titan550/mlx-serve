//! Typed decisions on a resident text trunk with LoRA adapters: request parsing, prompt building
//! and joint-head scoring. The joint-schema prompt format is the shared renderer.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../util/log.zig");
const djson = @import("json.zig");
const dtrunk = @import("trunk.zig");
const formats = @import("formats.zig");
const ops = @import("../../mlx/ops.zig");
const model = @import("../config/model.zig");
const params = @import("../quant/params.zig");
const tokenizer = @import("../tokenizer/tokenizer.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const free = dtrunk.free;

const V = std.json.Value;
const Allocator = std.mem.Allocator;

pub const MAX_LENGTH = 16384;

const Stamp = struct { size: u64 = 0, mtime: i128 = 0, ctime: i128 = 0, present: bool = false };

fn fileStamp(io: std.Io, path: []const u8) Stamp {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return .{};
    return .{ .size = st.size, .mtime = st.mtime.nanoseconds, .ctime = st.ctime.nanoseconds, .present = true };
}

fn sameStamp(a: Stamp, b: Stamp) bool {
    return a.present == b.present and a.size == b.size and a.mtime == b.mtime and a.ctime == b.ctime;
}

const StampCacheEntry = struct {
    dir: []u8,
    cfg: Stamp,
    weights: Stamp,
    key: u64,
};
var stamp_cache_mu: std.Io.Mutex = .init;
var stamp_cache: [32]StampCacheEntry = undefined;
var stamp_cache_n: usize = 0;
var stamp_cache_next: usize = 0;

/// Content identity of the head files for a selected head dir, remapped off 0 so it never collides with the
/// "no slot" sentinel. The digest is cached by (size, mtime, ctime) so a same-stamp rewrite still recomputes
/// while repeated requests do not re-read the weights.
pub fn headStampKey(io: std.Io, dir: []const u8) u64 {
    const a = std.heap.c_allocator;
    const cfg_path = std.fmt.allocPrint(a, "{s}/joint_head_config.json", .{dir}) catch return 1;
    defer a.free(cfg_path);
    const w_path = std.fmt.allocPrint(a, "{s}/joint_head.safetensors", .{dir}) catch return 1;
    defer a.free(w_path);
    const cfg = fileStamp(io, cfg_path);
    const weights = fileStamp(io, w_path);
    var hit: ?u64 = null;
    stamp_cache_mu.lockUncancelable(io);
    for (stamp_cache[0..stamp_cache_n]) |e| {
        if (e.cfg.present == cfg.present and e.cfg.size == cfg.size and e.cfg.mtime == cfg.mtime and e.cfg.ctime == cfg.ctime and
            e.weights.present == weights.present and e.weights.size == weights.size and e.weights.mtime == weights.mtime and e.weights.ctime == weights.ctime and
            std.mem.eql(u8, e.dir, dir))
        {
            hit = e.key;
            break;
        }
    }
    stamp_cache_mu.unlock(io);
    if (hit) |k| {
        // Re-stat before trusting a cache hit: a rewrite after the first stat must not return the old key.
        if (sameStamp(cfg, fileStamp(io, cfg_path)) and sameStamp(weights, fileStamp(io, w_path))) return k;
    }
    var h = std.hash.Wyhash.init(0x6865_6b65);
    for ([_][]const u8{ "joint_head_config.json", "joint_head.safetensors" }, [_][]const u8{ cfg_path, w_path }, [_]Stamp{ cfg, weights }) |name, path, st| {
        h.update(name);
        h.update(":");
        if (!st.present) {
            // A missing file is its own state: hash its path, not a shared sentinel, so two heads whose
            // files are absent never share a stamp key.
            h.update("missing:");
            h.update(path);
            continue;
        }
        const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
            h.update("missing:");
            h.update(path);
            continue;
        };
        defer f.close(io);
        var rb: [4096]u8 = undefined;
        var rs = f.reader(io, &rb);
        var piece: [64 << 10]u8 = undefined;
        while (true) {
            const n = rs.interface.readSliceShort(&piece) catch {
                h.update("readerr:");
                break;
            };
            h.update(piece[0..n]);
            if (n < piece.len) break;
        }
    }
    const d = h.final();
    const key = if (d == 0) 1 else d;
    // Cache only when the files did not change while hashing; otherwise the next call re-stats and recomputes.
    if (!sameStamp(cfg, fileStamp(io, cfg_path)) or !sameStamp(weights, fileStamp(io, w_path))) return key;
    stamp_cache_mu.lockUncancelable(io);
    const idx = if (stamp_cache_n < stamp_cache.len) blk: {
        const i = stamp_cache_n;
        stamp_cache_n += 1;
        break :blk i;
    } else blk: {
        const i = stamp_cache_next;
        stamp_cache_next = (stamp_cache_next + 1) % stamp_cache.len;
        std.heap.page_allocator.free(stamp_cache[i].dir);
        break :blk i;
    };
    const dir_copy = std.heap.page_allocator.dupe(u8, dir) catch {
        stamp_cache_mu.unlock(io);
        return key;
    };
    stamp_cache[idx] = .{ .dir = dir_copy, .cfg = cfg, .weights = weights, .key = key };
    stamp_cache_mu.unlock(io);
    return key;
}
const MAX_OPTIONS = 255;
const MAX_RENDER_BYTES = 1 << 20;
const system_prompt = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
const prefix = "<|im_start|>system\n" ++ system_prompt ++ "<|im_end|>\n<|im_start|>user\nSTATE:\n";
const suffix = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";

pub const Request = struct {
    model: ?[]const u8 = null,
    state: std.json.Value,
    questions: std.json.Value,
    max_length: ?std.json.Value = null,
    truncate: ?std.json.Value = null,
};

/// Resolve the request's input limit against an explicit budget (a head's effective max_length): an
/// optional positive `max_length` must not exceed it.
pub fn resolveMaxLengthBudget(budget: usize, requested: ?std.json.Value) !usize {
    const v = requested orelse return budget;
    const n = switch (v) {
        .null => return budget,
        .integer => |i| if (i <= 0) return error.BadMaxLength else std.math.cast(usize, i) orelse return error.BadMaxLength,
        .number_string => |s| std.fmt.parseInt(usize, s, 10) catch return error.BadMaxLength,
        else => return error.BadMaxLength,
    };
    if (n == 0 or n > budget) return error.BadMaxLength;
    return n;
}

/// Resolve the request's input limit for a model-bundled head: min(MAX_LENGTH, model window) and an
/// optional positive `max_length`.
pub fn resolveMaxLength(model_max_positions: u32, requested: ?std.json.Value) !usize {
    var limit: usize = MAX_LENGTH;
    if (model_max_positions != 0) limit = @min(limit, model_max_positions);
    return resolveMaxLengthBudget(limit, requested);
}

/// Parse a SystemOne `/v1/decisions` body: `{model?, state, questions}`.
pub fn parse(a: Allocator, body: []const u8) !std.json.Parsed(Request) {
    try djson.checkJsonDepth(body);
    var parsed = try djson.parseRequestJson(a, body);
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.BadDecisionRequest;
    const obj = parsed.value.object;
    const state = obj.get("state") orelse return error.MissingField;
    const questions = obj.get("questions") orelse return error.MissingField;
    const model_name: ?[]const u8 = if (obj.get("model")) |v| switch (v) {
        .null => null,
        .string => |s| s,
        else => return error.BadDecisionRequest,
    } else null;
    return .{ .value = .{ .model = model_name, .state = state, .questions = questions, .max_length = obj.get("max_length"), .truncate = obj.get("truncate") }, .arena = parsed.arena };
}

pub const QType = enum { noul, choice, score };

fn less(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

fn json(a: Allocator, out: *std.ArrayList(u8), value: V, depth: usize) !void {
    if (depth > djson.MAX_JSON_DEPTH) return error.NestingTooDeep;
    switch (value) {
        .object => |obj| {
            const keys = try a.dupe([]const u8, obj.keys());
            defer a.free(keys);
            std.mem.sort([]const u8, keys, {}, less);
            try out.append(a, '{');
            for (keys, 0..) |key, i| {
                if (i != 0) try out.append(a, ',');
                try djson.wireString(a, out, key);
                try out.append(a, ':');
                try json(a, out, obj.get(key).?, depth + 1);
            }
            try out.append(a, '}');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |v, i| {
                if (i != 0) try out.append(a, ',');
                try json(a, out, v, depth + 1);
            }
            try out.append(a, ']');
        },
        .string => |s| try djson.wireString(a, out, s),
        .number_string => |s| try djson.pyNumber(a, out, s),
        .float => |f| try djson.pyFloat(a, out, f),
        .integer => |i| try out.print(a, "{d}", .{i}),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .null => try out.appendSlice(a, "null"),
    }
    if (out.items.len > MAX_RENDER_BYTES) return error.RenderTooLarge;
}

fn render(a: Allocator, value: V) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (value == .string) try out.appendSlice(a, value.string) else try json(a, &out, value, 0);
    if (out.items.len > MAX_RENDER_BYTES) return error.RenderTooLarge;
    if (!std.unicode.utf8ValidateSlice(out.items)) return error.LoneSurrogate;
    return out.toOwnedSlice(a);
}

fn truthy(v: V) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .string => |s| s.len != 0,
        .array => |s| s.items.len != 0,
        .object => |s| s.count() != 0,
        .integer => |n| n != 0,
        .float => |n| n != 0,
        .number_string => |n| (std.fmt.parseFloat(f64, n) catch 1) != 0,
    };
}

pub const Option = struct { id: []u8, text: []u8, description: V, order: usize };

pub const Question = struct {
    id: []const u8,
    t: QType,
    instruction: []u8,
    options: []Option,

    fn deinit(self: *Question, a: Allocator) void {
        a.free(self.instruction);
        for (self.options) |o| {
            a.free(o.id);
            a.free(o.text);
        }
        a.free(self.options);
    }
};

pub const Questions = struct {
    qs: []Question,

    pub fn init(a: Allocator, v: V, max_questions: usize) !Questions {
        if (v != .object or v.object.count() == 0) return error.NoQuestions;
        if (v.object.count() > max_questions) return error.TooManyQuestions;
        var qs: std.ArrayList(Question) = .empty;
        errdefer {
            for (qs.items) |*q| q.deinit(a);
            qs.deinit(a);
        }
        var it = v.object.iterator();
        var size: usize = 0;
        while (it.next()) |entry| {
            var q = try parseQuestion(a, entry.key_ptr.*, entry.value_ptr.*);
            errdefer q.deinit(a);
            size += q.id.len + q.instruction.len;
            for (q.options) |o| size += o.text.len;
            if (size > MAX_RENDER_BYTES) return error.RenderTooLarge;
            try qs.append(a, q);
        }
        // FIELD order is the client's insertion order: the joint-schema reference renders it that way, and the shared head keeps it.
        return .{ .qs = try qs.toOwnedSlice(a) };
    }

    pub fn deinit(self: *Questions, a: Allocator) void {
        for (self.qs) |*q| q.deinit(a);
        a.free(self.qs);
    }
};

fn makeOption(a: Allocator, id: []const u8, description: V, order: usize) !Option {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    try text.append(a, '{');
    if (description != .null) {
        try text.appendSlice(a, "\"description\":");
        try json(a, &text, description, 0);
        try text.append(a, ',');
    }
    try text.appendSlice(a, "\"option_id\":");
    try djson.wireString(a, &text, id);
    try text.append(a, '}');
    if (!std.unicode.utf8ValidateSlice(text.items)) return error.LoneSurrogate;
    const owned_id = try a.dupe(u8, id);
    errdefer a.free(owned_id);
    return .{ .id = owned_id, .text = try text.toOwnedSlice(a), .description = description, .order = order };
}

fn optionLess(_: void, x: Option, y: Option) bool {
    return less({}, x.id, y.id);
}

fn parseQuestion(a: Allocator, id: []const u8, v: V) !Question {
    if (v != .object or id.len == 0 or !std.unicode.utf8ValidateSlice(id)) return error.BadQuestion;
    const tv = v.object.get("type") orelse return error.BadType;
    if (tv != .string) return error.BadType;
    const t = std.meta.stringToEnum(QType, tv.string) orelse return error.BadType;
    const criteria = v.object.get("criteria") orelse .null;
    switch (t) {
        .noul => if (criteria != .null and criteria != .object) return error.NoulCriteria,
        .choice => if (criteria != .object or criteria.object.count() == 0 or criteria.object.count() > MAX_OPTIONS) return error.ChoiceCriteria,
        .score => if (criteria != .array or criteria.array.items.len == 0 or criteria.array.items.len > MAX_OPTIONS) return error.ScoreCriteria,
    }
    var instruction = v.object.get("instructions") orelse .null;
    if (!truthy(instruction)) instruction = .{ .string = id };
    const instr = try render(a, instruction);
    errdefer a.free(instr);
    var opts: std.ArrayList(Option) = .empty;
    errdefer {
        for (opts.items) |o| {
            a.free(o.id);
            a.free(o.text);
        }
        opts.deinit(a);
    }
    const count: usize = switch (t) {
        .noul => 2,
        .choice => criteria.object.count(),
        .score => criteria.array.items.len,
    };
    try opts.ensureTotalCapacityPrecise(a, count);
    switch (t) {
        .noul => {
            for ([_][]const u8{ "true", "false" }, [_][]const u8{ "The proposition is true or the answer is yes.", "The proposition is false or the answer is no." }, 0..) |key, desc, i| {
                const d = if (criteria == .object) criteria.object.get(key) orelse V{ .string = desc } else V{ .string = desc };
                opts.appendAssumeCapacity(try makeOption(a, key, d, i));
            }
        },
        .choice => {
            var it = criteria.object.iterator();
            while (it.next()) |entry| opts.appendAssumeCapacity(try makeOption(a, entry.key_ptr.*, entry.value_ptr.*, opts.items.len));
            std.mem.sort(Option, opts.items, {}, optionLess);
            // `order` keeps the criteria's own order: the tie-break and the emitted probabilities follow the
            // pack's order, as the joint-schema renderer does.
        },
        .score => for (criteria.array.items, 0..) |desc, i| {
            var buf: [32]u8 = undefined;
            opts.appendAssumeCapacity(try makeOption(a, try std.fmt.bufPrint(&buf, "{d}", .{i}), desc, i));
        },
    }
    return .{ .id = id, .t = t, .instruction = instr, .options = try opts.toOwnedSlice(a) };
}

pub const Span = struct { start: usize, end: usize };
pub const EncodedQuestion = struct { instruction: Span, options: []Span };

pub const Encoded = struct {
    ids: []u32,
    questions: []EncodedQuestion,
    truncated_tokens: usize = 0,

    pub fn deinit(self: *Encoded, a: Allocator) void {
        a.free(self.ids);
        for (self.questions) |q| a.free(q.options);
        a.free(self.questions);
    }
};

fn tokens(a: Allocator, tok: *const tokenizer.Tokenizer, out: *std.ArrayList(u32), text: []const u8) !void {
    const ids = try tok.encode(a, text);
    defer a.free(ids);
    try out.appendSlice(a, ids);
}

/// Validate a decision prompt flavor (null, "joint_schema", or the "clef" alias).
pub fn checkPromptFlavor(s: ?[]const u8) !void {
    const name = s orelse return;
    if (std.mem.eql(u8, name, formats.prompt_default) or std.mem.eql(u8, name, formats.prompt_alias)) return;
    return error.UnknownDecisionPrompt;
}

/// Build the decision prompt: prefix + state + schema + suffix, with the instruction/option token spans.
pub fn buildPrompt(a: Allocator, tok: *const tokenizer.Tokenizer, state: V, qs: anytype, max_length: usize, truncate: bool) !Encoded {
    var schema: std.ArrayList(u32) = .empty;
    defer schema.deinit(a);
    var questions: std.ArrayList(EncodedQuestion) = .empty;
    errdefer {
        for (questions.items) |q| a.free(q.options);
        questions.deinit(a);
    }
    try tokens(a, tok, &schema, "\n\nSCHEMA FIELDS:\n");
    for (qs, 0..) |q, qi| {
        const label = try std.fmt.allocPrint(a, "\nFIELD {d}\nID: {s}\nTYPE: {s}\nINSTRUCTION: ", .{ qi + 1, q.id, @tagName(q.t) });
        defer a.free(label);
        try tokens(a, tok, &schema, label);
        const start = schema.items.len;
        try tokens(a, tok, &schema, q.instruction);
        const instruction = Span{ .start = start, .end = schema.items.len };
        if (instruction.start == instruction.end) return error.BadQuestion;
        try tokens(a, tok, &schema, "\nALLOWED OPTIONS:\n");
        const options = try a.alloc(Span, q.options.len);
        errdefer a.free(options);
        for (q.options, 0..) |o, oi| {
            var buf: [64]u8 = undefined;
            try tokens(a, tok, &schema, try std.fmt.bufPrint(&buf, "OPTION {d}: ", .{oi + 1}));
            const os = schema.items.len;
            try tokens(a, tok, &schema, o.text);
            options[oi] = .{ .start = os, .end = schema.items.len };
            try tokens(a, tok, &schema, "\n");
        }
        try tokens(a, tok, &schema, "END FIELD\n");
        if (schema.items.len > max_length) return error.TooManyInputTokens;
        try questions.append(a, .{ .instruction = instruction, .options = options });
    }
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    try tokens(a, tok, &ids, prefix);
    const end = try tok.encode(a, suffix);
    defer a.free(end);
    const fixed = ids.items.len + schema.items.len + end.len;
    if (fixed > max_length) return error.TooManyInputTokens;
    const state_text = try render(a, state);
    defer a.free(state_text);
    const state_ids = try tok.encode(a, state_text);
    defer a.free(state_ids);
    const kept = @min(state_ids.len, max_length - fixed);
    if (kept < state_ids.len) {
        if (!truncate) return error.TooManyInputTokens;
        log.warn("[decision] truncated state tokens kept={d} total={d} input limit={d}\n", .{ kept, state_ids.len, max_length });
    }
    try ids.appendSlice(a, state_ids[0..kept]);
    const offset = ids.items.len;
    for (questions.items) |*q| {
        q.instruction.start += offset;
        q.instruction.end += offset;
        for (q.options) |*o| {
            o.start += offset;
            o.end += offset;
        }
    }
    try ids.appendSlice(a, schema.items);
    try ids.appendSlice(a, end);
    return .{ .ids = try ids.toOwnedSlice(a), .questions = try questions.toOwnedSlice(a), .truncated_tokens = state_ids.len - kept };
}

// ── Joint schema head ────────────────────────────────────────────────────────────────────────────────

/// The joint head's own architecture tag (`format` in `joint_head_config.json`; default "joint_schema").
pub const HeadFormat = enum {
    /// The trained joint-schema head (transformer + residual scorer over hidden and option lexical rows).
    joint_schema,
    /// A zero-parameter, family-agnostic head: options scored by cosine similarity between their lm_head
    /// embedding mean and the normalized (instruction + final-hidden) anchor. Needs only the model's lm_head.
    lm_prior,
};

pub fn parseHeadFormat(s: ?[]const u8) !HeadFormat {
    const name = s orelse return .joint_schema;
    if (std.mem.eql(u8, name, formats.head_format_default) or std.mem.eql(u8, name, formats.head_format_alias)) return .joint_schema;
    if (std.mem.eql(u8, name, formats.lm_prior)) return .lm_prior;
    return error.UnknownDecisionHeadFormat;
}

pub const HeadConfig = struct {
    hidden_size: c_int,
    width: c_int = 0,
    routing_layers: usize = 0,
    /// 0 is invalid: a joint_schema config that omits it must be refused, never served as one layer.
    layers: usize = 0,
    heads: c_int = 0,
    feedforward: c_int = 0,
    format: HeadFormat = .joint_schema,
    /// `lm_prior` softmax temperature on the option-anchor cosine.
    prior_scale: f32 = 8.0,

    pub fn validate(self: HeadConfig, hidden: u32) !void {
        if (self.hidden_size != hidden) return error.BadHeadConfig;
        switch (self.format) {
            .lm_prior => if (!(self.prior_scale > 0 and self.prior_scale <= 100)) return error.BadHeadConfig,
            .joint_schema => if (self.width <= 0 or self.width > 8192 or self.heads <= 0 or @rem(self.width, self.heads) != 0 or
                self.feedforward <= 0 or self.feedforward > 65536 or self.routing_layers > 32 or self.layers == 0 or self.layers > 32) return error.BadHeadConfig,
        }
    }
};

/// A request adapter's lm_head delta (at [in,r], bt [r,out]), borrowed for the scoring pass.
pub const AdapterHead = struct { at: A = .{ .ctx = null }, bt: A = .{ .ctx = null }, scale: f32 = 1.0 };

fn adapterHeadDelta(o: *Ops, ids: []const u32, ah: AdapterHead) !A {
    const index = try o.own(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32));
    const bcols = try o.g.call(mlx.mlx_take_axis, .{ ah.bt, index, 1 });
    const prod = try o.binary(mlx.mlx_matmul, ah.at, bcols);
    const delta = try o.transpose(prod, &.{ 1, 0 });
    if (ah.scale == 1.0) return delta;
    return o.mul(delta, try o.scalar(delta, ah.scale));
}

pub const Ops = struct {
    g: ops.Graph,
    s: S,

    pub fn init(a: Allocator, s: S) Ops {
        return .{ .g = ops.Graph.init(a, s), .s = s };
    }
    pub fn deinit(self: *Ops) void {
        self.g.deinit();
    }
    pub fn own(self: *Ops, x: A) !A {
        return self.g.adopt(x);
    }
    fn binary(self: *Ops, comptime f: anytype, x: A, y: A) !A {
        return self.g.call(f, .{ x, y });
    }
    fn unary(self: *Ops, comptime f: anytype, x: A) !A {
        return self.g.call(f, .{x});
    }
    fn scalar(self: *Ops, x: A, value: f32) !A {
        const f = mlx.mlx_array_new_float(value);
        defer free(f);
        return self.own(try dtrunk.astype(f, mlx.mlx_array_dtype(x), self.s));
    }
    fn add(self: *Ops, x: A, y: A) !A {
        return self.binary(mlx.mlx_add, x, y);
    }
    fn mul(self: *Ops, x: A, y: A) !A {
        return self.binary(mlx.mlx_multiply, x, y);
    }
    fn reshape(self: *Ops, x: A, shape: []const c_int) !A {
        return self.own(try dtrunk.reshape(x, shape, self.s));
    }
    fn transpose(self: *Ops, x: A, axes: []const c_int) !A {
        return self.own(try dtrunk.transposeAxes(x, axes, self.s));
    }
    fn rows(self: *Ops, x: A, start: usize, end: usize) !A {
        const shape = mlx.getShape(x);
        if (shape.len > 4) return error.BadShape;
        var stops: [4]c_int = undefined;
        @memcpy(stops[0..shape.len], shape);
        stops[0] = @intCast(end);
        const starts = [_]c_int{ @intCast(start), 0, 0, 0 };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        return self.g.call(mlx.mlx_slice, .{ x, &starts, shape.len, &stops, shape.len, &strides, shape.len });
    }
    fn reduce(self: *Ops, comptime f: anytype, x: A, axis: c_int) !A {
        return self.g.call(f, .{ x, axis, true });
    }
    fn meanSpan(self: *Ops, x: A, span: anytype) !A {
        return self.reduce(mlx.mlx_mean_axis, try self.rows(x, span.start, span.end), 0);
    }
    pub fn cat(self: *Ops, xs: []const A, axis: c_int) !A {
        const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        return self.g.call(mlx.mlx_concatenate_axis, .{ vec, axis });
    }
    fn softmax(self: *Ops, x: A, axis: c_int) !A {
        return self.g.call(mlx.mlx_softmax_axis, .{ x, axis, true });
    }
    fn norm(self: *Ops, x: A) !A {
        return self.unary(mlx.mlx_sqrt, try self.reduce(mlx.mlx_sum_axis, try self.mul(x, x), -1));
    }
    fn normalize(self: *Ops, x: A) !A {
        const denom = try self.binary(mlx.mlx_maximum, try self.norm(x), try self.scalar(x, 1e-12));
        return self.binary(mlx.mlx_divide, x, denom);
    }
};

fn weight(weights: *const model.Weights, base: []const u8, suffix_: []const u8) !A {
    var buf: [256]u8 = undefined;
    return weights.get(try std.fmt.bufPrint(&buf, "{s}{s}", .{ base, suffix_ })) orelse error.MissingHeadWeight;
}

fn checkWeight(weights: *const model.Weights, base: []const u8, suffix_: []const u8, shape: []const c_int) !void {
    if (!std.mem.eql(c_int, mlx.getShape(try weight(weights, base, suffix_)), shape)) return error.BadHeadWeight;
}

fn checkNorm(weights: *const model.Weights, base: []const u8, width: c_int) !void {
    try checkWeight(weights, base, ".weight", &.{width});
    try checkWeight(weights, base, ".bias", &.{width});
}

fn checkLinear(weights: *const model.Weights, base: []const u8, input: c_int, output: c_int, bias: bool) !void {
    try checkWeight(weights, base, ".weight", &.{ output, input });
    if (bias) try checkWeight(weights, base, ".bias", &.{output});
}

fn checkAttention(weights: *const model.Weights, base: []const u8, width: c_int) !void {
    try checkWeight(weights, base, ".in_proj_weight", &.{ 3 * width, width });
    try checkWeight(weights, base, ".in_proj_bias", &.{3 * width});
    try checkWeight(weights, base, ".out_proj.weight", &.{ width, width });
    try checkWeight(weights, base, ".out_proj.bias", &.{width});
}

pub fn checkHead(weights: *const model.Weights, c: HeadConfig) !void {
    try checkNorm(weights, "hidden_norm", c.hidden_size);
    for ([_][]const u8{ "memory_projection", "question_projection", "option_question_projection", "global_projection", "option_context_projection", "option_lexical_projection" }) |name| try checkLinear(weights, name, c.hidden_size, c.width, false);
    try checkWeight(weights, "type_embedding", ".weight", &.{ 3, c.width });
    for ([_][]const u8{ "option_summary_norm", "field_norm", "option_norm" }) |name| try checkNorm(weights, name, c.width);
    try checkLinear(weights, "residual_scorer.0", 4 * c.width, c.width, true);
    try checkLinear(weights, "residual_scorer.3", c.width, 1, true);
    for ([_][]const u8{ "prior_logit_scale", "joint_logit_scale", "residual_gate" }) |name| try checkWeight(weights, name, "", &.{});
    var buf: [256]u8 = undefined;
    for (0..c.routing_layers) |i| {
        for ([_][]const u8{ "query_norm", "memory_norm", "feedforward_norm" }) |name| try checkNorm(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.{s}", .{ i, name }), c.width);
        try checkAttention(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.attention", .{i}), c.width);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.feedforward.0", .{i}), c.width, c.feedforward, true);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "evidence_layers.{d}.feedforward.3", .{i}), c.feedforward, c.width, true);
    }
    for (0..c.layers) |i| {
        for ([_][]const u8{ "norm1", "norm2", "norm3" }) |name| try checkNorm(weights, try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ i, name }), c.width);
        for ([_][]const u8{ "self_attn", "multihead_attn" }) |name| try checkAttention(weights, try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ i, name }), c.width);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "layers.{d}.linear1", .{i}), c.width, c.feedforward, true);
        try checkLinear(weights, try std.fmt.bufPrint(&buf, "layers.{d}.linear2", .{i}), c.feedforward, c.width, true);
    }
}

const Head = struct {
    weights: *const model.Weights,
    config: HeadConfig,
    ops: *Ops,
    gelu: mlx.mlx_closure,

    fn linear(self: Head, x: A, name: []const u8) !A {
        const wt = try self.ops.transpose(try weight(self.weights, name, ".weight"), &.{ 1, 0 });
        const bias = weight(self.weights, name, ".bias") catch |err| switch (err) {
            error.MissingHeadWeight => null,
            else => return err,
        };
        if (bias) |b| {
            return self.ops.g.call(mlx.mlx_addmm, .{ b, x, wt, @as(f32, 1), @as(f32, 1) });
        }
        return self.ops.binary(mlx.mlx_matmul, x, wt);
    }
    fn norm(self: Head, x: A, name: []const u8) !A {
        return self.ops.own(try dtrunk.layerNorm(x, try weight(self.weights, name, ".weight"), try weight(self.weights, name, ".bias"), 1e-5, self.ops.s));
    }
    fn attention(self: Head, query: A, memory: A, name: []const u8) !A {
        const o = self.ops;
        const w = try weight(self.weights, name, ".in_proj_weight");
        const b = try weight(self.weights, name, ".in_proj_bias");
        const d = self.config.width;
        const nh = self.config.heads;
        var qkv: [3]A = undefined;
        for (0..3) |i| {
            const x = if (i == 0) query else memory;
            const wt = try o.transpose(try o.rows(w, i * @as(usize, @intCast(d)), (i + 1) * @as(usize, @intCast(d))), &.{ 1, 0 });
            const bi = try o.rows(b, i * @as(usize, @intCast(d)), (i + 1) * @as(usize, @intCast(d)));
            const projected = try o.own(try dtrunk.linear(x, wt, bi, o.s));
            qkv[i] = try o.transpose(try o.reshape(projected, &.{ 1, mlx.getShape(x)[0], nh, @divExact(d, nh) }), &.{ 0, 2, 1, 3 });
        }
        var attended = mlx.mlx_array_new();
        mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attended, qkv[0], qkv[1], qkv[2], 1.0 / @sqrt(@as(f32, @floatFromInt(@divExact(d, nh)))), "", .{}, .{}, false, o.s)) catch |e| {
            free(attended);
            return e;
        };
        attended = try o.own(attended);
        const flat = try o.reshape(try o.transpose(attended, &.{ 0, 2, 1, 3 }), &.{ mlx.getShape(query)[0], d });
        const wt = try o.transpose(try weight(self.weights, name, ".out_proj.weight"), &.{ 1, 0 });
        return o.g.call(mlx.mlx_addmm, .{ try weight(self.weights, name, ".out_proj.bias"), flat, wt, @as(f32, 1), @as(f32, 1) });
    }
    fn feedforward(self: Head, x: A, first: []const u8, second: []const u8) !A {
        const input = mlx.mlx_vector_array_new_data(&.{try self.linear(x, first)}, 1);
        defer _ = mlx.mlx_vector_array_free(input);
        var output = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(output);
        try mlx.check(mlx.mlx_closure_apply(&output, self.gelu, input));
        var g = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&g, output, 0)) catch |e| {
            free(g);
            return e;
        };
        g = try self.ops.own(g);
        return self.linear(g, second);
    }
};

pub fn geluClosure(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const s: *S = @ptrCast(@alignCast(payload.?));
    var x = mlx.mlx_array_new();
    defer free(x);
    mlx.check(mlx.mlx_vector_array_get(&x, input, 0)) catch return -1;
    var o = Ops.init(std.heap.c_allocator, s.*);
    defer o.deinit();
    const scaled = o.binary(mlx.mlx_divide, x, o.scalar(x, @sqrt(@as(f32, 2))) catch return -1) catch return -1;
    const cdf = o.add(o.unary(mlx.mlx_erf, scaled) catch return -1, o.scalar(x, 1) catch return -1) catch return -1;
    const result = o.binary(mlx.mlx_divide, o.mul(x, cdf) catch return -1, o.scalar(x, 2) catch return -1) catch return -1;
    res.* = mlx.mlx_vector_array_new_data(&.{result}, 1);
    return 0;
}

fn lexical(o: *Ops, ids: []const u32, lm_head_w: A, lm_head_s: A, lm_head_b: A, cfg: *const model.ModelConfig, hidden_size: c_int, adapter: ?AdapterHead) !A {
    const index = try o.own(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32));
    const w = try o.own(try dtrunk.take(lm_head_w, index, 0, o.s));
    var base: A = w;
    if (lm_head_s.ctx != null) {
        const scales = try o.own(try dtrunk.take(lm_head_s, index, 0, o.s));
        const biases = if (lm_head_b.ctx != null) try o.own(try dtrunk.take(lm_head_b, index, 0, o.s)) else A{};
        const qp = params.computeQuantParams(.of(cfg), lm_head_w, lm_head_s, @intCast(hidden_size));
        var out = mlx.mlx_array_new();
        mlx.check(mlx.mlx_dequantize(&out, w, scales, biases, mlx.mlx_optional_int.some(@intCast(qp.group_size)), mlx.mlx_optional_int.some(@intCast(qp.bits)), qp.mode.cstr(), .{}, .{ .value = .bfloat16, .has_value = true }, o.s)) catch |e| {
            free(out);
            return e;
        };
        base = try o.own(out);
    }
    if (adapter) |ah| if (ah.at.ctx != null and ah.bt.ctx != null) {
        const delta = try adapterHeadDelta(o, ids, ah);
        const typed = try o.own(try dtrunk.astype(delta, mlx.mlx_array_dtype(base), o.s));
        base = try o.add(base, typed);
    };
    return base;
}

fn scoreLmPrior(a: Allocator, s: S, enc: anytype, qs: anytype, hidden_states: A, lm_head_w: A, lm_head_s: A, lm_head_b: A, cfg: *const model.ModelConfig, hidden_size: c_int, prior_scale: f32, adapter: ?AdapterHead) ![][]f64 {
    var o = Ops.init(a, s);
    defer o.deinit();
    const h = try o.reshape(hidden_states, &.{ @intCast(enc.ids.len), hidden_size });
    const global = try o.rows(h, enc.ids.len - 1, enc.ids.len);
    var probs: std.ArrayList([]f64) = .empty;
    errdefer {
        for (probs.items) |p| a.free(p);
        probs.deinit(a);
    }
    try probs.ensureTotalCapacityPrecise(a, qs.len);
    for (enc.questions) |q| {
        const vector = try o.meanSpan(h, q.instruction);
        const anchor = try o.own(try dtrunk.astype(try o.normalize(try o.add(vector, global)), .float32, o.s));
        const lexical_rows = try a.alloc(A, q.options.len);
        defer a.free(lexical_rows);
        for (q.options, 0..) |span, j| {
            lexical_rows[j] = try o.reduce(mlx.mlx_mean_axis, try lexical(&o, enc.ids[span.start..span.end], lm_head_w, lm_head_s, lm_head_b, cfg, hidden_size, adapter), 0);
        }
        const lexical_options = try o.cat(lexical_rows, 0);
        const lexv = try o.own(try dtrunk.astype(try o.normalize(lexical_options), .float32, o.s));
        const prior = try o.mul(try o.scalar(lexv, prior_scale), try o.binary(mlx.mlx_matmul, lexv, try o.transpose(anchor, &.{ 1, 0 })));
        const p = try o.softmax(prior, 0);
        try mlx.check(mlx.mlx_array_eval(p));
        const values = mlx.mlx_array_data_float32(p).?[0..q.options.len];
        const result = try a.alloc(f64, values.len);
        for (values, result) |x, *y| y.* = x;
        probs.appendAssumeCapacity(result);
    }
    return probs.toOwnedSlice(a);
}

pub fn scoreHidden(a: Allocator, s: S, head_weights: *const model.Weights, head_config: HeadConfig, gelu: mlx.mlx_closure, enc: anytype, qs: anytype, hidden_states: A, lm_head_w: A, lm_head_s: A, lm_head_b: A, cfg: *const model.ModelConfig, hidden_size: c_int, adapter: ?AdapterHead) ![][]f64 {
    if (head_config.format == .lm_prior) return scoreLmPrior(a, s, enc, qs, hidden_states, lm_head_w, lm_head_s, lm_head_b, cfg, hidden_size, head_config.prior_scale, adapter);
    var o = Ops.init(a, s);
    defer o.deinit();
    const head = Head{ .weights = head_weights, .config = head_config, .ops = &o, .gelu = gelu };
    const h = try head.norm(try o.reshape(hidden_states, &.{ @intCast(enc.ids.len), hidden_size }), "hidden_norm");
    const memory = try head.linear(h, "memory_projection");
    const global = try o.rows(h, enc.ids.len - 1, enc.ids.len);
    const vectors = try a.alloc(A, qs.len);
    defer a.free(vectors);
    const lexical_options = try a.alloc(A, qs.len);
    defer a.free(lexical_options);
    const option_queries = try a.alloc(A, qs.len);
    defer a.free(option_queries);
    for (enc.questions, 0..) |q, i| {
        vectors[i] = try o.meanSpan(h, q.instruction);
        const contexts = try a.alloc(A, q.options.len);
        defer a.free(contexts);
        const lexical_rows = try a.alloc(A, q.options.len);
        defer a.free(lexical_rows);
        for (q.options, 0..) |span, j| {
            contexts[j] = try o.meanSpan(h, span);
            lexical_rows[j] = try o.reduce(mlx.mlx_mean_axis, try lexical(&o, enc.ids[span.start..span.end], lm_head_w, lm_head_s, lm_head_b, cfg, hidden_size, adapter), 0);
        }
        lexical_options[i] = try o.cat(lexical_rows, 0);
        option_queries[i] = try o.add(try o.add(try head.linear(try o.cat(contexts, 0), "option_context_projection"), try head.linear(lexical_options[i], "option_lexical_projection")), try head.linear(vectors[i], "option_question_projection"));
    }
    var routed = try o.cat(option_queries, 0);
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    for (0..head_config.routing_layers) |i| {
        const m = try head.norm(memory, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.memory_norm", .{i}));
        const q = try head.norm(routed, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.query_norm", .{i}));
        routed = try o.add(routed, try head.attention(q, m, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.attention", .{i})));
        const n = try head.norm(routed, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.feedforward_norm", .{i}));
        routed = try o.add(routed, try head.feedforward(n, try std.fmt.bufPrint(&b1, "evidence_layers.{d}.feedforward.0", .{i}), try std.fmt.bufPrint(&b2, "evidence_layers.{d}.feedforward.3", .{i})));
    }
    const base_fields = try head.linear(try o.cat(vectors, 0), "question_projection");
    const options = try a.alloc(A, qs.len);
    defer a.free(options);
    const summaries = try a.alloc(A, qs.len);
    defer a.free(summaries);
    var offset: usize = 0;
    for (qs, 0..) |q, i| {
        options[i] = try o.rows(routed, offset, offset + q.options.len);
        offset += q.options.len;
        const field = try o.transpose(try o.rows(base_fields, i, i + 1), &.{ 1, 0 });
        const dots = try o.binary(mlx.mlx_matmul, options[i], field);
        const w = try o.softmax(try o.binary(mlx.mlx_divide, dots, try o.scalar(dots, @sqrt(@as(f32, @floatFromInt(head_config.width))))), 0);
        summaries[i] = try o.reduce(mlx.mlx_sum_axis, try o.mul(w, options[i]), 0);
    }
    const types = try a.alloc(u32, qs.len);
    defer a.free(types);
    for (qs, types) |q, *t| t.* = @backingInt(q.t);
    const type_ids = try o.own(mlx.mlx_array_new_data(types.ptr, &[_]c_int{@intCast(types.len)}, 1, .uint32));
    const type_embeddings = try o.own(try dtrunk.take(try weight(head_weights, "type_embedding", ".weight"), type_ids, 0, o.s));
    var fields = try o.add(try o.add(try o.add(base_fields, try head.norm(try o.cat(summaries, 0), "option_summary_norm")), try head.linear(global, "global_projection")), type_embeddings);
    for (0..head_config.layers) |i| {
        const norm1 = try head.norm(fields, try std.fmt.bufPrint(&b1, "layers.{d}.norm1", .{i}));
        fields = try o.add(fields, try head.attention(norm1, norm1, try std.fmt.bufPrint(&b1, "layers.{d}.self_attn", .{i})));
        const norm2 = try head.norm(fields, try std.fmt.bufPrint(&b1, "layers.{d}.norm2", .{i}));
        fields = try o.add(fields, try head.attention(norm2, memory, try std.fmt.bufPrint(&b1, "layers.{d}.multihead_attn", .{i})));
        const norm3 = try head.norm(fields, try std.fmt.bufPrint(&b1, "layers.{d}.norm3", .{i}));
        fields = try o.add(fields, try head.feedforward(norm3, try std.fmt.bufPrint(&b1, "layers.{d}.linear1", .{i}), try std.fmt.bufPrint(&b2, "layers.{d}.linear2", .{i})));
    }
    fields = try head.norm(fields, "field_norm");
    const prior_weight = try weight(head_weights, "prior_logit_scale", "");
    const joint_weight = try weight(head_weights, "joint_logit_scale", "");
    const max_log = try o.scalar(prior_weight, @log(@as(f32, 100)));
    const prior_scale = try o.unary(mlx.mlx_exp, try o.binary(mlx.mlx_minimum, prior_weight, max_log));
    const joint_scale = try o.unary(mlx.mlx_exp, try o.binary(mlx.mlx_minimum, joint_weight, max_log));
    const gate = try o.unary(mlx.mlx_sigmoid, try weight(head_weights, "residual_gate", ""));
    var probs: std.ArrayList([]f64) = .empty;
    errdefer {
        for (probs.items) |p| a.free(p);
        probs.deinit(a);
    }
    try probs.ensureTotalCapacityPrecise(a, qs.len);
    for (qs, 0..) |q, i| {
        const anchor = try o.transpose(try o.normalize(try o.add(vectors[i], global)), &.{ 1, 0 });
        const prior = try o.mul(prior_scale, try o.binary(mlx.mlx_matmul, try o.normalize(lexical_options[i]), anchor));
        const opts = try head.norm(options[i], "option_norm");
        const field = try o.rows(fields, i, i + 1);
        var rf = mlx.mlx_array_new();
        mlx.check(mlx.mlx_broadcast_to(&rf, field, mlx.getShape(opts).ptr, mlx.getShape(opts).len, o.s)) catch |e| {
            free(rf);
            return e;
        };
        rf = try o.own(rf);
        const prod = try o.mul(rf, opts);
        const denom = try o.binary(mlx.mlx_maximum, try o.mul(try o.norm(rf), try o.norm(opts)), try o.scalar(opts, 1e-8));
        const cosine = try o.binary(mlx.mlx_divide, try o.reduce(mlx.mlx_sum_axis, prod, -1), denom);
        const diff = try o.unary(mlx.mlx_abs, try o.binary(mlx.mlx_subtract, rf, opts));
        const features = try o.cat(&.{ rf, opts, prod, diff }, -1);
        const residual = try head.feedforward(features, "residual_scorer.0", "residual_scorer.3");
        const logits = try o.add(prior, try o.mul(gate, try o.add(try o.mul(joint_scale, cosine), residual)));
        const p = try o.softmax(try o.own(try dtrunk.astype(logits, .float32, o.s)), 0);
        try mlx.check(mlx.mlx_array_eval(p));
        const values = mlx.mlx_array_data_float32(p).?[0..q.options.len];
        const result = try a.alloc(f64, values.len);
        for (values, result) |x, *y| y.* = x;
        probs.appendAssumeCapacity(result);
    }
    return probs.toOwnedSlice(a);
}

/// The SystemOne `answers` object: one typed answer per question, with confidence and probabilities.
pub fn appendAnswers(a: Allocator, out: *std.ArrayList(u8), qs: anytype, probabilities: []const []const f64) !void {
    try out.append(a, '{');
    for (qs, probabilities, 0..) |q, probs, qi| {
        if (qi != 0) try out.append(a, ',');
        try djson.wireString(a, out, q.id);
        try out.print(a, ":{{\"type\":\"{s}\",", .{@tagName(q.t)});
        if (q.t == .noul) {
            try out.print(a, "\"noul\":{d}}}", .{djson.roundProb(probs[0])});
            continue;
        }
        var best: usize = 0;
        for (probs, 0..) |p, i| if (p > probs[best] or (p == probs[best] and q.options[i].order < q.options[best].order)) {
            best = i;
        };
        if (q.t == .choice) {
            try out.appendSlice(a, "\"choice\":");
            try djson.wireString(a, out, q.options[best].id);
        } else {
            var score: f64 = 0;
            for (probs, 0..) |p, i| score += @as(f64, @floatFromInt(q.options[i].order)) * p;
            try out.print(a, "\"score\":{d},\"legend\":{{", .{djson.roundProb(score)});
            for (q.options, 0..) |o, i| {
                if (i != 0) try out.append(a, ',');
                try djson.wireString(a, out, o.id);
                try out.append(a, ':');
                try json(a, out, o.description, 0);
            }
            try out.append(a, '}');
        }
        try out.print(a, ",\"confidence\":{d},\"probabilities\":{{", .{djson.roundProb(probs[best])});
        for (0..q.options.len) |order| {
            for (q.options, 0..) |o, i| if (o.order == order) {
                if (order != 0) try out.append(a, ',');
                try djson.wireString(a, out, o.id);
                try out.print(a, ":{d}", .{djson.roundProb(probs[i])});
                break;
            };
        }
        try out.appendSlice(a, "}}");
    }
    try out.append(a, '}');
}

pub const LoadedHead = struct {
    weights: model.Weights,
    config: HeadConfig,
    gelu: mlx.mlx_closure,
    stream: *S,

    pub fn deinit(self: *LoadedHead, a: Allocator) void {
        if (self.config.format == .joint_schema) _ = mlx.mlx_closure_free(self.gelu);
        self.weights.deinit();
        a.destroy(self.stream);
    }
};

/// Load a joint-schema head (`joint_head_config.json` + `joint_head.safetensors`) and compile its GELU.
pub fn loadHead(io: std.Io, a: Allocator, dir: []const u8, hidden_size: u32, s: S) !LoadedHead {
    const cfg_path = try std.fmt.allocPrint(a, "{s}/joint_head_config.json", .{dir});
    defer a.free(cfg_path);
    // A relative --model path reaches here as given; the cwd open accepts both forms.
    const f = if (std.fs.path.isAbsolute(cfg_path)) try std.Io.Dir.openFileAbsolute(io, cfg_path, .{}) else try std.Io.Dir.cwd().openFile(io, cfg_path, .{});
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var reader = f.reader(io, &rb);
    const bytes = try reader.interface.allocRemaining(a, .limited(256 << 10));
    defer a.free(bytes);
    const RawHeadConfig = struct {
        hidden_size: c_int,
        width: ?c_int = null,
        routing_layers: ?usize = null,
        layers: ?usize = null,
        heads: ?c_int = null,
        feedforward: ?c_int = null,
        format: ?[]const u8 = null,
        prior_scale: ?f32 = null,
    };
    const parsed = try std.json.parseFromSlice(RawHeadConfig, a, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const config = HeadConfig{
        .hidden_size = parsed.value.hidden_size,
        .width = parsed.value.width orelse 0,
        .routing_layers = parsed.value.routing_layers orelse 0,
        .layers = parsed.value.layers orelse 0,
        .heads = parsed.value.heads orelse 0,
        .feedforward = parsed.value.feedforward orelse 0,
        .format = try parseHeadFormat(parsed.value.format),
        .prior_scale = parsed.value.prior_scale orelse 8.0,
    };
    // A hidden-size disagreement is an attach/geometry refusal (AdapterBaseMismatch at the host);
    // a malformed shape stays BadHeadConfig (a pack fault).
    if (config.hidden_size != hidden_size) return error.HeadGeometryMismatch;
    try config.validate(hidden_size);
    const stream_ptr = try a.create(S);
    errdefer a.destroy(stream_ptr);
    stream_ptr.* = s;
    if (config.format == .lm_prior) {
        // Parameter-free: the model's own lm_head is the option table, so there is no head file to load.
        return .{ .weights = model.Weights.init(a), .config = config, .gelu = .{}, .stream = stream_ptr };
    }
    const head_path = try std.fmt.allocPrint(a, "{s}/joint_head.safetensors", .{dir});
    defer a.free(head_path);
    var weights = try model.loadWeightsSingleFile(a, head_path);
    errdefer weights.deinit();
    try checkHead(&weights, config);
    var it = weights.map.valueIterator();
    while (it.next()) |w| {
        const cast = try dtrunk.astype(w.*, .bfloat16, s);
        free(w.*);
        w.* = cast;
    }
    const raw_gelu = mlx.mlx_closure_new_func_payload(&geluClosure, stream_ptr, null);
    defer _ = mlx.mlx_closure_free(raw_gelu);
    var gelu: mlx.mlx_closure = .{};
    errdefer _ = mlx.mlx_closure_free(gelu);
    try mlx.check(mlx.mlx_compile(&gelu, raw_gelu, true));
    return .{ .weights = weights, .config = config, .gelu = gelu, .stream = stream_ptr };
}

test "resolveMaxLength caps at the head/model window and validates request max_length" {
    try std.testing.expectEqual(@as(usize, 16384), try resolveMaxLength(0, null));
    try std.testing.expectEqual(@as(usize, 4096), try resolveMaxLength(4096, null));
    try std.testing.expectEqual(@as(usize, 4096), try resolveMaxLength(4096, .null));
    try std.testing.expectEqual(@as(usize, 123), try resolveMaxLength(4096, .{ .number_string = "123" }));
    try std.testing.expectEqual(@as(usize, 120), try resolveMaxLength(4096, .{ .integer = 120 }));
    try std.testing.expectError(error.BadMaxLength, resolveMaxLength(4096, .{ .number_string = "0" }));
    try std.testing.expectError(error.BadMaxLength, resolveMaxLength(4096, .{ .float = 1.5 }));
    try std.testing.expectError(error.BadMaxLength, resolveMaxLength(4096, .{ .number_string = "5000" }));
}

test "resolveMaxLengthBudget: a head budget is the ceiling, not the format default" {
    try std.testing.expectEqual(@as(usize, 8192), try resolveMaxLengthBudget(8192, null));
    try std.testing.expectEqual(@as(usize, 8192), try resolveMaxLengthBudget(8192, .null));
    try std.testing.expectEqual(@as(usize, 3000), try resolveMaxLengthBudget(8192, .{ .integer = 3000 }));
    try std.testing.expectEqual(@as(usize, 8192), try resolveMaxLengthBudget(8192, .{ .number_string = "8192" }));
    try std.testing.expectError(error.BadMaxLength, resolveMaxLengthBudget(8192, .{ .number_string = "8193" }));
    try std.testing.expectError(error.BadMaxLength, resolveMaxLengthBudget(8192, .{ .number_string = "0" }));
    try std.testing.expectError(error.BadMaxLength, resolveMaxLengthBudget(8192, .{ .float = 1.5 }));
}

test "appendAnswers: choice, score and noul frame their fields and sorted probabilities" {
    const a = std.testing.allocator;
    var choice_opts = [_]Option{
        .{ .id = @constCast("no"), .text = @constCast("{}"), .description = .null, .order = 0 },
        .{ .id = @constCast("yes"), .text = @constCast("{}"), .description = .null, .order = 1 },
    };
    var score_opts = [_]Option{
        .{ .id = @constCast("0"), .text = @constCast("{}"), .description = .{ .string = "low" }, .order = 0 },
        .{ .id = @constCast("1"), .text = @constCast("{}"), .description = .{ .string = "mid" }, .order = 1 },
        .{ .id = @constCast("2"), .text = @constCast("{}"), .description = .{ .string = "high" }, .order = 2 },
    };
    const qs = [_]Question{
        .{ .id = @constCast("refund"), .t = .choice, .instruction = @constCast("Refund?"), .options = &choice_opts },
        .{ .id = @constCast("urgency"), .t = .score, .instruction = @constCast("How urgent?"), .options = &score_opts },
        .{ .id = @constCast("valid"), .t = .noul, .instruction = @constCast("Valid?"), .options = &.{} },
    };
    const probs = [_][]const f64{ &.{ 0.2, 0.8 }, &.{ 0.1, 0.2, 0.7 }, &.{0.9} };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendAnswers(a, &out, &qs, &probs);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"choice\":\"yes\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"probabilities\":{\"no\":0.2,\"yes\":0.8}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"score\":1.6") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"legend\":{\"0\":\"low\",\"1\":\"mid\",\"2\":\"high\"}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"noul\":0.9") != null);
}

test "appendAnswers: score weights by option order, not sorted array index" {
    const a = std.testing.allocator;
    const ids = [_][]const u8{ "0", "1", "10", "2", "3", "4", "5", "6", "7", "8", "9" };
    const orders = [_]usize{ 0, 1, 10, 2, 3, 4, 5, 6, 7, 8, 9 };
    var opts: [11]Option = undefined;
    for (&opts, ids, orders) |*o, id, order| o.* = .{ .id = @constCast(id), .text = @constCast("{}"), .description = .null, .order = order };
    const qs = [_]Question{.{ .id = @constCast("q"), .t = .score, .instruction = @constCast("Score?"), .options = &opts }};
    var probs: [11]f64 = @splat(0);
    probs[2] = 1.0;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendAnswers(a, &out, &qs, &.{&probs});
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"score\":10") != null);
}

test "Questions.init sorts choice options by id and keeps the criteria order" {
    const a = std.testing.allocator;
    const doc = try std.json.parseFromSlice(std.json.Value, a, "{\"q\":{\"type\":\"choice\",\"criteria\":{\"z\":\"Z\",\"a\":\"A\"}}}", .{});
    defer doc.deinit();
    var qs = try Questions.init(a, doc.value, 8);
    defer qs.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), qs.qs.len);
    const opts = qs.qs[0].options;
    try std.testing.expectEqualStrings("a", opts[0].id);
    try std.testing.expectEqualStrings("z", opts[1].id);
    try std.testing.expectEqual(@as(usize, 1), opts[0].order);
    try std.testing.expectEqual(@as(usize, 0), opts[1].order);
}

test "decision parse: a body carries state and questions, unknown fields ignored" {
    const a = std.testing.allocator;
    const parsed = try parse(a, "{\"model\":\"m\",\"state\":{\"x\":1},\"questions\":{\"q\":{\"type\":\"noul\"}},\"extra\":true}");
    defer parsed.deinit();
    try std.testing.expect(parsed.value.state == .object);
    try std.testing.expect(parsed.value.questions == .object);
}

test "decision parse: shared JSON guards reject deep nesting and preserve large numbers and lone surrogates" {
    const a = std.testing.allocator;
    var deep: std.ArrayList(u8) = .empty;
    defer deep.deinit(a);
    try deep.appendSlice(a, "{\"state\":");
    for (0..513) |_| try deep.append(a, '[');
    try deep.append(a, '0');
    for (0..513) |_| try deep.append(a, ']');
    try deep.append(a, '}');
    try std.testing.expectError(error.NestingTooDeep, parse(a, deep.items));
    const parsed = try parse(a, "{\"model\":\"\\ud800\",\"state\":{\"x\":12345678901234567890},\"questions\":{\"q\":{\"type\":\"noul\"}}}");
    defer parsed.deinit();
    try std.testing.expect(parsed.value.state.object.get("x").? == .number_string);
}

test "checkPromptFlavor: joint_schema, clef alias and absent are accepted, any other flavor is refused" {
    try checkPromptFlavor(null);
    try checkPromptFlavor("joint_schema");
    try checkPromptFlavor("clef");
    try std.testing.expectError(error.UnknownDecisionPrompt, checkPromptFlavor("other"));
}

test "loadHead refuses a joint_schema config without layers" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "joint_head_config.json", .data = "{\"hidden_size\":2560,\"width\":1024,\"heads\":8,\"feedforward\":4096}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expectError(error.BadHeadConfig, loadHead(std.testing.io, std.testing.allocator, dir, 2560, s));
}

test "loadHead refuses a head whose hidden_size does not match the trunk" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "joint_head_config.json", .data = "{\"hidden_size\":2560,\"width\":1024,\"heads\":8,\"feedforward\":4096,\"layers\":1}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expectError(error.HeadGeometryMismatch, loadHead(std.testing.io, std.testing.allocator, dir, 2048, s));
}

test "adapter head delta applies the adapter scale" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops.init(a, s);
    defer o.deinit();
    var atv = [_]f32{ 1, 2 };
    const at = mlx.mlx_array_new_data(&atv, &[_]c_int{ 2, 1 }, 2, .float32);
    defer free(at);
    var btv = [_]f32{ 3, 4 };
    const bt = mlx.mlx_array_new_data(&btv, &[_]c_int{ 1, 2 }, 2, .float32);
    defer free(bt);
    const ids = [_]u32{ 0, 1 };
    const d1 = try adapterHeadDelta(&o, &ids, .{ .at = at, .bt = bt, .scale = 1.0 });
    const d2 = try adapterHeadDelta(&o, &ids, .{ .at = at, .bt = bt, .scale = 2.0 });
    try mlx.check(mlx.mlx_array_eval(d1));
    try mlx.check(mlx.mlx_array_eval(d2));
    const p1 = mlx.mlx_array_data_float32(d1) orelse return error.NoData;
    const p2 = mlx.mlx_array_data_float32(d2) orelse return error.NoData;
    for (0..4) |i| try std.testing.expectApproxEqAbs(2.0 * p1[i], p2[i], 1e-5);
}

test "headStampKey hashes content across same-stamp rewrites" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "joint_head_config.json", .data = "{\"a\":1}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "joint_head.safetensors", .data = "abcd" });
    const first = headStampKey(io, dir);
    const st = try tmp.dir.statFile(io, "joint_head_config.json", .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "joint_head_config.json", .data = "{\"a\":2}" });
    const f = try tmp.dir.openFile(io, "joint_head_config.json", .{ .mode = .read_write });
    defer f.close(io);
    try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = st.mtime.nanoseconds } } });
    try std.testing.expect(first != headStampKey(io, dir));
}

test "lm_prior head format parses and validates without joint-schema layout fields" {
    try std.testing.expectEqual(HeadFormat.lm_prior, try parseHeadFormat("lm_prior"));
    try std.testing.expectEqual(HeadFormat.joint_schema, try parseHeadFormat("joint_schema"));
    try std.testing.expectEqual(HeadFormat.joint_schema, try parseHeadFormat("clef_joint"));
    const cfg = HeadConfig{ .hidden_size = 2560, .format = .lm_prior, .prior_scale = 8.0 };
    try cfg.validate(2560);
    try std.testing.expectError(error.BadHeadConfig, cfg.validate(2048));
    try std.testing.expectError(error.UnknownDecisionHeadFormat, parseHeadFormat("mystery"));
}
