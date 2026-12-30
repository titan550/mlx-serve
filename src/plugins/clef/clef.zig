//! Cloudflare Clef joint schema decisions, matching the mlx-community MLX packs.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const djson = @import("../../sdk/decision/json.zig");
const dtrunk = @import("../../sdk/decision/trunk.zig");
const dhead = @import("../../sdk/decision/head.zig");
const model = @import("../../sdk/config/model.zig");
const tokenizer = @import("../../sdk/tokenizer/tokenizer.zig");
const transformer = @import("../../engines/mlx/transformer.zig");
const plugin_config = @import("../../engines/mlx/plugin/config.zig");
const plugin_driver = @import("../../engines/mlx/plugin/driver.zig");
// Use the registered table so Clef doesn't compile a second copy of the trunk.
const qwen3_5_meta = @import("../qwen3_5/config.zig").plugin;
const qwen3_5_table = @import("../../sdk/plugin.zig").externEntries(&.{qwen3_5_meta})[0].model.?;
const cache_mod = @import("../../engines/mlx/kv/cache.zig");
const entry_mod = @import("../../engines/mlx/ssm/entry.zig");
const history = @import("../qwen4_exp/qsa/history.zig");
const params = @import("../../sdk/quant/params.zig");
const chat = @import("../../host/chat/chat.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const mrope = @import("../../sdk/vision/mrope.zig");
const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const free = dtrunk.free;
const V = std.json.Value;
const Allocator = std.mem.Allocator;

// The Clef and Clef-Flash joint heads were trained at 16k despite the backbone's longer context.
pub const MAX_LENGTH = 16384;
const MAX_OPTIONS = 255;
const MAX_RENDER_BYTES = 1 << 20;
const system_prompt = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
const prefix = "<|im_start|>system\n" ++ system_prompt ++ "<|im_end|>\n<|im_start|>user\nSTATE:\n";
const suffix = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";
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
    if (out.items.len > MAX_RENDER_BYTES) return error.ClefRenderTooLarge;
}

fn render(a: Allocator, value: V) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (value == .string) try out.appendSlice(a, value.string) else try json(a, &out, value, 0);
    if (out.items.len > MAX_RENDER_BYTES) return error.ClefRenderTooLarge;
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
        if (v != .object or v.object.count() == 0) return error.ClefNoQuestions;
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
            if (size > MAX_RENDER_BYTES) return error.ClefRenderTooLarge;
            try qs.append(a, q);
        }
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
    if (v != .object or id.len == 0 or !std.unicode.utf8ValidateSlice(id)) return error.ClefBadQuestion;
    const tv = v.object.get("type") orelse return error.ClefBadType;
    if (tv != .string) return error.ClefBadType;
    const t = std.meta.stringToEnum(QType, tv.string) orelse return error.ClefBadType;
    const criteria = v.object.get("criteria") orelse .null;
    switch (t) {
        .noul => if (criteria != .null and criteria != .object) {
            return error.ClefNoulCriteria;
        },
        .choice => if (criteria != .object or criteria.object.count() == 0 or criteria.object.count() > MAX_OPTIONS) {
            return error.ClefChoiceCriteria;
        },
        .score => if (criteria != .array or criteria.array.items.len == 0 or criteria.array.items.len > MAX_OPTIONS) {
            return error.ClefScoreCriteria;
        },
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
        },
        .score => for (criteria.array.items, 0..) |desc, i| {
            var buf: [32]u8 = undefined;
            opts.appendAssumeCapacity(try makeOption(a, try std.fmt.bufPrint(&buf, "{d}", .{i}), desc, i));
        },
    }
    return .{ .id = id, .t = t, .instruction = instr, .options = try opts.toOwnedSlice(a) };
}

const Span = dhead.Span;
const EncodedQuestion = dhead.EncodedQuestion;
const Encoded = dhead.Encoded;

fn tokens(a: Allocator, tok: *const tokenizer.Tokenizer, out: *std.ArrayList(u32), text: []const u8) !void {
    const ids = try tok.encode(a, text);
    defer a.free(ids);
    try out.appendSlice(a, ids);
}

fn encode(a: Allocator, tok: *const tokenizer.Tokenizer, state: V, qs: []const Question, media_ids: []const u32, max_length: usize, truncate: bool) !Encoded {
    // Text-only prompts are the SDK's prompt builder: one format for clef and a text trunk.
    if (media_ids.len == 0) return dhead.buildPrompt(a, tok, state, qs, max_length, truncate);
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
        if (instruction.start == instruction.end) return error.ClefBadQuestion;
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
    try ids.appendSlice(a, media_ids);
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
        log.warn("[clef] truncated state tokens kept={d} total={d} input limit={d}\n", .{ kept, state_ids.len, max_length });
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
    const owned_q = try questions.toOwnedSlice(a);
    errdefer {
        for (owned_q) |q| a.free(q.options);
        a.free(owned_q);
    }
    return .{ .ids = try ids.toOwnedSlice(a), .questions = owned_q, .truncated_tokens = state_ids.len - kept };
}


// Keep temporary array handles for one head evaluation; the backbone's caches have already been released.


pub const Engine = struct {
    allocator: Allocator,
    stream: S,
    config: model.ModelConfig,
    weights: model.Weights,
    head_weights: model.Weights,
    head_config: dhead.HeadConfig,
    xfm: transformer.Transformer,
    tok: tokenizer.Tokenizer,
    vision: ?qwen_vision.QwenVision = null,
    gelu: mlx.mlx_closure,

    pub fn load(io: std.Io, a: Allocator, dir: []const u8, s: S) !*Engine {
        const self = try a.create(Engine);
        errdefer a.destroy(self);
        self.allocator = a;
        self.stream = s;
        // The legacy parse alone: Clef's marker keeps the registry's claim off the pack, so the trunk is bound here.
        self.config = try model.parseConfigLegacy(io, a, dir);
        errdefer self.config.deinit(a);
        if (!std.mem.startsWith(u8, self.config.model_type, "qwen3_5") or self.config.isMoe() or self.config.hadamard_block != 0) return error.ClefUnsupportedBase;
        const cfg_path = try std.fmt.allocPrint(a, "{s}/joint_head_config.json", .{dir});
        defer a.free(cfg_path);
        const f = try std.Io.Dir.openFileAbsolute(io, cfg_path, .{});
        defer f.close(io);
        var rb: [4096]u8 = undefined;
        var reader = f.reader(io, &rb);
        const bytes = try reader.interface.allocRemaining(a, .limited(65536));
        defer a.free(bytes);
        const parsed = try std.json.parseFromSlice(dhead.HeadConfig, a, bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        self.head_config = parsed.value;
        // The parameter-free format belongs to a text trunk; a clef pack must ship the joint layout.
        if (std.mem.eql(u8, self.config.model_type, "clef") and self.head_config.format != .joint_schema) return error.ClefBadHeadConfig;
        try self.head_config.validate(self.config.hidden_size);
        const head_path = try std.fmt.allocPrint(a, "{s}/joint_head.safetensors", .{dir});
        defer a.free(head_path);
        self.head_weights = try model.loadWeightsSingleFile(a, head_path);
        errdefer self.head_weights.deinit();
        try dhead.checkHead(&self.head_weights, self.head_config);
        var it = self.head_weights.map.valueIterator();
        while (it.next()) |w| {
            const cast = try dtrunk.astype(w.*, .bfloat16, s);
            free(w.*);
            w.* = cast;
        }
        self.tok = try tokenizer.loadTokenizer(io, a, dir);
        errdefer self.tok.deinit();
        if (self.tok.definedVocabSize() > self.config.vocab_size) return error.ClefVocabMismatch;
        self.config.plugin = try plugin_config.bindTable(io, a, dir, qwen3_5_table) orelse return error.ClefUnsupportedBase;
        // The vision tower's tensors (the plugin never reads them).
        self.weights = model.Weights.init(a);
        errdefer self.weights.deinit();
        self.xfm = try plugin_driver.loadWith(io, a, &self.config, dir, mlx.gpuStream(), &self.weights);
        errdefer self.xfm.deinit();
        const raw_gelu = mlx.mlx_closure_new_func_payload(&dhead.geluClosure, &self.stream, null);
        defer _ = mlx.mlx_closure_free(raw_gelu);
        self.gelu = .{};
        errdefer _ = mlx.mlx_closure_free(self.gelu);
        try mlx.check(mlx.mlx_compile(&self.gelu, raw_gelu, true));
        self.vision = if (self.config.qwen_vision and qwen_vision.resolveVisionPrefix(&self.weights) != null)
            try qwen_vision.QwenVision.init(a, .of(&self.config), &self.weights)
        else
            null;
        return self;
    }

    pub fn deinit(self: *Engine) void {
        _ = mlx.mlx_closure_free(self.gelu);
        if (self.vision) |*v| v.deinit();
        self.xfm.deinit();
        self.weights.deinit();
        self.head_weights.deinit();
        self.tok.deinit();
        self.config.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    pub fn parseQuestions(_: *const Engine, a: Allocator, questions: V, max_questions: usize) !Questions {
        return Questions.init(a, questions, max_questions);
    }

    fn imagePreproc(self: *const Engine) chat.VisionPreproc {
        var vp = @import("../../host/http/server.zig").visionPreprocFromConfig(&self.config);
        vp.composite_alpha = false;
        return vp;
    }

    pub fn prepareImages(self: *const Engine, a: Allocator, request: V) ![]chat.ImageData {
        for ([_][]const u8{ "videos", "media_kwargs" }) |key| if (request.object.get(key)) |v| {
            if (truthy(v)) return if (std.mem.eql(u8, key, "videos")) error.ClefVideosUnsupported else error.ClefMediaOptionsUnsupported;
        };
        const value = request.object.get("images") orelse return a.alloc(chat.ImageData, 0);
        if (value == .null) return a.alloc(chat.ImageData, 0);
        if (value != .array or value.array.items.len > 16) return error.ClefBadImages;
        if (value.array.items.len != 0 and self.vision == null) return error.ClefNoVision;
        var images: std.ArrayList(chat.ImageData) = .empty;
        errdefer {
            for (images.items) |im| a.free(im.pixels);
            images.deinit(a);
        }
        try images.ensureTotalCapacityPrecise(a, value.array.items.len);
        const server = @import("../../host/http/server.zig");
        const vp = self.imagePreproc();
        for (value.array.items) |item| {
            if (item != .string or item.string.len == 0) return error.ClefBadImages;
            const image = if (std.mem.startsWith(u8, item.string, "data:"))
                server.parseImageUrlContent(a, item.string, vp) orelse return error.ClefBadImages
            else blk: {
                if (std.mem.startsWith(u8, item.string, "http:") or std.mem.startsWith(u8, item.string, "https:")) return error.ClefImageUrlUnsupported;
                const decoder = std.base64.standard.Decoder;
                const bytes = try a.alloc(u8, decoder.calcSizeForSlice(item.string) catch return error.ClefBadImages);
                defer a.free(bytes);
                decoder.decode(bytes, item.string) catch return error.ClefBadImages;
                break :blk server.decodeImageToPixels(a, bytes, vp) orelse return error.ClefBadImages;
            };
            images.appendAssumeCapacity(image);
        }
        return images.toOwnedSlice(a);
    }

    fn mediaTokens(self: *const Engine, a: Allocator, images: []const chat.ImageData, max_length: usize) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        const c = self.config;
        for (images) |im| {
            const n = @as(usize, im.grid_h) * im.grid_w / (@as(usize, c.qv_merge) * c.qv_merge);
            if (n == 0 or out.items.len + n + 2 > max_length) return error.TooManyInputTokens;
            try out.append(a, c.vision_start_token_id);
            try out.appendNTimes(a, c.image_token_id, n);
            try out.append(a, c.vision_end_token_id);
        }
        if (images.len != 0) try tokens(a, &self.tok, &out, "\n");
        return out.toOwnedSlice(a);
    }

    fn hidden(self: *Engine, a: Allocator, ids: []const u32, images: []const chat.ImageData) !A {
        var media_ops = dhead.Ops.init(a, self.stream);
        defer media_ops.deinit();
        const grids = try a.alloc(mrope.ImageGrid, images.len);
        defer a.free(grids);
        const embeddings = try a.alloc(A, images.len);
        defer a.free(embeddings);
        for (images, 0..) |im, i| {
            const tower = if (self.vision) |*v| v else return error.ClefNoVision;
            const shape = [_]c_int{ @intCast(im.grid_h * im.grid_w), @intCast(3 * self.config.qv_temporal_patch * self.config.qv_patch * self.config.qv_patch) };
            const pixels = try media_ops.own(mlx.mlx_array_new_data(im.pixels.ptr, &shape, 2, .float32));
            embeddings[i] = try media_ops.own(try tower.forward(pixels, im.grid_h, im.grid_w));
            grids[i] = .{ .t = 1, .h = im.grid_h, .w = im.grid_w };
        }
        const positions = try a.alloc(i32, 3 * ids.len);
        defer a.free(positions);
        var delta: i32 = 0;
        {
            var ri = try mrope.getRopeIndex(a, ids, grids, &.{}, self.config.image_token_id, self.config.video_token_id, self.config.vision_start_token_id, self.config.qv_merge);
            defer ri.deinit();
            for (0..3) |axis| @memcpy(positions[axis * ids.len ..][0..ids.len], ri.pos[axis]);
            delta = ri.delta;
        }
        var cache = try cache_mod.KVCache.init(a, self.config.num_hidden_layers);
        defer cache.deinit();
        const entries = try a.alloc(entry_mod.SSMCacheEntry, self.config.num_hidden_layers);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer {
            for (entries) |*e| {
                free(e.conv_state);
                free(e.ssm_state);
                history.ssmFreeQsaState(e);
            }
            a.free(entries);
        }
        var offset: usize = 0;
        var ctx = self.xfm.defaultCtx();
        ctx.cache = &cache;
        ctx.ssm_entries = entries;
        ctx.moe_seq_offset = &offset;
        ctx.capture_hidden = null;
        ctx.skip_lm_head = true;
        ctx.mrope_pos = positions;
        ctx.mrope_total = ids.len;
        ctx.mrope_delta = delta;
        if (images.len != 0) {
            ctx.vision_embeddings = try media_ops.cat(embeddings, 1);
        }
        const input = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .uint32);
        defer free(input);
        const output = try self.xfm.forwardWith(&ctx, input);
        errdefer free(output);
        try mlx.check(mlx.mlx_array_eval(output));
        return output;
    }

    fn score(self: *Engine, a: Allocator, enc: *const Encoded, qs: []const Question, images: []const chat.ImageData) ![][]f64 {
        const hidden_states = try self.hidden(a, enc.ids, images);
        defer free(hidden_states);
        return self.scoreHidden(a, enc, qs, hidden_states);
    }

    fn scoreHidden(self: *Engine, a: Allocator, enc: *const Encoded, qs: []const Question, hidden_states: A) ![][]f64 {
        return dhead.scoreHidden(a, self.stream, &self.head_weights, self.head_config, self.gelu, enc, qs, hidden_states, self.xfm.lm_head_w, self.xfm.lm_head_s, self.xfm.lm_head_b, &self.config, @intCast(self.config.hidden_size), null);
    }

    pub fn predict(self: *Engine, a: Allocator, model_id: []const u8, state: V, questions: *const Questions, max_length: usize, truncate: bool, images: []const chat.ImageData) ![]u8 {
        const media_ids = try self.mediaTokens(a, images, max_length);
        defer a.free(media_ids);
        var enc = try encode(a, &self.tok, state, questions.qs, media_ids, max_length, truncate);
        defer enc.deinit(a);
        const probs = try self.score(a, &enc, questions.qs, images);
        defer {
            for (probs) |p| a.free(p);
            a.free(probs);
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "{\"model\":");
        try djson.wireString(a, &out, model_id);
        try out.appendSlice(a, ",\"answers\":");
        try dhead.appendAnswers(a, &out, questions.qs, probs);
        try out.print(a, ",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0", .{enc.ids.len});
        if (enc.truncated_tokens != 0) try out.print(a, ",\"truncated_tokens\":{d}", .{enc.truncated_tokens});
        try out.appendSlice(a, "}}");
        return out.toOwnedSlice(a);
    }
};

pub fn errorMessage(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.ClefNoQuestions => "questions must be a non-empty object",
        error.ClefBadQuestion => "each question must have a non-empty id and instruction",
        error.ClefBadType => "question type must be noul, choice, or score",
        error.ClefNoulCriteria => "noul criteria must be an object",
        error.ClefChoiceCriteria => "choice criteria must be an object with 1 to 255 options",
        error.ClefScoreCriteria => "score criteria must be an array with 1 to 255 levels",
        error.ClefRenderTooLarge => "rendered state or schema exceeds 1 MiB",
        error.ClefBadImages => "images must contain up to 16 valid base64 images or image data URLs",
        error.ClefNoVision => "this Clef checkpoint has no vision tower",
        error.ClefVideosUnsupported => "videos are not supported by the Clef HTTP API",
        error.ClefMediaOptionsUnsupported => "media_kwargs is not supported; images use the checkpoint's preprocessing settings",
        error.ClefImageUrlUnsupported => "remote image URLs are not supported; send a base64 image or data URL",
        else => null,
    };
}

test "clef: rendering, option ordering and confidence follow the joint schema contract" {
    const a = std.testing.allocator;
    const p = try djson.parseRequestJson(a, "{\"q\":{\"type\":\"choice\",\"criteria\":{\"z\":null,\"a\":{\"z\":2,\"a\":\"é\"}}},\"s\":{\"type\":\"score\",\"criteria\":[\"low\",\"high\"]}}");
    defer p.deinit();
    var qs = try Questions.init(a, p.value, 64);
    defer qs.deinit(a);
    try std.testing.expectEqualStrings("q", qs.qs[0].instruction);
    try std.testing.expectEqualStrings("{\"description\":{\"a\":\"é\",\"z\":2},\"option_id\":\"a\"}", qs.qs[0].options[0].text);
    try std.testing.expectEqualStrings("{\"option_id\":\"z\"}", qs.qs[0].options[1].text);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try dhead.appendAnswers(a, &out, qs.qs, &.{ &.{ 0.5, 0.5 }, &.{ 0.25, 0.75 } });
    const answer = try std.json.parseFromSlice(V, a, out.items, .{});
    defer answer.deinit();
    const q = answer.value.object.get("q").?.object;
    try std.testing.expectEqualStrings("z", q.get("choice").?.string);
    try std.testing.expectEqual(@as(f64, 0.5), q.get("confidence").?.float);
    const s = answer.value.object.get("s").?.object;
    try std.testing.expectEqual(@as(f64, 0.75), s.get("score").?.float);
    try std.testing.expectEqual(@as(f64, 0.75), s.get("confidence").?.float);
}

test "clef: reject malformed schemas before inference" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "{\"q\":{\"type\":\"choice\",\"criteria\":[]}}", "{\"q\":{\"type\":\"score\",\"criteria\":{}}}", "{\"q\":{\"type\":\"noul\",\"criteria\":2}}", "{\"q\":null}", "{}" }) |body| {
        const p = try djson.parseRequestJson(a, body);
        defer p.deinit();
        if (Questions.init(a, p.value, 64)) |result| {
            var qs = result;
            qs.deinit(a);
            return error.ExpectedInvalidSchema;
        } else |err| try std.testing.expect(errorMessage(err) != null);
    }
}

fn checkSchemaAllocation(a: Allocator) !void {
    const parsed = try djson.parseRequestJson(a, "{\"q\":{\"type\":\"choice\",\"criteria\":{\"a\":null,\"b\":\"second\"}},\"s\":{\"type\":\"score\",\"criteria\":[\"low\",\"high\"]}}");
    defer parsed.deinit();
    var qs = try Questions.init(a, parsed.value, 64);
    defer qs.deinit(a);
    var answer: std.ArrayList(u8) = .empty;
    defer answer.deinit(a);
    try dhead.appendAnswers(a, &answer, qs.qs, &.{ &.{ 0.25, 0.75 }, &.{ 0.75, 0.25 } });
}

test "clef: schema allocation failures release partial questions and answers" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkSchemaAllocation, .{});
}

test "clef: reject incompatible head geometry before allocating the model" {
    const valid = dhead.HeadConfig{ .hidden_size = 4096, .width = 1024, .routing_layers = 2, .layers = 4, .heads = 16, .feedforward = 4096 };
    try valid.validate(4096);
    try std.testing.expectError(error.BadHeadConfig, valid.validate(5120));
    for ([_]c_int{ 0, -1, 3, 2048 }) |heads| {
        var invalid = valid;
        invalid.heads = heads;
        try std.testing.expectError(error.BadHeadConfig, invalid.validate(4096));
    }
}

test "clef: live joint head agrees with the published MLX loader" {
    const dir = std.mem.span(std.c.getenv("CLEF_TEST_MODEL") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const fixture = @import("http_test.zig");
    const engine = try Engine.load(io, a, dir, mlx.gpuStream());
    defer engine.deinit();
    const body = try fixture.readFile(io, "tests/fixtures/clef/request.json");
    defer a.free(body);
    const p = try djson.parseRequestJson(a, body);
    defer p.deinit();
    var qs = try Questions.init(a, p.value.object.get("questions").?, 64);
    defer qs.deinit(a);
    var enc = try encode(a, &engine.tok, p.value.object.get("state").?, qs.qs, &.{}, MAX_LENGTH, true);
    defer enc.deinit(a);
    var empty = try encode(a, &engine.tok, .{ .string = "" }, qs.qs, &.{}, MAX_LENGTH, true);
    defer empty.deinit(a);
    var truncated = try encode(a, &engine.tok, p.value.object.get("state").?, qs.qs, &.{}, empty.ids.len, true);
    defer truncated.deinit(a);
    try std.testing.expectEqualSlices(u32, empty.ids, truncated.ids);
    try std.testing.expectError(error.TooManyInputTokens, encode(a, &engine.tok, p.value.object.get("state").?, qs.qs, &.{}, enc.ids.len - 1, false));
    try std.testing.expectError(error.TooManyInputTokens, encode(a, &engine.tok, .{ .string = "" }, qs.qs, &.{}, empty.ids.len - 1, true));
    try std.testing.expectError(error.TooManyInputTokens, encode(a, &engine.tok, .{ .string = "" }, qs.qs, &.{}, 1, true));

    if (std.c.getenv("CLEF_TEST_REFERENCE")) |raw_path| {
        var reference = try model.loadWeightsSingleFile(a, std.mem.span(raw_path));
        defer reference.deinit();
        const ref_ids = try dtrunk.astype(reference.get("ids").?, .uint32, engine.stream);
        defer free(ref_ids);
        try mlx.check(mlx.mlx_array_eval(ref_ids));
        try std.testing.expectEqual(enc.ids.len, @as(usize, @intCast(mlx.getShape(ref_ids)[0])));
        try std.testing.expectEqualSlices(u32, mlx.mlx_array_data_uint32(ref_ids).?[0..enc.ids.len], enc.ids);
        const scores = try engine.scoreHidden(a, &enc, qs.qs, reference.get("hidden").?);
        defer {
            for (scores) |v| a.free(v);
            a.free(scores);
        }
        for (scores, 0..) |values, i| {
            var key: [32]u8 = undefined;
            const expected = reference.get(try std.fmt.bufPrint(&key, "prob_{d}", .{i})).?;
            try mlx.check(mlx.mlx_array_eval(expected));
            for (values, mlx.mlx_array_data_float32(expected).?[0..values.len]) |actual, wanted| {
                try std.testing.expectApproxEqAbs(@as(f64, wanted), actual, 0.001);
            }
        }
    }
    const oracle_bytes = try fixture.readFile(io, fixture.oraclePath());
    defer a.free(oracle_bytes);
    const oracle = try std.json.parseFromSlice(V, a, oracle_bytes, .{});
    defer oracle.deinit();
    const expected = oracle.value.object.get(std.fs.path.basename(dir)) orelse return error.MissingReference;
    const response = try engine.predict(a, "clef", p.value.object.get("state").?, &qs, MAX_LENGTH, true, &.{});
    defer a.free(response);
    const result = try std.json.parseFromSlice(V, a, response, .{});
    defer result.deinit();
    try fixture.compare(expected.object.get("text").?.object.get("answers").?, result.value.object.get("answers").?);
    try fixture.compare(expected.object.get("text").?.object.get("usage").?, result.value.object.get("usage").?);

    const bytes = try fixture.readFile(io, "tests/fixtures/robot.png");
    defer a.free(bytes);
    const image = @import("../../host/http/server.zig").decodeImageToPixels(a, bytes, engine.imagePreproc()) orelse return error.BadImage;
    defer a.free(image.pixels);
    const request = try fixture.readFile(io, "tests/fixtures/clef/image-request.json");
    defer a.free(request);
    const image_req = try djson.parseRequestJson(a, request);
    defer image_req.deinit();
    var image_qs = try Questions.init(a, image_req.value.object.get("questions").?, 64);
    defer image_qs.deinit(a);
    const image_response = try engine.predict(a, "clef", image_req.value.object.get("state").?, &image_qs, MAX_LENGTH, true, &.{image});
    defer a.free(image_response);
    const image_result = try std.json.parseFromSlice(V, a, image_response, .{});
    defer image_result.deinit();
    if (std.c.getenv("CLEF_TEST_VISION_REFERENCE")) |raw_path| {
        var reference = try model.loadWeightsSingleFile(a, std.mem.span(raw_path));
        defer reference.deinit();
        const ref_pixels = reference.get("pixels").?;
        try mlx.check(mlx.mlx_array_eval(ref_pixels));
        const actual_pixels = @as([*]const f32, @ptrCast(@alignCast(image.pixels.ptr)))[0 .. image.pixels.len / @sizeOf(f32)];
        try std.testing.expectEqual(mlx.mlx_array_size(ref_pixels), actual_pixels.len);
        var pixel_error: f32 = 0;
        for (actual_pixels, mlx.mlx_array_data_float32(ref_pixels).?[0..actual_pixels.len]) |x, y| pixel_error = @max(pixel_error, @abs(x - y));
        try std.testing.expect(pixel_error < 0.000001);
    }
    try fixture.compare(expected.object.get("image").?.object.get("answers").?, image_result.value.object.get("answers").?);
    try fixture.compare(expected.object.get("image").?.object.get("usage").?, image_result.value.object.get("usage").?);
}

// Bar: Clef's hidden rows bit-equal to the legacy trunk's, recorded in `fixtures/trunk.tape`.
test "clef: the served qwen3_5 trunk's hidden rows are bit-equal to the engine's own trunk" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const tape_mod = @import("../../engines/mlx/plugin/tape.zig");
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fx = try @import("plugin.zig").conformanceFixture(arena.allocator());
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const eng = try Engine.load(io, a, dir, s);
    defer eng.deinit();
    const ids = [_]u32{ 116, 104, 101, 32, 111, 114, 100, 101, 114, 10, 83, 58, 32, 120, 97, 98 };
    const h = try eng.hidden(a, &ids, &.{});
    defer free(h);
    var tape = try tape_mod.Tape.player(@embedFile("fixtures/trunk.tape"));
    try tape.expectNext(h, false);
    try tape.expectDone();
}
