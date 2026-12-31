//! GenJob runners; handleGen

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const scheduler_mod = @import("../gpu_thread/requests.zig");
const model_registry_mod = @import("../registry/registry.zig");
const media_mod = @import("gen.zig");
const sse_mod = @import("sse.zig");
const plugin_http = @import("plugin/http.zig");
const PluginEngine = @import("plugin/engine.zig").Engine;
const http_server = @import("../http/server.zig");
const decision_trunk = @import("../decision_trunk.zig");
const formats = @import("../../sdk/decision/formats.zig");
const djson = @import("../../sdk/decision/json.zig");
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;
const Scheduler = @import("../gpu_thread/scheduler.zig").Scheduler;
const mlx_engine = @import("../engines/mlx.zig");
const mlx = @import("../../mlx/ffi.zig");
const lora = @import("../../sdk/weights/lora.zig");

const conn_mod = @import("../http/conn.zig");
const Conn = conn_mod.Conn;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const sendWrongModel = @import("../http/errors.zig").sendWrongModel;

/// Media-generation job payload. Carries the connection + body + resolved
/// model into the inference thread, where `genJobRun` runs the actual
/// generation (mlx + SSE writes) on the GPU-stream-owning thread.
const GenJob = struct {
    allocator: std.mem.Allocator,
    conn: *Conn,
    body: []const u8,
    lm: *model_registry_mod.LoadedModel,
    route: media_mod.GenRoute,
};

/// Inference-thread entry point for a gen job. Dispatches on the engine slot
/// and writes the full HTTP/SSE response to the (parked) connection.
fn genJobRun(ctx: *anyopaque) void {
    const job: *GenJob = @ptrCast(@alignCast(ctx));
    if (job.route == .decisions) return genJobRunMany(&.{ctx});
    const p = job.lm.media_plugin orelse return;
    plugin_http.handle(job.allocator, job.conn, job.body, p, job.route, job.lm.id) catch |err| {
        if (err == error.OutOfMemory) {
            if (job.conn.sse_headers_sent) {
                sse_mod.sendTypedError(job.conn, "out_of_memory", "out of memory");
            } else {
                media_mod.sendTypedError(job.conn, 503, "out_of_memory", "out of memory") catch {};
            }
        }
        log.warn("[gen] {s} job failed: {s}\n", .{ @tagName(job.route), @errorName(err) });
    };
}

/// Inference-thread entry point for decision jobs queued back to back for one
/// model (`GenRequest.merge`): they are answered in one pass.
fn genJobRunMany(ctxs: []const *anyopaque) void {
    const first: *GenJob = @ptrCast(@alignCast(ctxs[0]));
    const p = first.lm.media_plugin orelse return;
    var queued: [scheduler_mod.MAX_MERGED_WEIGHT]plugin_http.Queued = undefined;
    for (ctxs, queued[0..ctxs.len]) |c, *q| {
        const job: *GenJob = @ptrCast(@alignCast(c));
        q.* = .{ .allocator = job.allocator, .conn = job.conn, .body = job.body };
    }
    plugin_http.handleMany(p, first.lm.id, queued[0..ctxs.len]);
}

const DecisionJob = struct {
    allocator: std.mem.Allocator,
    conn: *Conn,
    lm: *model_registry_mod.LoadedModel,
    enc: *decision_trunk.Encoded,
    qs: *decision_trunk.Questions,
    cfg: *const ModelConfig,
    target: mlx_engine.DecisionTarget,
    scheduler: *Scheduler,
    /// Request-level adapter id (launch adapter by default, 0 when none; runtime registry id for a request lora).
    adapter_id: u64 = 0,
    /// The resolved decision head's directory and format (a package/launch head or the model-level head).
    head_dir: []const u8,
    head_format: ?[]const u8 = null,
    /// The head's origin: a package/launch head is attach-validated; a model-level head is a pack fault.
    head_origin: conn_mod.DecisionHead.Origin = .model,
    /// The composite merge key: adapter id + head directory hash + prompt flavor + effective budget.
    merge_key: u64 = 0,
    /// The exact composite key compared field-wise by the merge predicate and asserted per batch.
    merge_key_struct: scheduler_mod.DecisionMergeKey = .{},
};

/// A cached joint head for the decision seam: loading it casts every tensor and compiles the GELU, so it
/// is kept across requests on the inference thread. The slots keep alternating decision models warm.
const HEAD_CACHE_SLOTS = model_registry_mod.HEAD_CACHE_SLOTS;

/// A head directory's identity: the model can keep a model-level head and an adapter head warm at once,
/// so residency, the peak bill and the bill cache name the selected head by this hash.
fn dirHash(dir: []const u8) u64 {
    const d = std.hash.Wyhash.hash(0x6465_6369_7369_6f6e, dir);
    // 0 is the "no slot" sentinel in HeadResident.dir_hash: a real dir never collides with it.
    return if (d == 0) 1 else d;
}

fn promptKey(p: ?[]const u8) []const u8 {
    const s = p orelse return formats.prompt_default;
    return if (std.mem.eql(u8, s, formats.prompt_alias)) formats.prompt_default else s;
}

fn formatKey(f: ?[]const u8) []const u8 {
    const s = f orelse return formats.head_format_default;
    return if (std.mem.eql(u8, s, formats.head_format_alias)) formats.head_format_default else s;
}

fn promptFlavorId(p: ?[]const u8) u8 {
    return if (std.mem.eql(u8, promptKey(p), formats.prompt_default)) 0 else 1;
}

/// The composite decision merge key: adapter id, head identity (dir hash), prompt flavor, head format
/// and the effective input budget. Jobs with different heads never share one batched prefill; null and
/// compatibility aliases normalize to the default names.
fn decisionMergeKey(adapter_id: u64, dir_hash: u64, prompt: ?[]const u8, format: ?[]const u8, budget: usize) u64 {
    var h = std.hash.Wyhash.init(0x6465_6369_6d72_676b);
    h.update(&std.mem.toBytes(adapter_id));
    h.update(&std.mem.toBytes(dir_hash));
    h.update(promptKey(prompt));
    h.update(formatKey(format));
    h.update(&std.mem.toBytes(budget));
    const d = h.final();
    return if (d == 0) 1 else d;
}

const DecisionHeadCache = struct {
    dir: ?[]u8 = null,
    dir_hash: u64 = 0,
    model: ?*model_registry_mod.LoadedModel = null,
    hidden: u32 = 0,
    stream_ctx: ?*anyopaque = null,
    /// The head files' content-hash key (cached by stat): an unchanged key reuses the loaded head.
    stamp_key: u64 = 0,
    load_generation: u64 = 0,
    bytes: u64 = 0,
    last_use: u64 = 0,
    loaded: decision_trunk.LoadedHead = undefined,
    has: bool = false,
};
var head_caches: [HEAD_CACHE_SLOTS]DecisionHeadCache = @splat(.{});
var head_clock: u64 = 0;

/// A cold head's config parse, cached per model generation: static per model, so a cold request does not
/// re-read `joint_head_config.json` on the connection thread.
const HeadBillCache = struct { model: ?*const model_registry_mod.LoadedModel = null, generation: u64 = 0, dir_hash: u64 = 0, stamp_key: u64 = 0, bill: HeadBill = .{}, last_use: u64 = 0 };
var head_bill_mu: std.Io.Mutex = .init;
var head_bills: [HEAD_CACHE_SLOTS]HeadBillCache = @splat(.{});
var head_lru_clock: u64 = 0;

/// The head files' content hash (cached by stat; the SDK owns it, the engine re-checks it at run).
fn headStampKey(io: std.Io, dir: []const u8) u64 {
    return decision_trunk.headStampKey(io, dir);
}

/// The head's resident bytes as loaded (every tensor cast to bf16), not its file size.
fn loadedBytes(head: *const decision_trunk.LoadedHead) u64 {
    var total: u64 = 0;
    var it = head.weights.map.valueIterator();
    while (it.next()) |w| total +|= @as(u64, mlx.mlx_array_size(w.*)) * @as(u64, mlx.mlx_array_itemsize(w.*));
    return total;
}

fn publishHeadResident() void {
    const hr = model_registry_mod.head_resident_shared.get();
    // Set once: the hook is invoked only in this process (`unloadResident`), and a function pointer is
    // not valid across a process boundary.
    if (hr.cleanup == null) hr.cleanup = &freeDecisionHeadFor;
    for (&head_caches, 0..) |*c, i| {
        // Publish the fields before the model pointer, and clear the pointer before the fields: a reader
        // matching the pointer sees that slot's own geometry, never a previous occupant's.
        if (!c.has) {
            hr.generations[i].store(0, .release);
            hr.models[i].store(0, .release);
        }
        hr.bytes[i].store(if (c.has) c.bytes else 0, .release);
        // `lm_prior` has no width: publish 1 so residency reads as present, not as a permanent cold load.
        hr.widths[i].store(if (c.has) @intCast(if (c.loaded.config.format == .lm_prior) 1 else c.loaded.config.width) else 0, .release);
        hr.formats[i].store(if (c.has) @intFromEnum(c.loaded.config.format) else 0, .release);
        hr.heads[i].store(if (c.has and c.loaded.config.format == .joint_schema) @intCast(c.loaded.config.heads) else 0, .release);
        hr.routing_layers[i].store(if (c.has and c.loaded.config.format == .joint_schema) @intCast(c.loaded.config.routing_layers) else 0, .release);
        hr.layers[i].store(if (c.has and c.loaded.config.format == .joint_schema) @intCast(c.loaded.config.layers) else 0, .release);
        hr.dir_hash[i].store(if (c.has) c.dir_hash else 0, .release);
        hr.stamp_key[i].store(if (c.has) c.stamp_key else 0, .release);
        if (c.has) {
            hr.generations[i].store(c.model.?.load_generation, .release);
            hr.models[i].store(@intFromPtr(c.model.?), .release);
        }
    }
}

fn freeHeadSlot(c: *DecisionHeadCache) void {
    if (!c.has) return;
    c.loaded.deinit(std.heap.c_allocator);
    if (c.dir) |d| std.heap.c_allocator.free(d);
    c.* = .{};
}

pub fn freeDecisionHeadFor(model: *const model_registry_mod.LoadedModel) callconv(.c) void {
    // Both caches are cleared before the caller releases the model, so no entry outlives its pointer.
    // `head_caches` has its own lifecycle (published atomics); `head_bill_mu` covers only `head_bills`.
    for (&head_caches) |*c| if (c.has and c.model == model) freeHeadSlot(c);
    // Tie the config cache to the model's lifecycle: a freed pointer must not alias a later model's.
    const io = std.Io.Threaded.global_single_threaded.io();
    head_bill_mu.lockUncancelable(io);
    defer head_bill_mu.unlock(io);
    for (&head_bills) |*c| {
        if (c.model == model) c.* = .{};
    }
    publishHeadResident();
}

fn acquireDecisionHead(lm: *model_registry_mod.LoadedModel, dir: []const u8, hidden: u32, stream: mlx.mlx_stream, want_format: ?[]const u8) !*const decision_trunk.LoadedHead {
    const io = std.Io.Threaded.global_single_threaded.io();
    const stamp_key = headStampKey(io, dir);
    const dir_hash = dirHash(dir);
    head_clock +%= 1;
    for (&head_caches) |*c| {
        if (!c.has) continue;
        if (c.model == lm and c.load_generation == lm.load_generation and c.hidden == hidden and
            c.stream_ctx == stream.ctx and c.stamp_key == stamp_key)
        {
            if (c.dir) |cached_dir| if (std.mem.eql(u8, cached_dir, dir)) {
                const format_ok = if (want_format) |f| std.mem.eql(u8, f, @tagName(c.loaded.config.format)) else true;
                if (format_ok) {
                    c.last_use = head_clock;
                    return &c.loaded;
                }
            };
        }
    }
    // The requested dir's slot is re-checked by stamp (its own files changed -> free); another dir's live slot
    // stays warm for the LRU pick and is re-checked when it is requested, so alternating model-level and
    // adapter heads neither thrash the cache nor pay two checks for every other slot per request.
    var freed_stale = false;
    for (&head_caches) |*c| {
        if (!c.has) continue;
        if (c.model == lm and c.load_generation != lm.load_generation) {
            freeHeadSlot(c);
            freed_stale = true;
            continue;
        }
        if (c.model != lm) continue;
        const stale = if (c.dir) |d| std.mem.eql(u8, d, dir) and headStampKey(io, d) != c.stamp_key else true;
        if (stale) {
            freeHeadSlot(c);
            freed_stale = true;
        }
    }
    if (freed_stale) publishHeadResident();
    // The conflict is dir-scoped: the config's format outranks a request for the same head dir. A changed
    // stamp reloads; a same-stamp conflict refuses and keeps the warm slot.
    if (want_format) |f| {
        const want = std.meta.stringToEnum(decision_trunk.HeadFormat, f) orelse return error.UnknownDecisionHeadFormat;
        var conflict = false;
        for (&head_caches) |*c| if (c.has and c.model == lm and c.load_generation == lm.load_generation and
            c.dir != null and std.mem.eql(u8, c.dir.?, dir) and c.loaded.config.format != want)
        {
            // The stale-free pass already freed a changed-stamp slot, so a same-dir slot here has the
            // current stamp: a request-supplied format refuses without evicting it.
            conflict = true;
        };
        if (conflict) return error.DecisionHeadFormatConflict;
    }
    // Replace the least recently used slot.
    var slot: *DecisionHeadCache = &head_caches[0];
    for (head_caches[1..]) |*c| if (c.last_use < slot.last_use) {
        slot = c;
    };
    freeHeadSlot(slot);
    // The freed slot must leave the published residency before the fallible load, or a failure leaves it stale.
    publishHeadResident();
    // A head load is a fresh GPU allocation beside whatever is resident: refuse before it, not in an uncatchable OOM.
    const head_bytes = headFileBytes(dir);
    const room = @import("../../sdk/util/system.zig").getLoadRoomBytes();
    if (room > 0 and head_bytes *| 2 +| (64 << 20) > room) return error.InsufficientMemory;
    var loaded = try decision_trunk.loadHead(io, std.heap.c_allocator, dir, hidden, stream);
    if (want_format) |f| if (!std.mem.eql(u8, f, @tagName(loaded.config.format))) {
        loaded.deinit(std.heap.c_allocator);
        return error.UnknownDecisionHeadFormat;
    };
    const dir_copy = std.heap.c_allocator.dupe(u8, dir) catch |e| {
        loaded.deinit(std.heap.c_allocator);
        return e;
    };
    slot.dir = dir_copy;
    slot.dir_hash = dir_hash;
    slot.model = lm;
    slot.load_generation = lm.load_generation;
    slot.stamp_key = stamp_key;
    slot.hidden = hidden;
    slot.stream_ctx = stream.ctx;
    slot.loaded = loaded;
    slot.bytes = loadedBytes(&loaded);
    slot.last_use = head_clock;
    slot.has = true;
    publishHeadResident();
    return &slot.loaded;
}

fn buildDecisionAnswers(job: *DecisionJob, probs: [][]f64) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(job.allocator);
    try out.appendSlice(job.allocator, "{\"model\":");
    try djson.wireString(job.allocator, &out, job.lm.id);
    try out.appendSlice(job.allocator, ",\"answers\":");
    try decision_trunk.appendAnswers(job.allocator, &out, job.qs.qs, probs);
    try out.print(job.allocator, ",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0", .{job.enc.ids.len});
    if (job.enc.truncated_tokens != 0) try out.print(job.allocator, ",\"truncated_tokens\":{d}", .{job.enc.truncated_tokens});
    try out.appendSlice(job.allocator, "}}");
    return out;
}

fn writeDecisionAnswers(job: *DecisionJob, probs: [][]f64) void {
    var out = buildDecisionAnswers(job, probs) catch {
        sendErrorResponse(job.allocator, job.conn, "500 Internal Server Error", "internal_error", "Decision response could not be written.", 500) catch {};
        return;
    };
    defer out.deinit(job.allocator);
    var hdr: [160]u8 = undefined;
    const h = std.fmt.bufPrint(&hdr, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{out.items.len}) catch return;
    job.conn.length_framed = true;
    job.conn.writeAll(h) catch return;
    job.conn.writeAll(out.items) catch return;
    job.conn.flush() catch return;
}

fn finishDecisionJob(job: *DecisionJob, head: *const decision_trunk.LoadedHead, hidden: mlx.mlx_array) void {
    var adapter_head: mlx_engine.DecisionAdapterHead = .{};
    if (mlx_engine.api().decision_adapter_head(job.lm, job.adapter_id, &adapter_head)) |name| {
        log.warn("[decision] adapter head unavailable ({s})\n", .{name});
        const permanent = @import("../../sdk/util/err_name.zig").isAdapterError(name);
        if (permanent and std.mem.eql(u8, name, "TooManyAdapters")) {
            sendErrorResponse(job.allocator, job.conn, "503 Service Unavailable", "service_unavailable", "The adapter registry is full; retry when a slot frees.", 503) catch {};
        } else if (permanent) {
            sendErrorResponse(job.allocator, job.conn, "400 Bad Request", "invalid_request_error", "The LoRA adapter could not be loaded or does not match this model.", 400) catch {};
        } else {
            sendErrorResponse(job.allocator, job.conn, "503 Service Unavailable", "service_unavailable", "The decision adapter's head is unavailable; retry the request.", 503) catch {};
        }
        return;
    }
    const adapter: ?decision_trunk.AdapterHead = if (adapter_head.at.ctx != null) .{ .at = adapter_head.at, .bt = adapter_head.bt, .scale = adapter_head.scale } else null;
    const probs = decision_trunk.scoreHidden(job.allocator, job.target.stream, &head.weights, head.config, head.gelu, job.enc, job.qs.qs, hidden, job.target.lm_head_w, job.target.lm_head_s, job.target.lm_head_b, job.cfg, @intCast(job.cfg.hidden_size), adapter) catch {
        sendErrorResponse(job.allocator, job.conn, "500 Internal Server Error", "internal_error", "Decision score failed.", 500) catch {};
        return;
    };
    defer {
        for (probs) |p| job.allocator.free(p);
        job.allocator.free(probs);
    }
    writeDecisionAnswers(job, probs);
}

/// Run one decision job or several queued back to back (`GenRequest.merge`): the prompts prefill as one batched
/// pass on the shared trunk, the head scores each request's hidden and each connection gets its own answer.
fn runDecisionJobs(jobs: []const *DecisionJob) void {
    if (jobs.len == 0) return;
    const first = jobs[0];
    const max_jobs = scheduler_mod.MAX_MERGED_WEIGHT;
    const head_dir = first.head_dir;
    const head = acquireDecisionHead(first.lm, head_dir, first.cfg.hidden_size, first.target.stream, first.head_format) catch |err| switch (err) {
        // Missing files are the pack's shape; a bad config/weight or an OOM is a server fault.
        error.FileNotFound => {
            for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "This model has no decision head (joint_head_config.json/joint_head.safetensors missing).", 400) catch {};
            return;
        },
        // A head that does not fit is a transient memory state, not a fault.
        error.InsufficientMemory, error.OutOfMemory => {
            for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "503 Service Unavailable", "service_unavailable", "The decision head does not fit beside live requests; retry when memory is free.", 503) catch {};
            return;
        },
        // A format disagreement is the request/pack's, not a server fault; a model-level config naming
        // an unknown format is a pack fault.
        error.UnknownDecisionHeadFormat => {
            if (first.head_origin == .model) {
                log.warn("[decision] head load failed: {s}\n", .{@errorName(err)});
                for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "500 Internal Server Error", "internal_error", "Decision head could not be loaded.", 500) catch {};
            } else {
                for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "The decision head format does not match the loaded head.", 400) catch {};
            }
            return;
        },
        // The config's format outranks a request that asks for another.
        error.DecisionHeadFormatConflict => {
            for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "This model's decision head is loaded in its config's format.", 400) catch {};
            return;
        },
        // A head whose hidden size does not fit this trunk is the request's (AdapterBaseMismatch); a
        // malformed head config is a pack fault and falls to the 500 arm below.
        error.HeadGeometryMismatch => {
            for (jobs) |j| @import("../http/errors.zig").sendErrorResponseWithReason(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "The decision head's geometry does not match this model.", 400, "AdapterBaseMismatch") catch {};
            return;
        },
        // A package/launch head's bounds are attach geometry (AdapterBaseMismatch); a model-level head's
        // malformed config is a pack fault.
        error.BadHeadConfig => {
            if (first.head_origin != .model) {
                for (jobs) |j| @import("../http/errors.zig").sendErrorResponseWithReason(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "The decision head's geometry does not match this model.", 400, "AdapterBaseMismatch") catch {};
                return;
            }
            log.warn("[decision] head load failed: {s}\n", .{@errorName(err)});
            for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "500 Internal Server Error", "internal_error", "Decision head could not be loaded.", 500) catch {};
            return;
        },
        else => {
            log.warn("[decision] head load failed: {s}\n", .{@errorName(err)});
            for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "500 Internal Server Error", "internal_error", "Decision head could not be loaded.", 500) catch {};
            return;
        },
    };
    var hiddens: [max_jobs]mlx.mlx_array = undefined;
    for (0..jobs.len) |k| hiddens[k] = mlx.mlx_array_new();
    defer for (hiddens[0..jobs.len]) |h| {
        if (h.ctx != null) _ = mlx.mlx_array_free(h);
    };
    var prompts: [max_jobs]mlx_engine.DecisionPrompt = undefined;
    for (jobs, 0..) |j, k| prompts[k] = .{ .ids = j.enc.ids, .out = &hiddens[k], .adapter_id = j.adapter_id };
    var failure: ?[]const u8 = null;
    if (mlx_engine.api().run_decision_prefills(first.scheduler, prompts[0..jobs.len], first.cfg, first.lm)) |name| {
        failure = name;
        if (jobs.len > 1) {
            log.warn("[decision] batched pass of {d} failed ({s}); retrying each request alone\n", .{ jobs.len, name });
        } else {
            log.warn("[decision] prefill failed ({s})\n", .{name});
        }
    } else {
        for (jobs, 0..) |j, k| finishDecisionJob(j, head, hiddens[k]);
        return;
    }
    // A poisoned GPU context is not per-prompt-shaped; fail the batch instead of re-prefilling every job.
    if (mlx.gpuContextLost()) {
        for (jobs) |j| sendErrorResponse(j.allocator, j.conn, "500 Internal Server Error", "internal_error", "GPU context lost", 500) catch {};
        return;
    }
    // A merged pass failed as a whole: retry each request alone so one poisoned prompt does not fail its
    // neighbours. A lone job's merged pass was already its solo pass: report that failure, never re-prefill it.
    if (jobs.len == 1) {
        sendDecisionPrefillFailure(jobs[0], failure.?);
        return;
    }
    for (jobs, 0..) |j, k| {
        if (hiddens[k].ctx != null) {
            _ = mlx.mlx_array_free(hiddens[k]);
            hiddens[k] = mlx.mlx_array_new();
        }
        const one = [_]mlx_engine.DecisionPrompt{.{ .ids = j.enc.ids, .out = &hiddens[k], .adapter_id = j.adapter_id }};
        if (mlx_engine.api().run_decision_prefills(j.scheduler, &one, j.cfg, j.lm)) |name| {
            sendDecisionPrefillFailure(j, name);
            continue;
        }
        finishDecisionJob(j, head, hiddens[k]);
    }
}

/// One decision job's prefill failure as its HTTP answer: memory/registry are retryable (503), a prompt
/// past the context or a bad adapter is the request's (400), anything else is a 500.
fn sendDecisionPrefillFailure(j: *DecisionJob, name: []const u8) void {
    const held = std.mem.eql(u8, name, "PrefillHeldForMemory") or std.mem.eql(u8, name, "Shutdown") or
        std.mem.eql(u8, name, "InsufficientMemory") or std.mem.eql(u8, name, "TooManyAdapters");
    const overflow = std.mem.eql(u8, name, "PromptPastServedContext");
    const no_fit = std.mem.eql(u8, name, "PrefillDoesNotFit");
    const decision_err = std.mem.eql(u8, name, "DecisionCaptureMissing") or std.mem.eql(u8, name, "DecisionTrunkMissing") or
        std.mem.eql(u8, name, "TooManyRows") or std.mem.eql(u8, name, "AblationSlots") or std.mem.eql(u8, name, "AblationWidth") or
        std.mem.eql(u8, name, "AblationShape") or std.mem.eql(u8, name, "AblationDtype") or std.mem.eql(u8, name, "AblationAcrossCluster") or
        std.mem.eql(u8, name, "AblationMixedSeq") or std.mem.eql(u8, name, "KvReuseStaleHybrid");
    const adapter_err = @import("../../sdk/util/err_name.zig").isAdapterError(name) and !decision_err;
    if (held) {
        sendErrorResponse(j.allocator, j.conn, "503 Service Unavailable", "service_unavailable", "Decision prefill is temporarily unavailable; retry when memory is free.", 503) catch {};
    } else if (overflow or no_fit) {
        const msg = if (overflow) "The decision prompt exceeds the served context." else "The decision prefill does not fit this machine's memory.";
        sendErrorResponse(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", msg, 400) catch {};
    } else if (std.mem.eql(u8, name, "DecisionCaptureMissing")) {
        sendErrorResponse(j.allocator, j.conn, "500 Internal Server Error", "internal_error", "Decision capture missing.", 500) catch {};
    } else if (decision_err) {
        sendErrorResponse(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "Invalid decision or ablation request.", 400) catch {};
    } else if (adapter_err) {
        sendErrorResponse(j.allocator, j.conn, "400 Bad Request", "invalid_request_error", "The LoRA adapter could not be loaded or does not match this model.", 400) catch {};
    } else {
        log.warn("[decision] prefill failed: {s}\n", .{name});
        sendErrorResponse(j.allocator, j.conn, "500 Internal Server Error", "internal_error", "Decision prefill failed.", 500) catch {};
    }
}

fn decisionJobRun(ctx: *anyopaque) void {
    const job: *DecisionJob = @ptrCast(@alignCast(ctx));
    runDecisionJobs(&.{job});
}

/// Inference-thread entry point for merged decision jobs (`GenRequest.merge`): answered in one batched pass.
fn decisionJobRunMany(ctxs: []const *anyopaque) void {
    var jobs: [scheduler_mod.MAX_MERGED_WEIGHT]*DecisionJob = undefined;
    for (ctxs, jobs[0..ctxs.len]) |c, *j| j.* = @ptrCast(@alignCast(c));
    // `takeMergeable` only merges jobs sharing the composite merge key (adapter id + head identity +
    // prompt flavor + budget), so this batch is same-adapter/same-head by construction; a per-job re-run
    // here would re-prefill what the merge saved.
    for (jobs[0..ctxs.len]) |j| std.debug.assert(j.merge_key_struct.eql(jobs[0].merge_key_struct));
    runDecisionJobs(jobs[0..ctxs.len]);
}

/// The decision job's transient peak: the prompt's final capture plus the joint head's scoring pass (norm and
/// memory projection over the prompt at the head's width, the routed option rows). Head residency bills separately.
fn decisionPeakBytes(lm: *model_registry_mod.LoadedModel, enc: *const decision_trunk.Encoded, qs: *const decision_trunk.Questions, hidden: u32, head_bytes: u64, dir: []const u8, dir_hash: u64, stamp_key: u64) u64 {
    const l: u64 = @intCast(enc.ids.len);
    var options: u64 = 0;
    for (qs.qs) |q| options += q.options.len;
    const cfg = decisionHeadConfig(lm, dir, dir_hash, stamp_key);
    const width: u64 = if (cfg.lm_prior) 0 else (if (cfg.width > 0) cfg.width else hidden);
    // The scoring pass keeps every intermediate alive and dequantizes the lm_head rows of each option's tokens.
    var option_tokens: u64 = 0;
    for (enc.questions) |q| {
        for (q.options) |sp| option_tokens += sp.end - sp.start;
    }
    return decisionPeakBytesFor(cfg.lm_prior, l, hidden, width, cfg.heads, options, qs.qs.len, option_tokens, head_bytes, cfg.routing_layers, cfg.layers);
}

/// The decision peak arithmetic, factored out so the format split is unit-testable.
fn decisionPeakBytesFor(lm_prior: bool, l: u64, hidden: u64, width: u64, heads: u64, options: u64, questions: u64, option_tokens: u64, head_bytes: u64, routing_layers: u64, layers: u64) u64 {
    // `lm_prior` has no attention or memory projection: its lexical rows and anchor are the whole pass.
    if (lm_prior) return l * hidden * 2 +| options * hidden * 2 +| option_tokens * hidden * 2 +| head_bytes;
    // The joint head keeps every intermediate live: one option score sheet per routing layer, and per field
    // layer a self-attention sheet over questions plus a multihead sheet over questions x prompt tokens.
    return l * hidden * 2 +| l * width * 4 +| options * width * 6 +| option_tokens * hidden * 2 +|
        routing_layers * heads * options * l * 8 +| layers * heads * questions * (l + questions) * 8 +| head_bytes;
}

test "decision peak: lm_prior bills no attention, joint_schema bills scores and rows" {
    const testing = std.testing;
    try testing.expectEqual(@as(u64, 467944), decisionPeakBytesFor(true, 100, 2048, 0, 8, 4, 2, 10, 1000, 0, 1));
    try testing.expectEqual(@as(u64, 948992), decisionPeakBytesFor(false, 100, 2048, 1024, 8, 4, 2, 10, 0, 2, 1));
}

test "decision merge key: head identity, prompt flavor, format and budget separate batches" {
    const k = decisionMergeKey(7, 0xabc, formats.prompt_default, formats.head_format_default, 4096);
    try std.testing.expectEqual(k, decisionMergeKey(7, 0xabc, formats.prompt_default, formats.head_format_default, 4096));
    // Null and compatibility aliases normalize to the default prompt and format.
    try std.testing.expectEqual(k, decisionMergeKey(7, 0xabc, null, formats.head_format_default, 4096));
    try std.testing.expectEqual(k, decisionMergeKey(7, 0xabc, formats.prompt_alias, formats.head_format_alias, 4096));
    try std.testing.expect(k != decisionMergeKey(8, 0xabc, formats.prompt_default, formats.head_format_default, 4096));
    try std.testing.expect(k != decisionMergeKey(7, 0xabd, formats.prompt_default, formats.head_format_default, 4096));
    try std.testing.expect(k != decisionMergeKey(7, 0xabc, formats.prompt_default, formats.lm_prior, 4096));
    try std.testing.expect(k != decisionMergeKey(7, 0xabc, formats.prompt_default, formats.head_format_default, 8192));
}

test "headPresence: joint_schema needs weights, lm_prior needs only the config, malformed is distinct" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "joint");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "joint/joint_head_config.json", .data = "{\"format\":\"joint_schema\",\"hidden_size\":2048,\"width\":1024,\"heads\":16,\"feedforward\":4096,\"layers\":4}" });
    try tmp.dir.createDirPath(std.testing.io, "prior");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "prior/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":2048}" });
    try tmp.dir.createDirPath(std.testing.io, "bad");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "bad/joint_head_config.json", .data = "not json" });
    try tmp.dir.createDirPath(std.testing.io, "fmt");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "fmt/joint_head_config.json", .data = "{\"format\":\"mystery\",\"hidden_size\":2048}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    var joint_buf: [std.fs.max_path_bytes]u8 = undefined;
    const joint = try std.fmt.bufPrint(&joint_buf, "{s}/joint", .{root});
    var prior_buf: [std.fs.max_path_bytes]u8 = undefined;
    const prior = try std.fmt.bufPrint(&prior_buf, "{s}/prior", .{root});
    var bad_buf: [std.fs.max_path_bytes]u8 = undefined;
    const bad = try std.fmt.bufPrint(&bad_buf, "{s}/bad", .{root});
    var fmt_buf: [std.fs.max_path_bytes]u8 = undefined;
    const fmt = try std.fmt.bufPrint(&fmt_buf, "{s}/fmt", .{root});
    try std.testing.expectEqual(HeadPresence.absent, headPresence(joint));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "joint/joint_head.safetensors", .data = "x" });
    try std.testing.expectEqual(HeadPresence.present, headPresence(joint));
    try std.testing.expectEqual(HeadPresence.present, headPresence(prior));
    try std.testing.expectEqual(HeadPresence.malformed, headPresence(bad));
    try std.testing.expectEqual(HeadPresence.malformed, headPresence(fmt));
    try std.testing.expectEqual(HeadPresence.absent, headPresence("/nonexistent/head"));
}

/// The head's format, width and attention-head count, read once: the warm width comes from the published
/// slot, the rest from `joint_head_config.json`.
const HeadBill = struct { lm_prior: bool = false, width: u64 = 0, heads: u64 = 0, routing_layers: u64 = 0, layers: u64 = 0 };

fn decisionHeadConfig(lm: *model_registry_mod.LoadedModel, dir: []const u8, dir_hash: u64, stamp_key: u64) HeadBill {
    const io = std.Io.Threaded.global_single_threaded.io();
    // The stamp invalidates a warm/cached bill when the head config is edited in place.
    // A warm slot publishes format/heads/width: the connection thread reads atomics only. The model can
    // keep a model-level head and an adapter head warm at once, so the selected dir is matched too.
    const hr = model_registry_mod.head_resident_shared.get();
    for (hr.models, hr.formats, hr.heads, hr.widths, hr.routing_layers, hr.layers, hr.generations, hr.dir_hash, hr.stamp_key) |m, f, h, w, rl, ly, g, dh, sk| {
        if (m.load(.acquire) != @intFromPtr(lm) or g.load(.acquire) != lm.load_generation or dh.load(.acquire) != dir_hash or sk.load(.acquire) != stamp_key) continue;
        const fmt = f.load(.acquire);
        const heads = h.load(.acquire);
        if (fmt != 0 or heads != 0) {
            return .{ .lm_prior = fmt == 1, .width = w.load(.acquire), .heads = heads, .routing_layers = rl.load(.acquire), .layers = ly.load(.acquire) };
        }
    }
    // A cold head's config is static per (model, head dir, stamp): cache the parse so every request does not re-read the file.
    head_bill_mu.lockUncancelable(io);
    defer head_bill_mu.unlock(io);
    head_lru_clock +%= 1;
    for (&head_bills) |*c| if (c.model == lm and c.generation == lm.load_generation and c.dir_hash == dir_hash and c.stamp_key == stamp_key) {
        c.last_use = head_lru_clock;
        return c.bill;
    };
    const out = computeHeadBill(lm, dir);
    if (out.heads != 0 or out.width != 0 or out.lm_prior) {
        // Prefer a null slot, else reclaim the least recently used entry: a stale entry must never clog the array,
        // or a full cache of superseded entries disables it and every cold request re-parses.
        var slot: usize = 0;
        var oldest_use: u64 = std.math.maxInt(u64);
        for (head_bills, 0..) |c, i| {
            if (c.model == null) {
                slot = i;
                break;
            }
            if (c.last_use < oldest_use) {
                oldest_use = c.last_use;
                slot = i;
            }
        }
        head_bills[slot] = .{ .model = lm, .generation = lm.load_generation, .dir_hash = dir_hash, .stamp_key = stamp_key, .bill = out, .last_use = head_lru_clock };
    }
    return out;
}

fn computeHeadBill(lm: *model_registry_mod.LoadedModel, dir: []const u8) HeadBill {
    var out: HeadBill = .{};
    const path = std.fmt.allocPrint(std.heap.c_allocator, "{s}/joint_head_config.json", .{dir}) catch return out;
    defer std.heap.c_allocator.free(path);
    const io = std.Io.Threaded.global_single_threaded.io();
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, std.heap.c_allocator, .limited(256 << 10)) catch return out;
    defer std.heap.c_allocator.free(bytes);
    const Raw = struct { format: ?[]const u8 = formats.head_format_default, width: ?c_int = null, heads: u32 = 8, routing_layers: ?u32 = null, layers: ?u32 = null };
    const parsed = std.json.parseFromSlice(Raw, std.heap.c_allocator, bytes, .{ .ignore_unknown_fields = true }) catch return out;
    defer parsed.deinit();
    // An unrecognized format is not joint_schema: bill the conservative joint default and let the load refuse it.
    const fmt = formatKey(parsed.value.format orelse formats.head_format_default);
    if (!std.mem.eql(u8, fmt, formats.lm_prior) and !std.mem.eql(u8, fmt, formats.head_format_default)) {
        out.heads = @max(@min(parsed.value.heads, 64), 1);
        out.layers = @max(@min(parsed.value.layers orelse 1, 64), 1);
        out.routing_layers = @max(@min(parsed.value.routing_layers orelse 1, 64), 1);
        if (parsed.value.width) |w| {
            if (w > 0) out.width = @intCast(w);
        }
        if (out.width == 0) {
            if (lm.config) |c| out.width = c.hidden_size;
        }
        // No width in the config: bill a conservative large head rather than an under-bill.
        if (out.width == 0) {
            out.width = 8192;
            const Once = struct {
                var warned = std.atomic.Value(bool).init(false);
            };
            if (Once.warned.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) {
                log.warn("[decision] head width unknown; billing {d}\n", .{out.width});
            }
        }
        return out;
    }
    out.lm_prior = std.mem.eql(u8, fmt, formats.lm_prior);
    if (out.width == 0) {
        if (parsed.value.width) |w| {
            if (w > 0) out.width = @intCast(w);
        }
    }
    if (parsed.value.heads > 0) out.heads = parsed.value.heads;
    if (parsed.value.routing_layers) |n| out.routing_layers = n;
    if (parsed.value.layers) |n| {
        if (n > 0) out.layers = n;
    }
    return out;
}

const HeadPresence = enum { absent, malformed, unreadable, present };

/// A head's presence, cached per (dir hash, stamp): a warm head does not re-read its config per request.
const HeadPresenceCache = struct { dir_hash: u64 = 0, stamp_key: u64 = 0, presence: HeadPresence = .absent, last_use: u64 = 0 };
var presence_cache: [HEAD_CACHE_SLOTS]HeadPresenceCache = @splat(.{});

/// Whether the selected head resolves: the "no decision head" 400 must win over a request field
/// refusal (max_length) on a headless trunk. A malformed model-level config is a pack fault (500),
/// not "no head". `joint_schema` also needs its weights file; `lm_prior` needs only the config.
fn headPresence(dir: []const u8) HeadPresence {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dh = dirHash(dir);
    const stamp = headStampKey(io, dir);
    head_bill_mu.lockUncancelable(io);
    defer head_bill_mu.unlock(io);
    head_lru_clock +%= 1;
    for (&presence_cache) |*c| if (c.dir_hash == dh and c.stamp_key == stamp) {
        c.last_use = head_lru_clock;
        return c.presence;
    };
    const out = readHeadPresence(dir);
    var slot: usize = 0;
    var oldest_use: u64 = std.math.maxInt(u64);
    for (presence_cache, 0..) |c, i| {
        if (c.dir_hash == 0) {
            slot = i;
            break;
        }
        if (c.last_use < oldest_use) {
            oldest_use = c.last_use;
            slot = i;
        }
    }
    presence_cache[slot] = .{ .dir_hash = dh, .stamp_key = stamp, .presence = out, .last_use = head_lru_clock };
    return out;
}

fn readHeadPresence(dir: []const u8) HeadPresence {
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = std.heap.c_allocator;
    const cfg_path = std.fmt.allocPrint(a, "{s}/joint_head_config.json", .{dir}) catch return .unreadable;
    defer a.free(cfg_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(256 << 10)) catch |err| switch (err) {
        error.FileNotFound => return .absent,
        else => return .unreadable,
    };
    defer a.free(bytes);
    const Raw = struct { format: ?[]const u8 = null };
    const parsed = std.json.parseFromSlice(Raw, a, bytes, .{ .ignore_unknown_fields = true }) catch return .malformed;
    defer parsed.deinit();
    // The loader treats a null format as joint_schema (parseHeadFormat(null)); a config it serves must not
    // be refused as malformed here. An unknown format is a pack fault before the weights check.
    const fmt = formatKey(parsed.value.format);
    if (!std.mem.eql(u8, fmt, formats.head_format_default) and !std.mem.eql(u8, fmt, formats.lm_prior)) return .malformed;
    if (std.mem.eql(u8, fmt, formats.lm_prior)) return .present;
    const w_path = std.fmt.allocPrint(a, "{s}/joint_head.safetensors", .{dir}) catch return .unreadable;
    defer a.free(w_path);
    const st = std.Io.Dir.cwd().statFile(io, w_path, .{}) catch return .absent;
    return if (st.kind == .file) .present else .absent;
}

/// The selected joint head's file bytes (config + weights): a cold load's reserve.
fn headFileBytes(dir: []const u8) u64 {
    return model_registry_mod.decisionHeadBytesAt(dir);
}

/// The selected head's width only when it is RESIDENT (a warm slot): a cold load's bytes are not yet billed.
fn headResidentWidth(lm: *model_registry_mod.LoadedModel, dir_hash: u64, stamp_key: u64) ?u64 {
    const hr = model_registry_mod.head_resident_shared.get();
    for (hr.models, hr.widths, hr.generations, hr.dir_hash, hr.stamp_key) |m, w, g, dh, sk| {
        if (m.load(.acquire) == @intFromPtr(lm) and g.load(.acquire) == lm.load_generation and dh.load(.acquire) == dir_hash and sk.load(.acquire) == stamp_key) {
            const width = w.load(.acquire);
            if (width > 0) return width;
        }
    }
    return null;
}



/// Dispatch a media-generation request to the inference thread. `lm` is the already-resolved and
/// refcounted model (so it cannot be evicted mid-gen). The generation runs on the scheduler's
/// inference thread (the sole mlx caller); the body writes its own response.
pub fn handleGen(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *model_registry_mod.LoadedModel, route: media_mod.GenRoute) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    // A text model with a transformer trunk serves typed decisions from its own trunk (adapter-scoped)
    // instead of a media plugin.
    if (route == .decisions and lm.media_plugin == null and lm.transformer != null and model_registry_mod.decisionTrunkCapable(lm)) {
        const parsed = decision_trunk.parse(allocator, body) catch {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Decision body must be a JSON object with state and questions.", 400);
            return;
        };
        defer parsed.deinit();
        const max_questions = @import("../../env.zig").int(.MLX_SERVE_LAYA_MAX_QUESTIONS, usize, 64);
        var qs = decision_trunk.Questions.init(allocator, parsed.value.questions, max_questions) catch |e| {
            const msg = switch (e) {
                error.TooManyQuestions => "Too many decision questions for this server.",
                error.RenderTooLarge => "The decision questions render past the prompt limit.",
                else => "Decision questions must be typed fields with criteria.",
            };
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            return;
        };
        defer qs.deinit(allocator);
        const tok = lm.tokenizer orelse {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Decision trunk path needs a text model with a tokenizer.", 400);
            return;
        };
        const cfg = lm.config orelse {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Decision trunk path needs a parsed model config.", 400);
            return;
        };
        // The router resolved the request's head (package -> launch adapter -> bundled model head); a
        // direct call without one falls back to the bundled head in the model's own directory.
        var fallback_dir: ?[]u8 = null;
        defer if (fallback_dir) |d| allocator.free(d);
        const sel = stream.decision_head;
        const head_dir: []const u8 = if (sel) |h| h.dir else blk: {
            fallback_dir = model_registry_mod.decisionHeadDir(allocator, lm) catch {
                try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Decision head path could not be resolved.", 500);
                return;
            };
            break :blk fallback_dir.?;
        };
        const head_format: ?[]const u8 = if (sel) |h| h.format else null;
        const prompt_flavor: ?[]const u8 = if (sel) |h| h.prompt else null;
        const declared_max_length: ?u32 = if (sel) |h| h.max_length else null;
        const batch_window_us: u32 = if (sel) |h| (h.batch_window_us orelse 2000) else 2000;
        // The head resolves before the request's max_length is validated: a headless trunk answers
        // "no decision head", never BadMaxLength for a field it would ignore; a malformed config is a
        // pack fault, not a missing head.
        switch (headPresence(head_dir)) {
            .absent => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "This model has no decision head (joint_head_config.json/joint_head.safetensors missing).", 400);
                return;
            },
            .malformed, .unreadable => {
                try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "The decision head config could not be read.", 500);
                return;
            },
            .present => {},
        }
        decision_trunk.checkPromptFlavor(prompt_flavor) catch {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Unknown decision prompt flavor.", 400);
            return;
        };
        const truncate = if (parsed.value.truncate) |t| switch (t) {
            .null => true,
            .bool => |b| b,
            else => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "truncate must be a boolean", 400);
                return;
            },
        } else true;
        const served_window: u32 = if (lm.served.tokens > 0) lm.served.tokens else cfg.max_position_embeddings;
        // Effective budget: min(declared head max_length, the format's limit, the served context). A declared
        // value above the served context is clamped with a warning; a request value above it is 400.
        const lm_prior = if (head_format) |f| std.mem.eql(u8, formatKey(f), formats.lm_prior) else false;
        var budget: usize = if (declared_max_length) |d| d else decision_trunk.MAX_LENGTH;
        if (!lm_prior) budget = @min(budget, decision_trunk.MAX_LENGTH);
        if (served_window != 0 and budget > served_window) {
            log.warn("[decision] head max_length {d} exceeds the served context {d}; clamping\n", .{ budget, served_window });
            budget = served_window;
        }
        const max_length = decision_trunk.resolveMaxLengthBudget(budget, parsed.value.max_length) catch {
            var msg_buf: [96]u8 = undefined;
            const msg = std.fmt.bufPrint(&msg_buf, "max_length must be an integer from 1 to {d}", .{budget}) catch "invalid max_length";
            try @import("../http/errors.zig").sendErrorResponseWithReason(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400, "BadMaxLength");
            return;
        };
        var enc = decision_trunk.buildPrompt(allocator, tok, parsed.value.state, qs.qs, max_length, truncate) catch |err| {
            if (err == error.TooManyInputTokens) {
                var msg_buf: [128]u8 = undefined;
                const msg = std.fmt.bufPrint(&msg_buf, "Decision schema and state exceed the {d}-token context window", .{max_length}) catch "Decision input exceeds the context window";
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            } else try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Decision prompt could not be built.", 400);
            return;
        };
        defer enc.deinit(allocator);
        const target = mlx_engine.api().decision_target(lm) orelse {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Decision trunk path needs a transformer trunk.", 400);
            return;
        };
        const adapter_id = if (!stream.adapter_explicit and stream.adapter_id == 0) lora.launchAdapterId(lm.path) else stream.adapter_id;
        const dir_hash = dirHash(head_dir);
        // The key's adapter component is the cache identity, not the runtime load id: relocated identical
        // weights and two KV-neutral scales share it and merge; each job still scores with its own head.
        // A launch adapter is not in the runtime registry, so its launch identity supplies the value.
        const merge_adapter = blk: {
            if (lora.runtimeIdentity(adapter_id)) |id| break :blk id;
            const launch = lora.launchFor(lm.path);
            if (adapter_id != 0 and launch.single_identity == adapter_id) break :blk launch.single_identity;
            for (launch.modules) |m| if (m.id == adapter_id) break :blk if (m.identity != 0) m.identity else adapter_id;
            break :blk adapter_id;
        };
        const head_stamp = headStampKey(std.Io.Threaded.global_single_threaded.io(), head_dir);
        const merge_key = decisionMergeKey(merge_adapter, dir_hash, prompt_flavor, head_format, budget);
        const head_format_id: u8 = if (head_format) |f| if (std.mem.eql(u8, formatKey(f), formats.lm_prior)) 1 else 0 else 0;
        const head_origin = if (sel) |h| h.origin else .model;
        const merge_key_struct = scheduler_mod.DecisionMergeKey{
            .model_fingerprint = std.hash.Wyhash.hash(0x6d6f_6465_6c21, lm.path),
            .adapter_identity = merge_adapter,
            .head_stamp_key = head_stamp,
            .head_dir_hash = dir_hash,
            .head_format = head_format_id,
            .head_origin = @intFromEnum(head_origin),
            .stream_ctx = target.stream.ctx,
            .prompt_flavor = promptFlavorId(prompt_flavor),
            .budget = budget,
            .batch_window_us = batch_window_us,
            .adapter_folded = adapter_id != 0 and lora.foldEpoch(adapter_id) > 0,
        };
        var job = DecisionJob{
            .allocator = allocator,
            .conn = stream,
            .lm = lm,
            .enc = &enc,
            .qs = &qs,
            .cfg = cfg,
            .target = target,
            .scheduler = scheduler,
            .adapter_id = adapter_id,
            .head_dir = head_dir,
            .head_format = head_format,
            .head_origin = head_origin,
            .merge_key = merge_key,
            .merge_key_struct = merge_key_struct,
        };
        // Merge weight is the prompt token count; the wait window is the selected head's.
        const pinned_adapter = lora.pinRuntimeAdapter(job.adapter_id);
        defer if (pinned_adapter) lora.unpinRuntimeAdapter(job.adapter_id);
        // One cold-head bill feeds both the peak and the merge subtraction; the file is stat'd once.
        const head_file_bytes = headFileBytes(head_dir);
        const head_bytes: u64 = if (headResidentWidth(lm, dir_hash, head_stamp) == null) head_file_bytes *| 2 else 0;
        var req = scheduler_mod.GenRequest{ .ctx = &job, .run = decisionJobRun, .model = lm, .decision = true, .peak_bytes = decisionPeakBytes(lm, &enc, &qs, cfg.hidden_size, head_bytes, head_dir, dir_hash, head_stamp), .head_bytes = head_bytes, .head_file_bytes = head_file_bytes, .head_dir_hash = dir_hash, .head_stamp_key = head_stamp, .head_dir = head_dir, .decision_head = true, .merge = .{ .run_many = decisionJobRunMany, .key = merge_key, .decision_key = merge_key_struct, .weight = @max(1, (enc.ids.len + 63) / 64), .window_us = batch_window_us, .batched = true } };
        scheduler.runGeneration(&req) catch |err| switch (err) {
            error.Shutdown => {
                try sendErrorResponse(allocator, stream, "503 Service Unavailable", "shutting_down", "Server is shutting down", 503);
                return;
            },
            error.PrefillHeldForMemory => {
                try @import("../http/errors.zig").sendErrorResponseWithReason(allocator, stream, "503 Service Unavailable", "service_unavailable", "decision prefill held for memory; retry when memory is free", 503, "PrefillHeldForMemory");
                return;
            },
            else => {
                try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Decision job could not run.", 500);
                return;
            },
        };
        return;
    }
    if (!PluginEngine.serves(lm.media_plugin, route.modality())) {
        try sendWrongModel(allocator, stream, "Target model does not support this modality. Load the matching image/audio/video/3D/decision model and target it by id.", 400);
        return;
    }
    var job = GenJob{ .allocator = allocator, .conn = stream, .body = body, .lm = lm, .route = route };
    var req = scheduler_mod.GenRequest{ .ctx = &job, .run = genJobRun, .model = lm, .decision = route == .decisions };
    if (lm.media_plugin) |p| req.peak_bytes = p.requestPeak(body);
    if (route == .decisions) if (lm.media_plugin) |p| {
        req.merge = .{ .run_many = genJobRunMany, .weight = plugin_http.questionCount(body), .window_us = p.batch_window_us };
    };
    scheduler.runGeneration(&req) catch |err| switch (err) {
        error.Shutdown => {
            try sendErrorResponse(allocator, stream, "503 Service Unavailable", "shutting_down", "Server is shutting down", 503);
            return;
        },
        else => return err,
    };
    // The job body wrote the full HTTP/SSE response on the inference thread.
}

test "genJobRun: stream OOM after SSE headers emits SSE error event, non-stream OOM emits HTTP 503" {
    const testing = std.testing;
    const abi = @import("../../abi/media.zig");
    const test_conn = @import("plugin/test_conn.zig");

    const Stub = struct {
        var handle_byte: u8 = 0;
        var arm_oom: ?*testing.FailingAllocator = null;
        fn claims(_: abi.Str, _: *const abi.PackDir) callconv(.c) abi.Claim {
            return .no;
        }
        fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
            out.* = .{};
        }
        fn billLoad(_: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
            return 1;
        }
        fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
            return 0;
        }
        fn load(_: *const abi.LoadCtx, _: *abi.Verdict) callconv(.c) ?*anyopaque {
            return &handle_byte;
        }
        fn unload(_: *anyopaque) callconv(.c) void {}
        fn step(_: *anyopaque, _: *const abi.Request, p: *const abi.Progress) callconv(.c) abi.Verdict {
            p.report(p.ctx, .of("denoise"), 0, 1);
            if (arm_oom) |fa| fa.fail_index = fa.alloc_index;
            return .ok;
        }
        fn encode(_: *anyopaque, out: *abi.Str) callconv(.c) abi.Verdict {
            out.* = .of("PNGDATA");
            return .ok;
        }
        fn run(conn: *Conn, job_alloc: std.mem.Allocator, body: []const u8, eng: *PluginEngine) !void {
            var lm = model_registry_mod.LoadedModel{
                .allocator = testing.allocator,
                .id = "img",
                .path = "",
                .bytes_on_disk = null,
                .arch_hint = "",
                .config = null,
                .weights = null,
                .transformer = null,
                .tokenizer = null,
                .chat_config = null,
                .vision_encoder = null,
                .drafter = null,
                .drafter_path = "",
                .drafter_block_size = 0,
                .prefix_cache = null,
                .media_plugin = eng,
                .refcount = std.atomic.Value(u32).init(0),
                .last_used_ns = 0,
                .bytes_resident = 0,
                .state = .ready,
                .error_name = null,
            };
            var job = GenJob{ .allocator = job_alloc, .conn = conn, .body = body, .lm = &lm, .route = .image };
            genJobRun(&job);
        }
    };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    const table = abi.MediaTable{
        .name = .of("stub"),
        .claims = Stub.claims,
        .required_file = .of("x"),
        .modality = .image,
        .caps = Stub.caps,
        .bill_load = Stub.billLoad,
        .bill_request = Stub.billRequest,
        .load = Stub.load,
        .unload = Stub.unload,
        .step = Stub.step,
        .encode = Stub.encode,
    };
    const eng = try PluginEngine.load(testing.io, testing.allocator, path, &table, mlx.mlx_default_cpu_stream_new());
    defer eng.deinit();

    // Streaming: Sink.begin sends SSE headers during step, then sendB64Result hits OOM.
    // Must emit an SSE error event and never append a second HTTP status line.
    var fail_stream = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    Stub.arm_oom = &fail_stream;
    defer Stub.arm_oom = null;
    const sse_resp = try test_conn.capture(testing.allocator, Stub.run, .{ fail_stream.allocator(), "{\"stream\":true}", eng });
    defer testing.allocator.free(sse_resp);
    try testing.expect(std.mem.startsWith(u8, sse_resp, "HTTP/1.1 200 OK\r\n"));
    try testing.expect(std.mem.indexOf(u8, sse_resp, "Content-Type: text/event-stream") != null);
    try testing.expect(std.mem.indexOf(u8, sse_resp, "HTTP/1.1 503") == null);
    try testing.expect(std.mem.indexOf(u8, sse_resp, "\"type\":\"error\",\"code\":\"out_of_memory\"") != null);

    // Non-streaming: no SSE headers were sent, so OOM answers HTTP 503 JSON.
    var fail_http = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    Stub.arm_oom = &fail_http;
    const http_resp = try test_conn.capture(testing.allocator, Stub.run, .{ fail_http.allocator(), "{}", eng });
    defer testing.allocator.free(http_resp);
    try testing.expect(std.mem.startsWith(u8, http_resp, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, http_resp, "\"type\":\"out_of_memory\"") != null);
}
