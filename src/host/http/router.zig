//! ROUTE_PATHS, routeExists, request size limits; handleConnection (route dispatch); isStatusRoute, isTextGenRoute

const request_options = @import("../api/request_options.zig");
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const startup_work = @import("../../sdk/util/startup_work.zig");
const log = @import("../../sdk/util/log.zig");
const env = @import("../../env.zig");
const adapter_request_mod = @import("adapters_request.zig");
const adapters_mod = @import("../../sdk/weights/adapters.zig");
const base_pin = @import("../../sdk/weights/base_pin.zig");
const media_mod = @import("../media_jobs/gen.zig");
const instr = @import("../metrics/metrics.zig");
const lan_mod = @import("../lan/lan.zig");
const multipart = @import("multipart.zig");
const ws_mod = @import("ws.zig");
const http_server = @import("server.zig");
const model_queue = @import("model_queue.zig");
const request_model = @import("../api/request_model.zig");

const Conn = @import("conn.zig").Conn;
const DecisionHead = @import("conn.zig").DecisionHead;
const lora_w = @import("../../sdk/weights/lora.zig");
const resolveRequestModelId = @import("../api/request_model.zig").resolveRequestModelId;
const queryModel = @import("../api/request_model.zig").queryModel;
const parseModelFromRequest = @import("../api/request_model.zig").parseModelFromRequest;
const MAX_JSON_DEPTH = @import("request.zig").MAX_JSON_DEPTH;
const jsonNestingDepth = @import("request.zig").jsonNestingDepth;
const RequestHead = @import("request.zig").RequestHead;
const readHead = @import("request.zig").readHead;
const readBody = @import("request.zig").readBody;
const drainBody = @import("request.zig").drainBody;
const REQUEST_READ_LIMIT_MS = @import("request.zig").REQUEST_READ_LIMIT_MS;
const sendOllamaError = @import("../api/ollama_routes.zig").sendOllamaError;
const sendOllamaErrorWithReason = @import("../api/ollama_routes.zig").sendOllamaErrorWithReason;
const handleOllamaEarly = @import("../api/ollama_routes.zig").handleOllamaEarly;
const handleOllamaChat = @import("../api/ollama_routes.zig").handleOllamaChat;
const handleOllamaGenerate = @import("../api/ollama_routes.zig").handleOllamaGenerate;
const handleOllamaEmbed = @import("../api/ollama_routes.zig").handleOllamaEmbed;
const admission = @import("../api/admission.zig");
const registry_mod = @import("../registry/registry.zig");
const ModelRegistry = registry_mod.ModelRegistry;
const TextGenTarget = @import("../api/media_gate.zig").TextGenTarget;
const textGenRejectReason = @import("../api/media_gate.zig").textGenRejectReason;
const textGenTargetOf = @import("../api/media_gate.zig").textGenTargetOf;
const handleModels = @import("../api/models.zig").handleModels;
const handleLaunchScript = @import("../launch/http.zig").handleLaunchScript;
const renderLoadProgressBody = @import("../api/models.zig").renderLoadProgressBody;
const handleModelsRescan = @import("../api/models.zig").handleModelsRescan;
const handleLoadModelStrict = @import("../api/models.zig").handleLoadModelStrict;
const handleTranscriptions = @import("../api/audio.zig").handleTranscriptions;
const handleSpeech = @import("../api/audio.zig").handleSpeech;
const handleGen = @import("../media_jobs/http.zig").handleGen;
const handleUnloadModelStrict = @import("../api/models.zig").handleUnloadModelStrict;
const handleProps = @import("../api/props.zig").handleProps;
const handlePropsNoModel = @import("../api/props.zig").handlePropsNoModel;
const handleStatusPage = @import("../api/props.zig").handleStatusPage;
const route_table = @import("routes.zig");
const openapi_api = @import("../api/openapi.zig");
const handleEmbeddings = @import("../api/embeddings.zig").handleEmbeddings;
const handleTokenize = @import("../api/tokenize.zig").handleTokenize;
const handleDetokenize = @import("../api/tokenize.zig").handleDetokenize;
const handleChatCompletions = chat_completions_api.handleChatCompletions;
pub const chat_completions_api = @import("../api/chat_completions.zig");
pub const completions_api = @import("../api/completions.zig");
pub const anthropic_api = @import("../api/anthropic.zig");
const handleCompletions = completions_api.handleCompletions;
const handleCacheImport = @import("../api/cache_transfer.zig").handleCacheImport;
const handleCacheExportRoute = @import("../api/cache_transfer.zig").handleExportRoute;
const cache_rdma = @import("../api/cache_rdma.zig");
const sendResponse = @import("respond.zig").sendResponse;
const sendResponseQuiet = @import("respond.zig").sendResponseQuiet;
const logHttpRequest = @import("respond.zig").logHttpRequest;
const logSafePath = @import("respond.zig").logSafePath;
const logSafeBody = @import("respond.zig").logSafeBody;
const findHeaderValue = @import("request.zig").findHeaderValue;
const apiKeyGateApplies = @import("auth.zig").apiKeyGateApplies;
const peerIsLoopback = @import("auth.zig").peerIsLoopback;
const checkCacheTransferAuth = @import("auth.zig").checkCacheTransferAuth;
const sendCacheTransferDenial = @import("auth.zig").sendCacheTransferDenial;
const lanGateApplies = @import("../lan/http.zig").lanGateApplies;
const isTunneledRequest = @import("../lan/http.zig").isTunneledRequest;
const lanShareDenial = @import("../lan/http.zig").lanShareDenial;
const handleLanProxy = @import("../lan/http.zig").handleLanProxy;
const handleProviderProxy = @import("../lan/http.zig").handleProviderProxy;
const handleProvidersReload = @import("../lan/http.zig").handleProvidersReload;
const queryParamValue = @import("auth.zig").queryParamValue;
const apiKeyAuthorized = @import("auth.zig").apiKeyAuthorized;
const encodedKeyMatches = @import("auth.zig").encodedKeyMatches;
const cookieSafe = @import("auth.zig").cookieSafe;
const loginFormKey = @import("auth.zig").loginFormKey;
const sendKeyCookie = @import("auth.zig").sendKeyCookie;
const wantsLoginPage = @import("auth.zig").wantsLoginPage;
const loginPage = @import("auth.zig").loginPage;
const loginPageHtml = @import("auth.zig").loginPageHtml;
const sendUnauthorized = @import("auth.zig").sendUnauthorized;
const sendEnsureLoadedError = @import("errors.zig").sendEnsureLoadedError;
const sendErrorResponse = @import("errors.zig").sendErrorResponse;
const ablation = @import("../api/ablation.zig");
const sendAnthropicError = anthropic_api.sendAnthropicError;
const handleAnthropicMessages = anthropic_api.handleAnthropicMessages;
pub const responses = @import("../api/responses/handler.zig");
const handleResponsesGet = responses.handleResponsesGet;
const handleResponsesDelete = responses.handleResponsesDelete;
const handleResponsesCompact = responses.handleResponsesCompact;
const handleResponses = responses.handleResponses;
const handleResponsesWebSocket = @import("../api/responses/ws.zig").handleResponsesWebSocket;

/// Every path `handleConnection` dispatches, derived from the single route table
/// (`routes.zig`) shared with `/openapi.json` and `app-web`.
/// Kept above dispatch because existence must be answerable BEFORE model resolution:
/// an unknown path on a server with no default model returns 404, not 503.
/// Every dispatch compare goes through `isRoute`, which refuses to compile a path missing here.
const ROUTE_PATHS = route_table.ROUTE_PATHS;

/// Is `path` an endpoint this server serves at all (any method)?
fn routeExists(path: []const u8) bool {
    // `/v1/responses/{id}` (GET/DELETE) is matched by prefix, not by a literal.
    if (std.mem.startsWith(u8, path, "/v1/responses/")) return true;
    for (ROUTE_PATHS) |p| if (std.mem.eql(u8, path, p)) return true;
    return false;
}

/// The LoRA gate's refusals as pure predicates: the router composes them with route and body facts,
/// and tests pin each one without a connection.
pub fn loraRouteRefusal(lora_route: bool, no_adapter_route: bool, has_lora_key: bool) ?[]const u8 {
    if (!lora_route and no_adapter_route and has_lora_key) return "this route does not apply LoRA adapters";
    return null;
}

pub fn singularLoraRefusal(post: bool, media_json_route: bool, json_body: bool, has_singular_key: bool) ?[]const u8 {
    if (post and media_json_route and json_body and has_singular_key) return "this route does not apply a singular LoRA adapter";
    return null;
}

const PackagePin = enum { ok, no_digest, mismatch };

/// Compare a selected package's base pin with the served model's effective base digest.
fn packagePinStatus(io: std.Io, lm: *registry_mod.LoadedModel, pin: *const [64]u8, allocator: std.mem.Allocator) PackagePin {
    const eff = ablation.effectiveModelDigest(io, allocator, lm) orelse return .no_digest;
    return if (std.mem.eql(u8, &eff, pin)) .ok else .mismatch;
}

const FreshLaunch = struct {
    path: []const u8,
    reference: []const u8,
    fingerprint: lora_w.AdapterFingerprint,
    manifest_hash: u64,
    scale: ?f32,
};

/// Resolve a launch adapter package for per-request reload detection. A refusal sends the named
/// error and returns null; `scale_override` replaces the package's lora default.
fn resolveLaunchFresh(
    allocator: std.mem.Allocator,
    stream: *Conn,
    path: []const u8,
    adapter_io: std.Io,
    arena: std.mem.Allocator,
    lm: *registry_mod.LoadedModel,
    ref: []const u8,
    scale_override: ?f32,
) !?FreshLaunch {
    const fresh = adapters_mod.resolve(arena, adapter_io, ref) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.AdapterNotFound => {
            try sendRequestRefusal(allocator, stream, path, 400, "AdapterNotFound", "the selected launch adapter was not found");
            return null;
        },
        else => {
            try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the selected launch adapter's manifest cannot be read");
            return null;
        },
    };
    const pkg = fresh.package orelse {
        try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the launch adapter package has no lora part");
        return null;
    };
    const lora_part = pkg.lora orelse {
        try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the launch adapter package has no lora part");
        return null;
    };
    switch (packagePinStatus(adapter_io, lm, &pkg.pin, arena)) {
        .ok => {},
        .no_digest => {
            try sendRequestRefusal(allocator, stream, path, 400, "AdapterBaseMismatch", "this model has no config.json digest for the package pin");
            return null;
        },
        .mismatch => {
            try sendRequestRefusal(allocator, stream, path, 400, "AdapterBaseMismatch", "adapter package base pin does not match the served model");
            return null;
        },
    }
    return .{
        .path = fresh.path,
        .reference = fresh.reference,
        .fingerprint = fresh.fingerprint,
        .manifest_hash = fresh.manifest_hash,
        .scale = scale_override orelse lora_part.scale,
    };
}

/// The decision head a decision request resolves: the request-selected
/// adapter package's `decision_head` part, then the selected launch adapter's (the `/v1/decisions`
/// default or a `--lora-module` alias with omitted `adapters`), then a head bundled in the model's own
/// directory. A request naming adapters replaces the launch adapter, so its paired head is never used.
fn resolveDecisionHead(
    adapter_req: adapter_request_mod.Request,
    model_dir: []const u8,
    launch_view: lora_w.LaunchView,
    launch_applies: bool,
    alias_id: u64,
    arena: std.mem.Allocator,
    io: std.Io,
) !DecisionHead {
    for (adapter_req.entries[0..adapter_req.count]) |e| {
        if (e.resolved.package) |p| if (p.decision_head) |h| return .{
            .dir = h.dir,
            .prompt = @tagName(h.prompt),
            .max_length = h.max_length,
            .batch_window_us = h.batch_window_us,
            .format = @tagName(h.format),
            .origin = .package,
        };
    }
    if (!adapter_req.present) {
        const ref: ?[]const u8 = blk: {
            if (alias_id != 0) for (launch_view.modules) |m| if (m.id == alias_id)
                break :blk if (m.reference.len > 0) m.reference else m.path;
            if (launch_applies) if (launch_view.single) |s| break :blk if (s.reference.len > 0) s.reference else s.path;
            break :blk null;
        };
        if (ref) |r| {
            // A malformed/missing launch package surfaces by name; it never silently falls back to the
            // model-level head (the request selected that adapter).
            const resolved = try adapters_mod.resolve(arena, io, r);
            if (resolved.package) |p| if (p.decision_head) |h| return .{
                .dir = h.dir,
                .prompt = @tagName(h.prompt),
                .max_length = h.max_length,
                .batch_window_us = h.batch_window_us,
                .format = @tagName(h.format),
                .origin = .launch,
            };
        }
    }
    // A bundled head ships beside the model's weights; a model without one answers "no decision head".
    return .{ .dir = try arena.dupe(u8, model_dir), .origin = .model };
}

/// One-shot log for the operator/model cache-default conflict resolved in favor of the operator shared arm.
var cache_defaults_conflict_logged = std.atomic.Value(bool).init(false);

/// A request refusal in the API's own error shape, carrying the named error reason so clients can branch.
fn sendRequestRefusal(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, status: u16, name: ?[]const u8, message: []const u8) !void {
    const status_line = switch (status) {
        401 => "401 Unauthorized",
        403 => "403 Forbidden",
        else => "400 Bad Request",
    };
    if (isRoute(path, "/v1/messages")) return anthropic_api.sendAnthropicErrorWithReason(allocator, stream, if (status == 403) "permission_error" else "invalid_request_error", message, status, name);
    if (std.mem.startsWith(u8, path, "/api/")) return sendOllamaErrorWithReason(allocator, stream, status_line, message, name);
    return @import("errors.zig").sendErrorResponseWithReason(allocator, stream, status_line, if (status == 403) "forbidden" else "invalid_request_error", message, status, name);
}

/// Text adapter fields and cache policy are local-route features: a proxied model (<id>@<provider>/<peer>) refuses them
/// rather than forwarding a host path.
const ProbeRefusal = struct { status: u16, name: []const u8, message: []const u8 };

fn proxiedAdapterFieldRefusal(keys: adapter_request_mod.Keys, nonnull_lora: bool, loopback: bool) ?ProbeRefusal {
    if (keys.adapters or nonnull_lora) {
        if (!loopback) {
            const plural_only = keys.lora_plural and !keys.adapters;
            return .{ .status = 403, .name = if (plural_only) "LoraPathsLocalOnly" else "AdaptersLocalOnly", .message = if (plural_only) "LoRA paths are served only to this machine" else "adapters are selectable only from this machine" };
        }
        return .{ .status = 400, .name = "UnsupportedAdapterKindOnRoute", .message = "adapters are not applied to a proxied model" };
    }
    if (keys.cache) return .{ .status = 400, .name = "CachePolicyNotServed", .message = "cache policy is not served on a proxied model" };
    return null;
}

fn refuseProxiedAdapterFields(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, body: []const u8) !bool {
    const keys = adapter_request_mod.topLevelKeys(body);
    var proxy_arena: ?std.heap.ArenaAllocator = null;
    defer if (proxy_arena) |*a| a.deinit();
    var nonnull_lora = false;
    if (keys.lora) {
        proxy_arena = std.heap.ArenaAllocator.init(allocator);
        nonnull_lora = adapter_request_mod.hasNonNullLoraFields(proxy_arena.?.allocator(), body);
    }
    const r = proxiedAdapterFieldRefusal(keys, nonnull_lora, peerIsLoopback(stream)) orelse return false;
    try sendRequestRefusal(allocator, stream, path, r.status, r.name, r.message);
    return true;
}

/// The per-route adapter acceptance table: ablation only on chat/completions; cache never on decisions/systemone.
pub fn adapterRouteOptions(path: []const u8, decision_post: bool) struct { allow_ablation: bool, allow_cache: bool } {
    return .{
        .allow_ablation = !decision_post and (isRoute(path, "/v1/chat/completions") or isRoute(path, "/v1/completions")),
        .allow_cache = !decision_post,
    };
}

fn decisionPostRoute(method: []const u8, path: []const u8) bool {
    return std.mem.eql(u8, method, "POST") and (isRoute(path, "/v1/decisions") or isRoute(path, "/v1/systemone"));
}

fn isMediaJsonRoute(path: []const u8) bool {
    return isRoute(path, "/v1/images/generations") or isRoute(path, "/v1/images/edits") or
        isRoute(path, "/v1/audio/music-generations") or isRoute(path, "/v1/audio/sound-generations") or
        isRoute(path, "/v1/video/generations") or isRoute(path, "/v1/3d/generations");
}

/// The routes whose main dispatch reaches the adapter/cache parser (decision POSTs and text-generation routes
/// except transcriptions). Every other route must refuse adapter/cache fields before any early return.
pub fn adapterBlockRoute(method: []const u8, path: []const u8) bool {
    return (isTextGenRoute(method, path) and !isRoute(path, "/v1/audio/transcriptions")) or decisionPostRoute(method, path);
}

/// `/health`: `ok` only once the model serves at full speed, so a client that waits for it measures no start-up.
pub fn healthReply(gpu_lost: bool, startup_pending: u32) struct { status: []const u8, body: []const u8 } {
    if (gpu_lost) return .{ .status = "503 Service Unavailable", .body = "{\"status\":\"gpu context lost\"}" };
    if (startup_pending > 0) return .{ .status = "503 Service Unavailable", .body = "{\"status\":\"warming\"}" };
    return .{ .status = "200 OK", .body = "{\"status\":\"ok\"}" };
}

/// `path == p` for a dispatched literal `p`; a `p` missing from ROUTE_PATHS does not compile.
pub fn isRoute(path: []const u8, comptime p: []const u8) bool {
    comptime {
        @setEvalBranchQuota(20_000);
        if (!routeExists(p)) @compileError("dispatched path missing from ROUTE_PATHS: " ++ p);
    }
    return std.mem.eql(u8, path, p);
}

pub const max_media_request_bytes: usize = 512 * 1024 * 1024;

/// A coding agent keeps its screenshots in the history, as base64: chat takes what media takes.
pub const max_request_bytes: usize = max_media_request_bytes;

/// A decision prompt keeps at most `max_len` state tokens, so a larger body only
/// buys tokenizer work on the inference thread.
pub const max_decision_request_bytes: usize = 4 * 1024 * 1024;
pub const max_cache_transfer_body_bytes: usize = 4 * 1024 * 1024 * 1024;
pub const max_cache_export_bytes: usize = max_cache_transfer_body_bytes;

/// Per-route request-body cap. Media bodies are base64 payloads — a single
/// ref2va reference video is ~100 MB of JPEG frames, three plus full-res
/// reference images approach 500 MB (issue #151) — and a vision agent's chat
/// history carries its screenshots the same way. Only a decision prompt is small.
pub fn maxRequestBytesFor(target: []const u8) usize {
    const path = target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len];
    if (isRoute(path, "/v1/cache/import")) return max_cache_transfer_body_bytes + 16 * 1024;
    if (cache_rdma.isRdmaPath(path)) return 1024 * 1024;
    for ([_][]const u8{ "/v1/images/", "/v1/video/", "/v1/audio/", "/v1/3d/" }) |p|
        if (std.mem.startsWith(u8, path, p)) return max_media_request_bytes;
    if (isRoute(path, "/v1/decisions") or isRoute(path, "/v1/systemone")) return max_decision_request_bytes;
    return max_request_bytes;
}

/// The 413 names BOTH numbers it compared (context-overflow-400 class): a
/// refusal that only names the cap reads as "this should have worked".
pub fn payloadTooLargeMessage(buf: []u8, got: usize, cap: usize) []const u8 {
    const mb = 1024 * 1024;
    return std.fmt.bufPrint(buf, "Request body too large: {d} MB exceeds this endpoint's {d} MB limit", .{
        got / mb + @intFromBool(got % mb != 0), cap / mb,
    }) catch "Request body too large";
}

fn keyGateCovers(stream: *const Conn, method: []const u8, path: []const u8) bool {
    return apiKeyGateApplies(http_server.g_api_key != null, http_server.g_api_key_strict, peerIsLoopback(stream)) and
        !std.mem.eql(u8, method, "OPTIONS") and
        !(std.mem.eql(u8, method, "GET") and isRoute(path, "/health"));
}

fn sendKeyRefusal(stream: *Conn, method: []const u8, path: []const u8, raw_headers: []const u8, raw_path: []const u8) !void {
    log.debug("{s} {s} -> 401 (missing/invalid API key)\n", .{ method, path });
    if (wantsLoginPage(method, path, raw_headers))
        try sendResponse(stream, "401 Unauthorized", "text/html; charset=utf-8", loginPage(raw_headers, raw_path))
    else
        try sendUnauthorized(stream);
}

/// The login form's POST carries a key of at most 512 encoded bytes.
const LOGIN_FORM_MAX_BYTES = 4096;

fn isCacheRoute(path: []const u8) bool {
    return isRoute(path, "/v1/cache/export") or isRoute(path, "/v1/cache/import");
}

fn isCacheTransferPath(path: []const u8) bool {
    return isCacheRoute(path) or cache_rdma.isRdmaPath(path);
}

/// The key gate on the head alone, so a client without the key gets no `100 Continue` and no
/// buffer for its body. Only the login form, which carries its key in the body, is let through.
fn refusedBeforeBody(stream: *Conn, head: *const RequestHead) !bool {
    const raw_headers = head.bytes();
    const line_end = std.mem.indexOf(u8, raw_headers, "\r\n") orelse return false;
    var it = std.mem.splitScalar(u8, raw_headers[0..line_end], ' ');
    const method = it.next() orelse return false;
    const raw_path = it.next() orelse return false;
    const path = raw_path[0 .. std.mem.indexOfScalar(u8, raw_path, '?') orelse raw_path.len];
    if (isCacheTransferPath(path)) return false;
    if (!keyGateCovers(stream, method, path) or apiKeyAuthorized(raw_headers, raw_path)) return false;
    const content_type = findHeaderValue(raw_headers, "content-type") orelse "";
    if (std.mem.eql(u8, method, "POST") and isRoute(path, "/") and
        std.mem.startsWith(u8, content_type, "application/x-www-form-urlencoded") and
        head.content_length <= LOGIN_FORM_MAX_BYTES) return false;
    try sendKeyRefusal(stream, method, path, raw_headers, raw_path);
    return true;
}

pub fn handleConnection(
    allocator: std.mem.Allocator,
    stream: *Conn,
) !void {
    // Plan 05: resolve which model this request targets. The registry was
    // set up in `serve()`; per-POST routing happens after we read the body
    // and parse out the optional `"model"` field. For Phase C we use the
    // default model for everything (only one is loaded), but the plumbing
    // is in place for Phase D's hot-load path.
    const registry = http_server.global_registry orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Server not ready", 503);
        return;
    };
    var head: RequestHead = .{};
    if (!try readHead(stream, &head, REQUEST_READ_LIMIT_MS)) return;
    if (try refusedBeforeBody(stream, &head)) return drainBody(stream, &head, REQUEST_READ_LIMIT_MS);
    const raw = (try readBody(allocator, stream, &head, REQUEST_READ_LIMIT_MS)) orelse return;
    defer raw.deinit(allocator);
    // The request's ablation key points into `raw.buf`.
    defer stream.clearAblation();
    const total_read = raw.len;
    const header_end_pos = raw.header_end;
    const request = raw.buf[0..total_read];
    const first_line_end = std.mem.indexOf(u8, request, "\r\n") orelse return;
    const first_line = request[0..first_line_end];

    var line_iter = std.mem.splitScalar(u8, first_line, ' ');
    const method = line_iter.next() orelse return;
    const raw_path = line_iter.next() orelse return;
    // Strip query string for route matching (e.g. /v1/messages?beta=true -> /v1/messages)
    const path = if (std.mem.indexOf(u8, raw_path, "?")) |qpos| raw_path[0..qpos] else raw_path;
    stream.decision_route = isRoute(path, "/v1/decisions") or isRoute(path, "/v1/systemone");
    const request_body = if (total_read > header_end_pos) request[header_end_pos..total_read] else "";
    // Needed before model resolution, not just at the handler: `/v1/images/edits`
    // carries its model in a multipart FIELD, which only the content-type's
    // boundary lets us find (`parseModelFromRequest`).
    const request_content_type = findHeaderValue(request[0..header_end_pos], "content-type") orelse "";
    logHttpRequest(method, logSafePath(raw_path), logSafeBody(method, path, request_content_type, request_body));
    if (!isRoute(path, "/v1/cache/import") and multipart.boundaryFromContentType(request_content_type) == null and jsonNestingDepth(request_body) > MAX_JSON_DEPTH) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request JSON nests deeper than 4096 levels", 400);
        return;
    }
    stream.noteRequestHeadersAt(request[0..header_end_pos], raw.header_read_ms);
    if (cache_rdma.isRdmaPath(path)) {
        try cache_rdma.handleRequest(allocator, stream, method, raw_path, path, request[0..header_end_pos], request_body);
        return;
    }
    const cache_internal = isCacheRoute(path);
    if (cache_internal) {
        const verdict = checkCacheTransferAuth(http_server.g_cache_transfer, stream.stream.socket.address, request[0..header_end_pos], raw_path);
        if (verdict != .allowed) {
            try sendCacheTransferDenial(allocator, stream, verdict);
            return;
        }
        if (!std.mem.eql(u8, method, "POST")) {
            try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Unknown endpoint", 404);
            return;
        }
        if (stream.cache_deadline_invalid) {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "X-Cache-Deadline-Ms must be a positive decimal integer", 400);
            return;
        }
    }

    // ── API-key auth gate. When --api-key is set, every NON-LOOPBACK request
    //    requires the key (the OpenAI/Anthropic/Ollama APIs AND the index page
    //    + metrics panel/feed) — EXCEPT `/health` and CORS preflight, which
    //    load balancers and browsers must reach unauthenticated. Loopback is
    //    trusted (the local app connects via 127.0.0.1), so it's exempt: the app
    //    + a local browser never need credentials, and the key protects network
    //    exposure. Browser-facing pages get a `WWW-Authenticate: Basic`
    //    challenge so the index + metrics panel prompt for the key; API clients
    //    pass Bearer / x-api-key. null key ⇒ fully open. See `apiKeyAuthorized`.
    if (!cache_internal and keyGateCovers(stream, method, path)) {
        const raw_headers = request[0..header_end_pos];
        if (loginFormKey(method, path, request_content_type, request_body)) |k| {
            if (encodedKeyMatches(k, http_server.g_api_key.?)) return sendKeyCookie(stream, k);
            return sendResponse(stream, "401 Unauthorized", "text/html; charset=utf-8", loginPageHtml("<p class=err>That key was not accepted. Try again.</p>"));
        }
        if (!apiKeyAuthorized(raw_headers, raw_path)) return sendKeyRefusal(stream, method, path, raw_headers, raw_path);
        // A page opened with `?api_key=` trades it for the cookie, so the key leaves the address bar.
        if (wantsLoginPage(method, path, raw_headers)) {
            if (queryParamValue(raw_path, "api_key") orelse queryParamValue(raw_path, "key")) |k| {
                if (cookieSafe(k) and encodedKeyMatches(k, http_server.g_api_key.?)) return sendKeyCookie(stream, k);
            }
        }
    }

    // ── LAN sharing gate. With sharing ON and no --api-key set, a non-loopback
    //    client gets exactly the shared inference surface: allowlisted routes
    //    (lan.routeClass) on shared models only. With a key set, unauthorized
    //    non-loopback requests already died above and key-holders keep full
    //    access — so this gate only exists in keyless mode.
    if (!cache_internal and lanGateApplies(stream)) {
        if (lanShareDenial(http_server.g_lan.?, registry, method, path, request_body, request_content_type, isTunneledRequest(request[0..header_end_pos]))) |denial| {
            log.debug("{s} {s} -> 403 (lan: {s})\n", .{ method, path, denial });
            try sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", denial, 403);
            return;
        }
    }

    // ── Plan 05: routes that don't depend on a loaded model (connectivity
    //    probes + CORS preflight + listing endpoints). Handle these BEFORE
    //    `scheduler.ensureLoaded` so they don't trigger a cold load of the
    //    default model just to read metadata. `/v1/models` and the GET-side
    //    of the Responses API are pure registry/store reads — no model
    //    needed.
    // The lossy reuse-stale header is loopback-only on every route, including early/proxied ones.
    if (stream.kv_reuse_stale and !peerIsLoopback(stream)) {
        try sendRequestRefusal(allocator, stream, path, 403, "CachePolicyLocalOnly", "lossy cache policies are served only to this machine");
        return;
    }
    // Every route returning before the adapter block still refuses adapter/cache fields: the mechanism is
    // loopback-only and served only on the listed inference routes (media keeps its own LoRA grammar).
    {
        const early_keys = adapter_request_mod.topLevelKeys(request_body);
        if ((early_keys.anyAdapterField() or early_keys.cache or early_keys.ablation) and !adapterBlockRoute(method, path)) {
            const loopback = peerIsLoopback(stream);
            if (early_keys.ablation) {
                try sendRequestRefusal(allocator, stream, path, 400, "BadAdapters", "the raw ablation request field was removed; select an ablation package with adapters");
                return;
            }
            if (early_keys.adapters) {
                if (!loopback) {
                    try sendRequestRefusal(allocator, stream, path, 403, "AdaptersLocalOnly", "adapters are selectable only from this machine");
                } else {
                    try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", "this route does not apply adapters");
                }
                return;
            }
            if (isMediaJsonRoute(path)) {
                if (early_keys.cache) {
                    try sendRequestRefusal(allocator, stream, path, 400, "CachePolicyNotServed", "cache policy is not served on this route");
                    return;
                }
            } else {
                var gate_arena = std.heap.ArenaAllocator.init(allocator);
                defer gate_arena.deinit();
                const outcome = adapter_request_mod.parse(gate_arena.allocator(), std.Io.Threaded.global_single_threaded.io(), request_body, .{
                    .loopback = loopback,
                    .allow_adapters = false,
                    .allow_ablation = false,
                    .allow_cache = true,
                }) catch {
                    try sendErrorResponse(allocator, stream, "500 Internal Server Error", "server_error", "adapter request failed", 500);
                    return;
                };
                switch (outcome) {
                    .ok => {
                        if (early_keys.cache) {
                            try sendRequestRefusal(allocator, stream, path, 400, "CachePolicyNotServed", "cache policy is not served on this route");
                            return;
                        }
                    },
                    .refused => |r| {
                        try sendRequestRefusal(allocator, stream, path, r.status, r.name, r.message);
                        return;
                    },
                }
            }
        }
    }
    if (std.mem.eql(u8, method, "HEAD") and isRoute(path, "/")) {
        log.debug("HEAD / -> 200\n", .{});
        try sendResponse(stream, "200 OK", "text/plain", "");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/health")) {
        const reply = healthReply(mlx.gpuContextLost(), startup_work.pending());
        log.debug("GET  /health -> {s}\n", .{reply.status});
        try sendResponse(stream, reply.status, "application/json", reply.body);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/openapi.json")) {
        log.debug("GET  /openapi.json -> 200\n", .{});
        const body = try openapi_api.renderJson(allocator);
        defer allocator.free(body);
        try sendResponseQuiet(stream, "200 OK", "application/json", body);
        return;
    }
    // The console. It belongs here, above resolution, for the same reason
    // /v1/models does: it IS the model picker, so it has to render before
    // anything is loaded. Dispatched after resolution it rendered one
    // *LoadedModel and a headless boot (`mlx-serve serve`, and every
    // app-launched server) answered 503 "No default model configured" at the
    // root — the first page a person opens. Everything it renders from
    // the model it now fetches from /v1/models + /props client-side.
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/")) {
        log.debug("GET  / -> 200 (console)\n", .{});
        try handleStatusPage(stream);
        return;
    }
    // Prometheus scrape endpoint. 503 when --metrics is off. Behind the global
    // API-key gate above when --api-key is set (auth already enforced here).
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/metrics")) {
        if (http_server.g_metrics) |m| {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            try instr.renderPrometheus(m, &out.writer);
            try model_queue.renderPrometheus(stream.io, &out.writer);
            // Quiet: don't dump the ~3 KB scrape body every 2 s at debug level.
            try sendResponseQuiet(stream, "200 OK", "text/plain; version=0.0.4; charset=utf-8", out.written());
        } else {
            try sendResponse(stream, "503 Service Unavailable", "text/plain", "metrics not enabled (start with --metrics)");
        }
        return;
    }
    // JSON feed — drives the console's Monitoring pane. Behind the
    // global API-key gate above when --api-key is set (same-origin browser
    // fetch inherits the page's Basic credentials).
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/metrics.json")) {
        if (http_server.g_metrics) |m| {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            var sessions: [2 * instr.MAX_SESSIONS]instr.Session = undefined;
            try instr.renderJson(m, liveSessions(registry, &sessions), &out.writer);
            // Quiet: the index panel polls this ~1 Hz — don't log the body.
            try sendResponseQuiet(stream, "200 OK", "application/json", out.written());
        } else {
            try sendResponse(stream, "503 Service Unavailable", "application/json", "{\"error\":\"metrics not enabled — start with --metrics\"}");
        }
        return;
    }
    if (std.mem.eql(u8, method, "OPTIONS")) {
        log.debug("OPTIONS {s} -> 204\n", .{path});
        try sendResponse(stream, "204 No Content", "text/plain", "");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/v1/models")) {
        log.debug("GET  /v1/models -> 200\n", .{});
        // A keyless LAN peer sees only shared models and never the remote
        // stubs (a mirrored entry would invite multi-hop loops). Peer
        // discovery fetches self-identify with the X-MLX-LAN marker and get
        // the SAME filtered view even over loopback — two servers on one Mac
        // resolve each other loopback-first, and the unfiltered list leaked
        // remote stubs into `@a@b` re-export chains.
        try handleModels(allocator, stream, lanGateApplies(stream) or
            (http_server.g_lan != null and isTunneledRequest(request[0..header_end_pos])));
        return;
    }
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/launch")) {
        try handleLaunchScript(allocator, stream, raw_path, request[0..header_end_pos], lanGateApplies(stream));
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.startsWith(u8, path, "/v1/responses/")) {
        const id = path["/v1/responses/".len..];
        try handleResponsesGet(allocator, stream, id);
        return;
    }
    if (std.mem.eql(u8, method, "DELETE") and std.mem.startsWith(u8, path, "/v1/responses/")) {
        const id = path["/v1/responses/".len..];
        try handleResponsesDelete(allocator, stream, id);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/responses/compact")) {
        // Compaction is a pure data transformation — no model load needed.
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleResponsesCompact(allocator, stream, body);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/load-model")) {
        // Phase E: explicit cold-load. Keep strict semantics — unknown ids
        // get a 404 here even though the main dispatch path below falls
        // back to default for SDK compatibility.
        log.debug("POST /v1/load-model -> 200\n", .{});
        try handleLoadModelStrict(allocator, stream, request_body);
        return;
    }
    // Any method: a status route never reaches `ensureLoaded`, whatever its body names.
    if (isRoute(path, "/v1/load-progress")) {
        const body = renderLoadProgressBody(allocator, stream.io) catch |err| switch (err) {
            error.RegistryNotReady => return sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Registry not ready", 503),
            else => return err,
        };
        defer allocator.free(body);
        try sendResponse(stream, "200 OK", "application/json", body);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/unload-model")) {
        // Free a model's resident GPU state (the app's load→generate→unload
        // default). The stub stays registered so it can reload. Idempotent.
        log.debug("POST /v1/unload-model -> 200\n", .{});
        try handleUnloadModelStrict(allocator, stream, request_body);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/providers/reload")) {
        try handleProvidersReload(allocator, stream);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/v1/providers")) {
        const body = if (http_server.g_providers) |p| try p.statusJson(allocator) else try allocator.dupe(u8, "{\"providers\":[]}");
        defer allocator.free(body);
        try sendResponse(stream, "200 OK", "application/json", body);
        return;
    }
    if (isRoute(path, "/v1/recall")) {
        // A status read over the persistent token-id records: dispatched
        // before any model resolution (like /v1/providers) so a poll never
        // cold-loads a model, and answers with no model at all.
        const recall_api = @import("../api/recall.zig");
        if (std.mem.eql(u8, method, "GET")) {
            try recall_api.handleGet(allocator, stream);
            return;
        }
        if (std.mem.eql(u8, method, "DELETE")) {
            try recall_api.handleDelete(allocator, stream);
            return;
        }
        try sendErrorResponse(allocator, stream, "405 Method Not Allowed", "method_not_allowed", "GET or DELETE /v1/recall", 405);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/models/rescan")) {
        // Absorb models downloaded AFTER boot (the Model Browser pulls while
        // the server runs; discovery only walks the roots at startup).
        try handleModelsRescan(allocator, stream);
        return;
    }

    // ── Ollama-compatible API (/api/*): endpoints that must not trigger a
    //    model load (version/tags/ps/show/pull/unsupported) are handled
    //    here; /api/chat, /api/generate and /api/embed(dings) fall through
    //    to the model-resolution path below. Glue lives at the bottom of
    //    this file; pure translation in src/host/api/ollama/translate.zig.
    if (std.mem.startsWith(u8, path, "/api/")) {
        if (try handleOllamaEarly(allocator, stream, method, path, request_body)) return;
    }

    // ── Plan 05 Phase D: resolve the request's target model via the
    //    scheduler (which delegates the fast path to registry.ensureLoaded
    //    and handles cold-load + eviction internally). Absent `model`
    //    field → default. Unknown id → 404. Unloaded id with no room and
    //    no LRU victim → 503 (NotEnoughMemory). Block-until-loaded is
    //    intentional; clients targeting an unloaded model should set a
    //    longer request timeout (or hit /v1/load-model first).
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    // Strip whatever the client passed in `"model":"..."` — except when the
    // id literally matches one we've discovered, in which case we honor it
    // and route. The OpenAI / Anthropic ecosystem commonly sends marketing
    // names like "gpt-4" or "claude-opus-4-x" expecting the local server to
    // just respond with whatever it has loaded; the multi-model registry's
    // strict-id semantics are opt-in by sending an id we registered.
    // Swift's JSON writers escape '/' as '\\/' (Foundation does this
    // unconditionally, both JSONSerialization and JSONEncoder). That is legal
    // JSON, but the id is read out of the RAW body, so an HF-style `org/repo`
    // id arrived as `Runpod\\/FLUX.2-…`, matched nothing in the registry, and
    // silently fell through to the default model — a 400 "does not support
    // this media modality" on the gen endpoints, and a wrong-model answer on
    // chat (live from the iPhone app). Canonicalise once, here,
    // so every consumer below (proxy, peek, ensureLoaded) sees the real id.
    var model_id_buf: [512]u8 = undefined;
    var query_model_buf: [512]u8 = undefined;
    // The proxies splice over the value as written, so they also get the raw slice.
    const body_model = if (isRoute(path, "/v1/cache/import")) null else parseModelFromRequest(request_body, request_content_type);
    var requested_model_id = lan_mod.unescapeJsonSlashes(
        &model_id_buf,
        body_model orelse queryModel(&query_model_buf, raw_path) orelse "",
    );
    // ── LAN-discovered remote model (`<id>@<peer>`) → proxy the request to
    //    its host byte-for-byte, model field rewritten to the bare id.
    //    Any DIRECT client may initiate the hop (loopback app, the
    //    agent-sandbox VM over its NAT interface, LAN clients); a request
    //    that itself arrived through a peer's tunnel never hops again —
    //    that marker, not loopback-ness, is the multi-hop bound. A
    //    registered LOCAL id containing '@' keeps winning via the peek; an
    //    offline peer is an honest 404, never a silent local-default answer.
    // ── Configured provider (`<id>@<provider>`) → proxied to its
    //    /v1/chat/completions with the provider's key. Checked before the LAN
    //    table: a provider is a URL the user typed, a peer is discovered.
    if (cache_internal and lan_mod.splitRemoteId(requested_model_id) != null and registry.peek(requested_model_id) == null) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Cache transfer cannot target a remote proxied model", 400);
        return;
    }
    if (!cache_internal) if (http_server.g_providers) |prov| if (lan_mod.splitRemoteId(requested_model_id)) |rid| if (prov.isProvider(rid.peer) and
        !isTunneledRequest(request[0..header_end_pos]) and registry.peek(requested_model_id) == null)
    {
        if (try refuseProxiedAdapterFields(allocator, stream, path, request_body)) return;
        if (try refuseProxiedAblation(allocator, stream, path, request_body)) return;
        try handleProviderProxy(allocator, stream, prov, path, request_body, body_model, requested_model_id);
        return;
    };
    if (!cache_internal and http_server.g_lan != null and lan_mod.splitRemoteId(requested_model_id) != null and
        !isTunneledRequest(request[0..header_end_pos]) and registry.peek(requested_model_id) == null)
    {
        if (try refuseProxiedAdapterFields(allocator, stream, path, request_body)) return;
        if (try refuseProxiedAblation(allocator, stream, path, request_body)) return;
        try handleLanProxy(allocator, stream, http_server.g_lan.?, method, raw_path, request_body, body_model, requested_model_id);
        return;
    }
    const text_gen = isTextGenRoute(method, path);
    // A `+glp` id names its base model, steered; every submit surface reads the flag off the conn.
    stream.glp = false;
    if (request_model.glpBase(requested_model_id, path)) |base| {
        requested_model_id = base;
        stream.glp = true;
    }
    // The request's adapter, off the RAW client string (the resolution below maps an alias to its base
    // entry): every submit surface reads it off the conn.
    stream.adapter_id = request_model.adapterIdFor(registry, requested_model_id, path);
    stream.adapter_explicit = false;
    stream.fallback_from = null;
    stream.cache_namespace = null;
    stream.cache_reuse_stale = null;
    stream.adapter_base_epoch = null;
    stream.decision_head = null;
    switch (resolveRequestModelId(registry, &request_model.g_model_aliases, requested_model_id, path)) {
        .id => |id| requested_model_id = id,
        .unknown_path => {
            try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "No model is registered at that path; load it first with POST /v1/load-model", 404);
            return;
        },
        // Unknown name — fall back to the default model rather than 404, so
        // off-the-shelf SDK clients keep working, unless the operator opted out.
        .unknown_name => {
            if (http_server.g_strict_model_ids and routeExists(path)) {
                try sendUnknownModel(allocator, stream, path);
                return;
            }
            if (requested_model_id.len > 0) stream.fallback_from = requested_model_id;
            requested_model_id = "";
        },
    }
    // Request-level adapters: the `adapters` field names local adapter packages applied only to this request.
    // Omitted = the surface default (base model; the launch adapter for decisions); `[]` = force the base model.
    // The spec is registered only after the model's capability gate passes, so a refused request leaves no entry.
    const adapter_io = std.Io.Threaded.global_single_threaded.io();
    var adapter_req: adapter_request_mod.Request = .{};
    var adapter_arena = std.heap.ArenaAllocator.init(allocator);
    defer adapter_arena.deinit();
    const adapter_keys = adapter_request_mod.topLevelKeys(request_body);
    const media_json_route = isMediaJsonRoute(path);
    const adapter_loopback = peerIsLoopback(stream);
    var pending_lora: ?struct { path: []const u8, reference: []const u8, scale: ?f32, manifest_hash: u64, fingerprint: lora_w.AdapterFingerprint } = null;
    // Transcriptions submit no adapter id, so adapters there would register an adapter nobody applies.
    const decision_post = decisionPostRoute(method, path);
    const lora_route = adapterBlockRoute(method, path);
    // A route that cannot apply an adapter must refuse the field, not silently ignore it.
    const no_adapter_route = isRoute(path, "/v1/embeddings") or isRoute(path, "/api/embed") or isRoute(path, "/api/embeddings") or
        isRoute(path, "/v1/audio/transcriptions") or isRoute(path, "/v1/audio/speech") or
        isRoute(path, "/v1/cache/export") or isRoute(path, "/v1/cache/import") or
        isRoute(path, "/tokenize") or isRoute(path, "/detokenize") or isRoute(path, "/v1/models") or isRoute(path, "/props") or
        (!std.mem.eql(u8, method, "POST") and (isRoute(path, "/v1/decisions") or isRoute(path, "/v1/systemone") or isRoute(path, "/v1/responses")));
    // Non-loopback adapter fields are 403 on every route (media plural/singular grammar keeps its own rules).
    if (!lora_route and !adapter_loopback) {
        if (adapter_keys.adapters or (adapter_keys.lora and !adapter_keys.lora_plural and !media_json_route and adapter_request_mod.hasNonNullLoraFields(adapter_arena.allocator(), request_body))) {
            try sendRequestRefusal(allocator, stream, path, 403, "AdaptersLocalOnly", "adapters are selectable only from this machine");
            return;
        }
        if (adapter_keys.lora_plural and !media_json_route and adapter_request_mod.hasNonNullLoraFields(adapter_arena.allocator(), request_body)) {
            try sendRequestRefusal(allocator, stream, path, 403, "LoraPathsLocalOnly", "LoRA paths are served only to this machine");
            return;
        }
    }
    const has_lora_fields = if (!lora_route and no_adapter_route and adapter_keys.lora) adapter_request_mod.hasNonNullLoraFields(adapter_arena.allocator(), request_body) else false;
    if (loraRouteRefusal(lora_route, no_adapter_route, has_lora_fields)) |msg| {
        try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", msg);
        return;
    }
    // Media routes own the plural grammar: a singular field on a JSON body is refused, never silently
    // ignored. A multipart body is translated first (the edits handler checks its JSON form).
    var lead: usize = 0;
    while (lead < request_body.len and (request_body[lead] == ' ' or request_body[lead] == '\t' or request_body[lead] == '\n' or request_body[lead] == '\r')) lead += 1;
    const json_body = std.mem.indexOf(u8, request_content_type, "application/json") != null or
        (lead < request_body.len and request_body[lead] == '{');
    if (singularLoraRefusal(std.mem.eql(u8, method, "POST"), media_json_route, json_body, media_mod.hasTopLevelSingularLoraKeyScanned(request_body))) |msg| {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return;
    }
    if (lora_route) {
        // Decision-route gate before resolution/parse: a media decision plugin refuses any adapters selection
        // before names/manifests are read. The target id is resolved first so an unloaded pack (or an omitted
        // model id resolving to the default) is still gated.
        var gate_id: []const u8 = requested_model_id;
        if (gate_id.len == 0 or std.mem.eql(u8, gate_id, "mlx-serve")) {
            registry.mutex.lockUncancelable(stream.io);
            gate_id = registry.default_id;
            registry.mutex.unlock(stream.io);
        }
        // Facts are copied under ONE registry hold: a borrowed peek pointer must never be dereferenced
        // after the lock drops (an unload can free it). An unloaded stub has no config yet, so the seam
        // question is deferred to the post-load gate instead of refusing a cold decision+adapter load.
        var gate_media_plugin = false;
        var gate_seam_ok = true;
        if (gate_id.len > 0) {
            registry.mutex.lockUncancelable(stream.io);
            defer registry.mutex.unlock(stream.io);
            if (registry.peekLocked(gate_id)) |plm| {
                gate_media_plugin = plm.media_plugin != null;
                if (plm.config != null) gate_seam_ok = registry_mod.decisionTrunkCapable(plm) and plm.media_plugin == null and plm.transformer != null;
            }
        }
        // A media decision plugin refuses package selection (`adapters`) and cache policy only; its own media
        // `lora_path`/`lora_paths` grammar stays unchanged (design doc §Route matrix).
        if (decision_post and gate_media_plugin) {
            if (adapter_keys.adapters) {
                if (!adapter_loopback) {
                    try sendRequestRefusal(allocator, stream, path, 403, "AdaptersLocalOnly", "adapters are selectable only from this machine");
                } else {
                    try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", "this model does not serve request-level adapters on /v1/decisions");
                }
                return;
            }
            if (adapter_keys.cache) {
                try sendRequestRefusal(allocator, stream, path, 400, "CachePolicyNotServed", "cache policy is not served on decisions routes");
                return;
            }
        } else {
            const route_opts = adapterRouteOptions(path, decision_post);
            const outcome = adapter_request_mod.parse(adapter_arena.allocator(), adapter_io, request_body, .{
                .loopback = adapter_loopback,
                .allow_adapters = true,
                .allow_ablation = route_opts.allow_ablation,
                .allow_cache = route_opts.allow_cache,
                .allow_decision_head = decision_post,
                .decision_seam_ok = if (decision_post) gate_seam_ok else true,
            }) catch {
                try sendErrorResponse(allocator, stream, "500 Internal Server Error", "server_error", "adapter request failed", 500);
                return;
            };
            switch (outcome) {
                .ok => |r| adapter_req = r,
                .refused => |r| {
                    try sendRequestRefusal(allocator, stream, path, r.status, r.name, r.message);
                    return;
                },
            }
        }
    } else {
        // Media routes keep their plural `lora_paths` grammar; the new text fields are refused there and everywhere
        // else that does not apply adapters.
        if (adapter_keys.adapters) {
            try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", "this route does not apply adapters");
            return;
        }
        if (adapter_keys.cache) {
            try sendRequestRefusal(allocator, stream, path, 400, "CachePolicyNotServed", "cache policy is not served on this route");
            return;
        }
    }
    for (adapter_req.entries[0..adapter_req.count]) |ae| {
        if (!ae.resolved.under_root) log.info("[adapter] absolute path resolved: {s}\n", .{ae.resolved.path});
    }

    // A headless server can promote a different default while a request waits, or between turns.
    if (requested_model_id.len == 0 or std.mem.eql(u8, requested_model_id, "mlx-serve")) {
        registry.mutex.lockUncancelable(stream.io);
        requested_model_id = registry.default_id;
        registry.mutex.unlock(stream.io);
        if (stream.fallback_from) |from| {
            if (routeExists(path) and requested_model_id.len > 0) noteModelFallback(method, path, from, requested_model_id);
        }
    }
    if (stream.glp and !glpServed(registry, stream.io, requested_model_id)) {
        try sendBadRequest(allocator, stream, path, "No GLP vector for this model: enable one in its Model Settings (GET /v1/models lists the +glp variants)");
        return;
    }
    // Text-gen route aimed at a KNOWN non-text model: reject before
    // ensureLoaded, or the request cold-loads a multi-GB media model just
    // to earn its 400. The post-load `text_gen_reject` below stays the
    // authoritative crash barrier (this peek can't see `--model` primaries
    // with no arch hint until they're resident).
    if (requested_model_id.len > 0 and (isTextGenRoute(method, path) or cache_internal)) {
        // Entry and snapshot under ONE hold — plain `peek` unlocks before it
        // returns. `arch_hint` outlives the unlock: entry-owned, freed in
        // `deinit`.
        const target: ?TextGenTarget = blk: {
            registry.mutex.lockUncancelable(stream.io);
            defer registry.mutex.unlock(stream.io);
            const peeked = registry.peekLocked(requested_model_id) orelse break :blk null;
            break :blk textGenTargetOf(peeked);
        };
        if (target) |t| {
            if (textGenRejectReason(t)) |reason| {
                try sendBadRequest(allocator, stream, path, reason);
                return;
            }
        }
    }
    // An endpoint that doesn't exist is a 404, and it must cost NOTHING to say
    // so. Resolution runs ahead of dispatch, so this has to be answered here
    // rather than inside one of `ensureLoaded`'s error arms: with a resolvable
    // `model` in the body, resolution SUCCEEDS — cold-loading the checkpoint —
    // and the unknown path only 404s afterwards. `POST /v1/load` (the route is
    // /v1/load-model) cost 2m42s and 121 GB resident for a typo, and the same
    // one-liner pins the box for anyone who sends it. Placed below the LAN
    // proxy so a `<id>@<peer>` hop is unchanged, and above every load.
    if (!routeExists(path)) {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Unknown endpoint", 404);
        return;
    }
    // `GET /props` is a STATUS read, and falling into `ensureLoaded` makes a
    // poll cold-load the model. With idle eviction on that is a loop: the sweep
    // hands the memory back and the next poll takes it straight again (the app's
    // tray polls every 3s). Nothing resident means nothing to report — the same
    // body the `NoDefaultModel` arm below already sends.
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/props")) {
        if (!isResident(registry, stream.io, requested_model_id)) {
            try handlePropsNoModel(allocator, stream);
            return;
        }
    }
    // A body its handler can only refuse must not load a model to earn that 400 (a client's probe
    // reloaded the 70 GB default its user had just unloaded). Parsed only when a load would follow.
    if (text_gen and !isResident(registry, stream.io, requested_model_id)) {
        if (bodyRejectReason(allocator, path, request_body)) |reason| {
            log.warn("{s} {s} -> 400 ({s}, no model loaded)\n", .{ method, path, reason });
            if (isRoute(path, "/v1/messages")) {
                try sendAnthropicError(allocator, stream, "invalid_request_error", reason, 400);
            } else {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            }
            return;
        }
    }
    const status_read = isStatusRoute(method, path);
    if (!status_read and requested_model_id.len == 0)
        return sendEnsureLoadedError(allocator, stream, scheduler, requested_model_id, error.NoDefaultModel);
    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/v1/responses") and ws_mod.isUpgrade(request[0..header_end_pos])) {
        if (http_server.shutdown_requested.load(.acquire))
            return sendAdmissionError(allocator, stream, path, 503, "server_shutting_down", "The server is shutting down.");
        return handleResponsesWebSocket(allocator, stream, request[0..header_end_pos], scheduler, requested_model_id);
    }
    if (!status_read) request_model.g_model_aliases.refreshNow(stream.io);
    const limited = !status_read and request_model.g_model_aliases.has_request_limits.load(.acquire);
    const permit: model_queue.Permit = if (status_read) .{} else switch (try model_queue.admit(allocator, stream, requested_model_id, text_gen)) {
        .admitted => |slot| slot,
        .cancelled => return,
        .refused => |e| {
            defer allocator.free(e.message);
            return sendAdmissionError(allocator, stream, path, e.code, e.reason, e.message);
        },
    };
    defer permit.finish(stream);
    const lm = scheduler.ensureLoaded(requested_model_id) catch |err| {
        // Headless gen-only boot (media models resident, no default chat
        // model): /props keeps answering with the live memory counters —
        // the app's tray polls it, and a 503 here read as "0 MB".
        if (err == error.NoDefaultModel and std.mem.eql(u8, method, "GET") and isRoute(path, "/props")) {
            try handlePropsNoModel(allocator, stream);
            return;
        }
        try sendEnsureLoadedError(allocator, stream, scheduler, requested_model_id, err);
        return;
    };
    // A status read must not look like use — see `isStatusRoute`.
    defer if (status_read) scheduler.releaseStatus(lm) else scheduler.release(lm);
    // Even a literal id of "mlx-serve" is resolved as the current default by ensureLoaded.
    if (limited and !std.mem.eql(u8, requested_model_id, lm.id))
        return sendAdmissionError(allocator, stream, path, 503, "default_model_changed", "The default model changed. Retry the request.");

    // ── Phase C: handlers take `lm` directly and extract their own
    //    locals. handleConnection only needs one decision for every
    //    text-generation route: encoder-only AND media (image/audio/video/
    //    3D) models get a clean 400 instead of reaching a prefill that has
    //    no transformer to run (the SIGSEGV class documented on
    //    textGenRejectReason).
    var cache_effective_shared = env.on(.MLX_SERVE_ADAPTER_SHARED_KV);
    var cache_effective_reuse = false;
    if (adapter_req.present) {
        stream.adapter_explicit = true;
        if (adapter_req.lora()) |le| {
            pending_lora = .{ .path = le.loraPath(), .reference = le.resolved.reference, .scale = le.scale, .manifest_hash = le.resolved.manifest_hash, .fingerprint = le.resolved.fingerprint };
        } else {
            // `adapters: []`, or a non-lora set: the request names no lora adapter, so a launch default is ignored.
            stream.adapter_id = lora_w.FORCE_BASE_ID;
        }
    }
    if (stream.adapter_explicit) {
        const sentinel_only = stream.adapter_id == lora_w.FORCE_BASE_ID;
        const per_request = if (lm.config) |cfg| if (cfg.plugin) |b| b.parsed.caps.lora_per_request else false else false;
        if (!per_request) {
            if (!sentinel_only) {
                try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", "this model does not support per-request LoRA adapters");
                return;
            }
            // A launch adapter that cannot be dropped is not a base request: refuse rather than silently serving it.
            if (lora_w.launchFor(lm.path).single != null) {
                try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", "this model cannot drop its launch adapter");
                return;
            }
            stream.adapter_id = 0;
        }
        // A per-request model keeps the sentinel: the plugin clears the launch head delta for an explicit base.
    }
    if (lora_route) {
        if (decision_post) {
            // Decisions/systemone do not use the prefix cache; the header alias is refused with the field.
            if (adapter_req.cache.present or stream.kv_reuse_stale) {
                try sendRequestRefusal(allocator, stream, path, 400, "CachePolicyNotServed", "cache policy is not served on decisions routes");
                return;
            }
            cache_effective_shared = env.on(.MLX_SERVE_ADAPTER_SHARED_KV);
        } else {
            const policy = switch (adapter_request_mod.resolveCachePolicy(adapter_req.cache, stream.kv_reuse_stale, env.on(.MLX_SERVE_ADAPTER_SHARED_KV), lm.config != null and (lm.config.?.kv_reuse_stale_override orelse false))) {
                .ok => |p| p,
                .refused => |r| {
                    try sendRequestRefusal(allocator, stream, path, r.status, r.name, r.message);
                    return;
                },
            };
            cache_effective_shared = policy.shared;
            cache_effective_reuse = policy.reuse_stale;
            if (policy.defaults_conflict and !cache_defaults_conflict_logged.swap(true, .monotonic)) {
                log.warn("[cache] shared-KV operator default ignores a model kv_reuse_stale default\n", .{});
            }
            stream.cache_reuse_stale = policy.request_reuse_stale;
            stream.cache_namespace = adapter_req.cache.namespace;
        }
    }
    const text_gen_reject: ?[]const u8 = textGenRejectReason(textGenTargetOf(lm));
    // A request the route will refuse must leave no registry entry: register only after the reject checks.
    if (pending_lora != null and isTextGenRoute(method, path)) if (text_gen_reject) |reason| {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
        return;
    };
    if (adapter_req.present and adapter_req.count > 0 and (isRoute(path, "/v1/decisions") or isRoute(path, "/v1/systemone")) and
        (!registry_mod.decisionTrunkCapable(lm) or lm.media_plugin != null or lm.transformer == null))
    {
        const msg = if (lm.media_plugin != null) "this model does not serve request-level adapters on /v1/decisions" else "this model has no decision trunk for adapter selection";
        try sendRequestRefusal(allocator, stream, path, 400, "UnsupportedAdapterKindOnRoute", msg);
        return;
    }
    if (adapter_req.ablation()) |ae| {
        const refusal = ablation.applyPackageAdapter(stream, lm, ae.ablationPath(), &ae.resolved.package.?.pin, ae.resolved.package.?.ablation.?.max_strength, ae.resolved.package.?.ablation.?.strength, ae.strength, ae.resolved.name, adapter_arena.allocator()) catch {
            try sendErrorResponse(allocator, stream, "500 Internal Server Error", "server_error", "adapter ablation failed", 500);
            return;
        };
        if (refusal) |r| {
            try sendRequestRefusal(allocator, stream, path, r.code, r.reason, r.msg);
            return;
        }
    }
    // Model-fit/pin check for every selected package entry, after capability/route checks.
    for (adapter_req.entries[0..adapter_req.count]) |*entry| {
        if (entry.resolved.package == null) continue;
        if (entry.hasAblation()) continue; // applyPackageAdapter checks capability before its pin
        switch (packagePinStatus(adapter_io, lm, &entry.resolved.package.?.pin, adapter_arena.allocator())) {
            .ok => {},
            .no_digest => {
                try sendRequestRefusal(allocator, stream, path, 400, "AdapterBaseMismatch", "this model has no config.json digest for the package pin");
                return;
            },
            .mismatch => {
                try sendRequestRefusal(allocator, stream, path, 400, "AdapterBaseMismatch", "adapter package base pin does not match the served model");
                return;
            },
        }
    }
    // The capability gate passed: register the request's adapter now (a spec equal to the launch adapter
    // names its pinned set, not a second resident copy). The registration is held until the slot pins it,
    // so an LRU tick cannot evict it while the request waits on the GPU queue.
    const launch_view = lora_w.launchFor(lm.path);
    const launch_single = launch_view.single;
    const per_request_log = if (lm.config) |cfg| if (cfg.plugin) |b| b.parsed.caps.lora_per_request else false else false;
    const launch_applies = launch_single != null and (!per_request_log or (decision_post and !adapter_req.present));
    // The decision head resolves package -> selected launch adapter -> model-level/bundled head. Stamped
    // before launch re-resolution so an alias module is still identified by its launch id.
    if (decision_post and lm.config != null and lm.media_plugin == null and lm.transformer != null and
        registry_mod.decisionTrunkCapable(lm))
    {
        stream.decision_head = resolveDecisionHead(adapter_req, lm.path, launch_view, launch_applies, stream.adapter_id, adapter_arena.allocator(), adapter_io) catch |err| switch (err) {
            error.AdapterNotFound => {
                try sendRequestRefusal(allocator, stream, path, 400, "AdapterNotFound", "the selected launch adapter was not found");
                return;
            },
            error.OutOfMemory => {
                try sendErrorResponse(allocator, stream, "503 Service Unavailable", "out_of_memory", "adapter resolution ran out of memory", 503);
                return;
            },
            error.AdapterOutsideRoot => {
                try sendRequestRefusal(allocator, stream, path, 400, "AdapterPathEscape", "the selected launch adapter escapes the adapter root");
                return;
            },
            error.BadAdapterName => {
                try sendRequestRefusal(allocator, stream, path, 400, "BadAdapters", "the selected launch adapter's name is invalid");
                return;
            },
            error.InvalidAdapterRoot => {
                try sendRequestRefusal(allocator, stream, path, 400, "BadAdapters", "the adapter root (MLX_SERVE_ADAPTERS_DIR) is not an absolute path");
                return;
            },
            else => {
                try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the selected launch adapter's manifest cannot be read");
                return;
            },
        };
    }
    var registered_runtime: ?u64 = null;
    defer if (registered_runtime) |id| lora_w.releaseRuntimeRegistration(id);
    var refreshed_name: []const u8 = "";
    var refreshed_scale: ?f32 = null;
    // Re-resolve launch adapters each request: edits to manifest or weights must change identity/scale.
    if (pending_lora == null and stream.adapter_id != 0) {
        for (lora_w.launchModules()) |m| {
            if (m.id != stream.adapter_id) continue;
            const ref = if (m.reference.len > 0) m.reference else m.path;
            const fresh = (try resolveLaunchFresh(allocator, stream, path, adapter_io, adapter_arena.allocator(), lm, ref, m.scale_override)) orelse return;
            const changed = !m.fingerprint.eql(fresh.fingerprint) or fresh.manifest_hash != m.manifest_hash or !std.meta.eql(fresh.scale, m.scale);
            if (changed) {
                if (!per_request_log) {
                    try sendRequestRefusal(allocator, stream, path, 400, "AdapterReloadRequired", "the launch adapter changed on disk; reload the model to apply it");
                    return;
                }
                stream.adapter_id = lora_w.registerRuntimeAdapter(fresh.path, fresh.scale, fresh.manifest_hash, if (m.reference.len > 0) m.reference else fresh.reference) catch |err| switch (err) {
                    error.TooManyAdapters => {
                        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "service_unavailable", "Too many runtime LoRA adapters are registered.", 503);
                        return;
                    },
                    error.AdapterIdentityUnavailable => {
                        try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the LoRA adapter config or weights cannot be read");
                        return;
                    },
                    else => {
                        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "LoRA adapter could not be loaded.", 400);
                        return;
                    },
                };
                registered_runtime = stream.adapter_id;
                refreshed_name = m.alias;
                refreshed_scale = fresh.scale;
            }
        }
    }
    if (pending_lora == null and adapter_req.lora() == null and launch_applies) {
        if (launch_single) |s| {
            const ref = if (s.reference.len > 0) s.reference else s.path;
            const fresh = (try resolveLaunchFresh(allocator, stream, path, adapter_io, adapter_arena.allocator(), lm, ref, s.scale_override)) orelse return;
            const changed = !s.fingerprint.eql(fresh.fingerprint) or fresh.manifest_hash != s.manifest_hash or !std.meta.eql(fresh.scale, s.scale);
            if (changed) {
                if (!per_request_log) {
                    try sendRequestRefusal(allocator, stream, path, 400, "AdapterReloadRequired", "the launch adapter changed on disk; reload the model to apply it");
                    return;
                }
                stream.adapter_id = lora_w.registerRuntimeAdapter(fresh.path, fresh.scale, fresh.manifest_hash, if (s.reference.len > 0) s.reference else fresh.reference) catch |err| switch (err) {
                    error.TooManyAdapters => {
                        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "service_unavailable", "Too many runtime LoRA adapters are registered.", 503);
                        return;
                    },
                    error.AdapterIdentityUnavailable => {
                        try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the LoRA adapter config or weights cannot be read");
                        return;
                    },
                    else => {
                        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "LoRA adapter could not be loaded.", 400);
                        return;
                    },
                };
                registered_runtime = stream.adapter_id;
                refreshed_name = std.fs.path.basename(fresh.path);
                refreshed_scale = fresh.scale;
            }
        }
    }
    if (pending_lora) |p| {
        var launch_id: ?u64 = null;
        if (lora_w.launchFor(lm.path).single) |s| {
            // A request may name the launch adapter by an equivalent path (relative vs absolute, dir vs
            // its weights file): compare the resolved weights files, not the raw strings.
            const io = std.Io.Threaded.global_single_threaded.io();
            const ca = std.heap.c_allocator;
            const launch_w = lora_w.resolveAdapterWeights(io, ca, s.path) catch null;
            defer if (launch_w) |w| ca.free(w);
            const req_w = lora_w.resolveAdapterWeights(io, ca, p.path) catch null;
            defer if (req_w) |w| ca.free(w);
            const same_path = if (launch_w != null and req_w != null)
                std.mem.eql(u8, launch_w.?, req_w.?)
            else
                std.mem.eql(u8, s.path, p.path);
            if (same_path and s.manifest_hash == p.manifest_hash and std.meta.eql(s.scale, p.scale) and s.fingerprint.eql(p.fingerprint))
                launch_id = lora_w.launchAdapterId(lm.path);
        }
        stream.adapter_id = launch_id orelse (lora_w.registerRuntimeAdapter(p.path, p.scale, p.manifest_hash, p.reference) catch |err| switch (err) {
            error.TooManyAdapters => {
                try sendErrorResponse(allocator, stream, "503 Service Unavailable", "service_unavailable", "Too many runtime LoRA adapters are registered.", 503);
                return;
            },
            error.AdapterIdentityUnavailable => {
                try sendRequestRefusal(allocator, stream, path, 400, "BadAdapterManifest", "the LoRA adapter config or weights cannot be read");
                return;
            },
            else => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "LoRA adapter could not be loaded.", 400);
                return;
            },
        });
        if (launch_id == null) registered_runtime = stream.adapter_id;
    }
    if (lora_route) stream.adapter_base_epoch = lora_w.adapterCacheEpoch(0);
    if (lora_route) {
        var lora_buf: [192]u8 = undefined;
        const lora_desc: []const u8 = if (adapter_req.lora()) |le|
            ((if (le.scale) |s| std.fmt.bufPrint(&lora_buf, "lora:{s} scale={d}", .{ le.resolved.name, s }) else std.fmt.bufPrint(&lora_buf, "lora:{s}", .{le.resolved.name})) catch "lora")
        else if (refreshed_name.len > 0) blk: {
            if (refreshed_scale) |s| break :blk (std.fmt.bufPrint(&lora_buf, "lora:{s} scale={d}", .{ refreshed_name, s }) catch "lora:named");
            break :blk (std.fmt.bufPrint(&lora_buf, "lora:{s}", .{refreshed_name}) catch "lora:named");
        } else if (stream.adapter_id != 0) blk: {
            for (launch_view.modules) |m| if (m.id == stream.adapter_id) {
                if (m.scale) |s| break :blk (std.fmt.bufPrint(&lora_buf, "lora:{s} scale={d}", .{ m.alias, s }) catch "lora:named");
                break :blk (std.fmt.bufPrint(&lora_buf, "lora:{s}", .{m.alias}) catch "lora:named");
            };
            break :blk "lora:named";
        } else if (launch_applies) blk: {
            if (launch_single) |single| {
                const sname = std.fs.path.basename(single.path);
                if (single.scale) |s| break :blk (std.fmt.bufPrint(&lora_buf, "lora:{s} scale={d}", .{ sname, s }) catch "lora:launch");
                break :blk (std.fmt.bufPrint(&lora_buf, "lora:{s}", .{sname}) catch "lora:launch");
            }
            break :blk "lora:base";
        } else if (adapter_req.present or pending_lora != null) "lora:base" else "lora:base";
        var abl_buf: [160]u8 = undefined;
        const abl_desc: []const u8 = if (adapter_req.ablation()) |ae|
            (std.fmt.bufPrint(&abl_buf, "ablation:{s} strength={d:.3}", .{ ae.resolved.name, ae.strength }) catch "ablation")
        else "ablation:none";
        const effective_id: u64 = if (stream.adapter_id != 0) stream.adapter_id else if (launch_applies) lora_w.launchAdapterId(lm.path) else 0;
        var logged_reuse = cache_effective_reuse;
        if (logged_reuse and lm.config != null) {
            const explicit_reuse_log: ?bool = adapter_req.cache.reuse_stale orelse if (stream.kv_reuse_stale) true else null;
            const model_default_reuse = lm.config.?.kv_reuse_stale_override orelse false;
            const real_adapter = effective_id != 0 and effective_id != lora_w.FORCE_BASE_ID;
            const state_affecting = real_adapter and lora_w.runtimeCacheImpact(effective_id) == .state;
            const blocked = lm.config.?.needsSsmEntries() or (real_adapter and state_affecting);
            if (explicit_reuse_log == null and model_default_reuse and blocked) logged_reuse = false;
        }
        const fold_state: []const u8 = if (effective_id != 0 and lora_w.foldEpoch(effective_id) > 0)
            "folded"
        else if (effective_id != 0 and lora_w.runtimeCacheImpact(effective_id) != .none and env.on(.MLX_SERVE_ADAPTER_FOLD))
            "on"
        else
            "off";
        log.info("[adapter] {s} {s} id={d} cache={s} reuse_stale={} fold={s}\n", .{
            lora_desc, abl_desc, effective_id, if (cache_effective_shared) "shared" else "isolated", logged_reuse, fold_state,
        });
    }

    if (std.mem.eql(u8, method, "GET") and isRoute(path, "/props")) {
        log.debug("GET  /props -> 200\n", .{});
        try handleProps(allocator, stream, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/chat/completions")) {
        if (text_gen_reject) |reason| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleChatCompletions(allocator, stream, body, lm, false);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/cache/export")) {
        if (text_gen_reject) |reason| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        try handleCacheExportRoute(allocator, stream, request_body, lm, raw.header_read_ms);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/cache/import")) {
        if (text_gen_reject) |reason| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        try handleCacheImport(allocator, stream, request_body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/completions")) {
        if (text_gen_reject) |reason| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleCompletions(allocator, stream, body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/embeddings")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleEmbeddings(allocator, stream, body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/messages")) {
        if (text_gen_reject) |reason| {
            try sendAnthropicError(allocator, stream, "invalid_request_error", reason, 400);
            return;
        }
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleAnthropicMessages(allocator, stream, body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/responses")) {
        if (text_gen_reject) |reason| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleResponses(allocator, stream, body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/tokenize")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleTokenize(allocator, stream, body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/detokenize")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleDetokenize(allocator, stream, body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/images/generations")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleGen(allocator, stream, body, lm, .image);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/images/edits")) {
        // OpenAI's image-EDIT surface: multipart/form-data, not JSON. Translated
        // into the `/v1/images/generations` edit body (gen.openaiEditFormToJson)
        // and served by the identical path — no second inference route.
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const ct = findHeaderValue(request[0..header_end], "content-type") orelse "";
        const body = request[header_end + 4 .. total_read];
        const json = media_mod.openaiEditFormToJson(allocator, body, ct) catch |err| {
            if (err == error.OutOfMemory) {
                try sendErrorResponse(allocator, stream, "503 Service Unavailable", "out_of_memory", media_mod.editFormErrorMessage(err), 503);
            } else {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", media_mod.editFormErrorMessage(err), 400);
            }
            return;
        };
        defer allocator.free(json);
        // The translated form is JSON: a singular LoRA field is refused like any JSON media route.
        if (media_mod.hasTopLevelSingularLoraKeyScanned(json)) {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "this route does not apply a singular LoRA adapter", 400);
            return;
        }
        try handleGen(allocator, stream, json, lm, .image);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/audio/transcriptions")) {
        if (text_gen_reject) |reason| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const ct = findHeaderValue(request[0..header_end], "content-type") orelse "";
        try handleTranscriptions(allocator, stream, request[header_end + 4 .. total_read], ct, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/audio/speech")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        // A language model that speaks (LFM3-Audio) answers here itself; media TTS backends go through the gen path.
        const speaks = if (lm.config) |c| c.speech() != null else false;
        if (speaks) try handleSpeech(allocator, stream, body, lm) else try handleGen(allocator, stream, body, lm, .speech);
    } else if (std.mem.eql(u8, method, "POST") and (isRoute(path, "/v1/decisions") or isRoute(path, "/v1/systemone"))) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleGen(allocator, stream, body, lm, .decisions);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/audio/music-generations")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleGen(allocator, stream, body, lm, .music);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/audio/sound-generations")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleGen(allocator, stream, body, lm, .sound);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/video/generations")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleGen(allocator, stream, body, lm, .video);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/v1/3d/generations")) {
        const header_end = std.mem.indexOf(u8, request, "\r\n\r\n") orelse return;
        const body = request[header_end + 4 .. total_read];
        try handleGen(allocator, stream, body, lm, .mesh);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/api/chat")) {
        if (text_gen_reject) |reason| {
            try sendOllamaError(allocator, stream, "400 Bad Request", reason);
            return;
        }
        try handleOllamaChat(allocator, stream, request_body, lm);
    } else if (std.mem.eql(u8, method, "POST") and isRoute(path, "/api/generate")) {
        if (text_gen_reject) |reason| {
            try sendOllamaError(allocator, stream, "400 Bad Request", reason);
            return;
        }
        try handleOllamaGenerate(allocator, stream, request_body, lm);
    } else if (std.mem.eql(u8, method, "POST") and (isRoute(path, "/api/embed") or isRoute(path, "/api/embeddings"))) {
        try handleOllamaEmbed(allocator, stream, request_body, lm, isRoute(path, "/api/embeddings"));
    } else {
        log.warn("{s} {s} -> 404\n", .{ method, path });
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "The requested endpoint does not exist", null);
    }
}

// ── Ollama-compatible API (/api/*) glue ─────────────────────────────────

// Pure translation (request shapes, SSE→NDJSON sink, renderers) lives in

// src/host/api/ollama/translate.zig; this section owns routing targets, registry access, and

// the Conn sink hook. The inner /v1 handlers are reused verbatim — an

// /api/chat request becomes a /v1/chat/completions body whose SSE output

// the Sink re-frames into Ollama NDJSON on the real socket.

/// True for a read-only route that reports on a model without using it.
/// `GET /props` is the only one: every other status endpoint either answers
/// before `ensureLoaded` (the Ollama block returns from `handleOllamaEarly`,
/// and `/health`, `/metrics`, `/v1/models` return above it) or is a real load
/// (`/v1/load-model`). `/props` alone falls through to the shared
/// `ensureLoaded`/release pair, so without this a poll stamps `last_used_ms`
/// and a client polling faster than `--idle-evict-secs` pins every model.
fn isStatusRoute(method: []const u8, path: []const u8) bool {
    return std.mem.eql(u8, method, "GET") and isRoute(path, "/props");
}

/// True for the routes textGenRejectReason protects — used for the
/// pre-load peek so naming a media model in a chat request doesn't
/// cold-load gigabytes just to earn its 400.
fn isTextGenRoute(method: []const u8, path: []const u8) bool {
    if (std.mem.eql(u8, method, "POST")) {
        const routes = [_][]const u8{
            "/v1/chat/completions",     "/v1/completions", "/v1/messages",
            "/v1/responses",            "/api/chat",       "/api/generate",
            "/v1/audio/transcriptions",
        };
        for (routes) |r| if (std.mem.eql(u8, path, r)) return true;
        return false;
    }
    // WebSocket upgrade handshake for /v1/responses.
    return std.mem.eql(u8, method, "GET") and isRoute(path, "/v1/responses");
}

/// Is the model `id` names (the default for "") resident right now?
fn isResident(registry: *ModelRegistry, io: std.Io, id: []const u8) bool {
    const e = registry.resolveEntry(id) catch return false;
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    return e.state == .ready;
}

/// What the handler at `path` would refuse `body` for before reading the model, or null: the handler's own check.
fn bodyRejectReason(allocator: std.mem.Allocator, path: []const u8, body: []const u8) ?[]const u8 {
    const check: *const fn (std.json.ObjectMap) ?[]const u8 =
        if (std.mem.eql(u8, path, "/v1/chat/completions")) chat_completions_api.messagesRejectReason else if (std.mem.eql(u8, path, "/v1/messages")) anthropic_api.messagesRejectReason else if (std.mem.eql(u8, path, "/v1/completions")) completions_api.promptRejectReason else return null;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return "Invalid JSON in request body";
    defer parsed.deinit();
    if (parsed.value != .object) return "Request body must be a JSON object";
    return check(parsed.value.object);
}

/// Live requests, then every hot-cache entry no live request restored from, each row stamped
/// with its model's context limit.
fn liveSessions(registry: *ModelRegistry, buf: *[2 * instr.MAX_SESSIONS]instr.Session) []instr.Session {
    const sch = http_server.launch().global_scheduler orelse return buf[0..0];
    sch.queue_mu.lockUncancelable(sch.io);
    const live = sch.live_session_count;
    @memcpy(buf[0..live], sch.live_sessions[0..live]);
    sch.queue_mu.unlock(sch.io);

    var n = live;
    sch.digest_mu.lockUncancelable(sch.io);
    for (sch.cached_sessions[0..sch.cached_session_count]) |c| {
        const in_use = for (buf[0..live]) |l| {
            if (l.entry_id == c.entry_id and std.mem.eql(u8, l.model(), c.model())) break true;
        } else false;
        if (in_use) continue;
        buf[n] = c;
        n += 1;
    }
    sch.digest_mu.unlock(sch.io);

    registry.mutex.lockUncancelable(registry.io);
    defer registry.mutex.unlock(registry.io);
    for (buf[0..n]) |*s| {
        const entry = registry.peekLocked(s.model()) orelse continue;
        if (entry.state != .ready) continue;
        if (entry.config) |cfg| s.context_length = admission.getEffectiveContextLength(cfg);
    }
    return buf[0..n];
}

/// A body that carries the retired raw `ablation` field never leaves the server: a provider or a LAN peer would
/// run it unablated. The refusal names the removed field like a local route.
fn refuseProxiedAblation(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, body: []const u8) !bool {
    if (!ablation.bodyNamesAblation(allocator, body)) return false;
    try sendRequestRefusal(allocator, stream, path, 400, "BadAdapters", "the raw ablation request field was removed; select an ablation package with adapters");
    return true;
}

/// A 400 in the shape of the route's API.
fn sendBadRequest(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, reason: []const u8) !void {
    if (isRoute(path, "/v1/messages")) return sendAnthropicError(allocator, stream, "invalid_request_error", reason, 400);
    if (std.mem.startsWith(u8, path, "/api/")) return sendOllamaError(allocator, stream, "400 Bad Request", reason);
    return sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
}

/// Whether the registered model `id` serves its `+glp` variant (`request_model.glpOffered`); an unknown id does not.
fn glpServed(registry: *ModelRegistry, io: std.Io, id: []const u8) bool {
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    return request_model.glpOffered(io, &request_model.g_model_aliases, registry.peekLocked(id) orelse return false);
}

fn sendAdmissionError(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, code: u32, reason: []const u8, message: []const u8) !void {
    stream.retry_after = true;
    const busy = code == 429;
    const status = if (busy) "429 Too Many Requests" else "503 Service Unavailable";
    if (isRoute(path, "/v1/messages"))
        return anthropic_api.sendAnthropicErrorWithReason(allocator, stream, if (busy) "rate_limit_error" else "api_error", message, code, reason);
    if (std.mem.startsWith(u8, path, "/api/"))
        return sendOllamaError(allocator, stream, status, message);
    return @import("errors.zig").sendErrorResponseWithReason(allocator, stream, status, if (busy) "rate_limit_error" else "server_error", message, code, reason);
}

/// `--strict-model-ids`: the 404 in the calling API's own error shape, so its SDK raises its not-found error.
fn sendUnknownModel(allocator: std.mem.Allocator, stream: *Conn, path: []const u8) !void {
    const msg = "Unknown model id; GET /v1/models lists the models this server serves";
    if (isRoute(path, "/v1/messages")) return sendAnthropicError(allocator, stream, "not_found_error", msg, 404);
    if (std.mem.startsWith(u8, path, "/api/")) return sendOllamaError(allocator, stream, "404 Not Found", msg);
    return sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", msg, 404);
}

/// Unknown ids that have already logged at info, as 4096 hashed bits. A collision only demotes a new id's line to debug.
const SeenIds = struct {
    bits: [64]std.atomic.Value(u64) = @splat(.init(0)),

    fn firstSight(self: *SeenIds, id: []const u8) bool {
        const h = std.hash.Wyhash.hash(0, id);
        const bit = @as(u64, 1) << @as(u6, @truncate(h));
        return self.bits[@as(u6, @truncate(h >> 6))].fetchOr(bit, .monotonic) & bit == 0;
    }
};
var fallback_seen: SeenIds = .{};

/// Later log lines name only the resolved model, so this is the one place the id a client sent is still known.
fn noteModelFallback(method: []const u8, path: []const u8, requested: []const u8, default_id: []const u8) void {
    const level: log.Level = if (fallback_seen.firstSight(requested)) .info else .debug;
    log.atLevel(level, "[router] unknown model \"{f}\" -> default {s} ({s} {s})\n", .{
        std.zig.fmtString(requested), default_id, method, path,
    });
    if (http_server.g_metrics) |m| m.model_fallback_total.inc();
}

// ── tests ──

test "/health answers warming while start-up work is owed, ok once none is left" {
    try std.testing.expectEqualStrings("{\"status\":\"warming\"}", healthReply(false, 1).body);
    try std.testing.expectEqualStrings("503 Service Unavailable", healthReply(false, 1).status);
    try std.testing.expectEqualStrings("{\"status\":\"ok\"}", healthReply(false, 0).body);
    try std.testing.expectEqualStrings("200 OK", healthReply(false, 0).status);
    try std.testing.expectEqualStrings("{\"status\":\"gpu context lost\"}", healthReply(true, 0).body);
}

test "LoRA gate: a no-adapter route refuses a LoRA field, a media JSON route refuses a singular one, a name and a path conflict" {
    try std.testing.expect(loraRouteRefusal(false, true, true) != null);
    try std.testing.expect(loraRouteRefusal(true, true, true) == null);
    try std.testing.expect(loraRouteRefusal(false, true, false) == null);
    try std.testing.expect(loraRouteRefusal(false, false, true) == null);
    try std.testing.expect(singularLoraRefusal(true, true, true, true) != null);
    try std.testing.expect(singularLoraRefusal(false, true, true, true) == null);
    try std.testing.expect(singularLoraRefusal(true, false, true, true) == null);
    try std.testing.expect(singularLoraRefusal(true, true, false, true) == null);
    try std.testing.expect(singularLoraRefusal(true, true, true, false) == null);
}

test "routeExists answers endpoint existence without consulting the model" {
    // Whether a path EXISTS has nothing to do with which models are loaded, but
    // model resolution runs ahead of dispatch — so on a headless boot (`--serve
    // --model-dir`, no `--model`, how the app always launches) an unknown path
    // never reached the 404 branch and came back 503 "No default model
    // configured". Any client that maps endpoints by probing them then concludes
    // the server implements EVERYTHING (llmprobe: "server answers unknown paths
    // with HTTP 503" → every surface scored absent, live).
    try std.testing.expect(routeExists("/v1/chat/completions"));
    try std.testing.expect(routeExists("/v1/images/edits"));
    try std.testing.expect(routeExists("/v1/embeddings"));
    try std.testing.expect(routeExists("/health"));
    // `/v1/responses/{id}` is served by prefix, not by an exact literal.
    try std.testing.expect(routeExists("/v1/responses/resp_abc123"));
    try std.testing.expect(routeExists("/v1/responses/compact"));

    try std.testing.expect(!routeExists("/v1/__llmprobe_no_such_endpoint__"));
    try std.testing.expect(!routeExists("/v1/audio/translations")); // real OpenAI route we don't serve
    try std.testing.expect(!routeExists("/nope"));
    try std.testing.expect(!routeExists(""));
}

test "the index page documents every endpoint the server serves (drift guard)" {
    // The API reference in app-web is generated from `src/host/http/routes.zig`;
    // a route added there without rebuilding `src/html/index.html` fails here.
    const page = @embedFile("../../html/index.html");
    for (ROUTE_PATHS) |p| {
        // "/" is the page itself — trivially present and not worth documenting
        // as an endpoint row.
        if (std.mem.eql(u8, p, "/") or isCacheRoute(p)) continue;
        if (std.mem.indexOf(u8, page, p) == null) {
            std.debug.print("endpoint missing from the index page: {s}\n", .{p});
            return error.EndpointNotDocumented;
        }
    }
}

test "the mlx-serve agent skill documents every /v1 endpoint it does not deliberately leave out" {
    // The skill is what an agent reads before writing client code; an endpoint
    // missing there does not exist for it.
    const left_out = [_][]const u8{ "/v1/cache/export", "/v1/cache/import", "/v1/completions", "/v1/models/rescan", "/v1/providers", "/v1/providers/reload", "/v1/responses/compact" };
    const skills = @import("agent_skills");
    outer: for (ROUTE_PATHS) |p| {
        if (!std.mem.startsWith(u8, p, "/v1/")) continue;
        for (left_out) |l| if (std.mem.eql(u8, p, l)) continue :outer;
        for (skills.files) |f| if (std.mem.indexOf(u8, f.bytes, p) != null) continue :outer;
        std.debug.print("endpoint missing from skills/mlx-serve: {s}\n", .{p});
        return error.EndpointNotInSkill;
    }
}

test "isTextGenRoute covers exactly the guarded surfaces" {
    try std.testing.expect(isTextGenRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/completions"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/messages"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/responses"));
    try std.testing.expect(isTextGenRoute("POST", "/api/chat"));
    try std.testing.expect(isTextGenRoute("POST", "/api/generate"));
    try std.testing.expect(isTextGenRoute("GET", "/v1/responses")); // WS upgrade
    // Transcription decodes text on the LM trunk: a media model is refused before it loads.
    try std.testing.expect(isTextGenRoute("POST", "/v1/audio/transcriptions"));
    // Media + embedding routes must NOT be gated — they serve these models.
    try std.testing.expect(!isTextGenRoute("POST", "/v1/images/generations"));
    try std.testing.expect(!isTextGenRoute("POST", "/v1/audio/speech"));
    try std.testing.expect(!isTextGenRoute("POST", "/v1/embeddings"));
    try std.testing.expect(!isTextGenRoute("POST", "/api/embed"));
    try std.testing.expect(!isTextGenRoute("GET", "/v1/models"));
}

test "a body its handler can only refuse is refused without a model" {
    const a = std.testing.allocator;
    const R = bodyRejectReason;
    try std.testing.expectEqualStrings("'messages' is a required field", R(a, "/v1/chat/completions", "{}").?);
    try std.testing.expectEqualStrings("'messages' must be an array", R(a, "/v1/chat/completions", "{\"messages\":\"hi\"}").?);
    try std.testing.expectEqualStrings("'prompt' is a required field", R(a, "/v1/completions", "{\"model\":\"m\"}").?);
    // A null prompt is missing to the handler, so it must not load a model to say so.
    try std.testing.expectEqualStrings("'prompt' is a required field", R(a, "/v1/completions", "{\"prompt\":null}").?);
    try std.testing.expectEqualStrings("'messages' is required", R(a, "/v1/messages", "{\"max_tokens\":8}").?);
    try std.testing.expectEqualStrings("Invalid JSON in request body", R(a, "/v1/chat/completions", "{nope").?);
    try std.testing.expectEqualStrings("Request body must be a JSON object", R(a, "/v1/completions", "[1]").?);
    // A well-formed body is the handler's to judge, and Ollama's promptless calls are its load handshake.
    try std.testing.expect(R(a, "/v1/chat/completions", "{\"messages\":[]}") == null);
    try std.testing.expect(R(a, "/v1/completions", "{\"prompt\":\"x\"}") == null);
    try std.testing.expect(R(a, "/api/chat", "{}") == null);
    try std.testing.expect(R(a, "/api/generate", "{}") == null);
    try std.testing.expect(R(a, "/v1/responses", "{}") == null);
}

test "isStatusRoute: only /props reaches the shared release" {
    try std.testing.expect(isStatusRoute("GET", "/props"));
    // Generation is use.
    try std.testing.expect(!isStatusRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(!isStatusRoute("POST", "/v1/completions"));
    // An explicit load is use — it is the whole point of the request.
    try std.testing.expect(!isStatusRoute("POST", "/v1/load-model"));
    // The Ollama status routes never reach the release: `handleOllamaEarly`
    // answers and returns above `ensureLoaded`, so listing them here would be
    // dead code that reads as coverage. Measured — polling each of these
    // against a resident model with a 5s window evicts on schedule.
    try std.testing.expect(!isStatusRoute("GET", "/api/ps"));
    try std.testing.expect(!isStatusRoute("GET", "/api/tags"));
    try std.testing.expect(!isStatusRoute("GET", "/api/version"));
    try std.testing.expect(!isStatusRoute("POST", "/api/show"));
    // Method matters: the path alone is not the predicate.
    try std.testing.expect(!isStatusRoute("POST", "/props"));
}

test "request body cap is per route: media bodies are base64 frame payloads" {
    // Issue #151: ONE ref2va reference video is ~100 MB of base64 JPEG frames,
    // three of them plus full-res ref images can approach 500 MB.
    for ([_][]const u8{
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/video/generations",
        "/v1/audio/speech",
        "/v1/audio/music-generations",
        "/v1/3d/generations",
    }) |p| try std.testing.expectEqual(max_media_request_bytes, maxRequestBytesFor(p));
    for ([_][]const u8{ "/v1/chat/completions", "/v1/messages", "/api/chat", "/", "" }) |p|
        try std.testing.expectEqual(max_request_bytes, maxRequestBytesFor(p));
    try std.testing.expectEqual(max_decision_request_bytes, maxRequestBytesFor("/v1/decisions"));
    try std.testing.expectEqual(max_decision_request_bytes, maxRequestBytesFor("/v1/decisions?x=1"));
}

test "the chat body cap admits an agent session that keeps its screenshots" {
    // 100 screenshots at 4 MiB of base64 each.
    const screenshots = 100;
    const base64_png = 4 * 1024 * 1024;
    for ([_][]const u8{ "/v1/chat/completions", "/v1/messages", "/v1/responses" }) |p|
        try std.testing.expect(maxRequestBytesFor(p) >= screenshots * base64_png);
}

test "the 413 names both counts it compared" {
    var buf: [128]u8 = undefined;
    const msg = payloadTooLargeMessage(&buf, 97 * 1024 * 1024 + 1, 64 * 1024 * 1024);
    try std.testing.expect(std.mem.indexOf(u8, msg, "98 MB") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "64 MB") != null);
}

test "a <id>@<provider> or <id>@<peer> body that asks for ablation is refused before any proxy sees it" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, io);
    defer _ = std.c.close(sv[0]);
    const a = std.testing.allocator;
    try std.testing.expect(!try refuseProxiedAblation(a, &conn, "POST /v1/chat/completions", "{\"model\":\"m@cloud\",\"messages\":[]}"));
    try std.testing.expect(try refuseProxiedAblation(a, &conn, "POST /v1/chat/completions", "{\"model\":\"m@cloud\",\"messages\":[],\"ablation\":{\"profile\":\"p\"}}"));
    var buf: [1024]u8 = undefined;
    const n = std.c.recv(sv[1], &buf, buf.len, 0);
    try std.testing.expect(n > 0);
    const got = buf[0..@intCast(n)];
    try std.testing.expect(std.mem.startsWith(u8, got, "HTTP/1.1 400"));
    try std.testing.expect(std.mem.indexOf(u8, got, "raw ablation request field was removed") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "\"reason\":\"BadAdapters\"") != null);
}

/// What a keyless loopback client under `--api-key-strict` reads back within a second of sending only `head`.
fn keylessStrictReply(head: []const u8, out: []u8) ![]const u8 {
    const a = std.testing.allocator;
    var reg = try ModelRegistry.init(a, std.testing.io, null, 3, 0, null);
    defer reg.deinit();
    const prev = .{ http_server.global_registry, http_server.g_api_key, http_server.g_api_key_strict };
    defer {
        http_server.global_registry = prev[0];
        http_server.g_api_key = prev[1];
        http_server.g_api_key_strict = prev[2];
    }
    http_server.global_registry = reg;
    http_server.g_api_key = "k";
    http_server.g_api_key_strict = true;

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, std.testing.io);
    _ = std.c.send(sv[1], head.ptr, head.len, 0);
    const server = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn) void {
            handleConnection(std.testing.allocator, c) catch {};
            c.close();
        }
    }.run, .{&conn});
    var got: isize = 0;
    var waited: u32 = 0;
    while (got <= 0 and waited < 1000) : (waited += 10) {
        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .real) catch {};
        got = std.c.recv(sv[1], out.ptr, out.len, std.c.MSG.DONTWAIT);
    }
    _ = std.c.close(sv[1]);
    server.join();
    return out[0..@intCast(@max(got, 0))];
}

test "an unauthenticated POST under --api-key-strict is refused before its body is read" {
    var buf: [2048]u8 = undefined;
    const chat = try keylessStrictReply("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 104857600\r\nExpect: 100-continue\r\n\r\n", &buf);
    try std.testing.expect(std.mem.startsWith(u8, chat, "HTTP/1.1 401"));
    const form = try keylessStrictReply("POST / HTTP/1.1\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: 104857600\r\n\r\n", &buf);
    try std.testing.expect(std.mem.startsWith(u8, form, "HTTP/1.1 401"));
}

test "cache transfer routes accept bodies above 512 MiB under the 4 GiB ceiling" {
    const body_size: usize = 768 * 1024 * 1024;
    try std.testing.expect(body_size <= max_cache_export_bytes);
    try std.testing.expect(body_size <= maxRequestBytesFor("/v1/cache/import"));
    try std.testing.expectEqual(@as(usize, 512 * 1024 * 1024), maxRequestBytesFor("/v1/chat/completions"));
    try std.testing.expectEqual(@as(usize, 512 * 1024 * 1024), maxRequestBytesFor("/v1/images/generations"));
}

test "cache export takes a JSON request under the normal body cap, and every /v1/cache route skips the key gate" {
    try std.testing.expectEqual(max_request_bytes, maxRequestBytesFor("/v1/cache/export"));
    try std.testing.expectEqual(max_request_bytes, maxRequestBytesFor("/v1/cache/export?model=m"));
    try std.testing.expect(isCacheTransferPath("/v1/cache/export"));
    try std.testing.expect(isCacheTransferPath("/v1/cache/import"));
    try std.testing.expect(isCacheTransferPath("/v1/cache/rdma/offer"));
    try std.testing.expect(!isCacheTransferPath("/v1/chat/completions"));
}

test "cache import route allows bounded headers around a 4 GiB body" {
    try std.testing.expectEqual(max_cache_transfer_body_bytes + 16 * 1024, maxRequestBytesFor("/v1/cache/import"));
    try std.testing.expectEqual(max_cache_transfer_body_bytes, max_cache_export_bytes);
}

test "POST /tokenize on an evicted model reloads via ensureLoaded before touching tokenizer" {
    // Bar: after unload drops `entry.tokenizer`, a request must go through `ensureLoaded`
    // rather than reaching `handleTokenize` with a null tokenizer.
    const mlx_engine = @import("../engines/mlx.zig");
    const cpu_state = @import("../registry/cpu_state.zig");
    const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/nonexistent/evicted-model", 1024);
    try reg.setDefault("m");

    const tok = try a.create(tokenizer_mod.Tokenizer);
    tok.* = tokenizer_mod.Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    entry.tokenizer = tok;
    entry.state = .ready;

    var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 0);
    defer cpu_state.freeCpuState(a, &stub);

    const sch = try mlx_engine.start(a, io, .{
        .registry = reg,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .warmup_eager = false,
    }, 1);
    defer sch.deinit();

    // Evict the model: `unloadModel` drops the tokenizer and marks the entry `.unloaded`.
    try sch.unloadModel("m");
    try std.testing.expect(entry.state == .unloaded);
    try std.testing.expect(entry.tokenizer == null);

    const prev_reg = http_server.global_registry;
    const prev_sch = http_server.launch().global_scheduler;
    const prev_key = http_server.g_api_key;
    defer {
        http_server.global_registry = prev_reg;
        http_server.launch().global_scheduler = prev_sch;
        http_server.g_api_key = prev_key;
    }
    http_server.global_registry = reg;
    http_server.launch().global_scheduler = sch;
    http_server.g_api_key = null;

    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, io);

    const req_body = "{\"model\":\"m\",\"content\":\"hello\"}";
    var req_buf: [256]u8 = undefined;
    const req = try std.fmt.bufPrint(
        &req_buf,
        "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ req_body.len, req_body },
    );
    _ = std.c.send(sv[1], req.ptr, req.len, 0);

    const server = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn) void {
            handleConnection(std.testing.allocator, c) catch {};
            c.close();
        }
    }.run, .{&conn});

    var resp: [2048]u8 = undefined;
    var total: usize = 0;
    while (total < resp.len) {
        const n = std.c.recv(sv[1], resp[total..].ptr, resp.len - total, 0);
        if (n <= 0) break;
        total += @intCast(n);
    }
    _ = std.c.close(sv[1]);
    server.join();

    // `ensureLoaded` tried to reload `/nonexistent/evicted-model` (500 from
    // `preloadCpuState`) rather than falling through to `handleTokenize` with a null tokenizer.
    try std.testing.expect(total > 0);
    const out = resp[0..total];
    try std.testing.expect(std.mem.startsWith(u8, out, "HTTP/1.1 500"));
    try std.testing.expect(std.mem.indexOf(u8, out, "model_load_failed") != null);
}

test "--strict-model-ids answers 404 in each API's error shape and fallback obeys the default model queue" {
    const mlx_engine = @import("../engines/mlx.zig");
    const cpu_state = @import("../registry/cpu_state.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/nonexistent/strict-model", 1024);
    try reg.setDefault("m");
    var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 0);
    defer cpu_state.freeCpuState(a, &stub);
    const sch = try mlx_engine.start(a, io, .{
        .registry = reg,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .warmup_eager = false,
    }, 1);
    defer sch.deinit();

    const prev = .{ http_server.global_registry, http_server.launch().global_scheduler, http_server.g_api_key, http_server.g_strict_model_ids, http_server.g_metrics };
    defer {
        http_server.global_registry = prev[0];
        http_server.launch().global_scheduler = prev[1];
        http_server.g_api_key = prev[2];
        http_server.g_strict_model_ids = prev[3];
        http_server.g_metrics = prev[4];
    }
    var metrics = instr.Metrics.init();
    http_server.global_registry = reg;
    http_server.launch().global_scheduler = sch;
    http_server.g_api_key = null;
    http_server.g_strict_model_ids = true;
    http_server.g_metrics = &metrics;

    const ask = struct {
        fn reply(route: []const u8, out: []u8) ![]const u8 {
            var sv: [2]std.posix.fd_t = undefined;
            try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            var conn: Conn = undefined;
            Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, std.testing.io);
            const body = "{\"model\":\"gpt-4o\",\"max_tokens\":1,\"prompt\":\"hi\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
            var req_buf: [512]u8 = undefined;
            const req = try std.fmt.bufPrint(&req_buf, "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ route, body.len, body });
            _ = std.c.send(sv[1], req.ptr, req.len, 0);
            const server = try std.Thread.spawn(.{}, struct {
                fn run(cn: *Conn) void {
                    handleConnection(std.testing.allocator, cn) catch {};
                    cn.close();
                }
            }.run, .{&conn});
            var total: usize = 0;
            while (total < out.len) {
                const n = std.c.recv(sv[1], out[total..].ptr, out.len - total, 0);
                if (n <= 0) break;
                total += @intCast(n);
            }
            _ = std.c.close(sv[1]);
            server.join();
            return out[0..total];
        }
    };
    var resp: [2048]u8 = undefined;
    const cases = [_][2][]const u8{
        .{ "/v1/chat/completions", "\"type\":\"model_not_found\"" },
        .{ "/v1/messages", "\"type\":\"not_found_error\"" },
        .{ "/api/chat", "{\"error\":\"" },
    };
    for (cases) |c| {
        const out = try ask.reply(c[0], &resp);
        try std.testing.expect(std.mem.startsWith(u8, out, "HTTP/1.1 404"));
        try std.testing.expect(std.mem.indexOf(u8, out, c[1]) != null);
    }
    const no_route = try ask.reply("/v1/load", &resp);
    try std.testing.expect(std.mem.startsWith(u8, no_route, "HTTP/1.1 404"));
    try std.testing.expect(std.mem.indexOf(u8, no_route, "Unknown endpoint") != null);
    try std.testing.expect(entry.state == .unloaded);
    // A strict 404 is not a fallback, so it is not counted as one.
    try std.testing.expectEqual(@as(u64, 0), metrics.model_fallback_total.load());

    // Off, the same request goes to the default (whose stub path then fails to load).
    http_server.g_strict_model_ids = false;
    const fallback = try ask.reply("/v1/chat/completions", &resp);
    try std.testing.expect(std.mem.indexOf(u8, fallback, "model_load_failed") != null);
    try std.testing.expectEqual(@as(u64, 1), metrics.model_fallback_total.load());

    // Refuse at the HTTP boundary even when the model would fail to load.
    const saved = try model_queue.Test.install(
        \\{"/nonexistent/strict-model":{"max_concurrent":1,"queue":0}}
    );
    defer model_queue.Test.restore(saved);
    defer model_queue.deinit(a);
    (try model_queue.Test.queue("m")).counts.in_flight = 1;
    for ([_][]const u8{ "/v1/chat/completions", "/v1/completions", "/v1/audio/transcriptions", "/v1/embeddings" }) |route| {
        const out = try ask.reply(route, &resp);
        try std.testing.expect(std.mem.startsWith(u8, out, "HTTP/1.1 429 Too Many Requests\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, out, "\r\nRetry-After: 1\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "\"type\":\"rate_limit_error\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "queue_full") != null);
    }
    for ([_][]const u8{ "/v1/decisions", "/v1/systemone" }) |route| {
        const out = try ask.reply(route, &resp);
        try std.testing.expect(std.mem.startsWith(u8, out, "HTTP/1.1 429 Too Many Requests\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, out, "\r\nRetry-After: 1\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "\"detail\":") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "queue_full") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "\"error\":") == null);
    }
    const shapes = [_][2][]const u8{
        .{ "/v1/messages", "{\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\"" },
        .{ "/api/chat", "{\"error\":\"Model m" },
    };
    for (shapes) |shape| {
        const out = try ask.reply(shape[0], &resp);
        try std.testing.expect(std.mem.startsWith(u8, out, "HTTP/1.1 429 "));
        try std.testing.expect(std.mem.indexOf(u8, out, "\r\nRetry-After: 1\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, shape[1]) != null);
    }
    const full = try model_queue.Test.install(
        \\{"/nonexistent/strict-model":{"max_concurrent":1,"queue":1,"queue_timeout_s":1}}
    );
    defer model_queue.Test.restore(full);
    const expired = try ask.reply("/v1/embeddings", &resp);
    try std.testing.expect(std.mem.startsWith(u8, expired, "HTTP/1.1 429 "));
    try std.testing.expect(std.mem.indexOf(u8, expired, "\r\nRetry-After: 1\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, expired, "queue_timeout") != null);
}

const QueueClient = struct {
    conn: Conn = undefined,
    peer: std.posix.fd_t = undefined,

    const msg = "{\"type\":\"response.create\",\"previous_response_id\":\"missing\"}";
    const turn = &[_]u8{ 0x81, 0x80 | msg.len, 0, 0, 0, 0 } ++ msg;

    fn upgrade(self: *@This(), comptime query: []const u8) !std.Thread {
        try self.open("GET /v1/responses" ++ query ++ " HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: test\r\n\r\n");
        return std.Thread.spawn(.{}, run, .{self});
    }

    fn open(self: *@This(), request: []const u8) !void {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        self.conn.init(.{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, std.testing.io);
        self.peer = sv[1];
        try self.send(request);
    }

    fn send(self: *@This(), data: []const u8) !void {
        try std.testing.expect(std.c.send(self.peer, data.ptr, data.len, 0) == data.len);
    }

    fn run(self: *@This()) void {
        defer self.conn.stream.close(std.testing.io);
        handleConnection(std.testing.allocator, &self.conn) catch {};
    }

    fn expectReply(self: *@This(), needles: []const []const u8) !void {
        var buf: [1024]u8 = undefined;
        var used: usize = 0;
        for (needles) |needle| {
            while (std.mem.indexOf(u8, buf[0..used], needle) == null) {
                if (!try http_server.socketReadable(self.peer, 2000)) return error.MissingReply;
                const n = std.c.recv(self.peer, buf[used..].ptr, buf.len - used, 0);
                if (n <= 0) return error.MissingReply;
                used += @intCast(n);
            }
        }
    }
};

fn checkQueueRoute(comptime wait: bool, comptime check: anytype) !void {
    const a = std.testing.allocator;
    var reg = try ModelRegistry.init(a, std.testing.io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/nonexistent/m", 1);
    try reg.setDefault("m");
    var engine: @import("../engines/served.zig").Served = undefined;
    entry.engine = &engine;
    entry.state = .ready;
    defer entry.engine = null;
    var sch: @import("../gpu_thread/scheduler.zig").Scheduler = undefined;
    sch.registry = reg;
    const prev = .{ http_server.global_registry, http_server.launch().global_scheduler };
    http_server.global_registry = reg;
    http_server.launch().global_scheduler = &sch;
    defer {
        http_server.global_registry = prev[0];
        http_server.launch().global_scheduler = prev[1];
    }
    const saved = try model_queue.Test.install(if (wait)
        \\{"/nonexistent/m":{"max_concurrent":1,"queue_timeout_s":5},"/other":{"max_concurrent":1,"queue_timeout_s":5}}
    else
        \\{"/nonexistent/m":{"max_concurrent":1,"queue":0}}
    );
    defer model_queue.Test.restore(saved);
    defer model_queue.deinit(a);
    try check(try model_queue.Test.queue("m"));
}

test "model queue: waiting chat is not company and receives 503 on shutdown" {
    try checkQueueRoute(true, struct {
        fn check(q: *model_queue.Queue) !void {
            var c: QueueClient = .{};
            try c.open("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}");
            defer _ = std.c.close(c.peer);
            try std.testing.expectEqual(.admitted, q.acquire(&c.conn));
            defer q.release(std.testing.io);
            defer http_server.shutdown_requested.store(false, .release);
            const t = try std.Thread.spawn(.{}, QueueClient.run, .{&c});
            defer t.join();
            try model_queue.Test.waitForDepth(q, 1);
            const live = request_options.text_gen_live.load(.monotonic);
            http_server.shutdown_requested.store(true, .release);
            try std.testing.expectEqual(0, live);
            try c.expectReply(&.{ "HTTP/1.1 503 ", "Retry-After: 1", "server_shutting_down" });
        }
    }.check);
}

test "model queue: +glp waits for its base model's slot" {
    try checkQueueRoute(true, struct {
        fn check(q: *model_queue.Queue) !void {
            const glp = @import("../../sdk/weights/glp.zig");
            var vector: glp.Vector = .{ .width = 1, .layers = &.{1}, .directions = &.{1}, .alpha_default = 1, .name = "test" };
            glp.setLaunch("/nonexistent/m", .{ .vector = &vector, .alpha = 1 });
            defer glp.setLaunch("", null);

            var c: QueueClient = .{};
            const body =
                \\{"model":"m+glp","messages":[{"role":"user","content":"Hi"}]}
            ;
            try c.open(std.fmt.comptimePrint("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body }));
            try std.testing.expectEqual(.admitted, q.acquire(&c.conn));
            defer q.release(std.testing.io);
            const t = try std.Thread.spawn(.{}, QueueClient.run, .{&c});
            defer t.join();
            defer _ = std.c.close(c.peer);
            try model_queue.Test.waitForDepth(q, 1);
            try std.testing.expect(c.conn.glp);
        }
    }.check);
}

test "model queue: a default named mlx-serve cannot send a queued request to a newly promoted model" {
    try checkQueueRoute(true, struct {
        fn check(_: *model_queue.Queue) !void {
            const reg = http_server.global_registry.?;
            _ = try reg.registerStub("mlx-serve", "/other", 1);
            try reg.setDefault("mlx-serve");
            const q = try model_queue.Test.queue("mlx-serve");
            var c: QueueClient = .{};
            try c.open("GET /tokenize HTTP/1.1\r\n\r\n");
            defer _ = std.c.close(c.peer);
            try std.testing.expectEqual(.admitted, q.acquire(&c.conn));
            const t = try std.Thread.spawn(.{}, QueueClient.run, .{&c});
            defer t.join();
            try model_queue.Test.waitForDepth(q, 1);
            try reg.setDefault("m");
            q.release(std.testing.io);
            try c.expectReply(&.{ "HTTP/1.1 503 ", "default_model_changed" });
        }
    }.check);
}

test "model queue: idle WebSocket is free and a busy turn gets a WebSocket error" {
    try checkQueueRoute(false, struct {
        fn check(q: *model_queue.Queue) !void {
            defer @import("../api/responses/store.zig").deinitGlobalResponseStore();
            var c: QueueClient = .{};
            const t = try c.upgrade("?model=m");
            defer t.join();
            defer _ = std.c.close(c.peer);
            try c.expectReply(&.{"\r\n\r\n"});
            try std.testing.expectEqual(0, request_options.text_gen_live.load(.monotonic));
            const entry = http_server.global_registry.?.peek("m").?;
            try std.testing.expectEqual(0, entry.refcount.load(.acquire));
            try c.send(QueueClient.turn);
            try c.expectReply(&.{"\"status\":404"});
            try c.send("\x89\x80\x00\x00\x00\x00");
            try c.expectReply(&.{"\x8a\x00"});
            try std.testing.expectEqual(0, entry.refcount.load(.acquire));
            try std.testing.expectEqual(.admitted, q.acquire(&c.conn));
            defer q.release(std.testing.io);
            try c.send(QueueClient.turn);
            try c.expectReply(&.{"\"status\":429"});
        }
    }.check);
}

test "model queue: a WebSocket snapshots the default even while it is evicting" {
    try checkQueueRoute(true, struct {
        fn check(q: *model_queue.Queue) !void {
            defer @import("../api/responses/store.zig").deinitGlobalResponseStore();
            const reg = http_server.global_registry.?;
            const original = reg.peek("m").?;
            const other = try reg.registerStub("other", "/other", 1);
            other.state = .ready;
            reg.mutex.lockUncancelable(reg.io);
            reg.markEvictingLocked(original);
            reg.mutex.unlock(reg.io);
            var c: QueueClient = .{};
            const t = try c.upgrade("");
            defer t.join();
            defer _ = std.c.close(c.peer);
            {
                defer {
                    reg.mutex.lockUncancelable(reg.io);
                    reg.unmarkEvictingLocked(original);
                    reg.mutex.unlock(reg.io);
                }
                try c.expectReply(&.{ "HTTP/1.1 101", "\r\n\r\n" });
                try reg.setDefault("other");
                try std.testing.expectEqual(.admitted, q.acquire(&c.conn));
                defer q.release(reg.io);
                try c.send(QueueClient.turn);
                try model_queue.Test.waitForDepth(q, 1);
            }
            try c.expectReply(&.{"\"status\":404"});
        }
    }.check);
}

test "model queue: a queued WebSocket answers Ping and unlinks on Close before the active request finishes" {
    try checkQueueRoute(true, struct {
        fn check(q: *model_queue.Queue) !void {
            var c: QueueClient = .{};
            const t = try c.upgrade("?model=m");
            defer t.join();
            defer _ = std.c.close(c.peer);
            try c.expectReply(&.{"\r\n\r\n"});
            try std.testing.expectEqual(.admitted, q.acquire(&c.conn));
            defer q.release(std.testing.io);
            try c.send(QueueClient.turn ++ "\x89\x82\x01\x02\x03\x04ni");
            try model_queue.Test.waitForDepth(q, 1);
            try c.expectReply(&.{"\x8a\x02ok"});
            try c.send("\x88\x80\x00\x00\x00\x00");
            try c.expectReply(&.{"\x88"});
            try model_queue.Test.waitForDepth(q, 0);
            try std.testing.expectEqual(0, request_options.text_gen_live.load(.monotonic));
        }
    }.check);
}

test "model queue: SIGTERM interrupts a partial WebSocket frame and refuses upgrades" {
    try checkQueueRoute(true, struct {
        fn check(_: *model_queue.Queue) !void {
            defer http_server.shutdown_requested.store(false, .release);
            var c: QueueClient = .{};
            const t = try c.upgrade("");
            defer t.join();
            defer _ = std.c.close(c.peer);
            try c.expectReply(&.{"\r\n\r\n"});
            try c.send("\x81");
            http_server.shutdown_requested.store(true, .release);
            try c.expectReply(&.{"\x88\x02\x03\xe9"});
            var late: QueueClient = .{};
            const next = try late.upgrade("");
            defer next.join();
            defer _ = std.c.close(late.peer);
            try late.expectReply(&.{ "HTTP/1.1 503", "server_shutting_down" });
        }
    }.check);
}

test "POST /v1/unload-model with if_idle refuses busy or loading models with 409 and unloads idle models" {
    const mlx_engine = @import("../engines/mlx.zig");
    const cpu_state = @import("../registry/cpu_state.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/nonexistent/idle-guard-model", 1024);
    try reg.setDefault("m");
    entry.state = .ready;

    var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 0);
    defer cpu_state.freeCpuState(a, &stub);

    const sch = try mlx_engine.start(a, io, .{
        .registry = reg,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .warmup_eager = false,
    }, 1);
    defer sch.deinit();

    const prev_reg = http_server.global_registry;
    const prev_sch = http_server.launch().global_scheduler;
    const prev_key = http_server.g_api_key;
    defer {
        http_server.global_registry = prev_reg;
        http_server.launch().global_scheduler = prev_sch;
        http_server.g_api_key = prev_key;
    }
    http_server.global_registry = reg;
    http_server.launch().global_scheduler = sch;
    http_server.g_api_key = null;

    const sendUnload = struct {
        fn call(io_arg: std.Io, body: []const u8, resp_buf: []u8) ![]const u8 {
            var sv: [2]std.posix.fd_t = undefined;
            try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            var conn: Conn = undefined;
            Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, io_arg);

            var req_buf: [256]u8 = undefined;
            const req = try std.fmt.bufPrint(
                &req_buf,
                "POST /v1/unload-model HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ body.len, body },
            );
            _ = std.c.send(sv[1], req.ptr, req.len, 0);

            const server = try std.Thread.spawn(.{}, struct {
                fn run(c: *Conn) void {
                    handleConnection(std.testing.allocator, c) catch {};
                    c.close();
                }
            }.run, .{&conn});

            var total: usize = 0;
            while (total < resp_buf.len) {
                const n = std.c.recv(sv[1], resp_buf[total..].ptr, resp_buf.len - total, 0);
                if (n <= 0) break;
                total += @intCast(n);
            }
            _ = std.c.close(sv[1]);
            server.join();
            return resp_buf[0..total];
        }
    }.call;

    var resp: [2048]u8 = undefined;

    // Non-boolean if_idle -> 400.
    const bad_resp = try sendUnload(io, "{\"model\":\"m\",\"if_idle\":\"yes\"}", &resp);
    try std.testing.expect(std.mem.startsWith(u8, bad_resp, "HTTP/1.1 400"));

    // Malformed or non-object JSON must never fall back to an unconditional unload.
    for ([_][]const u8{
        "{\"model\":\"m\",\"if_idle\":true",
        "{\"model\":\"m\",\"if_idle\":true,}",
        "\"m\"",
    }) |malformed| {
        const mal_resp = try sendUnload(io, malformed, &resp);
        try std.testing.expect(std.mem.startsWith(u8, mal_resp, "HTTP/1.1 400"));
        try std.testing.expect(entry.state == .ready);
    }

    // Active request (refcount > 0): unloadModelIfIdle remains a no-op for internal callers,
    // while POST /v1/unload-model with if_idle refuses with 409 model_busy.
    _ = entry.refcount.fetchAdd(1, .acq_rel);
    try sch.unloadModelIfIdle("m", 0);
    try std.testing.expect(entry.state == .ready);
    const busy_resp = try sendUnload(io, "{\"model\":\"m\",\"if_idle\":true}", &resp);
    try std.testing.expect(std.mem.startsWith(u8, busy_resp, "HTTP/1.1 409"));
    try std.testing.expect(std.mem.indexOf(u8, busy_resp, "model_busy") != null);
    try std.testing.expect(entry.state == .ready);
    _ = entry.refcount.fetchSub(1, .acq_rel);

    // Loading entry -> 409 immediately, model stays loading.
    entry.state = .loading;
    const loading_resp = try sendUnload(io, "{\"model\":\"m\",\"if_idle\":true}", &resp);
    try std.testing.expect(std.mem.startsWith(u8, loading_resp, "HTTP/1.1 409"));
    try std.testing.expect(std.mem.indexOf(u8, loading_resp, "model_busy") != null);
    try std.testing.expect(entry.state == .loading);

    // Idle ready entry (refcount == 0) -> 200, model unloads.
    entry.state = .ready;
    const ok_resp = try sendUnload(io, "{\"model\":\"m\",\"if_idle\":true}", &resp);
    try std.testing.expect(std.mem.startsWith(u8, ok_resp, "HTTP/1.1 200"));
    try std.testing.expect(entry.state == .unloaded);
}

test "an unknown model id that falls back to the default is counted, and nothing breaks with metrics off" {
    const saved = http_server.g_metrics;
    defer http_server.g_metrics = saved;
    http_server.g_metrics = null;
    noteModelFallback("POST", "/v1/chat/completions", "gpt-4", "m");

    var m = instr.Metrics.init();
    http_server.g_metrics = &m;
    noteModelFallback("POST", "/v1/chat/completions", "gpt-4", "m");
    noteModelFallback("POST", "/api/chat", "old\nid", "m");
    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try instr.renderPrometheus(&m, &w);
    try std.testing.expect(std.mem.indexOf(u8, buf[0..w.end], "mlx_serve:model_fallback_total 2\n") != null);
}

test "an unknown model id logs at info the first time it is seen, at debug after that" {
    var seen: SeenIds = .{};
    try std.testing.expect(seen.firstSight("gpt-4o"));
    try std.testing.expect(!seen.firstSight("gpt-4o"));
    try std.testing.expect(!seen.firstSight("gpt-4o"));
    try std.testing.expect(seen.firstSight("claude-3-opus"));
}

test "adapter route options: ablation on chat/completions only; cache refused on decisions/systemone" {
    const chat = adapterRouteOptions("/v1/chat/completions", false);
    try std.testing.expect(chat.allow_ablation and chat.allow_cache);
    const comp = adapterRouteOptions("/v1/completions", false);
    try std.testing.expect(comp.allow_ablation and comp.allow_cache);
    for ([_][]const u8{ "/v1/messages", "/v1/responses", "/api/chat", "/api/generate" }) |p| {
        const r = adapterRouteOptions(p, false);
        try std.testing.expect(!r.allow_ablation and r.allow_cache);
    }
    for ([_][]const u8{ "/v1/decisions", "/v1/systemone" }) |p| {
        const r = adapterRouteOptions(p, true);
        try std.testing.expect(!r.allow_ablation and !r.allow_cache);
    }
}

test "proxied adapter field refusal: adapter fields are local-only or unsupported, cache refused" {
    const remote = proxiedAdapterFieldRefusal(.{ .adapters = true }, false, false).?;
    try std.testing.expectEqual(@as(u16, 403), remote.status);
    try std.testing.expectEqualStrings("AdaptersLocalOnly", remote.name);
    const remote_legacy = proxiedAdapterFieldRefusal(.{ .lora = true }, true, false).?;
    try std.testing.expectEqualStrings("AdaptersLocalOnly", remote_legacy.name);
    const remote_plural = proxiedAdapterFieldRefusal(.{ .lora = true, .lora_plural = true }, true, false).?;
    try std.testing.expectEqualStrings("LoraPathsLocalOnly", remote_plural.name);
    // A null LoRA field behaves as omitted on a proxied model too.
    try std.testing.expect(proxiedAdapterFieldRefusal(.{ .lora = true }, false, false) == null);
    const local = proxiedAdapterFieldRefusal(.{ .adapters = true }, false, true).?;
    try std.testing.expectEqual(@as(u16, 400), local.status);
    try std.testing.expectEqualStrings("UnsupportedAdapterKindOnRoute", local.name);
    const cache = proxiedAdapterFieldRefusal(.{ .cache = true }, false, false).?;
    try std.testing.expectEqualStrings("CachePolicyNotServed", cache.name);
    try std.testing.expect(proxiedAdapterFieldRefusal(.{}, false, false) == null);
}

test "adapter block route: only inference routes reach the adapter parser" {
    try std.testing.expect(adapterBlockRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(adapterBlockRoute("POST", "/v1/completions"));
    try std.testing.expect(adapterBlockRoute("POST", "/v1/decisions"));
    try std.testing.expect(adapterBlockRoute("POST", "/v1/systemone"));
    try std.testing.expect(adapterBlockRoute("POST", "/api/chat"));
    try std.testing.expect(adapterBlockRoute("POST", "/api/generate"));
    try std.testing.expect(!adapterBlockRoute("POST", "/v1/load-model"));
    try std.testing.expect(!adapterBlockRoute("POST", "/v1/unload-model"));
    try std.testing.expect(!adapterBlockRoute("POST", "/v1/embeddings"));
    try std.testing.expect(!adapterBlockRoute("POST", "/v1/audio/transcriptions"));
    try std.testing.expect(!adapterBlockRoute("GET", "/v1/models"));
}

test "decision head resolution: request package, selected launch adapter, then a bundled model head" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();

    var pin: [64]u8 = undefined;
    @memset(&pin, '0');
    var req: adapter_request_mod.Request = .{ .present = true, .count = 1 };
    req.entries[0] = .{ .resolved = .{
        .path = @constCast("lora"),
        .name = @constCast("pkg"),
        .reference = @constCast("pkg"),
        .under_root = true,
        .package = .{
            .pin = pin,
            .decision_head = .{ .dir = @constCast("head"), .prompt = .joint_schema, .max_length = 4096, .batch_window_us = 1000, .format = .lm_prior },
        },
    } };

    const sel = try resolveDecisionHead(req, "/model", .{}, false, 0, al, std.testing.io);
    try std.testing.expectEqual(DecisionHead.Origin.package, sel.origin);
    try std.testing.expectEqualStrings("head", sel.dir);
    try std.testing.expectEqual(@as(u32, 4096), sel.max_length.?);
    try std.testing.expectEqual(@as(u32, 1000), sel.batch_window_us.?);
    try std.testing.expectEqualStrings("lm_prior", sel.format.?);

    // A request naming adapters replaces the launch adapter: its paired head is never used, so a
    // launch adapter that no longer resolves cannot fail such a request.
    const launch = lora_w.LaunchView{ .single = .{ .path = @constCast("/nonexistent/pkg") } };
    const base_req: adapter_request_mod.Request = .{ .present = true, .explicit_base = true };
    const model_sel = try resolveDecisionHead(base_req, "/model", launch, true, 0, al, std.testing.io);
    try std.testing.expectEqual(DecisionHead.Origin.model, model_sel.origin);
    try std.testing.expectEqualStrings("/model", model_sel.dir);
    // A selected launch adapter that cannot be resolved surfaces by name, never a silent model fallback.
    try std.testing.expectError(error.AdapterNotFound, resolveDecisionHead(.{}, "/model", launch, true, 0, al, std.testing.io));

}

test "decision head resolution: a selected launch package supplies its head" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "pkg");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":4096}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/joint_head.safetensors", .data = "" });
    const manifest = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"decision_head\":{\"dir\":\".\",\"prompt\":\"joint_schema\",\"max_length\":8192,\"batch_window_us\":3000}}}";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/manifest.json", .data = manifest });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(std.testing.io, &buf);
    const pkg_dir = try std.fs.path.join(std.testing.allocator, &.{ buf[0..n], "pkg" });
    defer std.testing.allocator.free(pkg_dir);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const launch = lora_w.LaunchView{ .single = .{ .path = pkg_dir } };
    const sel = try resolveDecisionHead(.{}, "/model", launch, true, 0, arena.allocator(), std.testing.io);
    try std.testing.expectEqual(DecisionHead.Origin.launch, sel.origin);
    try std.testing.expectEqualStrings(pkg_dir, sel.dir);
    try std.testing.expectEqual(@as(u32, 8192), sel.max_length.?);
    try std.testing.expectEqual(@as(u32, 3000), sel.batch_window_us.?);
}

test "decision head resolution: an alias module supplies its head unless adapters are present" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "pkg");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/joint_head_config.json", .data = "{\"format\":\"lm_prior\",\"hidden_size\":4096}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/joint_head.safetensors", .data = "" });
    const manifest = "{\"format\":\"adapter-package\",\"version\":1,\"base\":{\"config_sha256\":\"e6d60019df2479b700341c2b0d953ff3dee36fecf6e41824a4a239489341c123\"},\"parts\":{\"decision_head\":{\"dir\":\".\",\"prompt\":\"joint_schema\",\"max_length\":4096,\"batch_window_us\":1000}}}";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/manifest.json", .data = manifest });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(std.testing.io, &buf);
    const pkg_dir = try std.fs.path.join(std.testing.allocator, &.{ buf[0..n], "pkg" });
    defer std.testing.allocator.free(pkg_dir);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const modules = [_]lora_w.LaunchModule{.{ .alias = @constCast("alias"), .path = pkg_dir, .id = 42 }};
    const launch = lora_w.LaunchView{ .modules = &modules };
    const sel = try resolveDecisionHead(.{}, "/model", launch, false, 42, arena.allocator(), std.testing.io);
    try std.testing.expectEqual(DecisionHead.Origin.launch, sel.origin);
    try std.testing.expectEqualStrings(pkg_dir, sel.dir);
    // A request naming adapters drops the alias adapter and its paired head.
    const base_req: adapter_request_mod.Request = .{ .present = true, .explicit_base = true };
    const model_sel = try resolveDecisionHead(base_req, "/model", launch, false, 42, arena.allocator(), std.testing.io);
    try std.testing.expectEqual(DecisionHead.Origin.model, model_sel.origin);
}

test "decision head resolution: a package without a head falls back to the model head" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var pin: [64]u8 = undefined;
    @memset(&pin, '0');
    var req: adapter_request_mod.Request = .{ .present = true, .count = 1 };
    req.entries[0] = .{ .resolved = .{ .path = @constCast("lora"), .name = @constCast("pkg"), .reference = @constCast("pkg"), .under_root = true, .package = .{ .pin = pin } } };
    const sel = try resolveDecisionHead(req, "/model", .{}, false, 0, arena.allocator(), std.testing.io);
    try std.testing.expectEqual(DecisionHead.Origin.model, sel.origin);
    try std.testing.expectEqualStrings("/model", sel.dir);
}

/// Send one real HTTP/1.1 request through `handleConnection` and return the raw reply bytes.
fn syntheticHttpReply(method: []const u8, path: []const u8, body: []const u8, loopback: bool, out: []u8) ![]const u8 {
    return syntheticHttpReplyWithHeaders(method, path, body, loopback, "", out);
}

fn syntheticHttpReplyWithHeaders(method: []const u8, path: []const u8, body: []const u8, loopback: bool, extra_headers: []const u8, out: []u8) ![]const u8 {
    const mlx_engine = @import("../engines/mlx.zig");
    const cpu_state = @import("../registry/cpu_state.zig");
    const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/nonexistent/adapter-route-model", 1024);
    try reg.setDefault("m");
    const tok = try a.create(tokenizer_mod.Tokenizer);
    tok.* = tokenizer_mod.Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    entry.tokenizer = tok;
    entry.state = .ready;
    var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 0);
    defer cpu_state.freeCpuState(a, &stub);
    const sch = try mlx_engine.start(a, io, .{
        .registry = reg,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .warmup_eager = false,
    }, 1);
    defer sch.deinit();
    const prev = .{ http_server.global_registry, http_server.g_api_key, http_server.g_api_key_strict, http_server.g_lan, http_server.launch().global_scheduler };
    defer {
        http_server.global_registry = prev[0];
        http_server.g_api_key = prev[1];
        http_server.g_api_key_strict = prev[2];
        http_server.g_lan = prev[3];
        http_server.launch().global_scheduler = prev[4];
    }
    http_server.global_registry = reg;
    http_server.g_api_key = null;
    http_server.g_api_key_strict = false;
    http_server.g_lan = null;
    http_server.launch().global_scheduler = sch;
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    const addr: std.Io.net.IpAddress = if (loopback) .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } else .{ .ip4 = .{ .bytes = .{ 192, 168, 1, 5 }, .port = 1234 } };
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = addr } }, std.testing.io);
    const req = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{s}Content-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, extra_headers, body.len, body });
    defer a.free(req);
    _ = std.c.send(sv[1], req.ptr, req.len, 0);
    const server = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn) void {
            handleConnection(std.testing.allocator, c) catch {};
            c.close();
        }
    }.run, .{&conn});
    var total: usize = 0;
    while (total < out.len) {
        const n = std.c.recv(sv[1], out[total..].ptr, out.len - total, 0);
        if (n <= 0) break;
        total += @intCast(n);
    }
    server.join();
    return out[0..total];
}

test "adapter HTTP gates: early routes and inference routes refuse with named reasons" {
    var buf: [4096]u8 = undefined;
    const load_remote = try syntheticHttpReply("POST", "/v1/load-model", "{\"adapters\":[\"omp\"]}", false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, load_remote, "HTTP/1.1 403") != null);
    try std.testing.expect(std.mem.indexOf(u8, load_remote, "\"reason\":\"AdaptersLocalOnly\"") != null);
    const load_local = try syntheticHttpReply("POST", "/v1/load-model", "{\"adapters\":[\"omp\"]}", true, &buf);
    try std.testing.expect(std.mem.indexOf(u8, load_local, "HTTP/1.1 400") != null);
    try std.testing.expect(std.mem.indexOf(u8, load_local, "\"reason\":\"UnsupportedAdapterKindOnRoute\"") != null);
    const unload_remote = try syntheticHttpReply("POST", "/v1/unload-model", "{\"adapters\":[\"omp\"]}", false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, unload_remote, "\"reason\":\"AdaptersLocalOnly\"") != null);
    const root_remote = try syntheticHttpReply("POST", "/", "{\"lora_path\":\"omp\"}", false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, root_remote, "\"reason\":\"AdaptersLocalOnly\"") != null);
    const ollama_early = try syntheticHttpReply("POST", "/api/tags", "{\"adapters\":[\"omp\"]}", false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, ollama_early, "\"reason\":\"AdaptersLocalOnly\"") != null);
    const media_singular = try syntheticHttpReply("POST", "/v1/images/generations", "{\"model\":\"m\",\"lora_path\":\"omp\"}", false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, media_singular, "HTTP/1.1 400") != null);
    try std.testing.expect(std.mem.indexOf(u8, media_singular, "this route does not apply a singular LoRA adapter") != null);
    const header_main = try syntheticHttpReplyWithHeaders("POST", "/v1/chat/completions", "{\"model\":\"m\",\"messages\":[]}", false, "X-MLX-KV-Reuse-Stale: 1\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, header_main, "HTTP/1.1 403") != null);
    try std.testing.expect(std.mem.indexOf(u8, header_main, "\"reason\":\"CachePolicyLocalOnly\"") != null);
    const header_early = try syntheticHttpReplyWithHeaders("POST", "/v1/load-model", "{}", false, "X-MLX-KV-Reuse-Stale: 1\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, header_early, "HTTP/1.1 403") != null);
    try std.testing.expect(std.mem.indexOf(u8, header_early, "\"reason\":\"CachePolicyLocalOnly\"") != null);
    const embeddings_plural = try syntheticHttpReply("POST", "/v1/embeddings", "{\"lora_paths\":[\"omp\"]}", false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, embeddings_plural, "HTTP/1.1 403") != null);
    try std.testing.expect(std.mem.indexOf(u8, embeddings_plural, "\"reason\":\"LoraPathsLocalOnly\"") != null);
    const embeddings_local = try syntheticHttpReply("POST", "/v1/embeddings", "{\"adapters\":[\"omp\"]}", true, &buf);
    try std.testing.expect(std.mem.indexOf(u8, embeddings_local, "\"reason\":\"UnsupportedAdapterKindOnRoute\"") != null);
    for ([_][]const u8{ "/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat", "/api/generate", "/v1/decisions", "/v1/systemone" }) |p| {
        const reply = try syntheticHttpReply("POST", p, "{\"model\":\"m\",\"messages\":[],\"prompt\":\"x\",\"max_tokens\":1,\"adapters\":[\"omp\"]}", false, &buf);
        try std.testing.expect(std.mem.indexOf(u8, reply, "HTTP/1.1 403") != null);
        try std.testing.expect(std.mem.indexOf(u8, reply, "\"reason\":\"AdaptersLocalOnly\"") != null);
    }
    for ([_][]const u8{ "/v1/decisions", "/v1/systemone" }) |p| {
        const reply = try syntheticHttpReply("POST", p, "{\"model\":\"m\",\"cache\":{}}", true, &buf);
        try std.testing.expect(std.mem.indexOf(u8, reply, "HTTP/1.1 400") != null);
        try std.testing.expect(std.mem.indexOf(u8, reply, "\"reason\":\"CachePolicyNotServed\"") != null);
    }
    // The retired raw ablation field is refused by name on early, media and inference routes.
    for ([_][]const u8{ "/v1/embeddings", "/v1/load-model", "/v1/chat/completions" }) |p| {
        const reply = try syntheticHttpReply("POST", p, "{\"model\":\"m\",\"messages\":[],\"ablation\":{\"profile\":\"p\"}}", true, &buf);
        try std.testing.expect(std.mem.indexOf(u8, reply, "HTTP/1.1 400") != null);
        try std.testing.expect(std.mem.indexOf(u8, reply, "\"reason\":\"BadAdapters\"") != null);
    }
}

test {
    _ = @import("../api/request_options.zig");
    _ = @import("../api/admission.zig");
    _ = @import("../api/anthropic.zig");
    _ = @import("../api/anthropic_stream.zig");
    _ = @import("../api/audio.zig");
    _ = @import("../api/chat_completions.zig");
    _ = @import("../api/cache_transfer.zig");
    _ = @import("../api/cache_rdma.zig");
    _ = @import("../api/chat_stream.zig");
    _ = @import("../api/completions.zig");
    _ = @import("../api/embeddings.zig");
    _ = @import("../api/format.zig");
    _ = @import("../api/logprobs.zig");
    _ = @import("../api/media_gate.zig");
    _ = @import("../api/models.zig");
    _ = @import("../api/ollama_routes.zig");
    _ = @import("../api/props.zig");
    _ = @import("../api/recall.zig");
    _ = @import("../api/request_model.zig");
    _ = @import("../api/request_text.zig");
    _ = @import("../api/responses/envelope.zig");
    _ = @import("../api/responses/events.zig");
    _ = responses;
    _ = @import("../api/responses/store.zig");
    _ = @import("../api/responses/ws.zig");
    _ = @import("../api/sampling.zig");
    _ = @import("../api/submit.zig");
    _ = @import("../api/tokenize.zig");
    _ = @import("../chat/reasoning/request.zig");
    _ = @import("../chat/stops.zig");
    _ = @import("../chat/tools/pipeline.zig");
    _ = @import("auth.zig");
    _ = @import("conn.zig");
    _ = @import("errors.zig");
    _ = @import("listen.zig");
    _ = @import("request.zig");
    _ = @import("respond.zig");
    _ = @import("sse.zig");
    _ = @import("../lan/http.zig");
    _ = @import("../launch/http.zig");
    _ = @import("../media/decode.zig");
    _ = @import("../media/encode.zig");
    _ = @import("../media/placeholders.zig");
    _ = @import("../media/prepare.zig");
    _ = @import("../media/request_media.zig");
    _ = @import("../media_jobs/http.zig");
    _ = @import("../registry/memory_ceiling.zig");
    _ = @import("../../mlx/state.zig");
    _ = @import("../../plugins/deepseek_v4/bill.zig");
    _ = @import("../../plugins/deepseek_v41/bill.zig");
    _ = @import("../../plugins/lfm2/media.zig");
    _ = @import("../../plugins/nemotron_h/media.zig");
    _ = @import("../../plugins/qwen3_5/minicpm_media.zig");
    _ = @import("../../plugins/qwen4_exp/bill.zig");
    _ = @import("../media/qwen_mrope.zig");
}
