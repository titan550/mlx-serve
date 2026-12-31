//! Errors that cross a compile-unit boundary travel by name: every unit numbers its own error set, so a returned
//! `anyerror` value means something else on the other side.

const std = @import("std");

/// Every error the host tells apart from an engine call. Anything else arrives as `error.EngineFailed`, its name in
/// `last` for the message.
/// The adapter names a plugin may refuse a request with: every one maps to a 400 (a bad spec) or 503
/// (residency) rather than a generic forward failure.
pub fn isAdapterError(name: []const u8) bool {
    inline for ([_][]const u8{
        "AdapterIdentityUnavailable", "AdapterMixed", "AdapterNotSupported", "BadLoraShape",
        "EmptyAdapter",        "IncompleteAdapter", "LokrFusedSource",    "UnknownAdapterModule",
        "BadQuantizedAdapter",
        "LoraShape",           "LoraUnmatched",     "TooManyAdapters",    "UnknownAdapter",
        "AdapterStale",
        "AdapterHeadNotSupported", "KvReuseStaleHybrid", "AblationMixedSeq",
        "LokrUnsupported", "AblationAcrossCluster", "AblationSlots", "AblationWidth",
        "AblationShape", "AblationDtype", "TooManyRows", "DecisionTrunkMissing",
        "DecisionCaptureMissing", "PrefillHeldForMemory",
    }) |n| {
        if (std.mem.eql(u8, name, n)) return true;
    }
    return false;
}

pub const Known = error{
    AdapterIdentityUnavailable,
    AdapterMixed,
    AdapterNotSupported,
    BadLoraShape,
    BadQuantizedAdapter,
    EmptyAdapter,
    IncompleteAdapter,
    LokrFusedSource,
    UnknownAdapterModule,
    LoraShape,
    LoraUnmatched,
    TooManyAdapters,
    UnknownAdapter,
    AdapterStale,
    AdapterHeadNotSupported,
    KvReuseStaleHybrid,
    AblationMixedSeq,
    LokrUnsupported,
    AblationAcrossCluster,
    AblationSlots,
    AblationWidth,
    AblationShape,
    AblationDtype,
    TooManyRows,
    DecisionTrunkMissing,
    DecisionCaptureMissing,
    PrefillHeldForMemory,
    EmptyPrompt,
    EngineBusy,
    EngineUnsupported,
    GenerationFailed,
    GenerationOutOfMemory,
    GpuContextLost,
    GpuTimeout,
    InsufficientMemory,
    DistWorkerNotJoined,
    LoadFailed,
    NoDefaultModel,
    NotEnoughMemory,
    NotLoaded,
    OutOfMemory,
    PrefillDoesNotFit,
    PromptLogprobsUnavailable,
    Shutdown,
    UnknownModelId,
    WriteFailed,
    QueueFull,
    ModelBusy,
    NotEmbeddingModel,
    NoVisionEncoder,
    MissingVisionWeights,
    Timeout,
    EmbedFailed,
    VisionEncodeFailed,
    CacheExportFailed,
    CacheImportFailed,
    ModelNotReady,
    SlotFailed,
    Open,
    VideoUnsupported,
    EngineFailed,
};

/// The name of the last unknown error this thread received, one per thread across every compile unit.
pub const last_tls = @import("shared.zig").SharedThreadLocal([]const u8, "err_name_last", "", @This());
pub inline fn last() []const u8 {
    return last_tls.get().*;
}

/// The error `name` stands for on this side.
pub fn toError(name: []const u8) Known {
    inline for (@typeInfo(Known).error_set.error_names.?) |e| {
        if (std.mem.eql(u8, name, e)) return @field(Known, e);
    }
    last_tls.get().* = name;
    return error.EngineFailed;
}

/// Turns a call's result name (null = success) into this side's error.
pub fn check(name: ?[]const u8) Known!void {
    if (name) |n| return toError(n);
}

test "err_name: a known name comes back as the same error; an unknown one keeps its name" {
    try std.testing.expectEqual(error.PrefillDoesNotFit, toError("PrefillDoesNotFit"));
    // A load the GPU timed out on answers its own 503, not a generic 500.
    try std.testing.expectEqual(error.GpuTimeout, toError("GpuTimeout"));
    try std.testing.expectEqual(error.EngineFailed, toError("InvalidQwen4Indexer"));
    // The engine's load tells a missing tower (vision off) from a failed load, across the module unit too.
    try std.testing.expectEqual(error.MissingVisionWeights, toError("MissingVisionWeights"));
    try std.testing.expectEqualStrings("InvalidQwen4Indexer", last());
    try check(null);
}

test "err_name: the adapter block Known leads with is exactly what isAdapterError accepts" {
    const adapter_names = [_][]const u8{
        "AdapterIdentityUnavailable", "AdapterMixed", "AdapterNotSupported", "BadLoraShape",
        "BadQuantizedAdapter",         "EmptyAdapter",  "IncompleteAdapter",   "LokrFusedSource",
        "UnknownAdapterModule",        "LoraShape",     "LoraUnmatched",       "TooManyAdapters",
        "UnknownAdapter",              "AdapterStale",  "AdapterHeadNotSupported", "KvReuseStaleHybrid",
        "AblationMixedSeq", "LokrUnsupported", "AblationAcrossCluster", "AblationSlots",
        "AblationWidth", "AblationShape", "AblationDtype", "TooManyRows",
        "DecisionTrunkMissing", "DecisionCaptureMissing", "PrefillHeldForMemory",
    };
    const known = @typeInfo(Known).error_set.error_names.?;
    // The two lists must agree both ways: a name added to one and not the other silently breaks the 400/503
    // mapping. `error_names` is sorted, so compare as sets, not positions.
    var seen: usize = 0;
    for (known) |k| {
        var in_list = false;
        for (adapter_names) |a| if (std.mem.eql(u8, a, k)) {
            in_list = true;
            break;
        };
        if (in_list) {
            seen += 1;
            try std.testing.expect(isAdapterError(k));
        } else {
            try std.testing.expect(!isAdapterError(k));
        }
    }
    try std.testing.expectEqual(adapter_names.len, seen);
}
