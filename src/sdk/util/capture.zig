//! Append-or-set helper for engine capture buffers shared by chunked prefill and plugin forwards.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const array = @import("../../mlx/array.zig");

/// Append `src` to `target` along the token axis when `accumulate` is on and `target` already holds rows;
/// otherwise replace `target` with `src`.
pub fn appendOrSet(target: *mlx.mlx_array, src: mlx.mlx_array, accumulate: bool, s: mlx.mlx_stream) !void {
    // A plugin that wrote no rows must not wipe a capture accumulated by earlier chunks.
    if (src.ctx == null) return;
    if (accumulate and target.*.ctx != null and mlx.getShape(target.*).len > 0) {
        const parts = [_]mlx.mlx_array{ target.*, src };
        const joined = try array.concatAxis1(s, &parts);
        _ = mlx.mlx_array_free(target.*);
        target.* = joined;
    } else {
        if (target.*.ctx != null) {
            _ = mlx.mlx_array_free(target.*);
            target.* = mlx.mlx_array_new();
        }
        _ = mlx.mlx_array_set(target, src);
    }
}

test "appendOrSet: a null source keeps the capture, accumulate joins, replace swaps" {
    const testing = std.testing;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var buf2: [8]f32 = @splat(1);
    var buf1: [4]f32 = @splat(2);
    var target = mlx.mlx_array_new_data(&buf2, &[_]c_int{ 1, 2, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(target);
    // A plugin that wrote no rows must not wipe the accumulated capture.
    try appendOrSet(&target, mlx.mlx_array_new(), true, s);
    try testing.expectEqual(@as(usize, 8), mlx.mlx_array_size(target));
    // Accumulate appends along the token axis.
    const src = mlx.mlx_array_new_data(&buf1, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(src);
    try appendOrSet(&target, src, true, s);
    try testing.expectEqual(@as(usize, 12), mlx.mlx_array_size(target));
    // Replace swaps the whole capture.
    try appendOrSet(&target, src, false, s);
    try testing.expectEqual(@as(usize, 4), mlx.mlx_array_size(target));
}
