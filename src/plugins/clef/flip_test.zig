//! Clef's flip test against its legacy HTTP golden.

const harness = @import("../../host/media_jobs/plugin/flip_harness.zig");

test "flip: clef answers its legacy arm's bytes" {
    try harness.expectDecisions(harness.Fixture(@import("plugin.zig"), @embedFile("fixtures/legacy_http.golden")), &.{"{\"truncate\":1}"});
}
