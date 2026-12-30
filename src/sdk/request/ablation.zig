//! A request's directional ablation (`abi.Ablation`), resolved by the host from a profile the server loaded at launch.

/// The strongest ablation a request may ask for. Above 1 the projection removes more than the component along the
/// direction; the ceiling keeps a typo from clearing the whole stream.
pub const max_strength: f32 = 30;

pub const Request = struct {
    /// The profile's unit direction, `[hidden]` f32; owned by the server's profile set, which outlives every request.
    direction: []const f32,
    /// In (0, max_strength]: a strength of 0 never reaches the engine (the request runs as a standard one).
    strength: f32,
    /// The profile's content hash with the strength folded in (`abi.Ablation.key`).
    key: u64,
};
