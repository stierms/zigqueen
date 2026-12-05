//! Engine evaluation backend: a single pure-NNUE evaluator.
//!
//! The engine evaluates exclusively with the bullet-trained Chess768 net in
//! `nnue768.zig`. Per-ply white/black accumulators are maintained incrementally
//! across make/unmake: `prepareRoot` does one full refresh at the root, then
//! `onMakeMove`/`onMakeNullMove` apply only the changed features, and `evaluate`
//! runs the output layer over the maintained accumulator. `nnue768.evaluate`
//! (full refresh) remains the bit-exact correctness reference.

const std = @import("std");
const builtin = @import("builtin");
const nnue768 = @import("nnue768.zig");
const position = @import("../core/position.zig");
const move_mod = @import("../core/move.zig");
const make_unmake = @import("../movegen/make_unmake.zig");
const search_stack = @import("../search/stack.zig");
const score_mod = @import("../search/score.zig");
const net_share = @import("net_share.zig");
const shared_blob = @import("../util/shared_blob.zig");

pub const builtin_eval_file = "<builtin>";

comptime {
    // The v6 full-threat path stack must cover every search ply (nnue768 cannot
    // import the search stack — the modules would cycle — so bind them here).
    std.debug.assert(nnue768.FT_MAX_PLY >= search_stack.MAX_PLY);
}

/// Opt-in cross-check: when true (Debug only), every threats eval asserts the
/// incrementally-maintained accumulator matches a full refresh. Off by default
/// so search-logic unit tests can drive eval paths on an uninitialized root
/// accumulator (they assert on moves/scores, not eval magnitudes). The dedicated
/// `threats incremental == refresh` test flips this on and runs a real search
/// (with prepareRoot) across a battery of positions — that's the standing guard.
pub var verify_threats_incremental: bool = false;

/// Single source of truth for the default NNUE output scale (percent). Raw net output
/// is multiplied by net.scale * this/100 before search uses it; tuned per-net so the
/// engine's centipawn pruning margins read right. v3.1.1: 54 (readability, strength-
/// neutral). v4.4.0: 65 (the l16 layerstack net; implied 65.2). v4.0.6: 62 — the first principled look (working-band distribution match
/// vs the margin-tuned regime implied 58-63; probes on the SB1200 threats net read
/// s44 -3.1+/-9.3 / s62 +1.8+/-8.2 vs 54 = a shallow plateau, 62 the gentle top).
pub const default_nnue_scale_percent: u16 = 66;

/// v6 (ZQB9 full-threats) nets are calibrated at a DIFFERENT scale than the
/// ZQB1-8 family. Measured 2026-08-09 by fixed-nodes sweep on the v6 net:
/// 36 -> -3.5, 42 -> +52.2, 48 -> +52.9, 66 -> +15.5 Elo (plateau 42-48, cliff
/// below 40). Running a ZQB9 net at the inherited 66 costs ~35 Elo — three
/// quarters of the architecture's gain — so the scale must follow the NET, not
/// a global constant. An explicit `NNUE Scale Percent` still overrides.
/// 2026-10-01 (BT4, A1): BT4 scores 6-10% wider than 94da on search-like positions;
/// 44 against 48 at STC capped at 16,000 games, positive but unresolved; taken by
/// operator ruling (artifacts/research/a1-scale-20261001/).
pub const zqb9_nnue_scale_percent: u16 = 44;

/// ZQBA (ZQB9 + pawn-pair block): 2026-10-02 (B3 candidate, net A of the pilot). Net A's
/// eval spread on A1's tree mix is 0.979 of a637's (|eval| quantile ratios at p50/p75/p90;
/// game parents 0.987), so matching a637 at 44 gives round(44 / 0.979) = 45
/// (artifacts/research/b3-pawn-pairs-20260930/candidate/spread.json); v2 shipped at 45.
/// 2026-10-09: the embedded E-final (v2 extended with full-network QAT, SB 330) measures
/// k_tree 0.9954 by the same frozen rule, so round(44 / 0.9954) = 44
/// (artifacts/research/v2-ext-20261008/final/spread-e-final-sb330.json); accepted at 44
/// (VE3 STC H1 +5.75 against v2 at 45).
pub const zqba_nnue_scale_percent: u16 = 44;

/// ZQBC v3 (split-width asymmetric FT + PosSkip dual-act head): calibrated via
/// heldout RMS/MAD scale fit against E.zqba@44 (RMS=41.09%, MAD=41.54%).
pub const zqbc_nnue_scale_percent: u16 = 41;

/// The scale a net expects when the user has not chosen one.
pub fn autoScalePercent(net: *const nnue768.Net) u16 {
    if (net.pawn_psqt_bucketed) return zqbc_nnue_scale_percent;
    if (net.pawn_inputs != 0) return zqba_nnue_scale_percent;
    return if (net.full_threats) zqb9_nnue_scale_percent else default_nnue_scale_percent;
}

/// The scale the ENGINE STARTS AT — derived at comptime from the embedded net's
/// magic, so the UCI-advertised default can never drift from what the engine
/// actually uses. (A GUI that echoes the advertised default back as a
/// `setoption` must not silently downgrade the engine.)
/// Keyed like `autoScalePercent`: ZQBC carries `pawn_psqt_bucketed`, ZQBA/ZQBB
/// carry the pawn block.
pub const builtin_nnue_scale_percent: u16 = if (std.mem.eql(u8, nnue768.default_net_bytes[0..4], nnue768.MAGIC_C))
    zqbc_nnue_scale_percent
else if (std.mem.eql(u8, nnue768.default_net_bytes[0..4], nnue768.MAGIC_A) or std.mem.eql(u8, nnue768.default_net_bytes[0..4], nnue768.MAGIC_B))
    zqba_nnue_scale_percent
else if (std.mem.eql(u8, nnue768.default_net_bytes[0..4], nnue768.MAGIC9))
    zqb9_nnue_scale_percent
else
    default_nnue_scale_percent;

pub const Options = struct {
    nnue_scale_percent: u16 = builtin_nnue_scale_percent,
    eval_file_path: ?[]const u8 = null,
    /// Whether `nnue_scale_percent` is an explicit choice that a loaded net must not
    /// override. null: explicit iff it differs from the family default (the historic
    /// inference); the CLI passes true whenever a scale was given, so a scale equal to
    /// the default still pins a ZQBA net (B3 review finding 4).
    scale_explicit: ?bool = null,
    /// Map the loaded net's weights from one machine-wide read-only copy
    /// shared with every other zigqueen process of this user that loaded the
    /// same bytes (net_share.zig). Off by default; the UCI engine turns it on
    /// only through the option `NNUE Shared Weights` (default off).
    share_weights: bool = false,

    fn explicitScale(self: Options) bool {
        return self.scale_explicit orelse (self.nnue_scale_percent != builtin_nnue_scale_percent);
    }
};

/// Re-exported so callers that share one net across engines (datagen --threads)
/// can name the type without importing nnue768.
pub const Net = nnue768.Net;
pub const LeanThreatAux = nnue768.LeanThreatAux;

/// Load the embedded default net as a standalone caller-owned object — the
/// single shared copy behind `EngineState.initBorrowedNet`. Free with
/// `net.destroy(allocator)` after every borrowing engine is deinited.
pub fn loadDefaultNet(allocator: std.mem.Allocator) !*Net {
    return nnue768.loadDefault(allocator);
}

pub const EngineState = struct {
    allocator: std.mem.Allocator,
    nnue_scale_percent: u16 = builtin_nnue_scale_percent,
    /// True once the scale was chosen explicitly (UCI setoption / CLI); while
    /// false, loading a net adopts that net's `autoScalePercent`.
    scale_explicit: bool = false,
    /// The active net (a `ZQB1` Chess768 net). Always set after `init`.
    net: ?*const nnue768.Net = null,
    /// Destruction handle for a privately loaded net. Borrowing states leave
    /// this null; only the external owner may destroy their shared allocation.
    /// The search-facing view above never grants a mutable Net pointer.
    /// Net's slice fields are still shallow-const: their payloads must remain
    /// immutable after load, and the owner must outlive every borrower.
    owned_net: ?*nnue768.Net = null,
    /// Owned path of a file-loaded net; null when using the embedded default.
    net_path: ?[]u8 = null,
    /// Whether loads publish/attach the weights to a shared blob.
    share_weights: bool = false,
    /// How the owned net's weights are held (shared or private, and why).
    weights: net_share.Status = .{},
    /// Shared-blob namespace (tests use their own; the engine the default).
    share_config: shared_blob.Config = .{},

    pub fn init(allocator: std.mem.Allocator, options: Options) !EngineState {
        var state = EngineState{
            .allocator = allocator,
            .nnue_scale_percent = options.nnue_scale_percent,
            // An explicit caller-supplied scale must survive the load-time adoption below.
            .scale_explicit = options.explicitScale(),
            .share_weights = options.share_weights,
        };
        errdefer state.deinit();
        try state.loadModelFile(options.eval_file_path orelse builtin_eval_file);
        return state;
    }

    /// Borrow an already-loaded net instead of owning a private copy (the
    /// datagen --threads seam: N per-thread engines around ONE 74.6MB weight
    /// blob). The caller keeps ownership and must outlive this state; deinit
    /// never destroys a borrowed net. Scale adoption matches `init`'s.
    pub fn initBorrowedNet(allocator: std.mem.Allocator, net: *const nnue768.Net, options: Options) EngineState {
        var state = EngineState{
            .allocator = allocator,
            .nnue_scale_percent = options.nnue_scale_percent,
            .scale_explicit = options.explicitScale(),
            .net = net,
        };
        state.adoptNetScale();
        return state;
    }

    pub fn deinit(self: *EngineState) void {
        self.unload();
    }

    /// The owner must outlive this view. Preserve the exact selected scale,
    /// including whether it was explicit; never transfer destruction or path
    /// ownership to a worker. Path announcements belong to the pool owner.
    pub fn borrow(self: *const EngineState, allocator: std.mem.Allocator) EngineState {
        std.debug.assert(self.net != null);
        return .{
            .allocator = allocator,
            .net = self.net,
            .nnue_scale_percent = self.nnue_scale_percent,
            .scale_explicit = self.scale_explicit,
        };
    }

    pub fn setNnueScalePercent(self: *EngineState, nnue_scale_percent: u16) void {
        self.nnue_scale_percent = nnue_scale_percent;
        self.scale_explicit = true;
    }

    /// Adopt the loaded net's expected scale unless the user pinned one.
    fn adoptNetScale(self: *EngineState) void {
        if (self.scale_explicit) return;
        if (self.net) |net| self.nnue_scale_percent = autoScalePercent(net);
    }

    pub fn loadModelFile(self: *EngineState, path: []const u8) !void {
        const trimmed = std.mem.trim(u8, path, " \t\r\n");
        if (trimmed.len == 0 or std.mem.eql(u8, trimmed, builtin_eval_file)) {
            const net = try nnue768.loadDefault(self.allocator);
            errdefer net.destroy(self.allocator);
            // Share before the previous net goes: reloading the same bytes
            // attaches to the blob this process already holds.
            const weights = self.shareLoaded(net);
            self.unload();
            self.net = net;
            self.owned_net = net;
            self.weights = weights;
            self.adoptNetScale();
            return;
        }

        const net = try nnue768.loadFile(self.allocator, trimmed);
        errdefer net.destroy(self.allocator);
        const stored_path = try self.allocator.dupe(u8, trimmed);
        errdefer self.allocator.free(stored_path);
        const weights = self.shareLoaded(net);
        self.unload();
        self.net = net;
        self.owned_net = net;
        self.net_path = stored_path;
        self.weights = weights;
        self.adoptNetScale();
    }

    /// Move a freshly loaded net's weights into the shared blob when enabled.
    /// Infallible: on any failure the private weights stay and the status
    /// says why.
    fn shareLoaded(self: *const EngineState, net: *nnue768.Net) net_share.Status {
        if (!self.share_weights) return .{};
        return net_share.share(net, self.allocator, self.share_config);
    }

    pub fn evalFilePath(self: *const EngineState) []const u8 {
        if (self.net_path) |p| return p;
        return builtin_eval_file;
    }

    /// True only for legacy ZQB5-8 lean-threat networks, which require the
    /// lazily allocated `LeanThreatAux` sidecar attached to `FinnyTable`.
    pub fn needsLeanThreatAux(self: *const EngineState) bool {
        return if (self.net) |net| net.threats and !net.full_threats else false;
    }

    /// Recompute both perspective accumulators at the search root, and invalidate
    /// the finny (accumulator-refresh) cache so this search starts cold. For v6
    /// full-threat (ZQB9) nets, also reset the full-threat state at the root
    /// (empty path, cold flip cache).
    pub fn prepareRoot(self: *const EngineState, stack: *search_stack.SearchStack, pos: *const position.Position, finny: *nnue768.FinnyTable, ft: *nnue768.FullThreatState) void {
        finny.reset();
        stack.clean_depth = 0;
        stack.entry(0).acc_slot = 0;
        if (self.net) |net| {
            const lean_bits: ?*nnue768.LeanAccBits = if (net.threats and !net.full_threats)
                &finny.lean_aux.?.accs[0]
            else
                null;
            stack.accs[0].refreshWithLean(net, pos, lean_bits);
            if (net.full_threats) ft.prepare(pos);
        }
    }

    /// LAZY (nps package, 2026-07-17; R4b reconstruction, 2026-07-18): record only
    /// the move and mark the child dirty — the 6KB+ accumulator update is deferred
    /// until an eval actually needs it (ensureMaterialized). Nodes that cut before
    /// evaluating (TT cutoffs, TT-eval reuse) never pay the update at all.
    /// The POST-move boards applyMove needs are no longer snapshotted eagerly
    /// (~210B Position copy per make, a store-forward-stall family in the make
    /// path); they are reconstructed on demand at materialization time from the
    /// live position via unmake/re-make, using the parent stack entries' live
    /// StateInfos (each stays valid until its own unmake, which cannot precede
    /// any materialization inside its subtree).
    pub inline fn onMakeMove(
        self: *const EngineState,
        stack: *search_stack.SearchStack,
        mv: move_mod.Move,
        parent_ply: usize,
    ) void {
        if (self.net != null) {
            const child = stack.entry(parent_ply + 1);
            child.acc_state = .dirty_move;
            child.pending_mv = mv;
            // The clean prefix can never extend past this make's parent.
            if (stack.clean_depth > parent_ply) stack.clean_depth = parent_ply;
        }
    }

    /// A null move changes no pieces: defer the parent copy like any other make.
    pub fn onMakeNullMove(self: *const EngineState, stack: *search_stack.SearchStack, parent_ply: usize) void {
        if (self.net != null) {
            stack.entry(parent_ply + 1).acc_state = .dirty_null;
            if (stack.clean_depth > parent_ply) stack.clean_depth = parent_ply;
        }
    }

    /// Materialize the accumulator chain up to `ply`: walk up the CURRENT ancestor
    /// line to the nearest clean entry (the root is always clean via prepareRoot),
    /// then apply the deferred updates downward. Every pending entry was written
    /// by a make on the live line, so its move plus the PARENT entry's still-live
    /// StateInfo are exactly the eager path's inputs; the POST-move boards are
    /// reconstructed from the live `pos` (which IS the board at `ply`) by unmaking
    /// down to the first pending ply and re-making upward — make/unmake round
    /// trips are bit-exact (zobrist included), so the accumulators come out
    /// bit-identical to the eager path's, just computed only on the paths that
    /// actually evaluate. The common single-pending case touches no scratch board
    /// at all: `pos` is already the board applyMove needs.
    /// Single-ply fast path for `ensureMaterialized` (~85% of dirty evals):
    /// allocates zero `Position` scratch buffer (shrinks frame from 344 B to
    /// ~40 B and eliminates `vzeroupper`), shrink-wraps `.dirty_null` to a
    /// zero-push leaf path, and tail-calls `ensureMaterializedMulti` when
    /// `top + 1 < ply`.
    /// noinline: kept out of `evaluate` (layout: inlined, the materialization
    /// body made evaluate ~27 KB and cost front-end time, speed loop r3).
    noinline fn ensureMaterialized(net: *const nnue768.Net, stack: *search_stack.SearchStack, ply: usize, pos: *const position.Position, finny: *nnue768.FinnyTable, ft: *nnue768.FullThreatState) void {
        const top = stack.clean_depth;
        if (top + 1 < ply) {
            return ensureMaterializedMulti(net, stack, ply, pos, finny, ft);
        }
        const e = stack.entry(ply);
        const parent = stack.entry(ply - 1);
        if (e.acc_state == .dirty_null) {
            // Zero-copy null move: reuse parent's materialized slot directly.
            e.acc_slot = parent.acc_slot;
            if (net.full_threats) {
                ft.unwindTo(top);
                std.debug.assert(ft.depth == top);
                ft.advanceNull();
            }
            e.acc_state = .clean;
            stack.clean_depth = ply;
            return;
        }
        if (net.full_threats) {
            ft.unwindTo(top);
            std.debug.assert(ft.depth == top);
        }
        if (e.acc_state == .dirty_move) {
            const src_acc = &stack.accs[parent.acc_slot];
            const dst_acc = &stack.accs[ply];
            e.acc_slot = @intCast(ply);
            var chg: [nnue768.MAX_MOVE_CHANGES]nnue768.Change = undefined;
            const nchg = nnue768.decodeMoveChanges(e.pending_mv, &parent.state, &chg);
            if (net.full_threats)
                ft.advanceMove(net, dst_acc, src_acc, chg[0..nchg], pos, finny)
            else if (net.threats) {
                const aux = finny.lean_aux.?;
                dst_acc.applyMoveWithLean(src_acc, net, e.pending_mv, &parent.state, pos, finny, &aux.accs[ply], &aux.accs[parent.acc_slot], chg[0..nchg]);
            } else dst_acc.applyMove(src_acc, net, e.pending_mv, &parent.state, pos, finny, chg[0..nchg]);
        }
        e.acc_state = .clean;
        stack.clean_depth = ply;
    }

    /// Multi-ply deferred materialization (`top + 1 < ply`): reconstructs any
    /// intermediate post-move boards in a stack `Position` scratch buffer.
    noinline fn ensureMaterializedMulti(net: *const nnue768.Net, stack: *search_stack.SearchStack, ply: usize, pos: *const position.Position, finny: *nnue768.FinnyTable, ft: *nnue768.FullThreatState) void {
        const top = stack.clean_depth;

        // Multi-ply chain: only build the scratch board when an intermediate
        // ply (`top + 1 <= j < ply`) actually has a `.dirty_move` that needs an
        // intermediate board. Pure `.dirty_null` intermediaries (the common NMP
        // child case!) skip the ~200B Position copy and rewind completely.
        var scratch: position.Position = undefined;
        var need_scratch = false;
        if (top + 1 < ply) {
            var j = ply - 1;
            while (j >= top + 1) : (j -= 1) {
                if (stack.entry(j).acc_state == .dirty_move) {
                    need_scratch = true;
                    break;
                }
            }
            if (need_scratch) {
                scratch = pos.*;
                var u = ply;
                while (u > top + 1) : (u -= 1) {
                    if (stack.entry(u).acc_state == .dirty_null)
                        scratch.side_to_move = scratch.side_to_move.other()
                    else
                        make_unmake.unmakeMoveBoardOnly(&scratch, stack.entry(u).pending_mv, &stack.entry(u - 1).state);
                }
            }
        }

        // v6 full threats (ZQB9): the threat state stores nothing board-derived
        // on the path (each move's delta comes from the board and the change
        // list alone: fullthreats.emitMoveDelta), so re-anchoring at `top` is
        // depth bookkeeping only.
        if (net.full_threats) ft.unwindTo(top);
        if (net.full_threats) std.debug.assert(ft.depth == top);

        var k = top + 1;
        while (true) : (k += 1) {
            const e = stack.entry(k);
            const parent = stack.entry(k - 1);
            switch (e.acc_state) {
                .clean => {},
                .dirty_null => {
                    // Zero-copy null move: reuse parent's materialized slot directly.
                    e.acc_slot = parent.acc_slot;
                    if (net.full_threats) ft.advanceNull();
                },
                .dirty_move => {
                    const board: *const position.Position = if (k == ply) pos else &scratch;
                    const src_acc = &stack.accs[parent.acc_slot];
                    const dst_acc = &stack.accs[k];
                    e.acc_slot = @intCast(k);
                    // ONE decode of the move's piece feature list per materialized
                    // move, shared by the HalfKA update and the full-threat delta
                    // (they each used to decode it, and each copied the result out
                    // of a by-value aggregate — a store-to-load-forwarding stall
                    // that showed as ~2% of total cycles across the two sites).
                    var chg: [nnue768.MAX_MOVE_CHANGES]nnue768.Change = undefined;
                    const nchg = nnue768.decodeMoveChanges(e.pending_mv, &parent.state, &chg);
                    if (net.full_threats)
                        ft.advanceMove(net, dst_acc, src_acc, chg[0..nchg], board, finny)
                    else if (net.threats) {
                        const aux = finny.lean_aux.?;
                        dst_acc.applyMoveWithLean(src_acc, net, e.pending_mv, &parent.state, board, finny, &aux.accs[k], &aux.accs[parent.acc_slot], chg[0..nchg]);
                    } else dst_acc.applyMove(src_acc, net, e.pending_mv, &parent.state, board, finny, chg[0..nchg]);
                },
            }
            e.acc_state = .clean;
            if (k == ply) break;
            // Advance the scratch board to the next pending ply — unless that ply
            // is `ply` itself (whose board is the live `pos`) or no scratch was needed.
            if (need_scratch and k + 1 < ply) {
                if (stack.entry(k + 1).acc_state == .dirty_null)
                    scratch.side_to_move = scratch.side_to_move.other()
                else
                    make_unmake.makeMoveBoardOnly(&scratch, stack.entry(k + 1).pending_mv);
            }
        }
        stack.clean_depth = ply;
    }

    /// Cold evaluation fallback for legacy non-full-threats nets (ZQB5-8 and
    /// plain HalfKA). Out-of-line to keep `EngineState.evaluate` compact in L1I.
    noinline fn evaluateLegacy(net: *const nnue768.Net, cur_acc: *const nnue768.Accumulator, pos: *const position.Position, nnue_scale_percent: u16) i32 {
        @branchHint(.cold);
        if (net.threats) {
            const inc = nnue768.evaluateThreatsIncremental(net, cur_acc, pos, nnue_scale_percent);
            if (builtin.mode == .Debug and verify_threats_incremental)
                std.debug.assert(inc == nnue768.evaluate(net, pos, nnue_scale_percent));
            return score_mod.clampOrdinary(inc);
        }
        return score_mod.clampOrdinary(nnue768.evaluateAcc(net, cur_acc, pos.side_to_move, @popCount(pos.occupancy()), nnue_scale_percent));
    }

    /// Evaluate from the maintained accumulator at `ply` (output layer only),
    /// materializing any deferred updates first. The search's raw evaluation:
    /// clamped below the tablebase band at any NNUE scale
    /// (score.ORDINARY_SCORE_LIMIT).
    pub fn evaluate(self: *const EngineState, stack: *search_stack.SearchStack, ply: usize, pos: *const position.Position, finny: *nnue768.FinnyTable, ft: *nnue768.FullThreatState) align(64) i32 { // align(64): pins hot entry placement (layout stability, not call speed)
        const net = self.net orelse return 0;
        // The contiguous clean prefix is tracked (`clean_depth`): skip the
        // out-of-line materialization call + frame setup whenever `ply` is
        // already materialized.
        if (ply > stack.clean_depth) ensureMaterialized(net, stack, ply, pos, finny, ft);
        const cur_acc = stack.acc(ply);
        // ZQB9+ full threats: combined HalfKA + threat halves + maintained PSQT
        // scalars fed straight into the fused layerstack readout.
        if (net.full_threats) {
            const inc = nnue768.evaluateFull9Incremental(net, cur_acc, pos, self.nnue_scale_percent);
            if (builtin.mode == .Debug and verify_threats_incremental)
                std.debug.assert(inc == nnue768.evaluate(net, pos, self.nnue_scale_percent));
            return score_mod.clampOrdinary(inc);
        } else {
            @branchHint(.cold);
            return evaluateLegacy(net, cur_acc, pos, self.nnue_scale_percent);
        }
    }

    pub fn hiddenSize(self: *const EngineState) usize {
        return if (self.net) |net| net.hidden else 0;
    }

    pub fn nnueScalePercent(self: *const EngineState) u16 {
        return self.nnue_scale_percent;
    }

    pub fn backendName(self: *const EngineState) []const u8 {
        _ = self;
        return "nnue768";
    }

    fn unload(self: *EngineState) void {
        if (self.owned_net) |owned| {
            std.debug.assert(self.net == owned);
            owned.destroy(self.allocator);
        }
        self.net = null;
        self.owned_net = null;
        self.weights = .{};
        if (self.net_path) |p| {
            self.allocator.free(p);
            self.net_path = null;
        }
    }
};

test "engine state loads the builtin default net and evaluates out-of-the-box" {
    const fen = @import("../core/fen.zig");
    var state = try EngineState.init(std.testing.allocator, .{});
    defer state.deinit();
    try std.testing.expectEqualStrings(builtin_eval_file, state.evalFilePath());
    try std.testing.expect(state.net != null);

    // Eval via the full-refresh reference (the search path uses the incremental
    // accumulator; nnue768 has dedicated bit-exactness + accumulator tests).
    const start = try fen.startpos();
    const up_queen = try fen.parse("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    try std.testing.expect(@abs(nnue768.evaluate(state.net.?, &start, default_nnue_scale_percent)) < 120);
    try std.testing.expect(nnue768.evaluate(state.net.?, &up_queen, default_nnue_scale_percent) > 300);
}

test "borrowed net is shared (not copied) and survives engine-state deinit" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const net = try loadDefaultNet(allocator);
    defer net.destroy(allocator);

    var a = EngineState.initBorrowedNet(allocator, net, .{});
    var b = EngineState.initBorrowedNet(allocator, net, .{});
    try std.testing.expect(a.net.? == b.net.?); // same object, no per-state copy
    try std.testing.expectEqual(builtin_nnue_scale_percent, a.nnueScalePercent());
    a.deinit();
    b.deinit();

    // The owner's copy must still be alive and usable after both borrowers die.
    const start = try fen.startpos();
    try std.testing.expect(@abs(nnue768.evaluate(net, &start, builtin_nnue_scale_percent)) < 400);
}

test "nnue scale percent rescales the evaluation magnitude" {
    const fen = @import("../core/fen.zig");
    const up_queen = try fen.parse("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    var state = try EngineState.init(std.testing.allocator, .{});
    defer state.deinit();
    try std.testing.expect(nnue768.evaluate(state.net.?, &up_queen, 100) > nnue768.evaluate(state.net.?, &up_queen, 50));
}

test "search evaluations stay below the tablebase band at NNUE Scale Percent 360" {
    // Review round (S-TB-PLY, Astra judge A finding 4): at scale 360 this legal
    // five-queen position evaluated to 27,396, inside the tablebase band.
    const fen = @import("../core/fen.zig");
    const a = std.testing.allocator;
    var state = try EngineState.init(a, .{});
    defer state.deinit();
    state.setNnueScalePercent(360);
    const stack = try a.create(search_stack.SearchStack);
    defer a.destroy(stack);
    const finny = try a.create(nnue768.FinnyTable);
    defer a.destroy(finny);
    const ft = try a.create(nnue768.FullThreatState);
    defer a.destroy(ft);
    // Both signs: the witness with the queens to move (27,396), and with a
    // sixth queen and the bare king to move (-27,939; the witness itself
    // gives -23,698 that way).
    const cases = .{
        .{ "7k/8/8/8/Q7/8/Q1Q1Q1Q1/K7 w - - 0 1", @as(i32, 1) },
        .{ "7k/8/8/8/Q7/8/Q1Q1Q1Q1/K1Q5 b - - 0 1", @as(i32, -1) },
    };
    inline for (cases) |case| {
        const pos = try fen.parse(case[0]);
        stack.* = .{};
        finny.* = .{};
        ft.* = .{};
        state.prepareRoot(stack, &pos, finny, ft);
        const unclamped = nnue768.evaluate(state.net.?, &pos, 360);
        try std.testing.expect(case[1] * unclamped > score_mod.ORDINARY_SCORE_LIMIT);
        try std.testing.expectEqual(case[1] * score_mod.ORDINARY_SCORE_LIMIT, state.evaluate(stack, 0, &pos, finny, ft));
    }
}

/// ZQB9 walk harness: drives legal-move trees through the REAL backend plumbing —
/// makeMove into the stack entry's StateInfo (exactly the search's wiring),
/// onMakeMove/onMakeNullMove lazy marking, and EngineState.evaluate (which runs
/// ensureMaterialized: the fused HalfKA walk + FullThreatState unwind/advance).
/// Every checked node asserts incremental == evaluateFull9 refresh (via
/// nnue768.evaluate's full_threats dispatch). `eval_every=false` evaluates only
/// a sparse subset of nodes, so materializations regularly start several plies
/// up after sibling-branch excursions (multi-ply lazy chains, flip crossings).
const Zqb9Walker = struct {
    state: *const EngineState,
    stack: *search_stack.SearchStack,
    finny: *nnue768.FinnyTable,
    ft: *nnue768.FullThreatState,
    eval_every: bool,
    counter: u32 = 0,

    fn checkEval(self: *Zqb9Walker, pos: *const position.Position, ply: usize) !void {
        const net = self.state.net.?;
        const inc = self.state.evaluate(self.stack, ply, pos, self.finny, self.ft);
        try std.testing.expectEqual(nnue768.evaluate(net, pos, self.state.nnue_scale_percent), inc);
    }

    fn walk(self: *Zqb9Walker, pos: *position.Position, ply: usize, depth: u8) !void {
        const legal = @import("../movegen/legal.zig");
        self.counter +%= 1;
        if (self.eval_every or self.counter % 4 == 0)
            try self.checkEval(pos, ply);
        if (depth == 0) return;

        // Null-move probe (not in check — the search's null gate): exercises
        // dirty_null materialization + the empty full-threat path record.
        if (!legal.isInCheck(pos, pos.side_to_move)) {
            make_unmake.makeNullMove(pos, &self.stack.entry(ply).state);
            self.state.onMakeNullMove(self.stack, ply);
            try self.checkEval(pos, ply + 1);
            make_unmake.unmakeNullMove(pos, &self.stack.entry(ply).state);
        }

        var moves = move_mod.MoveList.init();
        legal.generate(pos, &moves);
        for (moves.slice()) |mv| {
            _ = make_unmake.makeMove(pos, mv, &self.stack.entry(ply).state);
            self.state.onMakeMove(self.stack, mv, ply);
            try self.walk(pos, ply + 1, depth - 1);
            make_unmake.unmakeMove(pos, mv, &self.stack.entry(ply).state);
        }
    }
};

const Zqb9Fixture = struct {
    state: EngineState,
    stack: *search_stack.SearchStack,
    finny: *nnue768.FinnyTable,
    ft: *nnue768.FullThreatState,

    fn init(allocator: std.mem.Allocator) !Zqb9Fixture {
        const blob = try nnue768.buildZqb9TestBlob(allocator);
        defer allocator.free(blob);
        return initWith(allocator, blob);
    }

    fn initWith(allocator: std.mem.Allocator, blob: []const u8) !Zqb9Fixture {
        const net = try nnue768.loadFromBytes(allocator, blob);
        errdefer net.destroy(allocator);
        const stack = try allocator.create(search_stack.SearchStack);
        errdefer allocator.destroy(stack);
        stack.* = .{};
        const finny = try allocator.create(nnue768.FinnyTable);
        errdefer allocator.destroy(finny);
        finny.* = .{};
        const ft = try allocator.create(nnue768.FullThreatState);
        errdefer allocator.destroy(ft);
        ft.* = .{};
        return .{
            .state = EngineState{ .allocator = allocator, .nnue_scale_percent = 100, .net = net, .owned_net = net },
            .stack = stack,
            .finny = finny,
            .ft = ft,
        };
    }

    fn deinit(self: *Zqb9Fixture) void {
        const allocator = self.state.allocator;
        self.state.deinit(); // destroys the net
        allocator.destroy(self.stack);
        allocator.destroy(self.finny);
        allocator.destroy(self.ft);
    }

    fn run(self: *Zqb9Fixture, fen_text: []const u8, depth: u8, eval_every: bool) !void {
        const fen = @import("../core/fen.zig");
        var pos = try fen.parse(fen_text);
        self.stack.* = .{}; // fresh acc_state/pending per position, like a new search context
        self.state.prepareRoot(self.stack, &pos, self.finny, self.ft);
        var walker = Zqb9Walker{
            .state = &self.state,
            .stack = self.stack,
            .finny = self.finny,
            .ft = self.ft,
            .eval_every = eval_every,
        };
        try walker.walk(&pos, 0, depth);
    }
};

test "backend ZQB9 full-threats incremental matches refresh over game trees" {
    // The Block B correctness gate: depth-3 trees through the real backend
    // (make, unmake, re-make down different branches, EP, castling, promotions,
    // mirror-flip crossings, null moves), incremental == evaluateFull9 at EVERY
    // node. Positions: startpos; kiwipete (castling both sides + e/d-file king
    // moves = flip barriers); a promotion tangle; a mixed-flip endgame (Ka5
    // flip 0 vs Kh4 flip 7, king walks crossing d/e).
    var fx = try Zqb9Fixture.init(std.testing.allocator);
    defer fx.deinit();
    try fx.run("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3, true);
    try fx.run("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, true);
    try fx.run("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, true);
    try fx.run("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, true);
}

test "backend ZQB9 full-threats lazy materialization matches refresh" {
    // Sparse-eval mirror of the lean path's lazy guard (engine.zig's real-search
    // test): only ~1/4 of nodes evaluate, so ensureMaterialized routinely starts
    // multi-ply dirty chains after already-abandoned sibling branches,
    // including across d/e flip crossings (the flip-cache rebuild path).
    var fx = try Zqb9Fixture.init(std.testing.allocator);
    defer fx.deinit();
    try fx.run("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, false);
    try fx.run("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, false);
    try fx.run("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, false);
}

const zqba_walk_fens = [_][]const u8{
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    // Kxd4 removes a pawn while the white king crosses e -> d (flip barrier).
    "8/8/2pp4/8/3p4/4K3/4P3/k7 w - - 0 1",
    // En passant with neighbours on both sides, and a pawn race.
    "4k3/8/8/2pP1p2/8/8/5P2/4K3 w - c6 0 2",
    "2k5/pp3p2/2p1p1p1/3pP2p/3P1P1P/2P3P1/PP6/2K5 b - - 0 30",
};

test "backend ZQBA pawn pairs: incremental matches refresh over game trees" {
    // B3 gate: the ZQB9 walker with a random pawn-pair block. Every node checks
    // incremental (threat halves + pawn rows via the move delta, flip-cache
    // diffs at barriers) against the evaluateFull9 reference, including null
    // moves, en passant, promotions and a king capturing a pawn across d/e.
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbaTestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    try std.testing.expect(fx.state.net.?.pawn_inputs != 0);
    for (zqba_walk_fens) |f| try fx.run(f, 3, true);
}

test "backend ZQBA pawn pairs: lazy materialization matches refresh" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbaTestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    for (zqba_walk_fens) |f| try fx.run(f, 3, false);
}

test "backend ZQBA with 16 king buckets (v2 shape): incremental and lazy match refresh over game trees" {
    // v2 = ZQBA + 16 king buckets: the walker on a 16-bucket split of the synthetic
    // ZQB9 (halves perturbed so they differ) with a random pawn block; king moves
    // across the new bucket boundaries exercise the finny refresh at 16 buckets.
    const allocator = std.testing.allocator;
    const base = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(base);
    const split = try nnue768.zqb9SplitKingBuckets16(allocator, base, 0x0016_cafe);
    defer allocator.free(split);
    const blob = try nnue768.zqb9ToZqba(allocator, split, 0x0bad_5eed);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    try std.testing.expectEqual(@as(usize, 16), fx.state.net.?.king_buckets);
    try std.testing.expect(fx.state.net.?.pawn_inputs != 0);
    for (zqba_walk_fens) |f| try fx.run(f, 3, true);
    for (zqba_walk_fens) |f| try fx.run(f, 3, false);
}

/// Random-game fuzz through the real backend plumbing (lane 2 #4, direct threat
/// delta): random legal moves with occasional second branches (so lazy chains
/// start from abandoned siblings), random null moves, sparse evals; every
/// checked node asserts incremental == evaluateFull9 refresh.
const FuzzWalker = struct {
    state: *const EngineState,
    stack: *search_stack.SearchStack,
    finny: *nnue768.FinnyTable,
    ft: *nnue768.FullThreatState,
    rng: u64,
    checks: u32 = 0,
    /// Scratch for the accumulator-level check (combined halves + PSQT vs refresh).
    fresh: *nnue768.Accumulator,
    /// Scratch for the split-layout check: [0] HalfKA halves, [1] threat halves.
    split: *[2][2][nnue768.MAX_HIDDEN]i16,

    fn next(self: *FuzzWalker) u64 {
        self.rng = self.rng *% 6364136223846793005 +% 1442695040888963407;
        return self.rng >> 33;
    }

    fn walk(self: *FuzzWalker, pos: *position.Position, ply: usize, depth: u8) !void {
        const legal = @import("../movegen/legal.zig");
        if (depth == 0 or self.next() % 3 == 0) {
            const net = self.state.net.?;
            const inc = self.state.evaluate(self.stack, ply, pos, self.finny, self.ft);
            try std.testing.expectEqual(nnue768.evaluate(net, pos, self.state.nnue_scale_percent), inc);
            // Stricter than the eval: the maintained combined halves and threat
            // PSQT scalars (both perspectives, incl. finny bucket crossings and
            // flip-cache rebuilds after a d/e king crossing) equal a full
            // refresh lane for lane.
            const acc = self.stack.acc(ply);
            self.fresh.refresh(net, pos);
            const h = net.hidden;
            try std.testing.expectEqualSlices(i16, self.fresh.white[0..h], acc.white[0..h]);
            try std.testing.expectEqualSlices(i16, self.fresh.black[0..h], acc.black[0..h]);
            // And against the former SPLIT layout (separate HalfKA and threat
            // halves, built from scratch): each combined lane is their wrapping
            // sum, the value the split eval formed in-register before clamping.
            nnue768.splitReferenceHalves(net, pos, &self.split[0], &self.split[1]);
            inline for (.{ &acc.white, &acc.black }, 0..) |half, pi| {
                for (half[0..h], 0..) |v, i| try std.testing.expectEqual(self.split[0][pi][i] +% self.split[1][pi][i], v);
            }
            const tpb: usize = if (net.pawn_psqt_bucketed) 9 else if (net.threat_psqt_shared) 1 else net.psqt_buckets;
            try std.testing.expectEqualSlices(i64, self.fresh.psqt_tw[0..tpb], acc.psqt_tw[0..tpb]);
            try std.testing.expectEqualSlices(i64, self.fresh.psqt_tb[0..tpb], acc.psqt_tb[0..tpb]);
            try std.testing.expectEqualSlices(i64, self.fresh.psqt_hw[0..net.psqt_buckets], acc.psqt_hw[0..net.psqt_buckets]);
            try std.testing.expectEqualSlices(i64, self.fresh.psqt_hb[0..net.psqt_buckets], acc.psqt_hb[0..net.psqt_buckets]);
            self.checks += 1;
        }
        if (depth == 0) return;
        if (ply > 0 and self.next() % 8 == 0 and !legal.isInCheck(pos, pos.side_to_move)) {
            make_unmake.makeNullMove(pos, &self.stack.entry(ply).state);
            self.state.onMakeNullMove(self.stack, ply);
            try self.walk(pos, ply + 1, depth - 1);
            make_unmake.unmakeNullMove(pos, &self.stack.entry(ply).state);
        }
        var moves = move_mod.MoveList.init();
        legal.generate(pos, &moves);
        const n = moves.slice().len;
        if (n == 0) return;
        const branches: usize = if (self.next() % 4 == 0) 2 else 1;
        for (0..branches) |_| {
            const mv = moves.slice()[@intCast(self.next() % n)];
            _ = make_unmake.makeMove(pos, mv, &self.stack.entry(ply).state);
            self.state.onMakeMove(self.stack, mv, ply);
            try self.walk(pos, ply + 1, depth - 1);
            make_unmake.unmakeMove(pos, mv, &self.stack.entry(ply).state);
        }
    }
};

fn fuzzNet(allocator: std.mem.Allocator, blob: []const u8, games: usize, depth: u8) !u32 {
    const fen = @import("../core/fen.zig");
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    const fresh = try allocator.create(nnue768.Accumulator);
    defer allocator.destroy(fresh);
    const split = try allocator.create([2][2][nnue768.MAX_HIDDEN]i16);
    defer allocator.destroy(split);
    var checks: u32 = 0;
    for (0..games) |g| {
        var pos = try fen.parse(zqba_walk_fens[g % zqba_walk_fens.len]);
        fx.stack.* = .{};
        fx.state.prepareRoot(fx.stack, &pos, fx.finny, fx.ft);
        var w = FuzzWalker{ .state = &fx.state, .stack = fx.stack, .finny = fx.finny, .ft = fx.ft, .rng = 0x5eed_0000 + g, .fresh = fresh, .split = split };
        try w.walk(&pos, 0, depth);
        checks += w.checks;
    }
    return checks;
}

test "backend direct threat delta: random-game fuzz matches refresh (embedded E-final, ZQB9 and its v2 shape, optional EvalFile)" {
    // The embedded net (the E-final ZQBA, v2 shape), a synthetic ZQB9 and its v2 shape
    // (16 king buckets + a random pawn-pair block), and, when ZQ_FUZZ_EVALFILE
    // names a ZQB9/ZQBA file (e.g. a637), that net: random games with captures,
    // promotions, en passant, castling, king bucket and d/e flip crossings and null moves.
    const allocator = std.testing.allocator;
    const games: usize = if (builtin.mode == .Debug) 7 else 28;
    const depth: u8 = if (builtin.mode == .Debug) 14 else 22;
    try std.testing.expect(try fuzzNet(allocator, nnue768.default_net_bytes, games, depth) > 0);
    const zqb9 = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(zqb9);
    try std.testing.expect(try fuzzNet(allocator, zqb9, games, depth) > 0);
    const split = try nnue768.zqb9SplitKingBuckets16(allocator, zqb9, null);
    defer allocator.free(split);
    const v2shape = try nnue768.zqb9ToZqba(allocator, split, 0x0bad_5eed);
    defer allocator.free(v2shape);
    try std.testing.expect(try fuzzNet(allocator, v2shape, games, depth) > 0);
    const path = std.process.getEnvVarOwned(allocator, "ZQ_FUZZ_EVALFILE") catch return;
    defer allocator.free(path);
    const bytes = try std.fs.cwd().readFileAlloc(allocator, path, 1 << 28);
    defer allocator.free(bytes);
    try std.testing.expect(try fuzzNet(allocator, bytes, games, depth) > 0);
}

test "the embedded ZQBA/ZQBB/ZQBC net starts at its own scale; loaded nets adopt their family's; an explicit scale wins" {
    const allocator = std.testing.allocator;
    const magic = nnue768.default_net_bytes[0..4];
    const is_zqbc = std.mem.eql(u8, nnue768.MAGIC_C, magic);
    try std.testing.expect(std.mem.eql(u8, nnue768.MAGIC_A, magic) or std.mem.eql(u8, nnue768.MAGIC_B, magic) or is_zqbc);
    const expected_builtin = if (is_zqbc) zqbc_nnue_scale_percent else zqba_nnue_scale_percent;
    try std.testing.expectEqual(expected_builtin, builtin_nnue_scale_percent);
    // Adoption is observed against the ZQB1 family (66): every load below changes the
    // scale unless it is pinned.
    try std.testing.expect(default_nnue_scale_percent != builtin_nnue_scale_percent);
    const zqb9 = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(zqb9);
    const zqb1 = try nnue768.buildZqb1TestBlob(allocator);
    defer allocator.free(zqb1);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "t.zqb9", .data = zqb9 });
    try tmp.dir.writeFile(.{ .sub_path = "t.zqb1", .data = zqb1 });
    const path9 = try tmp.dir.realpathAlloc(allocator, "t.zqb9");
    defer allocator.free(path9);
    const path = try tmp.dir.realpathAlloc(allocator, "t.zqb1");
    defer allocator.free(path);
    var state = try EngineState.init(allocator, .{});
    defer state.deinit();
    try std.testing.expectEqual(expected_builtin, state.nnueScalePercent());
    try state.loadModelFile(path);
    try std.testing.expectEqual(default_nnue_scale_percent, state.nnueScalePercent());
    try state.loadModelFile(path9);
    try std.testing.expectEqual(zqb9_nnue_scale_percent, state.nnueScalePercent());
    try state.loadModelFile(path);
    try std.testing.expectEqual(default_nnue_scale_percent, state.nnueScalePercent());
    try state.loadModelFile(builtin_eval_file);
    try std.testing.expectEqual(expected_builtin, state.nnueScalePercent());
    state.setNnueScalePercent(50);
    try state.loadModelFile(path);
    try std.testing.expectEqual(@as(u16, 50), state.nnueScalePercent());
    // Options: a scale equal to the builtin default pins a loaded net only when explicit.
    var pinned = try EngineState.init(allocator, .{ .eval_file_path = path, .nnue_scale_percent = builtin_nnue_scale_percent, .scale_explicit = true });
    defer pinned.deinit();
    try std.testing.expectEqual(builtin_nnue_scale_percent, pinned.nnueScalePercent());
    var inferred = try EngineState.init(allocator, .{ .eval_file_path = path, .nnue_scale_percent = builtin_nnue_scale_percent });
    defer inferred.deinit();
    try std.testing.expectEqual(default_nnue_scale_percent, inferred.nnueScalePercent());
}

test "net ownership accepts const borrowers and separates destruction handles" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(blob);
    const owner = try nnue768.loadFromBytes(allocator, blob);
    defer owner.destroy(allocator);
    const view: *const nnue768.Net = owner;
    var first = EngineState.initBorrowedNet(allocator, view, .{});
    defer first.deinit();
    var second = EngineState.initBorrowedNet(allocator, view, .{});
    defer second.deinit();
    try std.testing.expect(first.owned_net == null and second.owned_net == null);
    try std.testing.expect(first.net == view and second.net == view);
    first.setNnueScalePercent(73);
    try std.testing.expectEqual(zqb9_nnue_scale_percent, second.nnueScalePercent());
    first.deinit();
    try std.testing.expect(first.net == null and first.owned_net == null);
    const pos = try @import("../core/fen.zig").startpos();
    try std.testing.expectEqual(nnue768.evaluate(owner, &pos, zqb9_nnue_scale_percent), nnue768.evaluate(second.net.?, &pos, second.nnueScalePercent()));
}

test "net ownership replacement detaches only the replacing borrower" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(blob);
    const owner = try nnue768.loadFromBytes(allocator, blob);
    defer owner.destroy(allocator);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "net.zqb", .data = blob });
    const path = try tmp.dir.realpathAlloc(allocator, "net.zqb");
    defer allocator.free(path);
    var first = EngineState.initBorrowedNet(allocator, owner, .{});
    defer first.deinit();
    var second = EngineState.initBorrowedNet(allocator, owner, .{});
    defer second.deinit();
    first.setNnueScalePercent(73);
    try first.loadModelFile(path);
    try std.testing.expect(first.owned_net != null and first.net == first.owned_net);
    try std.testing.expect(first.net != owner and second.net == owner);
    try std.testing.expectEqual(@as(u16, 73), first.nnueScalePercent());
    const previous = first.net;
    try first.loadModelFile(path);
    try std.testing.expect(first.net != previous and first.net == first.owned_net);
    try std.testing.expectEqualStrings(path, first.evalFilePath());
    first.deinit();
    const pos = try @import("../core/fen.zig").startpos();
    try std.testing.expectEqual(nnue768.evaluate(owner, &pos, zqb9_nnue_scale_percent), nnue768.evaluate(second.net.?, &pos, second.nnueScalePercent()));
}

test "net ownership failed load preserves owned and borrowed states" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(blob);
    const owner = try nnue768.loadFromBytes(allocator, blob);
    defer owner.destroy(allocator);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "net.zqb", .data = blob });
    const path = try tmp.dir.realpathAlloc(allocator, "net.zqb");
    defer allocator.free(path);
    for ([_]bool{ false, true }) |owned| {
        var state = if (owned)
            try EngineState.init(allocator, .{ .eval_file_path = path })
        else
            EngineState.initBorrowedNet(allocator, owner, .{});
        defer state.deinit();
        state.setNnueScalePercent(73);
        const before = state;
        var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
        state.allocator = failing.allocator();
        defer state.allocator = allocator;
        try std.testing.expectError(error.OutOfMemory, state.loadModelFile(path));
        try std.testing.expect(failing.has_induced_failure);
        try std.testing.expectEqual(before.net, state.net);
        try std.testing.expectEqual(before.owned_net, state.owned_net);
        try std.testing.expectEqual(before.net_path, state.net_path);
        try std.testing.expectEqual(before.nnue_scale_percent, state.nnue_scale_percent);
        try std.testing.expectEqual(before.scale_explicit, state.scale_explicit);
    }
}

test "shared weights follow EvalFile changes, keep their mapping across scale changes and release on unload" {
    if (builtin.os.tag != .linux and builtin.os.tag != .windows) return error.SkipZigTest;
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    var ns_buf: [64]u8 = undefined;
    const ns = shared_blob.test_support.namespace(&ns_buf, "evalfile");
    defer shared_blob.test_support.removeRegistry(ns);

    // Two small distinct nets: a synthetic ZQB9 and a copy with its first
    // HalfKA weight bumped (the HalfKA rows are stored untransformed).
    const blob_a = try nnue768.buildZqb9TestBlob(allocator);
    defer allocator.free(blob_a);
    const private_a = try nnue768.loadFromBytes(allocator, blob_a);
    defer private_a.destroy(allocator);
    const blob_b = try allocator.dupe(u8, blob_a);
    defer allocator.free(blob_b);
    const fw_off = std.mem.indexOf(u8, blob_b, std.mem.sliceAsBytes(private_a.feature_weights[0..8])) orelse return error.TestUnexpectedResult;
    blob_b[fw_off] +%= 1;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "a.zqb", .data = blob_a });
    try tmp.dir.writeFile(.{ .sub_path = "b.zqb", .data = blob_b });
    const path_a = try tmp.dir.realpathAlloc(allocator, "a.zqb");
    defer allocator.free(path_a);
    const path_b = try tmp.dir.realpathAlloc(allocator, "b.zqb");
    defer allocator.free(path_b);

    const config = shared_blob.Config{ .namespace = ns };
    var s1 = EngineState{ .allocator = allocator, .share_weights = true, .share_config = config };
    defer s1.deinit();
    var s2 = EngineState{ .allocator = allocator, .share_weights = true, .share_config = config };
    defer s2.deinit();

    try s1.loadModelFile(path_a);
    try std.testing.expectEqual(net_share.Mode.created, s1.weights.mode);
    const key_a = s1.weights.key;
    try s2.loadModelFile(path_a);
    try std.testing.expectEqual(net_share.Mode.attached, s2.weights.mode);
    try std.testing.expectEqual(key_a, s2.weights.key);

    // EvalFile change: a different net never attaches to A's blob.
    try s1.loadModelFile(path_b);
    try std.testing.expectEqual(net_share.Mode.created, s1.weights.mode);
    try std.testing.expect(s1.weights.key != key_a);
    // ... and back: attaches to the A blob s2 still holds.
    try s1.loadModelFile(path_a);
    try std.testing.expectEqual(net_share.Mode.attached, s1.weights.mode);
    try std.testing.expectEqual(key_a, s1.weights.key);

    // A scale change is applied at evaluation time: same net, same mapping.
    const net_before = s1.net.?;
    s1.setNnueScalePercent(57);
    try std.testing.expectEqual(net_before, s1.net.?);
    try std.testing.expectEqual(net_share.Mode.attached, s1.weights.mode);
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
        "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50",
    };
    for (fens) |f| {
        const pos = try fen.parse(f);
        try std.testing.expectEqual(nnue768.evaluate(private_a, &pos, 57), nnue768.evaluate(s1.net.?, &pos, 57));
        try std.testing.expectEqual(nnue768.evaluate(private_a, &pos, 44), nnue768.evaluate(s2.net.?, &pos, 44));
    }

    // Sharing switched off: the next load is private and drops its record.
    s2.share_weights = false;
    try s2.loadModelFile(path_a);
    try std.testing.expectEqual(net_share.Mode.private, s2.weights.mode);
    try std.testing.expectEqualStrings("disabled", s2.weights.reason);
    if (builtin.os.tag == .linux) try std.testing.expectEqual(@as(usize, 1), shared_blob.test_support.recordCount(ns));
    s1.deinit();
    try std.testing.expectEqual(@as(usize, 0), shared_blob.test_support.recordCount(ns));
}

test "backend ZQBB full-threats + PSQT8 + dual-head incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbbTestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
}

test "backend ZQBB hybrid PSQT (HalfKA PSQT8 + Threat/Pawn PSQT1) incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbbHybridTestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
}

test "backend ZQBB single-pass L1=8 dual-head + hybrid PSQT incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbbDual8TestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
}

test "backend ZQBB SCReLU-head (0x308) + hybrid PSQT incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbbScreluHybridTestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    try std.testing.expect(!fx.state.net.?.dual_head);
    try std.testing.expect(fx.state.net.?.threat_psqt_shared);
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
}

test "backend ZQBB adaptive Dual16 (L2=32 and L2=64) + hybrid PSQT incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    inline for (.{ @as(usize, 32), @as(usize, 64) }) |l2_w| {
        const blob = try nnue768.buildZqbbDual16AdaptiveTestBlob(allocator, l2_w);
        defer allocator.free(blob);
        var fx = try Zqb9Fixture.initWith(allocator, blob);
        defer fx.deinit();
        try std.testing.expect(fx.state.net.?.dual_head);
        try std.testing.expect(!fx.state.net.?.bipolar_head);
        try std.testing.expect(fx.state.net.?.threat_psqt_shared);
        try std.testing.expectEqual(@as(usize, 16), fx.state.net.?.l2_size);
        try std.testing.expectEqual(l2_w, fx.state.net.?.l3_size);
        fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
        for (zqba_walk_fens) |f| {
            try fx.run(f, 2, true);
            try fx.run(f, 3, false);
        }
    }
}

test "backend ZQBB adaptive Dual16 Bipolar SCReLU (0x508, L2=64) incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbbDual16BipolarTestBlob(allocator, 64);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    try std.testing.expect(fx.state.net.?.dual_head);
    try std.testing.expect(fx.state.net.?.bipolar_head);
    try std.testing.expect(fx.state.net.?.threat_psqt_shared);
    try std.testing.expectEqual(@as(usize, 16), fx.state.net.?.l2_size);
    try std.testing.expectEqual(@as(usize, 64), fx.state.net.?.l3_size);
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
}

test "backend ZQBB PosSkip (0x708, L2=32) incremental matches refresh over game trees" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbbPosSkipTestBlob(allocator, 32);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    try std.testing.expect(fx.state.net.?.dual_head);
    try std.testing.expect(!fx.state.net.?.bipolar_head);
    try std.testing.expect(fx.state.net.?.posskip_head);
    try std.testing.expect(fx.state.net.?.threat_psqt_shared);
    try std.testing.expectEqual(@as(usize, 16), fx.state.net.?.l2_size);
    try std.testing.expectEqual(@as(usize, 32), fx.state.net.?.l3_size);
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
}

test "backend ZQBC v3 split-FT (32-KB, 8-bkt PP1 PSQT, rounded pairwise, QB=128) incremental and fuzz match refresh" {
    const allocator = std.testing.allocator;
    const blob = try nnue768.buildZqbcTestBlob(allocator);
    defer allocator.free(blob);
    var fx = try Zqb9Fixture.initWith(allocator, blob);
    defer fx.deinit();
    const net = fx.state.net.?;
    try std.testing.expectEqual(@as(usize, 32), net.king_buckets);
    try std.testing.expectEqual(@as(usize, 384), net.hidden);
    try std.testing.expectEqual(@as(usize, 256), net.threat_hidden);
    try std.testing.expect(net.dual_head);
    try std.testing.expect(net.posskip_head);
    try std.testing.expect(net.threat_psqt_shared);
    try std.testing.expect(net.pawn_psqt_bucketed);
    try std.testing.expect(net.rounded_pairwise);
    fx.state.nnue_scale_percent = zqba_nnue_scale_percent;
    for (zqba_walk_fens) |f| {
        try fx.run(f, 2, true);
        try fx.run(f, 3, false);
    }
    // Random-game fuzz: exercises 32 king buckets, d/e flip crossings, EP,
    // castling, promotions, null moves, split-FT Block A/B lane-for-lane,
    // and all 9 threat/pawn PSQT slots.
    const games: usize = if (builtin.mode == .Debug) 7 else 28;
    const depth: u8 = if (builtin.mode == .Debug) 14 else 22;
    try std.testing.expect(try fuzzNet(allocator, blob, games, depth) > 0);
}
