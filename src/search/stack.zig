const std = @import("std");
const move_mod = @import("../core/move.zig");
const piece = @import("../core/piece.zig");
const position = @import("../core/position.zig");
const square = @import("../core/square.zig");
const types = @import("../core/types.zig");
const make_unmake = @import("../movegen/make_unmake.zig");
const nnue768 = @import("../eval/nnue768.zig");

pub const MAX_PLY: usize = 128;

/// Lazy-accumulator state (nps package, 2026-07-17): `clean` = acc holds this
/// ply's position (or the entry was never part of a make chain — tests refresh
/// directly); `dirty_*` = a make recorded its inputs but the update is deferred
/// until an eval at-or-below this ply materializes the ancestor chain.
pub const AccState = enum(u2) { clean, dirty_move, dirty_null };

pub const StackEntry = struct {
    state: make_unmake.StateInfo = .{},
    /// Index into `SearchStack.accs` holding this ply's accumulator. Normal
    /// moves write slot `ply`; null moves alias `parent.acc_slot` directly with
    /// zero bytes copied (avoiding a 6.4 KB accumulator copy on every NMP probe).
    acc_slot: u8 = 0,
    acc_state: AccState = .clean,
    /// Deferred applyMove input (valid while acc_state == .dirty_move): the move
    /// that produced this ply. Everything else applyMove needs is recovered at
    /// materialization time — the PARENT entry's live `state` (the make's own
    /// undo info, valid until its unmake) plus board reconstruction from the
    /// live position by unmake/re-make (bit-exact round trip). No eager
    /// Position snapshot: the old ~210B copy per make was the endgame-annotate
    /// stall family, paid even on the 20-72% of makes that never materialize.
    pending_mv: move_mod.Move = move_mod.Move.init(.a1, .a1, .quiet),
    killer_a: ?move_mod.Move = null,
    killer_b: ?move_mod.Move = null,
    prev_move: ?move_mod.Move = null,
    /// Moving piece type of `prev_move`, recorded only for quiet predecessors
    /// (drives countermoves + quiet-history learning).
    prev_piece_type: ?piece.PieceType = null,
    /// Moving piece type of `prev_move` for ANY move type (quiet or tactical);
    /// used to key continuation history. Null only after a null move / at root.
    prev_cont_piece: ?piece.PieceType = null,
    static_eval: ?types.Score = null,
    /// Positive extension, in plies, granted on the line from the root to
    /// this node (extension_bound.zig bounds it). Written by the parent before it
    /// searches the node.
    ext_sum: u8 = 0,
    /// Number of move-loop beta cutoffs taken by children at this ply across
    /// the parent's sibling moves. Sits in existing struct padding (zero size
    /// growth) and drives extra LMR once sibling cutoffs accumulate (`> 3`).
    cutoff_cnt: u8 = 0,
    /// LMR reduction used by the parent to reach this child. Sits in existing
    /// struct padding next to `ext_sum` and `cutoff_cnt` (zero size growth).
    parent_lmr_reduction: u8 = 0,
};

fn initEntries() [MAX_PLY]StackEntry {
    var out = [_]StackEntry{.{}} ** MAX_PLY;
    for (&out, 0..) |*e, i| e.acc_slot = @intCast(i);
    return out;
}

/// One capture searched without a cutoff: enough to penalize its capture-history
/// slot on a later beta cutoff (quiet or tactical).
pub const TriedCapture = struct {
    to: square.Square,
    moved_piece: piece.PieceType,
    captured_piece: piece.PieceType,
};

pub const MAX_TRIED_CAPTURES: usize = 64;

/// Quiet and capture moves one negamax node searched without a cutoff (the
/// history malus inputs at a later beta cutoff). Slots live in
/// SearchContext.tried_moves, one per ply, keeping negamax's frame < 4 KB.
pub const TriedMoves = struct {
    moves: [move_mod.MAX_MOVES]move_mod.Move,
    pieces: [move_mod.MAX_MOVES]piece.PieceType,
    captures: [MAX_TRIED_CAPTURES]TriedCapture,
};

pub const SearchStack = struct {
    /// Hot per-ply search state (compact ~128B stride, all 128 plies fit in
    /// ~16 KB = 100% L1D & DTLB resident instead of 18 KB/ply apart).
    entries: [MAX_PLY]StackEntry = initEntries(),
    /// Length of the contiguous CLEAN accumulator prefix on the live line: every
    /// entry in 0..=clean_depth has a valid `acc_slot` in `accs`, and every
    /// ply made since the last materialization is above it. Maintained by
    /// prepareRoot (0), onMakeMove/onMakeNullMove (min with the parent ply) and
    /// ensureMaterialized (set to the materialized ply).
    clean_depth: usize = 0,
    /// Cold accumulator storage split out of `StackEntry` so `negamax`/`qsearch`
    /// never stride across multi-KB NNUE accumulators when touching `ply-2..ply+1`.
    accs: [MAX_PLY]nnue768.Accumulator = [_]nnue768.Accumulator{.{}} ** MAX_PLY,

    pub fn entry(self: *SearchStack, ply: usize) *StackEntry {
        std.debug.assert(ply < self.entries.len);
        return &self.entries[ply];
    }

    pub inline fn acc(self: *SearchStack, ply: usize) *nnue768.Accumulator {
        std.debug.assert(ply < self.entries.len);
        return &self.accs[self.entries[ply].acc_slot];
    }
};

test "search stack exposes bounded entries" {
    var stack = SearchStack{};
    stack.entry(0).killer_a = move_mod.Move.init(.e2, .e4, .double_push);
    try std.testing.expectEqual(move_mod.Move.init(.e2, .e4, .double_push), stack.entry(0).killer_a.?);
}
