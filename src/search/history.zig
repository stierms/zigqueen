const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const attacks = @import("../movegen/attacks.zig");
const basin = @import("basin.zig");
const hugealloc = @import("../util/hugealloc.zig");
const move_mod = @import("../core/move.zig");
const piece = @import("../core/piece.zig");
const position = @import("../core/position.zig");
const score_mod = @import("score.zig");
const square = @import("../core/square.zig");
const types = @import("../core/types.zig");

pub const HISTORY_LIMIT: i32 = 32_000;

/// Captured piece type for any capture move (regular, en passant, or capture-promotion).
pub inline fn capturedPieceType(pos: *const position.Position, mv: move_mod.Move) piece.PieceType {
    if (mv.flag == .en_passant) return .pawn;
    const captured = pos.pieceAt(mv.to);
    std.debug.assert(captured != .none);
    return captured.pieceType();
}

/// Depth-scaled bonus/malus for capture history (positive from depth 1 onward,
/// capped so shallow/deep cutoffs smoothly saturate via `applyGravity`).
pub inline fn captureBonusValue(depth: u16) i32 {
    return @min(@as(i32, depth) * 300, 2400);
}

pub inline fn captureMalusValue(depth: u16) i32 {
    return @min(@as(i32, depth) * 300, 2400);
}

/// Bits describe attacks in the unchanged node position, including occupied squares.
pub inline fn quietBucket(attacked: u64, mv: move_mod.Move) u2 {
    const from: u2 = @intCast((attacked >> @intFromEnum(mv.from)) & 1);
    const to: u2 = @intCast((attacked >> @intFromEnum(mv.to)) & 1);
    return (from << 1) | to;
}

/// Hash-move-first path: obtain the same key without constructing an attack map.
pub inline fn ttQuietBucket(pos: *const position.Position, mv: move_mod.Move) u2 {
    const by = pos.side_to_move.other();
    const from: u2 = @intFromBool(attacks.isSquareAttacked(pos, mv.from, by));
    const to: u2 = @intFromBool(attacks.isSquareAttacked(pos, mv.to, by));
    return (from << 1) | to;
}

/// Continuation history: how good a (piece, to) move is given the recent move
/// history. We key on the 1-ply previous move (opponent's last move), the 2-ply
/// previous move (our own last move), and the 4-ply previous move (our move two
/// turns ago). Previous moves carry color (`12 * 64 = 768`), which uniquely fixes
/// the current mover's color at every offset, so the current-move dimension only
/// needs piece type + destination (`6 * 64 = 384`). All 3 tables + butterfly +
/// low_ply total 1.78 MB and still fit inside a single 2 MB huge page.
pub const CONT_PLIES: usize = 3;
pub const LOW_PLY_MAX: usize = 4;
const CONT_PREV_KEYS: usize = 12 * 64; // piece-colour (0..11) * 64 + square
const CONT_CUR_KEYS: usize = 6 * 64; // piece-type (0..5) * 64 + square
pub const CONT_NONE: u16 = std.math.maxInt(u16);

/// Flat predecessor key for a (side, piece, to) triple: `(side*6 + piece)*64 + to`.
pub inline fn contKey(side: types.Color, moved_piece: piece.PieceType, to: square.Square) u16 {
    const pc: u16 = @as(u16, @intFromEnum(side)) * 6 + @intFromEnum(moved_piece);
    return pc * 64 + @intFromEnum(to);
}

/// Compact colour-stripped move key for a (piece_type, to) pair: `piece*64 + to` (0..383).
pub inline fn contCurKey(moved_piece: piece.PieceType, to: square.Square) u16 {
    std.debug.assert(moved_piece != .none);
    return @as(u16, @intFromEnum(moved_piece)) * 64 + @intFromEnum(to);
}

/// Compact current-move continuation key from a raw piece index and node-hoisted
/// `piece_base = @intFromEnum(stm) * 6` (avoids the PIECE_TYPES LUT load).
pub inline fn contCurKeyFromBase(moved: piece.Piece, piece_base: u16, to: square.Square) u16 {
    const pt: u16 = @as(u16, @intFromEnum(moved)) - piece_base;
    std.debug.assert(pt < 6);
    return pt * 64 + @intFromEnum(to);
}

/// The same predecessor key straight from the MOVER's mailbox piece. `Piece` is
/// encoded as `side * 6 + piece_type`, so the `(side, piece_type)` half of the
/// flat key IS the piece index: for any move by the side that owns the piece
/// this returns exactly `contKey(moved.color().?, moved.pieceType(), to)`.
pub inline fn contKeyOfPiece(moved: piece.Piece, to: square.Square) u16 {
    std.debug.assert(@intFromEnum(moved) < 12);
    return @as(u16, @intFromEnum(moved)) * 64 + @intFromEnum(to);
}

/// Stand-in row for a continuation ply with no usable predecessor. Reading it
/// contributes exactly the 0 the absent ply contributed before, so `ContRows`
/// can hold two plain pointers instead of two optionals: the per-move scoring
/// loop then does two unconditional loads rather than re-testing two
/// node-invariant conditions (and keeping the pair spilled) on every move.
const ZERO_CONT_ROW: [CONT_CUR_KEYS]i16 = [_]i16{0} ** CONT_CUR_KEYS;

/// Per-node pre-resolved conthist rows (see HistoryTable.contRows).
pub const ContRows = struct {
    rows: [CONT_PLIES]*const [CONT_CUR_KEYS]i16 = .{&ZERO_CONT_ROW} ** CONT_PLIES,

    /// Scale-invariant continuation-history sum across ply-1 (0.75), ply-2 (0.75),
    /// and ply-4 (0.50) -> total weight 2.00x (identical to the legacy 2-ply sum
    /// so LMR, history pruning, futility, and killer/countermove bonuses stay calibrated).
    pub inline fn total(self: *const ContRows, cur_key: u16) i32 {
        const c12: i32 = @as(i32, self.rows[0][cur_key]) + @as(i32, self.rows[1][cur_key]);
        const c4: i32 = self.rows[2][cur_key];
        return (c12 * 3 + c4 * 2) >> 2;
    }
};

/// The previous-move keys at a node, one per continuation ply (CONT_NONE when
/// that offset has no usable predecessor, e.g. after a null move or at the root).
pub const ContContext = struct {
    prev: [CONT_PLIES]u16 = .{CONT_NONE} ** CONT_PLIES,
};

const ContTables = struct {
    cont: [CONT_PLIES][CONT_PREV_KEYS][CONT_CUR_KEYS]i16,
    /// Threat-bucketed butterfly (from-to) quiet history: [stm][from_att][from][to*2 + to_att] (64 KB).
    /// Coalescing `to_att` beside `to` eliminates the 8 KB (4K-aliasing) stride
    /// between safe and attacked destinations of the same piece: all destinations
    /// along a rank now share a single 64-byte cache line.
    butterfly: [2][2][64][128]i16,
    /// Low-ply quiet history (ply 0..LOW_PLY_MAX-1): [ply][from][to].
    /// Side to move is fixed by `ply` parity within each search; on a confirmed
    /// 2-ply game continuation (`predecessor != null`), `ageForNewSearch()` shifts
    /// `ply p+2 -> p` with symmetric halving and clears the top 2 plies; otherwise
    /// all plies clear to zero so stale ply-shifted entries never carry across FEN jumps.
    low_ply: [LOW_PLY_MAX][64][64]i16,
};

comptime {
    std.debug.assert(@sizeOf(ContTables) <= hugealloc.HUGE_PAGE_BYTES);
}

/// Correction history, drift-removed (A3c form): small per-thread tables that
/// learn, online during search, how the raw static eval's error in five
/// position classes per side to move (pawn structure, each colour's non-pawn
/// placement, minor-piece placement, major-piece placement) DIFFERS from the
/// running mean error of its side to move and pawn-count bucket. The mean
/// itself is never applied: the search's learning events are selected (RFP and
/// null move cut high-eval nodes before any update), so their mean is a shift
/// the pruning margins already price (A3 diagnosis and A3b premise, +18 to
/// +24 cp). Only class deviations reach the eval; an untrained class adds 0.
///
/// Entries are in 1/CORR_GRAIN cp, means in 1/CORR_MEAN_GRAIN cp (a slow mean
/// needs the finer grain or its small steps truncate). The applied correction is the
/// weighted average of the five class entries (basin.Params corr_*). Which
/// node results teach the tables is decided in root.zig (`corr_learn`).
pub const CORR_BITS = 14;
pub const CORR_SIZE: usize = @as(usize, 1) << CORR_BITS; // 16384 entries per table (power of two)
const CORR_MASK: u64 = CORR_SIZE - 1;
const CORR_GRAIN: i32 = 64; // stored value = correction_cp * CORR_GRAIN
const CORR_MEAN_GRAIN: i32 = 4096;
pub const CORR_BUCKETS: usize = 4; // total pawns 0-4, 5-8, 9-12, 13-16
const CORR_DEVIATION_LIMIT: i32 = 32000;

/// [class key][stm]: placing both perspectives in the same 4-byte word / 64B
/// cache line turns the 3-4 structure keys unchanged across each child ply into
/// L1D hits instead of 32 KB-aliased L2/L3 misses.
const CorrRows = [CORR_SIZE][2]i16;

/// One 64 KB correction table plus 128 B trailing stagger so consecutive tables
/// sit +128 B apart mod 4096 (breaking inter-table 4K-aliasing & L1D set
/// conflicts when keys collide, e.g. minor/major = 0 in pawn endgames).
const CorrTableSlot = extern struct {
    rows: CorrRows,
    _stagger: [128]u8,
};

/// Learning events (build option `corr-learn`): bound-consistent scores or
/// exact scores only.
pub const CorrLearn = enum { bound, exact };
pub const corr_learn: CorrLearn = std.meta.stringToEnum(CorrLearn, build_options.corr_learn) orelse
    @compileError("-Dcorr-learn must be bound or exact");

/// Whether a node result teaches the tables. `estimate` is the learner's full
/// value estimate (raw + applied correction + bucket mean). Bound-consistent:
/// a fail high above it, a fail low below it, or any score inside the caller's
/// window; exact: only scores inside the caller's window.
pub inline fn correctionLearns(best: types.Score, alpha_orig: types.Score, beta: types.Score, estimate: i32) bool {
    const inside = best > alpha_orig and best < beta;
    return switch (comptime corr_learn) {
        .exact => inside,
        .bound => inside or (best >= beta and best > estimate) or (best <= alpha_orig and best < estimate),
    };
}

const CORR_CONT_KEYS: usize = 6 * 64; // piece_type (0..5) * 64 + destination
const CorrContRows = [2][CORR_CONT_KEYS]i16; // [stm][compact move key]
const CorrContPair = [2][CORR_CONT_KEYS][CORR_CONT_KEYS]i16; // [stm][k2][k1] (576 KB)
pub const PAWN_HIST_BUCKETS: usize = 512;
const PAWN_HIST_MASK: u64 = PAWN_HIST_BUCKETS - 1;
const ZERO_PAWN_HIST_PLANE: [6][64]i16 = std.mem.zeroes([6][64]i16);

const CorrTables = extern struct {
    pawn: CorrTableSlot,
    nonpawn_white: CorrTableSlot,
    nonpawn_black: CorrTableSlot,
    minor: CorrTableSlot,
    major: CorrTableSlot,
    /// 1D continuation classes: opponent's last move (k1) and our last move
    /// (k2), compacted to piece_type * 64 + to (`contCurKey`, since stm fixes
    /// each predecessor's colour).
    cont1: CorrContRows,
    cont2: CorrContRows,
    /// 2D continuation pair: [stm][our last move (k2)][opponent reply (k1)].
    /// Fits inside the same single 2 MB huge page as the rest of CorrTables.
    cont_pair: CorrContPair,
    /// Pawn-structure quiet history: [pawn_key & 511][stm][piece_type][to] (768 KB).
    /// Co-located inside the same 2 MB huge page as CorrTables (~1.63 MB total,
    /// zero extra dTLB entry).
    pawn_hist: [PAWN_HIST_BUCKETS][2][6][64]i16,
    /// Running mean learning target per [stm][pawn bucket]; never applied.
    mean: [2][CORR_BUCKETS]i32,
};

comptime {
    std.debug.assert((@offsetOf(CorrTables, "nonpawn_white") - @offsetOf(CorrTables, "pawn")) % 4096 == 128);
    std.debug.assert(@sizeOf(CorrTables) < hugealloc.HUGE_PAGE_BYTES);
}

/// The previous-move keys of a node for the continuation classes; CONT_NONE
/// after a null move, at the root and in quiescence (which keeps no move
/// stack). Plain sentinel keys, not optionals: a `?u16` built in negamax's
/// frame was written as a 2-byte payload plus a 1-byte flag and read back as
/// one 4-byte word, a failed store-to-load forward on every static eval.
pub const CorrCont = struct {
    k1: u16 = CONT_NONE,
    k2: u16 = CONT_NONE,
};

/// Pawn-count bucket of a position (total pawns of both colours).
pub inline fn corrBucket(pos: *const position.Position) usize {
    const pawns = @popCount(pos.pieces[0][0] | pos.pieces[1][0]);
    return @min(@as(usize, @intCast(pawns)) -| 1, 15) / 4;
}

/// One EMA step toward `target` (grain units): min(depth, 16) * step / 1024 of the gap.
inline fn corrStep(entry: *i16, target: i32, depth: u16, step: i32) void {
    const w: i32 = @min(@as(i32, depth), 16);
    const current: i32 = entry.*;
    entry.* = @intCast(current + @divTrunc((target - current) * w * step, 1024));
}

/// The five position-class table indices of a position, read directly from the
/// incrementally maintained Zobrist sub-hashes in `Position.sub_keys`
/// (updated branch-free in `makeMove` and restored in `unmakeMove`).
pub const CorrKeys = struct {
    pawn: u16,
    nonpawn_white: u16,
    nonpawn_black: u16,
    minor: u16,
    major: u16,
};

comptime {
    std.debug.assert(CORR_SIZE - 1 <= std.math.maxInt(u16));
}

pub inline fn corrKeys(pos: *const position.Position) CorrKeys {
    return .{
        .pawn = @intCast(pos.sub_keys[0] & CORR_MASK),
        .nonpawn_white = @intCast(pos.sub_keys[1] & CORR_MASK),
        .nonpawn_black = @intCast(pos.sub_keys[2] & CORR_MASK),
        .minor = @intCast(pos.sub_keys[3] & CORR_MASK),
        .major = @intCast(pos.sub_keys[4] & CORR_MASK),
    };
}
pub const HISTORY_SNAPSHOT_BUCKET_NAMES = [_][]const u8{
    "negative_saturated_90p",
    "negative_high_50_90",
    "negative_mid_10_50",
    "negative_low_1_10",
    "zero",
    "positive_low_1_10",
    "positive_mid_10_50",
    "positive_high_50_90",
    "positive_saturated_90p",
};
pub const HISTORY_SNAPSHOT_BUCKET_COUNT: usize = HISTORY_SNAPSHOT_BUCKET_NAMES.len;
pub const HISTORY_SNAPSHOT_SIDE_NAMES = [_][]const u8{ "white", "black" };
pub const HISTORY_SNAPSHOT_PIECE_NAMES = [_][]const u8{ "pawn", "knight", "bishop", "rook", "queen", "king" };

pub const HistoryPieceSnapshot = struct {
    positive_entries: u16 = 0,
    negative_entries: u16 = 0,
    zero_entries: u16 = 0,
    max_positive: i32 = 0,
    min_negative: i32 = 0,
    max_abs: i32 = 0,
    abs_sum: u64 = 0,
};

pub const HistoryTableSnapshot = struct {
    total_entries: u16 = 0,
    positive_entries: u16 = 0,
    negative_entries: u16 = 0,
    zero_entries: u16 = 0,
    max_positive: i32 = 0,
    min_negative: i32 = 0,
    max_abs: i32 = 0,
    abs_sum: u64 = 0,
    bucket_counts: [HISTORY_SNAPSHOT_BUCKET_COUNT]u16 = [_]u16{0} ** HISTORY_SNAPSHOT_BUCKET_COUNT,
    side_piece_stats: [2][6]HistoryPieceSnapshot = [_][6]HistoryPieceSnapshot{[_]HistoryPieceSnapshot{.{}} ** 6} ** 2,
};

pub const CountermovePieceSnapshot = struct {
    occupied_entries: u16 = 0,
};

pub const CountermoveTableSnapshot = struct {
    total_slots: u16 = 0,
    occupied_slots: u16 = 0,
    empty_slots: u16 = 0,
    remember_calls: u64 = 0,
    overwrite_same: u64 = 0,
    overwrite_different: u64 = 0,
    side_piece_stats: [2][6]CountermovePieceSnapshot = [_][6]CountermovePieceSnapshot{[_]CountermovePieceSnapshot{.{}} ** 6} ** 2,
};

pub const HistoryTable = struct {
    /// Threat-bucketed piece-to quiet history: [stm][piece][from_att][to*2 + to_att] (6 KB).
    /// Coalescing `to_att` beside `to` keeps safe and attacked destinations of the
    /// same piece contiguous in one 256-byte row (zero cross-plane striding).
    quiet: [2][6][2][128]i16 = std.mem.zeroes([2][6][2][128]i16),
    /// Capture history indexed by [side][moved_piece][to][captured_piece].
    /// Small enough (9 KB) to stay inline in L1 alongside quiet history.
    capture: [2][6][64][6]i16 = std.mem.zeroes([2][6][64][6]i16),
    countermove: [2][6][64]?move_mod.Move = std.mem.zeroes([2][6][64]?move_mod.Move),
    countermove_remember_calls: u64 = 0,
    countermove_overwrite_same: u64 = 0,
    countermove_overwrite_different: u64 = 0,
    /// Heap-owned continuation + butterfly quiet-history tables (~1.19 MB). Null
    /// when disabled, in which case all conthist/butterfly queries/updates are
    /// no-ops -- this keeps the default `.{}` value cheap for tests and for the
    /// `Engine` field default; the live engine allocates it via `initContinuation`.
    continuation: ?*ContTables = null,
    /// How the continuation/butterfly tables are backed: one whole 2MB huge page
    /// when the OS grants it (Linux THP/hugetlb or Windows MEM_LARGE_PAGES).
    /// Frees must go through hugealloc with this.
    continuation_method: hugealloc.Method = .heap,
    /// Heap-owned correction-history tables (~899 KB). Null when disabled — all
    /// corrhist reads return 0 and updates are no-ops (same pattern as conthist).
    correction: ?*CorrTables = null,
    /// How the correction tables are backed: one whole 2MB huge page when the
    /// OS grants it (keyed random access over 4KB pages otherwise). Frees
    /// must go through hugealloc with this.
    correction_method: hugealloc.Method = .heap,

    /// Allocate the continuation + butterfly tables on one whole 2MB huge page
    /// (idempotent). Because `ContTables` is below 2MB (~1.19 MB), plain
    /// `hugealloc.alloc` would fall back to 300+ 4KB heap pages on both Linux
    /// and Windows; `allocWholePages` keeps it behind a single dTLB entry.
    pub fn initContinuation(self: *HistoryTable, allocator: std.mem.Allocator) !void {
        if (self.continuation != null) return;
        const backed = try hugealloc.allocWholePages(ContTables, allocator, 1);
        @memset(std.mem.asBytes(&backed.items[0]), 0);
        self.continuation = &backed.items[0];
        self.continuation_method = backed.method;
    }

    pub fn deinitContinuation(self: *HistoryTable, allocator: std.mem.Allocator) void {
        if (self.continuation) |table| {
            const items: []ContTables = @as([*]ContTables, @ptrCast(table))[0..1];
            hugealloc.free(ContTables, allocator, .{ .items = items, .method = self.continuation_method });
            self.continuation = null;
            self.continuation_method = .heap;
        }
    }

    /// Allocate the correction-history tables (idempotent).
    pub fn initCorrection(self: *HistoryTable, allocator: std.mem.Allocator) !void {
        if (self.correction != null) return;
        const backed = try hugealloc.allocWholePages(CorrTables, allocator, 1);
        @memset(std.mem.asBytes(&backed.items[0]), 0);
        self.correction = &backed.items[0];
        self.correction_method = backed.method;
    }

    pub fn deinitCorrection(self: *HistoryTable, allocator: std.mem.Allocator) void {
        if (self.correction) |tables| {
            const items: []CorrTables = @as([*]CorrTables, @ptrCast(tables))[0..1];
            hugealloc.free(CorrTables, allocator, .{ .items = items, .method = self.correction_method });
            self.correction = null;
            self.correction_method = .heap;
        }
    }

    pub fn clear(self: *HistoryTable) void {
        const saved = self.continuation;
        const saved_method = self.continuation_method;
        const saved_corr = self.correction;
        const saved_corr_method = self.correction_method;
        self.* = .{ .continuation = saved, .continuation_method = saved_method, .correction = saved_corr, .correction_method = saved_corr_method };
        if (saved) |table| @memset(std.mem.asBytes(table), 0);
        if (saved_corr) |tables| @memset(std.mem.asBytes(tables), 0);
    }

    inline fn halveSlice(entries: []i16) void {
        for (entries) |*entry| {
            entry.* = @divTrunc(entry.*, 2);
        }
    }

    inline fn decayThreeQuartersSlice(entries: []i16) void {
        for (entries) |*entry| {
            entry.* = @intCast(@divTrunc(@as(i32, entry.*) * 3, 4));
        }
    }

    /// Inter-move history aging at the start of each root search:
    /// - Global quiet, capture, and butterfly tables (~79 KiB) halve toward zero (50% retention).
    /// - Move-pair continuation tables (`cont1` + `cont2`, 1,152 KiB) decay by 3/4 toward zero
    ///   (75% retention: keeps sparse continuation lines warm for the next move while decaying
    ///   stale opening move-pairs to ~1% within 15 moves and preventing 4:1 imbalance against
    ///   halved main history).
    /// - Low-ply quiet history (`low_ply`, 32 KiB for `LOW_PLY_MAX = 4`): when `is_successor` is
    ///   true (confirmed exact 2-ply game continuation via `predecessor`), shifts `ply 2..3 -> 0..1`
    ///   symmetrically halved toward zero and clears `ply 2..3`; otherwise clears all plies to zero
    ///   so stale entries never carry across FEN jumps or analysis.
    /// - Structure-keyed correction tables are preserved intact.
    /// Cold searches (`ucinewgame`) are 100% bit-exact no-ops.
    pub fn ageForNewSearch(self: *HistoryTable, is_successor: bool) void {
        halveSlice(@as([*]i16, @ptrCast(&self.quiet))[0..(@sizeOf(@TypeOf(self.quiet)) / @sizeOf(i16))]);
        halveSlice(@as([*]i16, @ptrCast(&self.capture))[0..(@sizeOf(@TypeOf(self.capture)) / @sizeOf(i16))]);
        if (self.continuation) |tables| {
            halveSlice(@as([*]i16, @ptrCast(&tables.butterfly))[0..(@sizeOf(@TypeOf(tables.butterfly)) / @sizeOf(i16))]);
            decayThreeQuartersSlice(@as([*]i16, @ptrCast(&tables.cont))[0..(@sizeOf(@TypeOf(tables.cont)) / @sizeOf(i16))]);
            if (is_successor and LOW_PLY_MAX > 2) {
                for (0..LOW_PLY_MAX - 2) |p| {
                    const dst = @as([*]i16, @ptrCast(&tables.low_ply[p]))[0..(64 * 64)];
                    const src = @as([*]const i16, @ptrCast(&tables.low_ply[p + 2]))[0..(64 * 64)];
                    for (dst, src) |*d, s| {
                        d.* = @divTrunc(s, 2);
                    }
                }
                @memset(std.mem.sliceAsBytes(tables.low_ply[LOW_PLY_MAX - 2 .. LOW_PLY_MAX]), 0);
            } else {
                @memset(std.mem.asBytes(&tables.low_ply), 0);
            }
        }
        if (self.correction) |ctables| {
            decayThreeQuartersSlice(@as([*]i16, @ptrCast(&ctables.pawn_hist))[0..(@sizeOf(@TypeOf(ctables.pawn_hist)) / @sizeOf(i16))]);
        }
    }

    /// Blend main quiet history (5/8) with pawn-structure quiet history (3/8) ->
    /// exact 1.00x scale invariance (preserves LMR, futility, history-prune, and
    /// killer/countermove ordering thresholds). Falls back to `main_score` when
    /// pawn history is disabled (`pawn_rows == &ZERO_PAWN_HIST_PLANE`).
    pub inline fn blendMainWithPawn(main_score: i32, pawn_rows: *const [6][64]i16, pt: usize, to: square.Square) i32 {
        if (pawn_rows == &ZERO_PAWN_HIST_PLANE) return main_score;
        return (main_score * 5 + @as(i32, pawn_rows[pt][@intFromEnum(to)]) * 3) >> 3;
    }

    pub inline fn pawnHistoryPlane(self: *const HistoryTable, side: types.Color, pawn_key: u64) *const [6][64]i16 {
        const ctables = self.correction orelse return &ZERO_PAWN_HIST_PLANE;
        return &ctables.pawn_hist[@intCast(pawn_key & PAWN_HIST_MASK)][@intFromEnum(side)];
    }

    pub fn pawnHistoryBonus(self: *HistoryTable, side: types.Color, pawn_key: u64, moved_piece: piece.PieceType, to: square.Square, depth: u16) void {
        self.pawnHistoryAdjust(side, pawn_key, moved_piece, to, if (basin.ENABLED) basin.historyBonus(depth) else @as(i32, depth) * @as(i32, depth) + 8);
    }

    pub fn pawnHistoryBonusWithPolicy(self: *HistoryTable, policy: *const basin.Params, side: types.Color, pawn_key: u64, moved_piece: piece.PieceType, to: square.Square, depth: u16) void {
        self.pawnHistoryAdjust(side, pawn_key, moved_piece, to, policy.historyBonus(depth));
    }

    pub fn pawnHistoryPenalize(self: *HistoryTable, side: types.Color, pawn_key: u64, moved_piece: piece.PieceType, to: square.Square, depth: u16) void {
        self.pawnHistoryAdjust(side, pawn_key, moved_piece, to, -(if (basin.ENABLED) basin.historyMalus(depth) else @as(i32, depth) * @as(i32, depth) + 8));
    }

    pub fn pawnHistoryPenalizeWithPolicy(self: *HistoryTable, policy: *const basin.Params, side: types.Color, pawn_key: u64, moved_piece: piece.PieceType, to: square.Square, depth: u16) void {
        self.pawnHistoryAdjust(side, pawn_key, moved_piece, to, -policy.historyMalus(depth));
    }

    fn pawnHistoryAdjust(self: *HistoryTable, side: types.Color, pawn_key: u64, moved_piece: piece.PieceType, to: square.Square, delta: i32) void {
        const ctables = self.correction orelse return;
        const slot = &ctables.pawn_hist[@intCast(pawn_key & PAWN_HIST_MASK)][@intFromEnum(side)][@intFromEnum(moved_piece)][@intFromEnum(to)];
        slot.* = @intCast(applyGravity(@as(i32, slot.*), delta));
    }

    /// Static eval corrected by the learned class deviations, clamped below the
    /// tablebase band (score.ORDINARY_SCORE_LIMIT): a static eval must never
    /// look like a tablebase or mate score.
    pub fn correctedEval(self: *const HistoryTable, pos: *const position.Position, raw: types.Score, cont: CorrCont, params: *const basin.Params) types.Score {
        if (self.correction == null) return raw;
        return self.correctedEvalKeyed(pos.side_to_move, corrKeys(pos), raw, cont, params);
    }

    /// Element pointer into one of the five `[CORR_SIZE][2]i16` structure tables:
    /// hoisting `tables + stm * 2` lets all five lookups fold into single-instruction
    /// `[base_stm + key*4 + table_off]` SIB loads/prefetches.
    inline fn corrEntryPtr(tables: *const CorrTables, comptime field: []const u8, stm: usize, key: u16) *const i16 {
        const base_stm: [*]const u8 = @as([*]const u8, @ptrCast(tables)) + stm * @sizeOf(i16);
        return @ptrCast(@alignCast(base_stm + @offsetOf(CorrTables, field) + @as(usize, key) * @sizeOf([2]i16)));
    }

    /// Prefetch the five class entries of `keys` (row `stm`), so the corrected
    /// eval that follows the raw eval finds them in L1 instead of stalling on
    /// L2/L3. No effect on values.
    pub inline fn prefetchCorrection(self: *const HistoryTable, stm: types.Color, keys: CorrKeys) void {
        const tables = self.correction orelse return;
        const s = @intFromEnum(stm);
        @prefetch(corrEntryPtr(tables, "pawn", s, keys.pawn), .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(corrEntryPtr(tables, "nonpawn_white", s, keys.nonpawn_white), .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(corrEntryPtr(tables, "nonpawn_black", s, keys.nonpawn_black), .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(corrEntryPtr(tables, "minor", s, keys.minor), .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(corrEntryPtr(tables, "major", s, keys.major), .{ .rw = .read, .locality = 3, .cache = .data });
    }

    /// Prefetch the child node's exact 2D continuation-pair entry `[stm][k2][k1]`.
    pub inline fn prefetchCorrectionPair(self: *const HistoryTable, stm: types.Color, k2: u16, k1: u16) void {
        const tables = self.correction orelse return;
        if (k2 == CONT_NONE or k1 == CONT_NONE) return;
        const row: *const [CORR_CONT_KEYS]i16 = &tables.cont_pair[@intFromEnum(stm)][k2];
        @prefetch(&row[k1], .{ .rw = .read, .locality = 3, .cache = .data });
    }

    /// Constant-divisor scaling for default (non-tuning) correction weights:
    /// compile-time continuation-presence flags turn the per-node hardware
    /// `idiv` into a single straight-line multiply-shift (zero indirect jump
    /// table, bit-exact including the 2D continuation-pair weight when both k1
    /// and k2 are set).
    inline fn defaultCorrectionDeltaConst(weighted: i32, comptime has_k1: bool, comptime has_k2: bool) i64 {
        const base_w: i64 = basin.defaults.corr_weight_pawn + 2 * basin.defaults.corr_weight_nonpawn + basin.defaults.corr_weight_minor + basin.defaults.corr_weight_major;
        const ws: i64 = base_w +
            (if (has_k1) @as(i64, basin.defaults.corr_weight_cont1) else 0) +
            (if (has_k2) @as(i64, basin.defaults.corr_weight_cont2) else 0) +
            (if (has_k1 and has_k2) @as(i64, basin.defaults.corr_weight_cont1 + basin.defaults.corr_weight_cont2) else 0);
        if (comptime ws <= 0) return 0;
        const scaled: i64 = @as(i64, weighted) * basin.defaults.corr_apply_scale;
        return @divTrunc(scaled, ws * CORR_GRAIN * 64);
    }

    /// `correctedEval` with the position's class keys already computed
    /// (`corrKeys` of the same position, `stm` its side to move).
    pub noinline fn correctedEvalKeyed(self: *const HistoryTable, side_to_move: types.Color, keys: CorrKeys, raw: types.Score, cont: CorrCont, params: *const basin.Params) types.Score {
        const tables = self.correction orelse return raw;
        const stm = @intFromEnum(side_to_move);
        const p = if (comptime build_options.tuning or builtin.is_test) params else &basin.defaults;
        // Take explicit element pointers to force direct SIB addressing
        // (`[base + key*4 + off]`) with zero stack copies.
        var weighted = p.corr_weight_pawn * @as(i32, corrEntryPtr(tables, "pawn", stm, keys.pawn).*) +
            p.corr_weight_nonpawn * (@as(i32, corrEntryPtr(tables, "nonpawn_white", stm, keys.nonpawn_white).*) +
                @as(i32, corrEntryPtr(tables, "nonpawn_black", stm, keys.nonpawn_black).*)) +
            p.corr_weight_minor * @as(i32, corrEntryPtr(tables, "minor", stm, keys.minor).*) +
            p.corr_weight_major * @as(i32, corrEntryPtr(tables, "major", stm, keys.major).*);
        // A missing continuation key drops that class from the average.
        const has_k1 = cont.k1 != CONT_NONE;
        const has_k2 = cont.k2 != CONT_NONE;
        var correction: i64 = undefined;
        if (has_k1 and has_k2) {
            // Fast path (>95% of main-search nodes): both continuation keys present.
            const r1: *const [CORR_CONT_KEYS]i16 = &tables.cont1[stm];
            const r2: *const [CORR_CONT_KEYS]i16 = &tables.cont2[stm];
            const pair_row: *const [CORR_CONT_KEYS]i16 = &tables.cont_pair[stm][cont.k2];
            const pair_w = p.corr_weight_cont1 + p.corr_weight_cont2;
            weighted += p.corr_weight_cont1 * @as(i32, r1[cont.k1]) +
                p.corr_weight_cont2 * @as(i32, r2[cont.k2]) +
                pair_w * @as(i32, pair_row[cont.k1]);
            correction = if (comptime build_options.tuning or builtin.is_test) blk: {
                const weight_sum = p.corr_weight_pawn + 2 * p.corr_weight_nonpawn + p.corr_weight_minor + p.corr_weight_major +
                    2 * (p.corr_weight_cont1 + p.corr_weight_cont2);
                if (weight_sum <= 0) return raw;
                break :blk @divTrunc(@as(i64, weighted) * p.corr_apply_scale, @as(i64, weight_sum) * CORR_GRAIN * 64);
            } else defaultCorrectionDeltaConst(weighted, true, true);
        } else {
            @branchHint(.cold);
            if (has_k1) {
                const row: *const [CORR_CONT_KEYS]i16 = &tables.cont1[stm];
                weighted += p.corr_weight_cont1 * @as(i32, row[cont.k1]);
                correction = if (comptime build_options.tuning or builtin.is_test) blk: {
                    const weight_sum = p.corr_weight_pawn + 2 * p.corr_weight_nonpawn + p.corr_weight_minor + p.corr_weight_major + p.corr_weight_cont1;
                    if (weight_sum <= 0) return raw;
                    break :blk @divTrunc(@as(i64, weighted) * p.corr_apply_scale, @as(i64, weight_sum) * CORR_GRAIN * 64);
                } else defaultCorrectionDeltaConst(weighted, true, false);
            } else if (has_k2) {
                const row: *const [CORR_CONT_KEYS]i16 = &tables.cont2[stm];
                weighted += p.corr_weight_cont2 * @as(i32, row[cont.k2]);
                correction = if (comptime build_options.tuning or builtin.is_test) blk: {
                    const weight_sum = p.corr_weight_pawn + 2 * p.corr_weight_nonpawn + p.corr_weight_minor + p.corr_weight_major + p.corr_weight_cont2;
                    if (weight_sum <= 0) return raw;
                    break :blk @divTrunc(@as(i64, weighted) * p.corr_apply_scale, @as(i64, weight_sum) * CORR_GRAIN * 64);
                } else defaultCorrectionDeltaConst(weighted, false, true);
            } else {
                correction = if (comptime build_options.tuning or builtin.is_test) blk: {
                    const weight_sum = p.corr_weight_pawn + 2 * p.corr_weight_nonpawn + p.corr_weight_minor + p.corr_weight_major;
                    if (weight_sum <= 0) return raw;
                    break :blk @divTrunc(@as(i64, weighted) * p.corr_apply_scale, @as(i64, weight_sum) * CORR_GRAIN * 64);
                } else defaultCorrectionDeltaConst(weighted, false, false);
            }
        }
        const corrected = @as(i64, raw) + correction;
        return @intCast(std.math.clamp(corrected, -score_mod.ORDINARY_SCORE_LIMIT, score_mod.ORDINARY_SCORE_LIMIT));
    }

    /// Specialized `correctedEvalKeyed` for quiescence nodes (`cont == .{}`):
    /// skips continuation-key checks and the 4-way weight-sum dispatch while
    /// producing bit-identical results.
    pub noinline fn correctedEvalQsearch(self: *const HistoryTable, side_to_move: types.Color, keys: CorrKeys, raw: types.Score, params: *const basin.Params) types.Score {
        const tables = self.correction orelse return raw;
        const stm = @intFromEnum(side_to_move);
        const p = if (comptime build_options.tuning or builtin.is_test) params else &basin.defaults;
        const weighted = p.corr_weight_pawn * @as(i32, corrEntryPtr(tables, "pawn", stm, keys.pawn).*) +
            p.corr_weight_nonpawn * (@as(i32, corrEntryPtr(tables, "nonpawn_white", stm, keys.nonpawn_white).*) +
                @as(i32, corrEntryPtr(tables, "nonpawn_black", stm, keys.nonpawn_black).*)) +
            p.corr_weight_minor * @as(i32, corrEntryPtr(tables, "minor", stm, keys.minor).*) +
            p.corr_weight_major * @as(i32, corrEntryPtr(tables, "major", stm, keys.major).*);
        const correction: i64 = if (comptime build_options.tuning or builtin.is_test) blk: {
            const weight_sum = p.corr_weight_pawn + 2 * p.corr_weight_nonpawn + p.corr_weight_minor + p.corr_weight_major;
            if (weight_sum <= 0) return raw;
            break :blk @divTrunc(@as(i64, weighted) * p.corr_apply_scale, @as(i64, weight_sum) * CORR_GRAIN * 64);
        } else defaultCorrectionDeltaConst(weighted, false, false);
        const corrected = @as(i64, raw) + correction;
        return @intCast(std.math.clamp(corrected, -score_mod.ORDINARY_SCORE_LIMIT, score_mod.ORDINARY_SCORE_LIMIT));
    }

    /// The running mean learning target (cp) of the position's side to move and
    /// pawn bucket: part of the learner's estimate, never applied.
    pub inline fn correctionMean(self: *const HistoryTable, pos: *const position.Position) i32 {
        const tables = self.correction orelse return 0;
        return @divTrunc(tables.mean[@intFromEnum(pos.side_to_move)][corrBucket(pos)], CORR_MEAN_GRAIN);
    }

    /// One learning step toward `diff_cp` (= search score - RAW static eval),
    /// clamped to +/-corr_target_cap: the bucket mean moves toward it, then every
    /// class entry toward its deviation from the updated mean.
    pub fn updateCorrection(self: *HistoryTable, pos: *const position.Position, cont: CorrCont, diff_cp: i32, depth: u16, params: *const basin.Params) void {
        if (self.correction == null) return;
        self.updateCorrectionKeyed(pos, corrKeys(pos), cont, diff_cp, depth, params);
    }

    /// `updateCorrection` with the position's class keys already computed
    /// (`corrKeys` of the same position).
    pub fn updateCorrectionKeyed(self: *HistoryTable, pos: *const position.Position, keys: CorrKeys, cont: CorrCont, diff_cp: i32, depth: u16, params: *const basin.Params) void {
        const tables = self.correction orelse return;
        const stm = @intFromEnum(pos.side_to_move);
        const target_cp = std.math.clamp(diff_cp, -params.corr_target_cap, params.corr_target_cap);
        const mean = &tables.mean[stm][corrBucket(pos)];
        mean.* += @divTrunc((target_cp * CORR_MEAN_GRAIN - mean.*) * params.corr_mean_step, 4096);
        const deviation = std.math.clamp(target_cp * CORR_GRAIN - @divTrunc(mean.*, CORR_MEAN_GRAIN / CORR_GRAIN), -CORR_DEVIATION_LIMIT, CORR_DEVIATION_LIMIT);
        const step = params.corr_step;
        corrStep(&tables.pawn.rows[keys.pawn][stm], deviation, depth, step);
        corrStep(&tables.nonpawn_white.rows[keys.nonpawn_white][stm], deviation, depth, step);
        corrStep(&tables.nonpawn_black.rows[keys.nonpawn_black][stm], deviation, depth, step);
        corrStep(&tables.minor.rows[keys.minor][stm], deviation, depth, step);
        corrStep(&tables.major.rows[keys.major][stm], deviation, depth, step);
        if (cont.k1 != CONT_NONE) corrStep(&tables.cont1[stm][cont.k1], deviation, depth, step);
        if (cont.k2 != CONT_NONE) {
            corrStep(&tables.cont2[stm][cont.k2], deviation, depth, step);
            if (cont.k1 != CONT_NONE) corrStep(&tables.cont_pair[stm][cont.k2][cont.k1], deviation, depth, step);
        }
    }

    pub fn score(self: *const HistoryTable, side: types.Color, moved_piece: piece.PieceType, to: square.Square, bucket: u2) i32 {
        // Explicit row pointer prevents LLVM from materialising a 256-byte stack
        // copy on runtime-indexed multi-dim array reads.
        const row: *const [128]i16 = &self.quiet[@intFromEnum(side)][@intFromEnum(moved_piece)][bucket >> 1];
        return row[(@as(usize, @intFromEnum(to)) << 1) | (bucket & 1)];
    }

    /// Live [piece][from_att][to*2 + to_att] rows for the side to move; never copied.
    pub inline fn quietPlane(self: *const HistoryTable, side: types.Color) *const [6][2][128]i16 {
        return &self.quiet[@intFromEnum(side)];
    }

    /// Live [piece][to][captured] plane for the side to move; never copied.
    pub inline fn capturePlane(self: *const HistoryTable, side: types.Color) *const [6][64][6]i16 {
        return &self.capture[@intFromEnum(side)];
    }

    /// Direct element-pointer read into a resolved capture plane (no stack copy).
    pub inline fn captureScoreFromPlane(
        plane: *const [6][64][6]i16,
        moved_piece: piece.PieceType,
        to: square.Square,
        captured_piece: piece.PieceType,
    ) i32 {
        std.debug.assert(moved_piece != .none and captured_piece != .none);
        const slot: *const i16 = &plane[@intFromEnum(moved_piece)][@intFromEnum(to)][@intFromEnum(captured_piece)];
        return slot.*;
    }

    pub inline fn captureScore(
        self: *const HistoryTable,
        side: types.Color,
        moved_piece: piece.PieceType,
        to: square.Square,
        captured_piece: piece.PieceType,
    ) i32 {
        return captureScoreFromPlane(self.capturePlane(side), moved_piece, to, captured_piece);
    }

    pub fn captureBonus(
        self: *HistoryTable,
        side: types.Color,
        moved_piece: piece.PieceType,
        to: square.Square,
        captured_piece: piece.PieceType,
        depth: u16,
    ) void {
        self.adjustCapture(side, moved_piece, to, captured_piece, captureBonusValue(depth));
    }

    pub fn capturePenalize(
        self: *HistoryTable,
        side: types.Color,
        moved_piece: piece.PieceType,
        to: square.Square,
        captured_piece: piece.PieceType,
        depth: u16,
    ) void {
        self.adjustCapture(side, moved_piece, to, captured_piece, -captureMalusValue(depth));
    }

    pub fn adjustCapture(
        self: *HistoryTable,
        side: types.Color,
        moved_piece: piece.PieceType,
        to: square.Square,
        captured_piece: piece.PieceType,
        delta: i32,
    ) void {
        std.debug.assert(moved_piece != .none and captured_piece != .none);
        const slot = &self.capture[@intFromEnum(side)][@intFromEnum(moved_piece)][@intFromEnum(to)][@intFromEnum(captured_piece)];
        slot.* = @intCast(applyGravity(@as(i32, slot.*), delta));
    }

    pub fn counterMove(self: *const HistoryTable, previous_side: types.Color, previous_piece: piece.PieceType, to: square.Square) ?move_mod.Move {
        // Row pointer for the same reason as `score` (the [64]?Move row copy is
        // 256 bytes; it dominated previousQuietCountermove's self time).
        const row: *const [64]?move_mod.Move = &self.countermove[@intFromEnum(previous_side)][@intFromEnum(previous_piece)];
        return row[@intFromEnum(to)];
    }

    pub fn rememberCounterMove(self: *HistoryTable, previous_side: types.Color, previous_piece: piece.PieceType, to: square.Square, response: move_mod.Move) void {
        const side_index = @intFromEnum(previous_side);
        const piece_index = @intFromEnum(previous_piece);
        const square_index = @intFromEnum(to);
        const slot = &self.countermove[side_index][piece_index][square_index];
        if (slot.*) |existing| {
            if (existing == response) {
                self.countermove_overwrite_same += 1;
            } else {
                self.countermove_overwrite_different += 1;
            }
        }
        self.countermove_remember_calls += 1;
        slot.* = response;
    }

    pub fn bonus(self: *HistoryTable, side: types.Color, moved_piece: piece.PieceType, to: square.Square, depth: u16, bucket: u2) void {
        const bonus_value: i32 = if (basin.ENABLED) basin.historyBonus(depth) else @as(i32, depth) * @as(i32, depth) + 8;
        adjust(self, side, moved_piece, to, bonus_value, bucket);
    }

    pub fn bonusWithPolicy(self: *HistoryTable, policy: *const basin.Params, side: types.Color, moved_piece: piece.PieceType, to: square.Square, depth: u16, bucket: u2) void {
        adjust(self, side, moved_piece, to, policy.historyBonus(depth), bucket);
    }

    pub fn penalize(self: *HistoryTable, side: types.Color, moved_piece: piece.PieceType, to: square.Square, depth: u16, bucket: u2) void {
        const penalty: i32 = if (basin.ENABLED) basin.historyMalus(depth) else @as(i32, depth) * @as(i32, depth) + 8;
        adjust(self, side, moved_piece, to, -penalty, bucket);
    }

    pub fn penalizeWithPolicy(self: *HistoryTable, policy: *const basin.Params, side: types.Color, moved_piece: piece.PieceType, to: square.Square, depth: u16, bucket: u2) void {
        adjust(self, side, moved_piece, to, -policy.historyMalus(depth), bucket);
    }

    /// Apply an already-calibrated signed update to MAIN quiet history only.
    /// Used by the tuning-only eval-policy arm; continuation history is
    /// intentionally untouched.
    pub fn adjustMain(self: *HistoryTable, side: types.Color, moved_piece: piece.PieceType, to: square.Square, delta: i32, bucket: u2) void {
        adjust(self, side, moved_piece, to, delta, bucket);
    }

    /// Live [from_att][from][to*2 + to_att] threat-bucketed butterfly plane for
    /// `side`, or null when unallocated. Never copied.
    pub inline fn butterflyPlane(self: *const HistoryTable, side: types.Color) ?*const [2][64][128]i16 {
        const tables = self.continuation orelse return null;
        return &tables.butterfly[@intFromEnum(side)];
    }

    pub inline fn combinedQuietScore(
        quiet_val: i16,
        plane: ?*const [2][64][128]i16,
        from: square.Square,
        to: square.Square,
        bucket: u2,
    ) i32 {
        const q: i32 = quiet_val;
        const bf = plane orelse return q;
        const row: *const [128]i16 = &bf[bucket >> 1][@intFromEnum(from)];
        return (q + @as(i32, row[(@as(usize, @intFromEnum(to)) << 1) | (bucket & 1)])) >> 1;
    }

    pub inline fn butterflyScore(self: *const HistoryTable, side: types.Color, from: square.Square, to: square.Square, bucket: u2) i32 {
        const bf = self.butterflyPlane(side) orelse return 0;
        const row: *const [128]i16 = &bf[bucket >> 1][@intFromEnum(from)];
        return row[(@as(usize, @intFromEnum(to)) << 1) | (bucket & 1)];
    }

    pub fn butterflyBonus(self: *HistoryTable, side: types.Color, from: square.Square, to: square.Square, depth: u16, bucket: u2) void {
        self.butterflyAdjust(side, from, to, @min(@as(i32, depth) * 250, 2400), bucket);
    }

    pub fn butterflyPenalize(self: *HistoryTable, side: types.Color, from: square.Square, to: square.Square, depth: u16, bucket: u2) void {
        self.butterflyAdjust(side, from, to, -@min(@as(i32, depth) * 200, 1200), bucket);
    }

    fn butterflyAdjust(self: *HistoryTable, side: types.Color, from: square.Square, to: square.Square, delta: i32, bucket: u2) void {
        const tables = self.continuation orelse return;
        const slot = &tables.butterfly[@intFromEnum(side)][bucket >> 1][@intFromEnum(from)][(@as(usize, @intFromEnum(to)) << 1) | (bucket & 1)];
        slot.* = @intCast(applyGravity(@as(i32, slot.*), delta));
    }

    /// Live [from][to] low-ply quiet history plane for `ply < LOW_PLY_MAX`, or
    /// null when continuation/low-ply tables are unallocated. Never copied.
    pub inline fn lowPlyPlane(self: *const HistoryTable, ply: usize) ?*const [64][64]i16 {
        std.debug.assert(ply < LOW_PLY_MAX);
        const tables = self.continuation orelse return null;
        return &tables.low_ply[ply];
    }

    pub inline fn lowPlyScoreFromPlane(plane: *const [64][64]i16, from: square.Square, to: square.Square) i32 {
        const row: *const [64]i16 = &plane[@intFromEnum(from)];
        return row[@intFromEnum(to)];
    }

    pub inline fn lowPlyScore(self: *const HistoryTable, ply: usize, from: square.Square, to: square.Square) i32 {
        if (ply >= LOW_PLY_MAX) return 0;
        const plane = self.lowPlyPlane(ply) orelse return 0;
        return lowPlyScoreFromPlane(plane, from, to);
    }

    pub fn lowPlyBonus(self: *HistoryTable, ply: usize, from: square.Square, to: square.Square, depth: u16) void {
        const delta: i32 = if (basin.ENABLED) basin.historyBonus(depth) else @as(i32, depth) * @as(i32, depth) + 8;
        self.lowPlyAdjust(ply, from, to, delta);
    }

    pub fn lowPlyBonusWithPolicy(self: *HistoryTable, policy: *const basin.Params, ply: usize, from: square.Square, to: square.Square, depth: u16) void {
        self.lowPlyAdjust(ply, from, to, policy.historyBonus(depth));
    }

    pub fn lowPlyPenalize(self: *HistoryTable, ply: usize, from: square.Square, to: square.Square, depth: u16) void {
        const penalty: i32 = if (basin.ENABLED) basin.historyMalus(depth) else @as(i32, depth) * @as(i32, depth) + 8;
        self.lowPlyAdjust(ply, from, to, -penalty);
    }

    pub fn lowPlyPenalizeWithPolicy(self: *HistoryTable, policy: *const basin.Params, ply: usize, from: square.Square, to: square.Square, depth: u16) void {
        self.lowPlyAdjust(ply, from, to, -policy.historyMalus(depth));
    }

    fn lowPlyAdjust(self: *HistoryTable, ply: usize, from: square.Square, to: square.Square, delta: i32) void {
        if (ply >= LOW_PLY_MAX) return;
        const tables = self.continuation orelse return;
        const slot = &tables.low_ply[ply][@intFromEnum(from)][@intFromEnum(to)];
        slot.* = @intCast(applyGravity(@as(i32, slot.*), delta));
    }

    /// Scale-invariant continuation-history score across ply-1 (0.75), ply-2 (0.75),
    /// and ply-4 (0.50) -> total weight 2.00x (matches ContRows.total bit-identically).
    pub fn contTotal(self: *const HistoryTable, cont: *const ContContext, cur_key: u16) i32 {
        const tables = self.continuation orelse return 0;
        const c1: i32 = if (cont.prev[0] != CONT_NONE) tables.cont[0][cont.prev[0]][cur_key] else 0;
        const c2: i32 = if (cont.prev[1] != CONT_NONE) tables.cont[1][cont.prev[1]][cur_key] else 0;
        const c4: i32 = if (cont.prev[2] != CONT_NONE) tables.cont[2][cont.prev[2]][cur_key] else 0;
        return ((c1 + c2) * 3 + c4 * 2) >> 2;
    }

    /// Resolve the node's conthist row base pointers once. Row addresses depend
    /// only on the table base and the node's prev keys — both fixed for the
    /// node — so hoisting this out of the per-move scoring loop is value-
    /// identical to calling contTotal per move (reads still deref the LIVE
    /// table; only the address computation and null/none checks are hoisted).
    pub fn contRows(self: *const HistoryTable, cont: *const ContContext) ContRows {
        var result = ContRows{};
        const tables = self.continuation orelse return result;
        inline for (0..CONT_PLIES) |off| {
            const prev = cont.prev[off];
            if (prev != CONT_NONE) result.rows[off] = &tables.cont[off][prev];
        }
        return result;
    }

    pub fn contBonus(self: *HistoryTable, cont: *const ContContext, cur_key: u16, depth: u16) void {
        self.contAdjust(cont, cur_key, if (basin.ENABLED) basin.historyBonus(depth) else @as(i32, depth) * @as(i32, depth) + 8);
    }

    pub fn contBonusWithPolicy(self: *HistoryTable, policy: *const basin.Params, cont: *const ContContext, cur_key: u16, depth: u16) void {
        self.contAdjust(cont, cur_key, policy.historyBonus(depth));
    }

    pub fn contPenalize(self: *HistoryTable, cont: *const ContContext, cur_key: u16, depth: u16) void {
        self.contAdjust(cont, cur_key, -(if (basin.ENABLED) basin.historyMalus(depth) else @as(i32, depth) * @as(i32, depth) + 8));
    }

    pub fn contPenalizeWithPolicy(self: *HistoryTable, policy: *const basin.Params, cont: *const ContContext, cur_key: u16, depth: u16) void {
        self.contAdjust(cont, cur_key, -policy.historyMalus(depth));
    }

    fn contAdjust(self: *HistoryTable, cont: *const ContContext, cur_key: u16, delta: i32) void {
        const tables = self.continuation orelse return;
        inline for (0..CONT_PLIES) |off| {
            const prev = cont.prev[off];
            if (prev != CONT_NONE) {
                const slot = &tables.cont[off][prev][cur_key];
                slot.* = @intCast(applyGravity(@as(i32, slot.*), delta));
            }
        }
    }

    pub fn snapshot(self: *const HistoryTable) HistoryTableSnapshot {
        var result = HistoryTableSnapshot{};
        for (0..2) |side_index| {
            for (0..6) |piece_index| {
                for (0..2) |from_att| {
                    for (0..128) |to_slot| {
                        const value: i32 = self.quiet[side_index][piece_index][from_att][to_slot];
                        recordHistoryValue(&result, &result.side_piece_stats[side_index][piece_index], value);
                    }
                }
            }
        }
        return result;
    }

    pub fn countermoveSnapshot(self: *const HistoryTable) CountermoveTableSnapshot {
        var result = CountermoveTableSnapshot{
            .total_slots = 2 * 6 * 64,
            .remember_calls = self.countermove_remember_calls,
            .overwrite_same = self.countermove_overwrite_same,
            .overwrite_different = self.countermove_overwrite_different,
        };
        for (0..2) |side_index| {
            for (0..6) |piece_index| {
                for (0..64) |square_index| {
                    if (self.countermove[side_index][piece_index][square_index] != null) {
                        result.occupied_slots += 1;
                        result.side_piece_stats[side_index][piece_index].occupied_entries += 1;
                    }
                }
            }
        }
        result.empty_slots = result.total_slots - result.occupied_slots;
        return result;
    }
};

fn recordHistoryValue(snapshot: *HistoryTableSnapshot, piece_snapshot: *HistoryPieceSnapshot, value: i32) void {
    snapshot.total_entries += 1;
    const abs_value: u32 = @abs(value);
    const abs_i32: i32 = @intCast(abs_value);
    snapshot.abs_sum += abs_value;
    piece_snapshot.abs_sum += abs_value;
    snapshot.max_abs = @max(snapshot.max_abs, abs_i32);
    piece_snapshot.max_abs = @max(piece_snapshot.max_abs, abs_i32);

    if (value > 0) {
        snapshot.positive_entries += 1;
        piece_snapshot.positive_entries += 1;
        snapshot.max_positive = @max(snapshot.max_positive, value);
        piece_snapshot.max_positive = @max(piece_snapshot.max_positive, value);
    } else if (value < 0) {
        snapshot.negative_entries += 1;
        piece_snapshot.negative_entries += 1;
        snapshot.min_negative = @min(snapshot.min_negative, value);
        piece_snapshot.min_negative = @min(piece_snapshot.min_negative, value);
    } else {
        snapshot.zero_entries += 1;
        piece_snapshot.zero_entries += 1;
    }
    snapshot.bucket_counts[historyBucketIndex(value)] += 1;
}

fn historyBucketIndex(value: i32) usize {
    const ten_percent = @divTrunc(HISTORY_LIMIT, 10);
    const half_limit = @divTrunc(HISTORY_LIMIT, 2);
    const saturation_band = @divTrunc(HISTORY_LIMIT * 9, 10);
    if (value <= -saturation_band) return 0;
    if (value <= -half_limit) return 1;
    if (value <= -ten_percent) return 2;
    if (value < 0) return 3;
    if (value == 0) return 4;
    if (value < ten_percent) return 5;
    if (value < half_limit) return 6;
    if (value < saturation_band) return 7;
    return 8;
}

fn adjust(self: *HistoryTable, side: types.Color, moved_piece: piece.PieceType, to: square.Square, delta: i32, bucket: u2) void {
    // Slot pointer instead of value indexing avoids materialising a row copy on stack.
    const slot = &self.quiet[@intFromEnum(side)][@intFromEnum(moved_piece)][bucket >> 1][(@as(usize, @intFromEnum(to)) << 1) | (bucket & 1)];
    const next = applyGravity(@as(i32, slot.*), delta);
    slot.* = @intCast(next);
}

/// Gravity update shared by quiet and continuation history: move toward the
/// signed limit by `delta`, decayed proportionally to the current magnitude so
/// repeated bonuses saturate smoothly rather than pinning at the limit.
fn applyGravity(current: i32, delta: i32) i32 {
    const magnitude = @min(@abs(delta), HISTORY_LIMIT);
    const decay = @divTrunc(current * magnitude, HISTORY_LIMIT);
    return std.math.clamp(current + delta - decay, -HISTORY_LIMIT, HISTORY_LIMIT);
}

test "correction history is inert until allocated, then learns a class deviation" {
    const fen = @import("../core/fen.zig");
    const params = basin.Params{};
    var history = HistoryTable{};
    const pos = try fen.startpos();
    history.updateCorrection(&pos, .{}, 100, 8, &params);
    try std.testing.expectEqual(@as(types.Score, 37), history.correctedEval(&pos, 37, .{}, &params));

    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);
    try std.testing.expectEqual(@as(types.Score, 37), history.correctedEval(&pos, 37, .{}, &params));

    history.updateCorrection(&pos, .{}, 40, 16, &params);
    try std.testing.expect(history.correctedEval(&pos, 37, .{}, &params) > 37);
    // The other side to move has its own tables and means.
    var black = pos;
    black.side_to_move = .black;
    try std.testing.expectEqual(@as(types.Score, 37), history.correctedEval(&black, 37, .{}, &params));
    try std.testing.expectEqual(@as(i32, 0), history.correctionMean(&black));

    history.clear();
    try std.testing.expectEqual(@as(types.Score, 37), history.correctedEval(&pos, 37, .{}, &params));
    try std.testing.expectEqual(@as(i32, 0), history.correctionMean(&pos));
    try std.testing.expect(history.correction != null);
}

test "correction history never applies the mean, only class deviations" {
    const fen = @import("../core/fen.zig");
    const params = basin.Params{};
    var history = HistoryTable{};
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);
    // A uniform residual everywhere is a mean, not a deviation: it fades out.
    const pos = try fen.startpos();
    for (0..4000) |_| history.updateCorrection(&pos, .{}, 40, 16, &params);
    try std.testing.expect(history.correctionMean(&pos) >= 38);
    try std.testing.expect(@abs(history.correctedEval(&pos, 0, .{}, &params)) <= 1);

    // Two pawn structures in one bucket (same pieces otherwise) with residuals
    // +60 and -20: the mean settles near +20 and each structure keeps its
    // deviation, with opposite signs (the shared classes see both and stay small).
    history.clear();
    const a = try fen.parse("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1");
    const b = try fen.parse("4k3/4pppp/8/8/8/8/4PPPP/4K3 w - - 0 1");
    try std.testing.expectEqual(corrBucket(&a), corrBucket(&b));
    for (0..4000) |_| {
        history.updateCorrection(&a, .{}, 60, 16, &params);
        history.updateCorrection(&b, .{}, -20, 16, &params);
    }
    const ca = history.correctedEval(&a, 0, .{}, &params);
    const cb = history.correctedEval(&b, 0, .{}, &params);
    try std.testing.expect(ca > 0 and cb < 0);
    try std.testing.expect(ca - cb >= 10);
    try std.testing.expect(history.correctionMean(&a) >= 18 and history.correctionMean(&a) <= 22);
}

test "correction history caps the target and never reaches the mate band" {
    const fen = @import("../core/fen.zig");
    var params = basin.Params{};
    params.corr_mean_step = 4; // keep the mean slow so the deviation stays visible
    var history = HistoryTable{};
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);
    const pos = try fen.startpos();
    for (0..50) |_| history.updateCorrection(&pos, .{}, 5000, 16, &params);
    // Entries are capped at the target cap; the applied correction scales them by
    // corr_apply_scale / 64, so its bound is the cap times that factor.
    const applied_cap = @divTrunc(params.corr_target_cap * @max(params.corr_apply_scale, 64), 64);
    try std.testing.expect(history.correctedEval(&pos, 0, .{}, &params) <= applied_cap);
    try std.testing.expect(history.correctionMean(&pos) <= params.corr_target_cap);
    const near_mate: types.Score = score_mod.MATE_THRESHOLD - 2;
    try std.testing.expect(history.correctedEval(&pos, near_mate, .{}, &params) < score_mod.MATE_THRESHOLD);
    for (0..200) |_| history.updateCorrection(&pos, .{}, -5000, 16, &params);
    try std.testing.expect(history.correctedEval(&pos, -near_mate, .{}, &params) > -score_mod.MATE_THRESHOLD);
}

test "corrected evaluation stays below the tablebase band" {
    // Review round (S-TB-PLY): the clamp sat at the mate threshold, so a raw
    // evaluation just below the tablebase band plus a correction landed in it.
    const fen = @import("../core/fen.zig");
    var params = basin.Params{};
    params.corr_mean_step = 4; // keep the mean slow so the deviation stays visible
    var history = HistoryTable{};
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);
    const pos = try fen.startpos();
    const limit = score_mod.ORDINARY_SCORE_LIMIT;
    for (0..50) |_| history.updateCorrection(&pos, .{}, 5000, 16, &params);
    const up = history.correctedEval(&pos, 0, .{}, &params);
    try std.testing.expect(up > 0);
    try std.testing.expectEqual(limit, history.correctedEval(&pos, limit - 1, .{}, &params));
    try std.testing.expectEqual(limit, history.correctedEval(&pos, limit, .{}, &params));
    // Below the edge the correction still applies in full.
    try std.testing.expectEqual(limit - 1, history.correctedEval(&pos, limit - up - 1, .{}, &params));
    for (0..200) |_| history.updateCorrection(&pos, .{}, -5000, 16, &params);
    const down = history.correctedEval(&pos, 0, .{}, &params);
    try std.testing.expect(down < 0);
    try std.testing.expectEqual(-limit, history.correctedEval(&pos, -limit + 1, .{}, &params));
    try std.testing.expectEqual(-limit, history.correctedEval(&pos, -limit, .{}, &params));
}

test "continuation correction applies only with its key" {
    const fen = @import("../core/fen.zig");
    const params = basin.Params{};
    var history = HistoryTable{};
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);
    const pos = try fen.startpos();
    const cont = CorrCont{ .k1 = contCurKey(.knight, .f6) };
    // Train the continuation class against a mean that moves slowly.
    var slow = params;
    slow.corr_mean_step = 4;
    for (0..20) |_| history.updateCorrection(&pos, cont, 60, 16, &slow);
    // Later evidence without the key moves only the position classes.
    for (0..40) |_| history.updateCorrection(&pos, .{}, -20, 16, &slow);
    const with_key = history.correctedEval(&pos, 0, cont, &params);
    const without = history.correctedEval(&pos, 0, .{}, &params);
    try std.testing.expect(with_key > without);
}

test "2D continuation-pair correction distinguishes move pairs and fits in one 2MB huge page" {
    const fen = @import("../core/fen.zig");
    try std.testing.expect(@sizeOf(CorrTables) < hugealloc.HUGE_PAGE_BYTES);
    var slow = basin.Params{};
    slow.corr_mean_step = 4;
    var history = HistoryTable{};
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);
    const pos = try fen.startpos();
    const pair_a = CorrCont{ .k1 = contCurKey(.knight, .f6), .k2 = contCurKey(.pawn, .e4) };
    const pair_b = CorrCont{ .k1 = contCurKey(.knight, .f6), .k2 = contCurKey(.pawn, .d4) };
    for (0..30) |_| {
        history.updateCorrection(&pos, pair_a, 160, 16, &slow);
        history.updateCorrection(&pos, pair_b, -160, 16, &slow);
    }
    const ca = history.correctedEval(&pos, 0, pair_a, &slow);
    const cb = history.correctedEval(&pos, 0, pair_b, &slow);
    try std.testing.expect(ca > cb + 20);
}

test "pawn buckets split by total pawn count" {
    const fen = @import("../core/fen.zig");
    try std.testing.expectEqual(@as(usize, 3), corrBucket(&(try fen.startpos())));
    try std.testing.expectEqual(@as(usize, 0), corrBucket(&(try fen.parse("4k3/8/8/8/8/8/8/4K3 w - - 0 1"))));
    try std.testing.expectEqual(@as(usize, 1), corrBucket(&(try fen.parse("4k3/pppp4/8/8/8/8/P7/4K3 w - - 0 1"))));
}

test "history snapshot buckets quiet move scores" {
    var history = HistoryTable{};
    history.bonus(.white, .knight, .f3, 8, 0);
    history.penalize(.black, .bishop, .g4, 10, 0);

    const snap = history.snapshot();
    try std.testing.expectEqual(@as(u16, 3072), snap.total_entries);
    try std.testing.expect(snap.positive_entries > 0);
    try std.testing.expect(snap.negative_entries > 0);
    try std.testing.expect(snap.zero_entries < snap.total_entries);
    try std.testing.expect(snap.max_positive > 0);
    try std.testing.expect(snap.min_negative < 0);
    try std.testing.expect(snap.max_abs > 0);
    try std.testing.expect(snap.side_piece_stats[@intFromEnum(types.Color.white)][@intFromEnum(piece.PieceType.knight)].positive_entries > 0);
    try std.testing.expect(snap.side_piece_stats[@intFromEnum(types.Color.black)][@intFromEnum(piece.PieceType.bishop)].negative_entries > 0);
}

test "history table stores signed piece-to quiet move scores" {
    var history = HistoryTable{};
    history.bonus(.white, .pawn, .e4, 4, 0);
    try std.testing.expect(history.score(.white, .pawn, .e4, 0) > 0);
    try std.testing.expectEqual(@as(i32, 0), history.score(.white, .knight, .e4, 0));
    history.penalize(.white, .pawn, .e4, 8, 0);
    try std.testing.expect(history.score(.white, .pawn, .e4, 0) < 0);
}

test "history gravity updates avoid immediate saturation" {
    var history = HistoryTable{};
    for (0..256) |_| {
        history.bonus(.white, .knight, .f3, 12, 0);
    }
    const saturated = history.score(.white, .knight, .f3, 0);
    try std.testing.expect(saturated > 0);
    try std.testing.expect(saturated <= HISTORY_LIMIT);

    history.penalize(.white, .knight, .f3, 4, 0);
    try std.testing.expect(history.score(.white, .knight, .f3, 0) < saturated);
}

test "continuation history is a no-op until allocated, then bonuses/penalties move the score" {
    var history = HistoryTable{};
    const cur = contCurKey(.knight, .f3);
    var cont = ContContext{ .prev = .{ contKey(.black, .pawn, .e5), CONT_NONE, CONT_NONE } };

    // Disabled (null table): every query is zero and updates do nothing.
    try std.testing.expectEqual(@as(i32, 0), history.contTotal(&cont, cur));
    history.contBonus(&cont, cur, 6);
    try std.testing.expectEqual(@as(i32, 0), history.contTotal(&cont, cur));

    try history.initContinuation(std.testing.allocator);
    defer history.deinitContinuation(std.testing.allocator);

    history.contBonus(&cont, cur, 6);
    const after_bonus = history.contTotal(&cont, cur);
    try std.testing.expect(after_bonus > 0);

    // A different predecessor keys a different slot (still zero).
    var other = ContContext{ .prev = .{ contKey(.black, .knight, .e5), CONT_NONE, CONT_NONE } };
    try std.testing.expectEqual(@as(i32, 0), history.contTotal(&other, cur));

    history.contPenalize(&cont, cur, 6);
    try std.testing.expect(history.contTotal(&cont, cur) < after_bonus);

    history.clear();
    try std.testing.expectEqual(@as(i32, 0), history.contTotal(&cont, cur));
    try std.testing.expect(history.continuation != null); // clear keeps the allocation
}

test "bucketed quiet plane matches direct reads for every key" {
    var history = HistoryTable{};
    var seed: i16 = 0;
    for (0..2) |side_index| {
        const side: types.Color = @enumFromInt(side_index);
        const piece_base: u16 = @as(u16, @intCast(side_index)) * 6;
        const rows = history.quietPlane(side);
        for (0..4) |bucket_index| {
            const bucket: u2 = @intCast(bucket_index);
            for (0..6) |piece_index| {
                const pt: piece.PieceType = @enumFromInt(piece_index);
                const p = piece.Piece.make(side, pt);
                for (0..64) |sq_index| {
                    const sq: square.Square = @enumFromInt(sq_index);
                    seed +%= 37;
                    const to_slot = (sq_index << 1) | (bucket & 1);
                    history.quiet[side_index][piece_index][bucket >> 1][to_slot] = seed;
                    try std.testing.expectEqual(history.score(side, pt, sq, bucket), @as(i32, rows[piece_index][bucket >> 1][to_slot]));
                    try std.testing.expectEqual(contKey(side, pt, sq), contKeyOfPiece(p, sq));
                    try std.testing.expectEqual(contCurKey(pt, sq), contCurKeyFromBase(p, piece_base, sq));
                }
            }
        }
    }
}

test "resolved conthist rows total the same as the direct table read" {
    var history = HistoryTable{};
    try history.initContinuation(std.testing.allocator);
    defer history.deinitContinuation(std.testing.allocator);

    const contexts = [_]ContContext{
        .{ .prev = .{ CONT_NONE, CONT_NONE, CONT_NONE } },
        .{ .prev = .{ contKey(.black, .pawn, .e5), CONT_NONE, CONT_NONE } },
        .{ .prev = .{ CONT_NONE, contKey(.white, .knight, .f3), CONT_NONE } },
        .{ .prev = .{ contKey(.black, .rook, .d8), contKey(.white, .queen, .h5), contKey(.white, .bishop, .c4) } },
    };
    for (contexts) |cont| {
        history.contBonus(&cont, contCurKey(.bishop, .c4), 9);
        history.contPenalize(&cont, contCurKey(.knight, .g5), 7);
    }
    for (contexts) |cont| {
        const rows = history.contRows(&cont);
        var key: u16 = 0;
        while (key < CONT_CUR_KEYS) : (key += 1) {
            try std.testing.expectEqual(history.contTotal(&cont, key), rows.total(key));
        }
    }

    // Disabled table: both plies fall back to the zero stand-in row.
    const empty = HistoryTable{};
    for (contexts) |cont| {
        const rows = empty.contRows(&cont);
        try std.testing.expectEqual(@as(i32, 0), rows.total(contCurKey(.bishop, .c4)));
    }
}

test "defaultCorrectionDeltaConst matches runtime weighted division across all continuation masks" {
    const p = basin.defaults;
    const base_w: i64 = p.corr_weight_pawn + 2 * p.corr_weight_nonpawn + p.corr_weight_minor + p.corr_weight_major;
    const samples = [_]i32{ -50_000_000, -1_234_567, -1000, -1, 0, 1, 1000, 1_234_567, 50_000_000 };
    inline for (.{ false, true }) |has_k1| {
        inline for (.{ false, true }) |has_k2| {
            const ws = base_w +
                (if (has_k1) @as(i64, p.corr_weight_cont1) else 0) +
                (if (has_k2) @as(i64, p.corr_weight_cont2) else 0) +
                (if (has_k1 and has_k2) @as(i64, p.corr_weight_cont1 + p.corr_weight_cont2) else 0);
            for (samples) |weighted| {
                const want = @divTrunc(@as(i64, weighted) * p.corr_apply_scale, ws * CORR_GRAIN * 64);
                try std.testing.expectEqual(want, HistoryTable.defaultCorrectionDeltaConst(weighted, has_k1, has_k2));
            }
        }
    }
}

test "history table stores piece-to countermoves" {
    var history = HistoryTable{};
    const response = move_mod.Move.init(.g8, .f6, .quiet);
    history.rememberCounterMove(.white, .pawn, .e4, response);

    try std.testing.expectEqual(response, history.counterMove(.white, .pawn, .e4).?);
    try std.testing.expect(history.counterMove(.white, .knight, .e4) == null);
    const snap = history.countermoveSnapshot();
    try std.testing.expectEqual(@as(u16, 768), snap.total_slots);
    try std.testing.expectEqual(@as(u16, 1), snap.occupied_slots);
    try std.testing.expectEqual(@as(u16, 767), snap.empty_slots);
    try std.testing.expectEqual(@as(u64, 1), snap.remember_calls);
    try std.testing.expectEqual(@as(u16, 1), snap.side_piece_stats[@intFromEnum(types.Color.white)][@intFromEnum(piece.PieceType.pawn)].occupied_entries);
}

test "quiet history has four fixed threat buckets" {
    const table = HistoryTable{};
    try std.testing.expectEqual(@as(usize, 6144), @sizeOf(@TypeOf(table.quiet)));
}

test "quiet threat bucket bits and updates stay independent" {
    const mv = move_mod.Move.init(.g1, .f3, .quiet);
    const from = @as(u64, 1) << @intFromEnum(mv.from);
    const to = @as(u64, 1) << @intFromEnum(mv.to);
    const maps = [_]u64{ 0, to, from, from | to };
    const policy = basin.Params{};
    for (maps, 0..) |map, i| {
        const bucket: u2 = @intCast(i);
        try std.testing.expectEqual(bucket, quietBucket(map, mv));
        var history = HistoryTable{};
        history.bonus(.white, .knight, mv.to, 4, bucket);
        const bonus = history.score(.white, .knight, mv.to, bucket);
        try std.testing.expectEqual(if (basin.ENABLED) basin.historyBonus(4) else 24, bonus);
        history.penalize(.white, .knight, mv.to, 8, bucket);
        try std.testing.expect(history.score(.white, .knight, mv.to, bucket) < bonus);
        history.bonusWithPolicy(&policy, .white, .knight, mv.to, 4, bucket);
        history.penalizeWithPolicy(&policy, .white, .knight, mv.to, 8, bucket);
        for (0..4) |other| {
            if (other == i) continue;
            try std.testing.expectEqual(@as(i32, 0), history.score(.white, .knight, mv.to, @intCast(other)));
        }
        try std.testing.expectEqual(@as(i32, 0), history.score(.black, .knight, mv.to, bucket));
        try std.testing.expectEqual(@as(i32, 0), history.score(.white, .bishop, mv.to, bucket));
        history.clear();
        try std.testing.expectEqual(@as(u16, 3072), history.snapshot().zero_entries);
    }
}

test "TT square queries agree with map buckets for both sides and every square pair" {
    const fen = @import("../core/fen.zig");
    const cases = [_][]const u8{
        fen.STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/4n3/8/8/8/8/4R3/4K3 w - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    };
    var seen: [4]bool = .{ false, false, false, false };
    for (cases) |text| {
        var pos = try fen.parse(text);
        for ([_]types.Color{ .white, .black }) |side| {
            pos.side_to_move = side;
            const map = attacks.attackedSquares(&pos, side.other());
            for (0..64) |from| {
                for (0..64) |to| {
                    const mv = move_mod.Move.init(@enumFromInt(from), @enumFromInt(to), .quiet);
                    const bucket = ttQuietBucket(&pos, mv);
                    try std.testing.expectEqual(quietBucket(map, mv), bucket);
                    seen[bucket] = true;
                }
            }
        }
    }
    for (seen) |present| try std.testing.expect(present);
}

test "capture history stores independent piece-to-victim entries with gravity and clears" {
    const fen = @import("../core/fen.zig");
    var history = HistoryTable{};

    history.captureBonus(.white, .knight, .e5, .pawn, 4);
    const after_bonus = history.captureScore(.white, .knight, .e5, .pawn);
    try std.testing.expectEqual(captureBonusValue(4), after_bonus);
    try std.testing.expectEqual(@as(i32, 0), history.captureScore(.white, .knight, .e5, .knight));
    try std.testing.expectEqual(@as(i32, 0), history.captureScore(.white, .bishop, .e5, .pawn));
    try std.testing.expectEqual(@as(i32, 0), history.captureScore(.black, .knight, .e5, .pawn));

    history.capturePenalize(.white, .knight, .e5, .pawn, 6);
    try std.testing.expect(history.captureScore(.white, .knight, .e5, .pawn) < after_bonus);

    for (0..256) |_| history.captureBonus(.white, .queen, .f7, .pawn, 12);
    const sat = history.captureScore(.white, .queen, .f7, .pawn);
    try std.testing.expect(sat > 0 and sat <= HISTORY_LIMIT);

    const ep_pos = try fen.parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    try std.testing.expectEqual(piece.PieceType.pawn, capturedPieceType(&ep_pos, move_mod.Move.init(.e5, .d6, .en_passant)));

    history.clear();
    try std.testing.expectEqual(@as(i32, 0), history.captureScore(.white, .queen, .f7, .pawn));
}

test "threat-bucketed butterfly history distinguishes from squares and clears cleanly" {
    var history = HistoryTable{};
    // Inert until allocated.
    history.butterflyBonus(.white, .a1, .e1, 4, 0);
    try std.testing.expectEqual(@as(i32, 0), history.butterflyScore(.white, .a1, .e1, 0));

    try history.initContinuation(std.testing.allocator);
    defer history.deinitContinuation(std.testing.allocator);

    history.butterflyBonus(.white, .a1, .e1, 4, 2);
    const after_bonus = history.butterflyScore(.white, .a1, .e1, 2);
    try std.testing.expect(after_bonus > 0);
    // Different origin square (Rf1-e1), threat bucket, and colour stay independent.
    try std.testing.expectEqual(@as(i32, 0), history.butterflyScore(.white, .f1, .e1, 2));
    try std.testing.expectEqual(@as(i32, 0), history.butterflyScore(.white, .a1, .e1, 0));
    try std.testing.expectEqual(@as(i32, 0), history.butterflyScore(.black, .a1, .e1, 2));

    history.butterflyPenalize(.white, .a1, .e1, 6, 2);
    try std.testing.expect(history.butterflyScore(.white, .a1, .e1, 2) < after_bonus);

    history.clear();
    try std.testing.expectEqual(@as(i32, 0), history.butterflyScore(.white, .a1, .e1, 2));
}

test "correctedEvalQsearch matches correctedEvalKeyed with empty continuation" {
    const fen = @import("../core/fen.zig");
    var history = HistoryTable{};
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);

    const pos = try fen.parse("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    const keys = corrKeys(&pos);
    for ([_]i32{ 120, -180, 400, -400, 0 }) |diff| {
        history.updateCorrectionKeyed(&pos, keys, .{}, diff, 8, &basin.defaults);
        for ([_]types.Score{ -20000, -500, -1, 0, 1, 500, 20000 }) |raw| {
            const expected = history.correctedEvalKeyed(pos.side_to_move, keys, raw, .{}, &basin.defaults);
            const got = history.correctedEvalQsearch(pos.side_to_move, keys, raw, &basin.defaults);
            try std.testing.expectEqual(expected, got);
        }
    }
}

test "ageForNewSearch halves global tables, decays cont by 3/4, and shifts or clears low_ply" {
    const fen = @import("../core/fen.zig");
    var history = HistoryTable{};
    // Safe when continuation and correction are unallocated.
    history.quiet[0][2][0][7] = 2001;
    history.quiet[1][3][1][8] = -1;
    history.capture[0][1][2][3] = -1501;
    history.ageForNewSearch(false);
    try std.testing.expectEqual(@as(i16, 1000), history.quiet[0][2][0][7]);
    try std.testing.expectEqual(@as(i16, 0), history.quiet[1][3][1][8]);
    try std.testing.expectEqual(@as(i16, -750), history.capture[0][1][2][3]);

    try history.initContinuation(std.testing.allocator);
    defer history.deinitContinuation(std.testing.allocator);
    try history.initCorrection(std.testing.allocator);
    defer history.deinitCorrection(std.testing.allocator);

    history.continuation.?.butterfly[0][1][10][40] = -4001;
    history.continuation.?.butterfly[1][1][5][13] = -1;
    const prev1 = contKey(.black, .pawn, .e5);
    const prev2 = contKey(.white, .pawn, .d4);
    const cur = contCurKey(.knight, .f3);
    const cur_neg = contCurKey(.bishop, .c4);
    history.continuation.?.cont[0][prev1][cur] = 4000;
    history.continuation.?.cont[1][prev2][cur] = -4003;
    history.continuation.?.cont[0][prev1][cur_neg] = -3;
    history.continuation.?.cont[1][prev2][cur_neg] = 1;
    // Non-successor (FEN jump / analysis): clears all low_ply slots to zero.
    history.continuation.?.low_ply[0][@intFromEnum(square.Square.e2)][@intFromEnum(square.Square.e4)] = 3500;
    history.continuation.?.low_ply[2][@intFromEnum(square.Square.g1)][@intFromEnum(square.Square.f3)] = 2001;
    history.continuation.?.low_ply[3][@intFromEnum(square.Square.g8)][@intFromEnum(square.Square.f6)] = -2501;

    const pos = try fen.parse("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    history.updateCorrection(&pos, .{}, 180, 8, &basin.defaults);
    const corr_before = history.correctedEval(&pos, 0, .{}, &basin.defaults);
    try std.testing.expect(corr_before != 0);

    history.ageForNewSearch(false);
    try std.testing.expectEqual(@as(i16, 500), history.quiet[0][2][0][7]);
    try std.testing.expectEqual(@as(i16, -375), history.capture[0][1][2][3]);
    try std.testing.expectEqual(@as(i16, -2000), history.continuation.?.butterfly[0][1][10][40]);
    try std.testing.expectEqual(@as(i16, 0), history.continuation.?.butterfly[1][1][5][13]);
    try std.testing.expectEqual(@as(i16, 3000), history.continuation.?.cont[0][prev1][cur]);
    try std.testing.expectEqual(@as(i16, -3002), history.continuation.?.cont[1][prev2][cur]);
    try std.testing.expectEqual(@as(i16, -2), history.continuation.?.cont[0][prev1][cur_neg]);
    try std.testing.expectEqual(@as(i16, 0), history.continuation.?.cont[1][prev2][cur_neg]);
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(0, .e2, .e4));
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(0, .g1, .f3));
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(2, .g1, .f3));
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(3, .g8, .f6));
    try std.testing.expectEqual(corr_before, history.correctedEval(&pos, 0, .{}, &basin.defaults));

    // Successor (exact 2-ply game continuation): shifts ply p+2 -> p halved symmetrically
    // toward zero and clears the top 2 plies.
    history.continuation.?.low_ply[0][@intFromEnum(square.Square.e2)][@intFromEnum(square.Square.e4)] = 9999;
    history.continuation.?.low_ply[2][@intFromEnum(square.Square.g1)][@intFromEnum(square.Square.f3)] = 2001;
    history.continuation.?.low_ply[3][@intFromEnum(square.Square.g8)][@intFromEnum(square.Square.f6)] = -2501;
    history.continuation.?.low_ply[3][@intFromEnum(square.Square.a7)][@intFromEnum(square.Square.a6)] = -1;
    if (LOW_PLY_MAX >= 6) {
        history.continuation.?.low_ply[4][@intFromEnum(square.Square.d2)][@intFromEnum(square.Square.d4)] = 1601;
        history.continuation.?.low_ply[5][@intFromEnum(square.Square.d7)][@intFromEnum(square.Square.d5)] = -1601;
    }
    history.ageForNewSearch(true);
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(0, .e2, .e4));
    try std.testing.expectEqual(@as(i32, 1000), history.lowPlyScore(0, .g1, .f3));
    try std.testing.expectEqual(@as(i32, -1250), history.lowPlyScore(1, .g8, .f6));
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(1, .a7, .a6));
    if (LOW_PLY_MAX >= 6) {
        try std.testing.expectEqual(@as(i32, 800), history.lowPlyScore(2, .d2, .d4));
        try std.testing.expectEqual(@as(i32, -800), history.lowPlyScore(3, .d7, .d5));
        try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(4, .d2, .d4));
        try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(5, .d7, .d5));
    } else {
        try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(2, .g1, .f3));
        try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(3, .g8, .f6));
    }
}

test "low-ply quiet history tracks ply 0..3 independently and ignores ply >= 4" {
    var history = HistoryTable{};
    // Safe no-op before allocation.
    history.lowPlyBonus(0, .e2, .e4, 6);
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(0, .e2, .e4));

    try history.initContinuation(std.testing.allocator);
    defer history.deinitContinuation(std.testing.allocator);

    history.lowPlyBonus(1, .g1, .f3, 6);
    const after_bonus = history.lowPlyScore(1, .g1, .f3);
    try std.testing.expect(after_bonus > 0);
    // Distinct plies stay independent and ply >= LOW_PLY_MAX is a no-op.
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(2, .g1, .f3));
    history.lowPlyBonus(LOW_PLY_MAX, .g1, .f3, 6);
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(LOW_PLY_MAX, .g1, .f3));

    history.lowPlyPenalize(1, .g1, .f3, 6);
    try std.testing.expect(history.lowPlyScore(1, .g1, .f3) < after_bonus);

    history.clear();
    try std.testing.expectEqual(@as(i32, 0), history.lowPlyScore(1, .g1, .f3));
}
