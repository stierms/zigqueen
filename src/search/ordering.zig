const std = @import("std");
const builtin = @import("builtin");
const piece_values = @import("../core/piece_values.zig");
const move_mod = @import("../core/move.zig");
const piece = @import("../core/piece.zig");
const position = @import("../core/position.zig");
const types = @import("../core/types.zig");
const basin = @import("basin.zig");
const history_mod = @import("history.zig");
const see = @import("see.zig");

pub const Killers = struct {
    a: ?move_mod.Move = null,
    b: ?move_mod.Move = null,
};

const COUNTERMOVE_SCORE: i32 = 246_000;
const LOSING_CAPTURE_TIER: i32 = 200_000;

/// Killers and the countermove as bonuses in one quiet score (basin.Params
/// order_*). `.{}` keeps them as fixed tiers.
pub const QuietBonuses = struct {
    unified: bool = false,
    killer_a: i32 = 0,
    killer_b: i32 = 0,
    counter: i32 = 0,
    /// The losing captures' level on the quiet scale.
    losing_capture_base: i32 = 0,

    pub inline fn init(params: *const basin.Params) QuietBonuses {
        if (params.order_unified == 0) return .{};
        return .{ .unified = true, .killer_a = params.order_killer_a_bonus, .killer_b = params.order_killer_b_bonus, .counter = params.order_counter_bonus, .losing_capture_base = params.order_losing_capture_base };
    }
};

/// Outside the u16 move-pattern range: compares equal to no real move, so a
/// null tt/killer/countermove needs no per-move tag test.
const NO_MOVE_SENTINEL: u32 = 1 << 16;

pub const MovePicker = struct {
    list: *move_mod.MoveList,
    scores: *[move_mod.MAX_MOVES]i32,
    capture_see_scores: ?*[move_mod.MAX_MOVES]i32,

    pub inline fn init(
        list: *move_mod.MoveList,
        scores: *[move_mod.MAX_MOVES]i32,
        capture_see_scores: ?*[move_mod.MAX_MOVES]i32,
    ) MovePicker {
        return .{
            .list = list,
            .scores = scores,
            .capture_see_scores = capture_see_scores,
        };
    }

    pub inline fn next(self: *MovePicker, start_index: usize) move_mod.Move {
        return pickNext(self.list, self.scores, self.capture_see_scores, start_index);
    }

    pub inline fn captureSee(self: *const MovePicker, index: usize) i32 {
        const see_scores = self.capture_see_scores orelse return 0;
        return see_scores[index];
    }
};

/// Scores every listed move for the move picker. Returns whether the
/// countermove is one of the listed moves: in a node's legal list, whether it
/// is legal there (read by negamax's forward quiet futility exemption).
pub fn scoreMoves(
    pos: *const position.Position,
    list: *const move_mod.MoveList,
    tt_move: ?move_mod.Move,
    killers: Killers,
    countermove: ?move_mod.Move,
    history: *const history_mod.HistoryTable,
    cont: *const history_mod.ContContext,
    attacked: u64,
    bonuses: QuietBonuses,
    noalias scores: *[move_mod.MAX_MOVES]i32,
    noalias capture_see_scores: ?*[move_mod.MAX_MOVES]i32,
) align(64) bool { // align(64): pins hot entry placement (layout stability, not call speed)
    // Hoist the conthist context resolution out of the per-move loop: the
    // compiler cannot prove the scores[] stores don't alias *cont/*history, so
    // calling contTotal per move reloaded the table pointer, both prev keys,
    // and redid the row address chain for every scored move. Row addresses are
    // fixed for the node; per-move reads still see the live table values.
    const cont_rows = history.contRows(cont);
    // Further loop-invariant hoists (annotate-driven, v5.5.0 endgame profile —
    // scoreMoves was 10.9% of cycles, almost all in the quiet path):
    // - tt/killer/countermove candidates as raw u16 move patterns with an
    //   out-of-u16 sentinel: one register compare per move instead of an
    //   optional-tag reload + compare (the by-ref optionals were re-read every
    //   iteration for the same aliasing reason as above; `scores` is now also
    //   declared noalias so the stores can't pin those reloads).
    // - the moving side: every move in the list is by pos.side_to_move, so the
    //   side half of the quiet-history row address and of the cont key is
    //   node-invariant — this drops the per-move mailbox color-table lookup
    //   and the per-move side*6 cmove chain in contKey.
    // All hoists are value-identical: scores come out bit-identical, so the
    // swap-based picker's ordering (ties included) is unchanged.
    const tt_raw: u32 = if (tt_move) |m| @as(u16, @bitCast(m)) else NO_MOVE_SENTINEL;
    const killer_a_raw: u32 = if (killers.a) |m| @as(u16, @bitCast(m)) else NO_MOVE_SENTINEL;
    const killer_b_raw: u32 = if (killers.b) |m| @as(u16, @bitCast(m)) else NO_MOVE_SENTINEL;
    const counter_raw: u32 = if (countermove) |m| @as(u16, @bitCast(m)) else NO_MOVE_SENTINEL;
    const stm = pos.side_to_move;
    const quiet_rows = history.quietPlane(stm);
    const capture_plane = history.capturePlane(stm);
    const butterfly_rows = history.butterflyPlane(stm);
    const pawn_rows = history.pawnHistoryPlane(stm, pos.sub_keys[0]);
    // Hot fast path (all normal search nodes): unified ordering with butterfly
    // plane and capture SEE output array present. Keep the other combinations
    // out-of-line so `scoreMoves` stays single-copy and I-cache compact.
    if (bonuses.unified and butterfly_rows != null and capture_see_scores != null) {
        return scoreMovesLoop(true, true, true, pos, list, tt_raw, killer_a_raw, killer_b_raw, counter_raw, stm, quiet_rows, capture_plane, butterfly_rows.?, &cont_rows, pawn_rows, attacked, bonuses, scores, capture_see_scores.?);
    }
    return scoreMovesSlow(pos, list, tt_raw, killer_a_raw, killer_b_raw, counter_raw, stm, quiet_rows, capture_plane, butterfly_rows, &cont_rows, pawn_rows, attacked, bonuses, scores, capture_see_scores);
}

noinline fn scoreMovesSlow(
    pos: *const position.Position,
    list: *const move_mod.MoveList,
    tt_raw: u32,
    killer_a_raw: u32,
    killer_b_raw: u32,
    counter_raw: u32,
    stm: types.Color,
    quiet_rows: *const [6][2][128]i16,
    capture_plane: *const [6][64][6]i16,
    butterfly_rows: ?*const [2][64][128]i16,
    cont_rows: *const history_mod.ContRows,
    pawn_rows: *const [6][64]i16,
    attacked: u64,
    bonuses: QuietBonuses,
    noalias scores: *[move_mod.MAX_MOVES]i32,
    noalias capture_see_scores: ?*[move_mod.MAX_MOVES]i32,
) bool {
    @branchHint(.cold);
    var see_pins: ?see.Pins = null;
    const piece_base: u16 = @as(u16, @intFromEnum(stm)) * 6;
    var counter_hits: u32 = 0;
    if (bonuses.unified) {
        for (list.slice(), 0..) |mv, idx| {
            const scored = scoreMove(true, pos, mv, tt_raw, killer_a_raw, killer_b_raw, counter_raw, stm, piece_base, quiet_rows, capture_plane, butterfly_rows, cont_rows, pawn_rows, attacked, bonuses, &see_pins);
            scores[idx] = scored.score;
            if (capture_see_scores) |see_scores| see_scores[idx] = scored.capture_see;
            counter_hits |= @intFromBool(@as(u32, @as(u16, @bitCast(mv))) == counter_raw);
        }
    } else {
        for (list.slice(), 0..) |mv, idx| {
            const scored = scoreMove(false, pos, mv, tt_raw, killer_a_raw, killer_b_raw, counter_raw, stm, piece_base, quiet_rows, capture_plane, butterfly_rows, cont_rows, pawn_rows, attacked, bonuses, &see_pins);
            scores[idx] = scored.score;
            if (capture_see_scores) |see_scores| see_scores[idx] = scored.capture_see;
            counter_hits |= @intFromBool(@as(u32, @as(u16, @bitCast(mv))) == counter_raw);
        }
    }
    return counter_hits != 0;
}

/// Prefetch the first half (`pt = 0..2`: pawns, knights, bishops — or all
/// present piece types in minorless endgames) of `pawn_rows` and `cont_rows`
/// right before move generation (~200-300 ns before `scoreMoves` starts).
/// Strictly `@prefetch` hints; no value changes.
pub noinline fn prefetchScoreHistoryPreMovegen(
    pos: *const position.Position,
    cont_rows: *const history_mod.ContRows,
    pawn_rows: *const [6][64]i16,
) void {
    const row_bb = pos.pieceRow(pos.side_to_move);
    prefetchHistoryPieceTypes(row_bb, cont_rows, pawn_rows, 0, 3);
    if ((row_bb[1] | row_bb[2]) == 0) {
        prefetchHistoryPieceTypes(row_bb, cont_rows, pawn_rows, 3, 6);
    }
}

inline fn prefetchHistoryPieceTypes(
    row_bb: *const [6]u64,
    cont_rows: *const history_mod.ContRows,
    pawn_rows: *const [6][64]i16,
    comptime pt_lo: usize,
    comptime pt_hi: usize,
) void {
    const r0 = cont_rows.rows[0];
    const r1 = cont_rows.rows[1];
    const r2 = cont_rows.rows[2];
    inline for (pt_lo..pt_hi) |pt| {
        if (row_bb[pt] != 0) {
            const off = pt * 64;
            @prefetch(&pawn_rows[pt][0], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&pawn_rows[pt][32], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&r0[off], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&r0[off + 32], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&r1[off], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&r1[off + 32], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&r2[off], .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(&r2[off + 32], .{ .rw = .read, .locality = 3, .cache = .data });
        }
    }
}

inline fn scoreMovesLoop(
    comptime unified: bool,
    comptime has_bf: bool,
    comptime has_see: bool,
    pos: *const position.Position,
    list: *const move_mod.MoveList,
    tt_raw: u32,
    killer_a_raw: u32,
    killer_b_raw: u32,
    counter_raw: u32,
    stm: types.Color,
    quiet_rows: *const [6][2][128]i16,
    capture_plane: *const [6][64][6]i16,
    butterfly_rows: if (has_bf) *const [2][64][128]i16 else void,
    cont_rows: *const history_mod.ContRows,
    pawn_rows: *const [6][64]i16,
    attacked: u64,
    bonuses: QuietBonuses,
    noalias scores: *[move_mod.MAX_MOVES]i32,
    noalias capture_see_scores: if (has_see) *[move_mod.MAX_MOVES]i32 else void,
) bool {
    var see_pins: ?see.Pins = null;
    const bf_opt: ?*const [2][64][128]i16 = if (comptime has_bf) butterfly_rows else null;
    const piece_base: u16 = @as(u16, @intFromEnum(stm)) * 6;
    const moves_slice = list.slice();
    if (comptime has_bf) {
        // Warm the remaining piece types (`pt = 3..5`: rooks, queens, king)
        // while pawns/knights/bishops are scored.
        const row_bb = pos.pieceRow(stm);
        if ((row_bb[1] | row_bb[2]) != 0) {
            prefetchHistoryPieceTypes(row_bb, cont_rows, pawn_rows, 3, 6);
        }
    }
    // Whether the countermove is one of the listed (legal) moves: one
    // compare per move beside the scoring's own (no legality query).
    var counter_hits: u32 = 0;
    for (moves_slice, 0..) |mv, idx| {
        const scored = scoreMove(unified, pos, mv, tt_raw, killer_a_raw, killer_b_raw, counter_raw, stm, piece_base, quiet_rows, capture_plane, bf_opt, cont_rows, pawn_rows, attacked, bonuses, &see_pins);
        scores[idx] = scored.score;
        if (comptime has_see) capture_see_scores[idx] = scored.capture_see;
        counter_hits |= @intFromBool(@as(u32, @as(u16, @bitCast(mv))) == counter_raw);
    }
    return counter_hits != 0;
}

pub fn scoreTacticalMoves(
    pos: *const position.Position,
    list: *const move_mod.MoveList,
    tt_move: ?move_mod.Move,
    history: *const history_mod.HistoryTable,
    noalias scores: *[move_mod.MAX_MOVES]i32,
    noalias capture_see_scores: *[move_mod.MAX_MOVES]i32,
) void {
    const tt_raw: u32 = if (tt_move) |m| @as(u16, @bitCast(m)) else NO_MOVE_SENTINEL;
    const capture_plane = history.capturePlane(pos.side_to_move);
    var see_pins: ?see.Pins = null;
    for (list.slice(), 0..) |mv, idx| {
        if (@as(u16, @bitCast(mv)) == tt_raw) {
            scores[idx] = 1_000_000;
            capture_see_scores[idx] = 0;
            continue;
        }

        const flag = @intFromEnum(mv.flag);
        if (flag >= @intFromEnum(move_mod.MoveFlag.promo_knight)) {
            scores[idx] = 900_000 + piece_values.value(mv.promotionPieceType().?);
            capture_see_scores[idx] = 0;
            continue;
        }

        const moving_piece = pos.pieceAt(mv.from);
        const moving_type = moving_piece.pieceType();
        const captured_type = history_mod.capturedPieceType(pos, mv);
        const tactical_score = 16 * piece_values.value(captured_type) - piece_values.value(moving_type);
        const see_score = see.captureScoreWith(pos, mv, see.lazyPins(&see_pins, pos));
        capture_see_scores[idx] = see_score;
        const capt_hist = history_mod.HistoryTable.captureScoreFromPlane(capture_plane, moving_type, mv.to, captured_type);
        scores[idx] = if (see_score >= 0)
            500_000 + tactical_score + @min(see_score, 1024) + @divTrunc(capt_hist, 2)
        else
            200_000 + see_score + @divTrunc(capt_hist, 2);
    }
}

/// True at comptime when the target supports 512-bit AVX-512BW vectors via LLVM
/// (`x86_64_v4` and native Zen5; false on `x86_64_v3`).
const has_avx512bw_512 = blk: {
    if (builtin.cpu.arch != .x86_64 or builtin.zig_backend != .stage2_llvm) break :blk false;
    break :blk std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bw) and
        std.Target.x86.featureSetHas(builtin.cpu.features, .evex512);
};

/// SIMD width of the branch-free move picker (`W = 16` ZMM on AVX-512, `W = 8` YMM elsewhere).
const PICK_W: usize = if (has_avx512bw_512) 16 else 8;

fn laneIndices(comptime T: type, comptime W: usize) @Vector(W, T) {
    var out: [W]T = undefined;
    inline for (0..W) |i| out[i] = @intCast(i);
    return out;
}

/// Index of the highest score in `scores[start..count)`, ties broken by the
/// LOWEST index — bit-identical to the scalar scan it replaces (which only
/// updates on `>`, so the first maximum wins and stays).
///
/// This scan is the hottest single block in negamax (17.4% of its cycles in the
/// r7 profile = 5.2% of all cycles): the picker runs once per searched move over
/// a ~30-move list, and LLVM's 8-way-unrolled compare chain pays a
/// data-dependent branch per element. The vector form is branch-free — one
/// max/select per W lanes plus one horizontal reduction — and touches exactly
/// the same scores in the same order.
///
/// Identity argument. Lane `j` sees the sub-sequence `start + j, start + j + W,
/// ...` in increasing order and, seeded with `(scores[start], start)`, keeps the
/// first element that strictly exceeds its running max. So `vbest[j]` is the max
/// over lane `j` and `scores[start]`, and their overall max is exactly the
/// scalar `M`. Every lane holding `M` holds the first index in that lane at
/// which `M` occurs (or `start`, when no lane element beats `scores[start]` —
/// which can only happen when `scores[start] == M`), so the minimum index among
/// those lanes is `min{ i : scores[i] == M }`, the scalar answer.
inline fn bestScoredIndex(scores: *const [move_mod.MAX_MOVES]i32, start: usize, count: usize) usize {
    return bestScoredIndexWith(PICK_W, scores, start, count);
}

inline fn bestScoredIndexWith(comptime W: usize, scores: *const [move_mod.MAX_MOVES]i32, start: usize, count: usize) usize {
    const V = @Vector(W, i32);
    const LANE: V = comptime laneIndices(i32, W);
    std.debug.assert(start < count and count <= move_mod.MAX_MOVES);

    // Lists of at most W moves (most of qsearch's, and up to 16 moves on
    // AVX-512) take one masked chunk: no scalar loop with a data-dependent
    // branch per element and a variable exit.
    if (count <= W) return bestScoredIndexSmallWith(W, scores, start, count);

    // Every list of more than W moves takes the vector path to the end: the
    // last partial chunk is the overlapping chunk [count - W, count) with the
    // lanes below `index` (already scanned, or before `start`) masked off, so
    // no scalar remainder loop and none of its per-element data-dependent
    // branches remain. Each lane still meets its indices in increasing order
    // (the overlapping chunk's live lanes lie above everything scanned
    // before), which is all the identity argument above needs.
    var index = start;
    var vbest: V = @splat(scores[start]);
    // Lane `j`'s running best index is `vbase[j] + j`: a lane that takes a
    // chunk element records only the chunk's base index, so the loop keeps no
    // lane-offset vector live (one vector register fewer where negamax inlines
    // an unrolled copy; on Windows x64 a seventh one is callee-saved xmm6).
    // The seed `start - j` makes seed lanes read `start`.
    var vbase: V = @as(V, @splat(@as(i32, @intCast(start)))) - LANE;
    while (index + W <= count) : (index += W) {
        const chunk: V = scores[index..][0..W].*;
        const better = chunk > vbest;
        vbest = @select(i32, better, chunk, vbest);
        vbase = @select(i32, better, @as(V, @splat(@as(i32, @intCast(index)))), vbase);
    }
    if (index < count) {
        const tail_base = count - W;
        const chunk: V = scores[tail_base..][0..W].*;
        const tail_index: V = @as(V, @splat(@as(i32, @intCast(tail_base)))) + LANE;
        const live = tail_index >= @as(V, @splat(@as(i32, @intCast(index))));
        const better = @select(bool, live, chunk > vbest, @as(@Vector(W, bool), @splat(false)));
        vbest = @select(i32, better, chunk, vbest);
        vbase = @select(i32, better, @as(V, @splat(@as(i32, @intCast(tail_base)))), vbase);
    }
    const best_score = @reduce(.Max, vbest);
    const at_best = vbest == @as(V, @splat(best_score));
    // Lane indices are >= 0, so an unsigned min over them is the signed min;
    // the all-ones filler for non-maximum lanes exceeds every index.
    // (A maxInt(i32) filler is a constant-pool broadcast LLVM hoisted and
    // spilled to a 32-byte stack slot, which forced a realigned frame in every
    // function the picker is inlined into; all-ones is a register idiom.)
    const U = @Vector(W, u32);
    const vindex: U = @bitCast(vbase + LANE);
    const candidates = @select(u32, at_best, vindex, @as(U, @splat(std.math.maxInt(u32))));
    return @reduce(.Min, candidates);
}

/// `bestScoredIndex` for `start < count <= W`: the first chunk of `scores`,
/// the lanes outside `[start, count)` masked off before they are compared
/// (slots past `count` hold no score; only their masked-off lanes read them).
/// Lane `j` is index `j`, so `@ctz` of the maximum-match mask is the lowest
/// index achieving the maximum: bit-identical to the scalar scan.
inline fn bestScoredIndexSmallWith(comptime W: usize, scores: *const [move_mod.MAX_MOVES]i32, start: usize, count: usize) usize {
    const V = @Vector(W, i32);
    const U = @Vector(W, u32);
    const MaskInt = std.meta.Int(.unsigned, W);
    const LANE: U = comptime laneIndices(u32, W);
    std.debug.assert(start < count and count <= W);

    // start <= lane < count, as one unsigned compare.
    const live = (LANE -% @as(U, @splat(@intCast(start)))) < @as(U, @splat(@intCast(count - start)));
    const chunk: V = scores[0..W].*;
    const values = @select(i32, live, chunk, @as(V, @splat(std.math.minInt(i32))));
    const best_score = @reduce(.Max, values);
    const at_best = @select(bool, live, values == @as(V, @splat(best_score)), @as(@Vector(W, bool), @splat(false)));
    if (comptime W == 16 and has_avx512bw_512) {
        const mask: MaskInt = @bitCast(at_best);
        std.debug.assert(mask != 0);
        return @ctz(mask);
    }
    return @reduce(.Min, @select(u32, at_best, LANE, @as(U, @splat(std.math.maxInt(u32)))));
}

pub fn pickNext(
    list: *move_mod.MoveList,
    scores: *[move_mod.MAX_MOVES]i32,
    capture_see_scores: ?*[move_mod.MAX_MOVES]i32,
    start_index: usize,
) move_mod.Move {
    if (start_index + 1 >= list.count) return list.moves[start_index];

    const best_index = bestScoredIndex(scores, start_index, list.count);

    // Unconditional swap (a self-swap when the best is already in place): the
    // in-place test was a data-dependent branch on every pick.
    const best_move = list.moves[best_index];
    list.moves[best_index] = list.moves[start_index];
    list.moves[start_index] = best_move;

    const best_score_value = scores[best_index];
    scores[best_index] = scores[start_index];
    scores[start_index] = best_score_value;

    if (capture_see_scores) |see_scores| {
        const best_see_score = see_scores[best_index];
        see_scores[best_index] = see_scores[start_index];
        see_scores[start_index] = best_see_score;
    }

    return best_move;
}

const ScoredMove = struct {
    score: i32,
    capture_see: i32 = 0,
};

inline fn scoreMove(
    comptime unified: bool,
    pos: *const position.Position,
    mv: move_mod.Move,
    tt_raw: u32,
    killer_a_raw: u32,
    killer_b_raw: u32,
    counter_raw: u32,
    stm: types.Color,
    piece_base: u16,
    quiet_rows: *const [6][2][128]i16,
    capture_plane: *const [6][64][6]i16,
    butterfly_rows: ?*const [2][64][128]i16,
    cont_rows: *const history_mod.ContRows,
    pawn_rows: *const [6][64]i16,
    attacked: u64,
    bonuses: QuietBonuses,
    see_pins: *?see.Pins,
) ScoredMove {
    // Move equality on the packed(u16) Move is bit equality, so the raw-vs-raw
    // compares below are identical to the previous `?Move` unwrap + `==`.
    const mv_raw: u32 = @as(u16, @bitCast(mv));
    if (mv_raw == tt_raw) return .{ .score = 1_000_000 };

    const flag = @intFromEnum(mv.flag);
    if (flag >= @intFromEnum(move_mod.MoveFlag.promo_knight)) {
        return .{ .score = 900_000 + piece_values.value(mv.promotionPieceType().?) };
    }

    const is_capture = flag == @intFromEnum(move_mod.MoveFlag.capture) or flag == @intFromEnum(move_mod.MoveFlag.en_passant);
    if (is_capture) {
        const moving_piece = pos.pieceAt(mv.from);
        const moving_type = moving_piece.pieceType();
        const captured_type = history_mod.capturedPieceType(pos, mv);
        const tactical_score = 16 * piece_values.value(captured_type) - piece_values.value(moving_type);
        const see_score = see.captureScoreWith(pos, mv, see.lazyPins(see_pins, pos));
        const capt_hist = history_mod.HistoryTable.captureScoreFromPlane(capture_plane, moving_type, mv.to, captured_type);
        const good_threshold = -@divTrunc(capt_hist, 128);
        if (see_score >= good_threshold) {
            return .{ .score = 500_000 + tactical_score + @min(see_score, 1024) + @divTrunc(capt_hist, 2), .capture_see = see_score };
        }
        const losing_base: i32 = if (comptime unified) bonuses.losing_capture_base else LOSING_CAPTURE_TIER;
        return .{ .score = losing_base + see_score + capt_hist, .capture_see = see_score };
    }

    if (comptime unified) {
        // One score: 50/50 piece-to + from-to butterfly + conthist, plus killer/countermove bonuses.
        const moving_piece = pos.pieceAt(mv.from);
        const pt: usize = @as(u16, @intFromEnum(moving_piece)) - piece_base;
        const bucket = history_mod.quietBucket(attacked, mv);
        const quiet_row: *const [128]i16 = &quiet_rows[pt][bucket >> 1];
        const main_base = history_mod.HistoryTable.combinedQuietScore(quiet_row[(@as(usize, @intFromEnum(mv.to)) << 1) | (bucket & 1)], butterfly_rows, mv.from, mv.to, bucket);
        const main_score = history_mod.HistoryTable.blendMainWithPawn(main_base, pawn_rows, pt, mv.to);
        var score: i32 = main_score + cont_rows.total(@as(u16, @intCast(pt)) * 64 + @intFromEnum(mv.to));
        if (mv_raw == killer_a_raw) score += bonuses.killer_a;
        if (mv_raw == killer_b_raw) score += bonuses.killer_b;
        if (mv_raw == counter_raw) score += bonuses.counter;
        return .{ .score = score };
    }

    if (mv_raw == killer_a_raw) return .{ .score = 250_000 };
    if (mv_raw == killer_b_raw) return .{ .score = 249_000 };

    // Quiet rows are resolved for the moving side and indexed by its threat bucket.
    const moving_piece = pos.pieceAt(mv.from);
    std.debug.assert(moving_piece.color().? == stm);
    const pt: usize = @as(u16, @intFromEnum(moving_piece)) - piece_base;
    const bucket = history_mod.quietBucket(attacked, mv);
    const quiet_row: *const [128]i16 = &quiet_rows[pt][bucket >> 1];
    const history_base = history_mod.HistoryTable.combinedQuietScore(quiet_row[(@as(usize, @intFromEnum(mv.to)) << 1) | (bucket & 1)], butterfly_rows, mv.from, mv.to, bucket);
    const history_score = history_mod.HistoryTable.blendMainWithPawn(history_base, pawn_rows, pt, mv.to);
    if (mv_raw == counter_raw) return .{ .score = COUNTERMOVE_SCORE + @divTrunc(@max(history_score, 0), 4) };
    // Plain quiet: combined main history + continuation history. The combined
    // magnitude stays well under the bad-capture floor, so quiets keep their tier.
    const cont_score = cont_rows.total(@as(u16, @intCast(pt)) * 64 + @intFromEnum(mv.to));
    return .{ .score = history_score + cont_score };
}

test "vector best-score scan matches the scalar first-maximum scan" {
    // Differential test against the scalar reference the vector scan replaced,
    // over lengths that exercise every lane/tail split and score distributions
    // dense in ties (the only case where the two could disagree).
    const reference = struct {
        fn scan(scores: *const [move_mod.MAX_MOVES]i32, start: usize, count: usize) usize {
            var best_index = start;
            var best_score = scores[start];
            var i = start + 1;
            while (i < count) : (i += 1) {
                if (scores[i] > best_score) {
                    best_score = scores[i];
                    best_index = i;
                }
            }
            return best_index;
        }
    }.scan;

    var prng = std.Random.DefaultPrng.init(0x5eed_1234);
    const rand = prng.random();
    var scores: [move_mod.MAX_MOVES]i32 = [_]i32{0} ** move_mod.MAX_MOVES;
    // Exhaustively test every count in 1..64 and every start in 0..count across
    // tie-dense, extreme (minInt/maxInt), and random distributions for both W=8
    // and W=16 (plus the active target's PICK_W).
    for (1..65) |count| {
        // Extreme all-minInt case with garbage outside [0..count) (verifies
        // masked-off lanes never leak into best_score or at_best).
        @memset(&scores, std.math.maxInt(i32));
        for (0..count) |i| scores[i] = std.math.minInt(i32);
        for (0..count) |start| {
            const expected = reference(&scores, start, count);
            try std.testing.expectEqual(expected, bestScoredIndex(&scores, start, count));
            try std.testing.expectEqual(expected, bestScoredIndexWith(8, &scores, start, count));
            try std.testing.expectEqual(expected, bestScoredIndexWith(16, &scores, start, count));
        }

        // Dense-tie random values with high garbage past `count`.
        for (0..count) |i| scores[i] = rand.intRangeAtMost(i32, -2, 2);
        for (count..move_mod.MAX_MOVES) |i| scores[i] = 1_000_000;
        for (0..count) |start| {
            const expected = reference(&scores, start, count);
            try std.testing.expectEqual(expected, bestScoredIndex(&scores, start, count));
            try std.testing.expectEqual(expected, bestScoredIndexWith(8, &scores, start, count));
            try std.testing.expectEqual(expected, bestScoredIndexWith(16, &scores, start, count));
        }
    }
    for (0..400) |trial| {
        // Narrow ranges force ties; wide ones cover the ordinary case.
        const span: i32 = switch (trial % 4) {
            0 => 1, // all equal
            1 => 3,
            2 => 64,
            else => 1_000_000,
        };
        for (&scores) |*slot| slot.* = rand.intRangeAtMost(i32, -span, span);
        const count = rand.intRangeAtMost(usize, 1, move_mod.MAX_MOVES);
        for (0..count) |start| {
            const expected = reference(&scores, start, count);
            try std.testing.expectEqual(expected, bestScoredIndex(&scores, start, count));
            try std.testing.expectEqual(expected, bestScoredIndexWith(8, &scores, start, count));
            try std.testing.expectEqual(expected, bestScoredIndexWith(16, &scores, start, count));
        }
    }
}

test "tt move outranks other ordering terms" {
    const fen = @import("../core/fen.zig");

    const pos = try fen.startpos();
    var moves = move_mod.MoveList.init();
    moves.add(move_mod.Move.init(.a2, .a3, .quiet));
    moves.add(move_mod.Move.init(.e2, .e4, .double_push));

    var scores: [move_mod.MAX_MOVES]i32 = [_]i32{0} ** move_mod.MAX_MOVES;
    const history = history_mod.HistoryTable{};
    const cont = history_mod.ContContext{};
    _ = scoreMoves(&pos, &moves, move_mod.Move.init(.e2, .e4, .double_push), .{}, null, &history, &cont, 0, .{}, &scores, null);

    const first = pickNext(&moves, &scores, null, 0);
    try std.testing.expectEqual(move_mod.Move.init(.e2, .e4, .double_push), first);
}

test "killer quiet outranks quiet history ordering" {
    const fen = @import("../core/fen.zig");

    const pos = try fen.startpos();
    var moves = move_mod.MoveList.init();
    moves.add(move_mod.Move.init(.a2, .a3, .quiet));
    moves.add(move_mod.Move.init(.h2, .h3, .quiet));

    var history = history_mod.HistoryTable{};
    history.bonus(.white, .pawn, .a3, 4, 0);

    var scores: [move_mod.MAX_MOVES]i32 = [_]i32{0} ** move_mod.MAX_MOVES;
    const cont = history_mod.ContContext{};
    _ = scoreMoves(&pos, &moves, null, .{ .a = move_mod.Move.init(.h2, .h3, .quiet) }, null, &history, &cont, 0, .{}, &scores, null);

    const first = pickNext(&moves, &scores, null, 0);
    try std.testing.expectEqual(move_mod.Move.init(.h2, .h3, .quiet), first);
}

test "scoreMoves reports whether the countermove is one of the listed moves" {
    const fen = @import("../core/fen.zig");
    const pos = try fen.startpos();
    var moves = move_mod.MoveList.init();
    moves.add(move_mod.Move.init(.a2, .a3, .quiet));
    moves.add(move_mod.Move.init(.g1, .f3, .quiet));
    moves.add(move_mod.Move.init(.e2, .e4, .double_push));
    var history = history_mod.HistoryTable{};
    var scores: [move_mod.MAX_MOVES]i32 = [_]i32{0} ** move_mod.MAX_MOVES;
    var see_scores: [move_mod.MAX_MOVES]i32 = [_]i32{0} ** move_mod.MAX_MOVES;
    const cont = history_mod.ContContext{};
    const params = basin.Params{};
    for ([_]QuietBonuses{ .{}, QuietBonuses.init(&params) }) |bonuses| {
        for ([_]?*[move_mod.MAX_MOVES]i32{ null, &see_scores }) |see_out| {
            // Listed (also as the table move), not listed, and none.
            try std.testing.expect(scoreMoves(&pos, &moves, null, .{}, move_mod.Move.init(.g1, .f3, .quiet), &history, &cont, 0, bonuses, &scores, see_out));
            try std.testing.expect(scoreMoves(&pos, &moves, move_mod.Move.init(.e2, .e4, .double_push), .{}, move_mod.Move.init(.e2, .e4, .double_push), &history, &cont, 0, bonuses, &scores, see_out));
            try std.testing.expect(!scoreMoves(&pos, &moves, null, .{}, move_mod.Move.init(.b1, .c3, .quiet), &history, &cont, 0, bonuses, &scores, see_out));
            try std.testing.expect(!scoreMoves(&pos, &moves, null, .{}, null, &history, &cont, 0, bonuses, &scores, see_out));
        }
    }
}

test "countermove quiet outranks plain quiet history but stays below killers" {
    const fen = @import("../core/fen.zig");

    const pos = try fen.startpos();
    var moves = move_mod.MoveList.init();
    const history_move = move_mod.Move.init(.a2, .a3, .quiet);
    const counter_move = move_mod.Move.init(.h2, .h3, .quiet);
    moves.add(history_move);
    moves.add(counter_move);

    var history = history_mod.HistoryTable{};
    history.bonus(.white, .pawn, history_move.to, 10, 0);

    var scores: [move_mod.MAX_MOVES]i32 = [_]i32{0} ** move_mod.MAX_MOVES;
    const cont = history_mod.ContContext{};
    _ = scoreMoves(&pos, &moves, null, .{}, counter_move, &history, &cont, 0, .{}, &scores, null);
    try std.testing.expect(scores[1] > scores[0]);

    _ = scoreMoves(&pos, &moves, null, .{ .a = history_move }, counter_move, &history, &cont, 0, .{}, &scores, null);
    try std.testing.expect(scores[0] > scores[1]);
}

test "quiet ordering and countermove tie break use the moves threat bucket" {
    const fen = @import("../core/fen.zig");
    const pos = try fen.parse("4k3/8/8/8/8/r7/8/N3K3 w - - 0 1");
    const mv = move_mod.Move.init(.a1, .c2, .quiet);
    const map = @import("../movegen/attacks.zig").attackedSquares(&pos, .black);
    const bucket = history_mod.quietBucket(map, mv);
    try std.testing.expectEqual(@as(u2, 2), bucket);
    var history = history_mod.HistoryTable{};
    history.adjustMain(.white, .knight, mv.to, 800, bucket);
    history.adjustMain(.white, .knight, mv.to, -400, 0);
    var moves = move_mod.MoveList.init();
    moves.add(mv);
    var scores: [move_mod.MAX_MOVES]i32 = undefined;
    const cont = history_mod.ContContext{};
    _ = scoreMoves(&pos, &moves, null, .{}, null, &history, &cont, map, .{}, &scores, null);
    try std.testing.expectEqual(@as(i32, 800), scores[0]);
    _ = scoreMoves(&pos, &moves, null, .{}, mv, &history, &cont, map, .{}, &scores, null);
    try std.testing.expectEqual(COUNTERMOVE_SCORE + 200, scores[0]);
}

test "one quiet score: a strong history passes a killer, the bonuses add up" {
    const fen = @import("../core/fen.zig");
    const pos = try fen.startpos();
    var moves = move_mod.MoveList.init();
    const plain = move_mod.Move.init(.a2, .a3, .quiet);
    const killer = move_mod.Move.init(.h2, .h3, .quiet);
    moves.add(plain);
    moves.add(killer);
    var history = history_mod.HistoryTable{};
    history.adjustMain(.white, .pawn, .a3, 30_000, 0);
    const cont = history_mod.ContContext{};
    var scores: [move_mod.MAX_MOVES]i32 = undefined;
    var params = basin.Params{};
    params.order_unified = 0;
    // Tiers: the killer is first whatever the history says.
    _ = scoreMoves(&pos, &moves, null, .{ .a = killer }, null, &history, &cont, 0, QuietBonuses.init(&params), &scores, null);
    try std.testing.expect(scores[1] > scores[0]);
    params.order_unified = 1;
    params.order_killer_a_bonus = 20_000;
    params.order_counter_bonus = 15_000;
    _ = scoreMoves(&pos, &moves, null, .{ .a = killer }, null, &history, &cont, 0, QuietBonuses.init(&params), &scores, null);
    try std.testing.expectEqual(@as(i32, 30_000), scores[0]);
    try std.testing.expectEqual(@as(i32, 20_000), scores[1]);
    // Killer and countermove at once: both bonuses.
    _ = scoreMoves(&pos, &moves, null, .{ .a = killer }, killer, &history, &cont, 0, QuietBonuses.init(&params), &scores, null);
    try std.testing.expectEqual(@as(i32, 35_000), scores[1]);
}

test "capture history reorders equal captures and modulates losing capture ordering" {
    const fen = @import("../core/fen.zig");
    // White has two captures of black pawns: Nxd5 (SEE 100) and exd5 (SEE 100).
    // Without history, PxP (1500) outranks NxP (1280); with positive capture
    // history on Nxd5, Nxd5 outranks exd5 in both main and tactical scoring.
    const pos = try fen.parse("4k3/8/8/3p4/4P3/2N5/8/4K3 w - - 0 1");
    const pxp = move_mod.Move.init(.e4, .d5, .capture);
    const nxp = move_mod.Move.init(.c3, .d5, .capture);
    var moves = move_mod.MoveList.init();
    moves.add(pxp);
    moves.add(nxp);

    var history = history_mod.HistoryTable{};
    const cont = history_mod.ContContext{};
    var scores: [move_mod.MAX_MOVES]i32 = undefined;
    var see_scores: [move_mod.MAX_MOVES]i32 = undefined;
    const bonuses = QuietBonuses.init(&basin.defaults);

    _ = scoreMoves(&pos, &moves, null, .{}, null, &history, &cont, 0, bonuses, &scores, &see_scores);
    try std.testing.expect(scores[0] > scores[1]);

    history.adjustCapture(.white, .knight, .d5, .pawn, 4000);
    _ = scoreMoves(&pos, &moves, null, .{}, null, &history, &cont, 0, bonuses, &scores, &see_scores);
    try std.testing.expect(scores[1] > scores[0]);

    scoreTacticalMoves(&pos, &moves, null, &history, &scores, &see_scores);
    try std.testing.expect(scores[1] > scores[0]);

    // A strongly negative SEE=0 capture drops below the good-capture tier.
    const eq_pos = try fen.parse("4k3/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1");
    var eq_moves = move_mod.MoveList.init();
    eq_moves.add(pxp);
    history.clear();
    history.adjustCapture(.white, .pawn, .d5, .pawn, -4000);
    _ = scoreMoves(&eq_pos, &eq_moves, null, .{}, null, &history, &cont, 0, bonuses, &scores, &see_scores);
    try std.testing.expectEqual(@as(i32, 0), see_scores[0]);
    try std.testing.expect(scores[0] < 500_000);
}

test "butterfly history orders same-piece quiet moves from different origins distinctly" {
    const fen = @import("../core/fen.zig");
    const pos = try fen.parse("4k3/8/8/8/8/8/8/R4RK1 w - - 0 1");
    const rae1 = move_mod.Move.init(.a1, .e1, .quiet);
    const rfe1 = move_mod.Move.init(.f1, .e1, .quiet);
    var moves = move_mod.MoveList.init();
    moves.add(rae1);
    moves.add(rfe1);

    var history = history_mod.HistoryTable{};
    try history.initContinuation(std.testing.allocator);
    defer history.deinitContinuation(std.testing.allocator);
    history.butterflyBonus(.white, .f1, .e1, 6, 0);

    const cont = history_mod.ContContext{};
    var scores: [move_mod.MAX_MOVES]i32 = undefined;
    _ = scoreMoves(&pos, &moves, null, .{}, null, &history, &cont, 0, QuietBonuses.init(&basin.defaults), &scores, null);
    try std.testing.expect(scores[1] > scores[0]);
}
