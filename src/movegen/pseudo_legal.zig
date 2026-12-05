const std = @import("std");
const attacks = @import("attacks.zig");
const bitboard = @import("../core/bitboard.zig");
const move_mod = @import("../core/move.zig");
const piece = @import("../core/piece.zig");
const position = @import("../core/position.zig");
const square = @import("../core/square.zig");
const types = @import("../core/types.zig");

const NOT_FILE_A: bitboard.Bitboard = ~bitboard.FILE_A_MASK;
const NOT_FILE_H: bitboard.Bitboard = ~(bitboard.FILE_A_MASK << 7);
const RANK_2: bitboard.Bitboard = @as(bitboard.Bitboard, 0xFF) << 8;
const RANK_7: bitboard.Bitboard = @as(bitboard.Bitboard, 0xFF) << 48;

inline fn pawnCapturersTo(comptime side: types.Color, targets: bitboard.Bitboard) bitboard.Bitboard {
    return if (side == .white)
        ((targets & NOT_FILE_H) >> 7) | ((targets & NOT_FILE_A) >> 9)
    else
        ((targets & NOT_FILE_H) << 9) | ((targets & NOT_FILE_A) << 7);
}

inline fn appendMove(moves: *[move_mod.MAX_MOVES]move_mod.Move, count: *usize, mv: move_mod.Move) void {
    std.debug.assert(count.* < move_mod.MAX_MOVES);
    moves[count.*] = mv;
    count.* += 1;
}

inline fn appendPromotions(
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    count: *usize,
    from: square.Square,
    to: square.Square,
    is_capture: bool,
) void {
    const flags = if (is_capture)
        [_]move_mod.MoveFlag{ .promo_knight_capture, .promo_bishop_capture, .promo_rook_capture, .promo_queen_capture }
    else
        [_]move_mod.MoveFlag{ .promo_knight, .promo_bishop, .promo_rook, .promo_queen };

    inline for (flags) |flag| appendMove(moves, count, move_mod.Move.init(from, to, flag));
}

pub fn generate(pos: *const position.Position, list: *move_mod.MoveList) void {
    list.clear();
    switch (pos.side_to_move) {
        .white => generateFor(.white, pos, list),
        .black => generateFor(.black, pos, list),
    }
}

fn generateFor(comptime side: types.Color, pos: *const position.Position, list: *move_mod.MoveList) void {
    const moves = &list.moves;
    var count: usize = 0;
    count = generatePawnMoves(side, pos, moves, count, false, 0);
    count = generateLeaperMoves(side, pos, .knight, attacks.knightAttacksFrom, moves, count, false, 0);
    count = generateSliderMoves(side, pos, .bishop, attacks.bishopAttacksOnTheFly, moves, count, false, 0);
    count = generateSliderMoves(side, pos, .rook, attacks.rookAttacksOnTheFly, moves, count, false, 0);
    count = generateSliderMoves(side, pos, .queen, attacks.queenAttacksOnTheFly, moves, count, false, 0);
    count = generateLeaperMoves(side, pos, .king, attacks.kingAttacksFrom, moves, count, false, 0);
    list.count = count;
    generateCastlingMoves(side, pos, list);
}

/// Legality-FUSED generation (perf-r8; pins, castling and en passant since
/// perf r3) for a side NOT in check. A pseudo-legal move can then be illegal
/// only as a capture of the enemy king (`enemy_king` is masked out of every
/// target set, the filter's `capturesOpponentKing` guard), a king step onto a
/// square the opponent attacks (`king_unsafe`: the opponent's attack map with
/// our king removed from occupancy; occupancy at a destination never blocks
/// attacks to it, and a captured piece never attacks its own square), a
/// pinned piece leaving its line through the king (it keeps only
/// `pin_lines[from]`, the squares the filter's collinearity test accepts), or
/// one of the two moves a mask cannot decide, en passant and castling, which
/// are emitted only when `special.allows` them (the filter's full per-move
/// check). So the caller no longer re-reads and re-packs the whole list, and
/// move CONTENT and ORDER are identical to generate-then-filter: every move
/// is emitted at its generator position or dropped exactly when the filter
/// drops it.
pub fn generateLegalPinned(
    pos: *const position.Position,
    list: *move_mod.MoveList,
    enemy_king: bitboard.Bitboard,
    king_unsafe: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    pin_lines: *const [64]bitboard.Bitboard,
    special: anytype,
) void {
    list.clear();
    switch (pos.side_to_move) {
        .white => generateLegalPinnedFor(.white, pos, list, enemy_king, king_unsafe, pinned, pin_lines, special),
        .black => generateLegalPinnedFor(.black, pos, list, enemy_king, king_unsafe, pinned, pin_lines, special),
    }
}

fn generateLegalPinnedFor(
    comptime side: types.Color,
    pos: *const position.Position,
    list: *move_mod.MoveList,
    enemy_king: bitboard.Bitboard,
    king_unsafe: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    pin_lines: *const [64]bitboard.Bitboard,
    special: anytype,
) void {
    const moves = &list.moves;
    var count: usize = 0;
    count = generatePawnMovesPinned(side, pos, moves, count, enemy_king, pinned, pin_lines, special);
    count = generatePieceMovesPinned(side, pos, .knight, moves, count, enemy_king, pinned, pin_lines);
    count = generatePieceMovesPinned(side, pos, .bishop, moves, count, enemy_king, pinned, pin_lines);
    count = generatePieceMovesPinned(side, pos, .rook, moves, count, enemy_king, pinned, pin_lines);
    count = generatePieceMovesPinned(side, pos, .queen, moves, count, enemy_king, pinned, pin_lines);
    count = generateLeaperMoves(side, pos, .king, attacks.kingAttacksFrom, moves, count, true, enemy_king | king_unsafe);
    list.count = count;
    // generateCastlingMoves emits nothing without a right of the mover; the
    // test spares its in-check query.
    const rights: u4 = @bitCast(pos.castling_rights);
    const mover_rights: u4 = if (side == .white) 0b0011 else 0b1100;
    if ((rights & mover_rights) == 0) return;
    const before_castling = count;
    generateCastlingMoves(side, pos, list);
    var write_index = before_castling;
    for (list.moves[before_castling..list.count]) |mv| {
        if (!special.allows(mv)) continue;
        list.moves[write_index] = mv;
        write_index += 1;
    }
    list.count = write_index;
}

/// The squares a piece on `from` may move to: all when it is not pinned, its
/// line through the king when it is.
inline fn pinAllowed(pinned: bitboard.Bitboard, pin_lines: *const [64]bitboard.Bitboard, from: square.Square) bitboard.Bitboard {
    const index = @intFromEnum(from);
    return if (((pinned >> index) & 1) != 0) pin_lines[index] else ~@as(bitboard.Bitboard, 0);
}

/// `generatePawnMoves` with every push, double push, promotion and capture
/// target intersected with the pawn's pin mask, captures of the enemy king
/// dropped, and en passant emitted only when `special.allows` it. Same
/// per-pawn emission order.
fn generatePawnMovesPinned(
    comptime side: types.Color,
    pos: *const position.Position,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    enemy_king: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    pin_lines: *const [64]bitboard.Bitboard,
    special: anytype,
) usize {
    const opponent_occ = pos.occupancyFor(side.other()) & ~enemy_king;
    const empty = ~pos.occupied;
    const ep = pos.en_passant;
    const ep_mask: bitboard.Bitboard = if (ep) |ep_sq| bitboard.bit(ep_sq) else 0;
    const push_sources = if (side == .white) (empty >> 8) else (empty << 8);
    const active_pawns = push_sources | pawnCapturersTo(side, opponent_occ | ep_mask);
    var pawns = pos.pieceBitboard(side, .pawn) & active_pawns;
    if (pawns == 0) return start_count;

    const start_rank: u3 = if (side == .white) 1 else 6;
    const promotion_from_rank: u3 = if (side == .white) 6 else 1;
    var count = start_count;

    while (pawns != 0) {
        const from = bitboard.popLsbUnchecked(&pawns);
        const from_idx: u6 = @intFromEnum(from);
        const rank = from.rank();
        const allowed = pinAllowed(pinned, pin_lines, from);

        // Every bit of `active_pawns` lies below rank 8 (White) or above rank 1
        // (Black), so the single-step target is guaranteed in-bounds.
        const one_step: square.Square = @enumFromInt(if (side == .white) from_idx + 8 else from_idx - 8);
        const one_step_mask = bitboard.bit(one_step);
        if ((empty & one_step_mask) != 0) {
            const one_step_allowed = (allowed & one_step_mask) != 0;
            if (rank == promotion_from_rank) {
                if (one_step_allowed) appendPromotions(moves, &count, from, one_step, false);
            } else {
                if (one_step_allowed) appendMove(moves, &count, move_mod.Move.init(from, one_step, .quiet));
                if (rank == start_rank) {
                    const two_step: square.Square = @enumFromInt(if (side == .white) from_idx + 16 else from_idx - 16);
                    const two_step_mask = bitboard.bit(two_step);
                    if ((empty & two_step_mask) != 0 and (allowed & two_step_mask) != 0) {
                        appendMove(moves, &count, move_mod.Move.init(from, two_step, .double_push));
                    }
                }
            }
        }

        const pawn_attacks = attacks.pawnAttacksFrom(side, from);
        var capture_targets = pawn_attacks & opponent_occ & allowed;
        while (capture_targets != 0) {
            const to = bitboard.popLsbUnchecked(&capture_targets);
            if (rank == promotion_from_rank) {
                appendPromotions(moves, &count, from, to, true);
            } else {
                appendMove(moves, &count, move_mod.Move.init(from, to, .capture));
            }
        }

        if (ep_mask != 0) {
            @branchHint(.unlikely);
            if ((pawn_attacks & ep_mask) != 0) {
                const mv = move_mod.Move.init(from, ep.?, .en_passant);
                if (special.allows(mv)) appendMove(moves, &count, mv);
            }
        }
    }
    return count;
}

/// `generateLeaperMoves` / `generateSliderMoves` (knight, bishop, rook,
/// queen) with each piece's targets intersected with its pin mask and the
/// enemy king dropped. A pinned knight keeps nothing (no knight step stays on
/// a line through its square).
fn generatePieceMovesPinned(
    comptime side: types.Color,
    pos: *const position.Position,
    comptime piece_type: piece.PieceType,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    enemy_king: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    pin_lines: *const [64]bitboard.Bitboard,
) usize {
    var pieces = pos.pieceBitboard(side, piece_type);
    if (comptime piece_type == .knight) pieces &= ~pinned;
    if (pieces == 0) return start_count;
    const blocked = pos.occupancyFor(side) | enemy_king;
    const opp_occ = pos.occupancyFor(side.other());
    const occupied = pos.occupancy();
    var count = start_count;

    while (pieces != 0) {
        const from = bitboard.popLsbUnchecked(&pieces);
        const reach = switch (piece_type) {
            .knight => attacks.knightAttacksFrom(from),
            .bishop => attacks.bishopAttacksOnTheFly(from, occupied),
            .rook => attacks.rookAttacksOnTheFly(from, occupied),
            .queen => attacks.queenAttacksOnTheFly(from, occupied),
            else => @compileError("pawns and kings have their own generators"),
        };
        var targets = if (comptime piece_type == .knight)
            reach & ~blocked
        else
            reach & ~blocked & pinAllowed(pinned, pin_lines, from);
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            const flag: move_mod.MoveFlag = if ((opp_occ & bitboard.bit(to)) != 0) .capture else .quiet;
            appendMove(moves, &count, move_mod.Move.init(from, to, flag));
        }
    }
    return count;
}

/// Legality-FUSED evasion generation for a side IN CHECK (single or double
/// check, with `checkers != 0`).
/// - Under single check, `allow` holds the sole checker plus the squares
///   strictly between it and the king (with `enemy_king` masked out). Any
///   unpinned non-king non-en-passant move landing on `allow` captures or
///   blocks the sole checker without exposing another line, so it is legal;
///   any pinned piece cannot simultaneously stay on its pin ray and resolve a
///   check on a distinct ray, so `~pinned` drops all pinned non-king pieces at
///   the source.
/// - Under double check (`allow == 0`), all non-king piece loops are skipped
///   (only rare en passant is checked via `filter.epAllows`).
/// - King evasions test `filter.kingSafe(to)` directly on `occupied & ~king`,
///   and en passant tests `filter.epAllows(mv)`.
/// Content and emission order are identical to `generate` + `filterGeneral`.
pub fn generateLegalEvasions(
    pos: *const position.Position,
    list: *move_mod.MoveList,
    allow: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    enemy_king: bitboard.Bitboard,
    filter: anytype,
) void {
    list.clear();
    switch (pos.side_to_move) {
        .white => generateLegalEvasionsFor(.white, pos, list, allow, pinned, enemy_king, filter),
        .black => generateLegalEvasionsFor(.black, pos, list, allow, pinned, enemy_king, filter),
    }
}

fn generateLegalEvasionsFor(
    comptime side: types.Color,
    pos: *const position.Position,
    list: *move_mod.MoveList,
    allow: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    enemy_king: bitboard.Bitboard,
    filter: anytype,
) void {
    const moves = &list.moves;
    var count: usize = 0;
    const own_occ = pos.occupancyFor(side);
    const opp_occ = pos.occupancyFor(side.other());

    if (allow != 0) {
        count = generateLegalPawnEvasions(side, pos, moves, count, allow, pinned, enemy_king, filter);
        const occupied = pos.occupancy();
        const blocked = own_occ | ~allow;
        count = generateUnpinnedPieceEvasions(side, pos, .knight, moves, count, pinned, blocked, opp_occ, occupied);
        count = generateUnpinnedPieceEvasions(side, pos, .bishop, moves, count, pinned, blocked, opp_occ, occupied);
        count = generateUnpinnedPieceEvasions(side, pos, .rook, moves, count, pinned, blocked, opp_occ, occupied);
        count = generateUnpinnedPieceEvasions(side, pos, .queen, moves, count, pinned, blocked, opp_occ, occupied);
    } else if (pos.en_passant) |ep_sq| {
        @branchHint(.cold);
        var ep_pawns = pos.pieceBitboard(side, .pawn) & pawnCapturersTo(side, bitboard.bit(ep_sq));
        while (ep_pawns != 0) {
            const from = bitboard.popLsbUnchecked(&ep_pawns);
            const mv = move_mod.Move.init(from, ep_sq, .en_passant);
            if (filter.epAllows(mv)) appendMove(moves, &count, mv);
        }
    }

    var kings = pos.pieceBitboard(side, .king);
    const king_blocked = own_occ | enemy_king;
    while (kings != 0) {
        const from = bitboard.popLsbUnchecked(&kings);
        var targets = attacks.kingAttacksFrom(from) & ~king_blocked;
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            if (!filter.kingSafe(to)) continue;
            const flag: move_mod.MoveFlag = if ((opp_occ & bitboard.bit(to)) != 0) .capture else .quiet;
            appendMove(moves, &count, move_mod.Move.init(from, to, flag));
        }
    }
    list.count = count;
    // No castling: castling is never legal while in check.
}

fn generateUnpinnedPieceEvasions(
    comptime side: types.Color,
    pos: *const position.Position,
    comptime piece_type: piece.PieceType,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    pinned: bitboard.Bitboard,
    blocked: bitboard.Bitboard,
    opp_occ: bitboard.Bitboard,
    occupied: bitboard.Bitboard,
) usize {
    var pieces = pos.pieceBitboard(side, piece_type) & ~pinned;
    if (pieces == 0) return start_count;
    var count = start_count;
    while (pieces != 0) {
        const from = bitboard.popLsbUnchecked(&pieces);
        const reach = switch (piece_type) {
            .knight => attacks.knightAttacksFrom(from),
            .bishop => attacks.bishopAttacksOnTheFly(from, occupied),
            .rook => attacks.rookAttacksOnTheFly(from, occupied),
            .queen => attacks.queenAttacksOnTheFly(from, occupied),
            else => @compileError("pawns and kings have their own generators"),
        };
        var targets = reach & ~blocked;
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            const flag: move_mod.MoveFlag = if ((opp_occ & bitboard.bit(to)) != 0) .capture else .quiet;
            appendMove(moves, &count, move_mod.Move.init(from, to, flag));
        }
    }
    return count;
}

/// Legal pawn evasions under single check: unpinned pushes/double-pushes/captures
/// landing on `allow`, plus en passant verified by `filter.epAllows`. Exact same
/// per-pawn emission order as `generatePawnMoves`.
fn generateLegalPawnEvasions(
    comptime side: types.Color,
    pos: *const position.Position,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    allow: bitboard.Bitboard,
    pinned: bitboard.Bitboard,
    enemy_king: bitboard.Bitboard,
    filter: anytype,
) usize {
    const opponent_occ = pos.occupancyFor(side.other()) & ~enemy_king;
    const empty = ~pos.occupied;
    const empty_allow = empty & allow;
    const ep = pos.en_passant;
    const ep_mask: bitboard.Bitboard = if (ep) |ep_sq| bitboard.bit(ep_sq) else 0;
    const single_push_sources = if (side == .white) (empty_allow >> 8) else (empty_allow << 8);
    const double_push_sources = if (side == .white)
        (RANK_2 & (empty >> 8) & (empty_allow >> 16))
    else
        (RANK_7 & (empty << 8) & (empty_allow << 16));
    const cap_sources = pawnCapturersTo(side, opponent_occ & allow);
    const ep_sources = if (ep_mask != 0) pawnCapturersTo(side, ep_mask) else 0;
    var pawns = pos.pieceBitboard(side, .pawn) & (((single_push_sources | double_push_sources | cap_sources) & ~pinned) | ep_sources);
    if (pawns == 0) return start_count;

    const start_rank: u3 = if (side == .white) 1 else 6;
    const promotion_from_rank: u3 = if (side == .white) 6 else 1;
    var count = start_count;

    while (pawns != 0) {
        const from = bitboard.popLsbUnchecked(&pawns);
        const from_idx: u6 = @intFromEnum(from);
        const rank = from.rank();
        const unpinned = (bitboard.bit(from) & pinned) == 0;

        if (unpinned) {
            const one_step: square.Square = @enumFromInt(if (side == .white) from_idx + 8 else from_idx - 8);
            const one_step_mask = bitboard.bit(one_step);
            if ((empty & one_step_mask) != 0) {
                const one_step_allowed = (allow & one_step_mask) != 0;
                if (rank == promotion_from_rank) {
                    if (one_step_allowed) appendPromotions(moves, &count, from, one_step, false);
                } else {
                    if (one_step_allowed) appendMove(moves, &count, move_mod.Move.init(from, one_step, .quiet));
                    if (rank == start_rank) {
                        const two_step: square.Square = @enumFromInt(if (side == .white) from_idx + 16 else from_idx - 16);
                        const two_step_mask = bitboard.bit(two_step);
                        if ((empty & two_step_mask) != 0 and (allow & two_step_mask) != 0) {
                            appendMove(moves, &count, move_mod.Move.init(from, two_step, .double_push));
                        }
                    }
                }
            }

            const pawn_attacks = attacks.pawnAttacksFrom(side, from);
            var capture_targets = pawn_attacks & opponent_occ & allow;
            while (capture_targets != 0) {
                const to = bitboard.popLsbUnchecked(&capture_targets);
                if (rank == promotion_from_rank) {
                    appendPromotions(moves, &count, from, to, true);
                } else {
                    appendMove(moves, &count, move_mod.Move.init(from, to, .capture));
                }
            }

            if (ep_mask != 0) {
                @branchHint(.unlikely);
                if ((pawn_attacks & ep_mask) != 0) {
                    const mv = move_mod.Move.init(from, ep.?, .en_passant);
                    if (filter.epAllows(mv)) appendMove(moves, &count, mv);
                }
            }
        } else if (ep_mask != 0) {
            const pawn_attacks = attacks.pawnAttacksFrom(side, from);
            if ((pawn_attacks & ep_mask) != 0) {
                const mv = move_mod.Move.init(from, ep.?, .en_passant);
                if (filter.epAllows(mv)) appendMove(moves, &count, mv);
            }
        }
    }
    return count;
}

pub fn generateTactical(pos: *const position.Position, list: *move_mod.MoveList) void {
    list.clear();
    switch (pos.side_to_move) {
        .white => generateTacticalFor(.white, pos, list),
        .black => generateTacticalFor(.black, pos, list),
    }
}

fn generateTacticalFor(comptime side: types.Color, pos: *const position.Position, list: *move_mod.MoveList) void {
    const moves = &list.moves;
    var count: usize = 0;
    count = generateTacticalPawnMoves(side, pos, moves, count, false, 0);
    count = generateTacticalLeaperMoves(side, pos, .knight, attacks.knightAttacksFrom, moves, count, false, 0);
    count = generateTacticalSliderMoves(side, pos, .bishop, attacks.bishopAttacksOnTheFly, moves, count, false, 0);
    count = generateTacticalSliderMoves(side, pos, .rook, attacks.rookAttacksOnTheFly, moves, count, false, 0);
    count = generateTacticalSliderMoves(side, pos, .queen, attacks.queenAttacksOnTheFly, moves, count, false, 0);
    count = generateTacticalLeaperMoves(side, pos, .king, attacks.kingAttacksFrom, moves, count, false, 0);
    list.count = count;
}

fn generatePawnMoves(
    comptime side: types.Color,
    pos: *const position.Position,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    comptime masked: bool,
    forbidden: bitboard.Bitboard,
) usize {
    const opponent_occ = if (masked) pos.occupancyFor(side.other()) & ~forbidden else pos.occupancyFor(side.other());
    const empty = ~pos.occupied;
    const ep = if (!masked) pos.en_passant else null;
    const ep_mask: bitboard.Bitboard = if (ep) |ep_sq| bitboard.bit(ep_sq) else 0;
    const push_sources = if (side == .white) (empty >> 8) else (empty << 8);
    const active_pawns = push_sources | pawnCapturersTo(side, opponent_occ | ep_mask);
    var pawns = pos.pieceBitboard(side, .pawn) & active_pawns;
    if (pawns == 0) return start_count;

    const start_rank: u3 = if (side == .white) 1 else 6;
    const promotion_from_rank: u3 = if (side == .white) 6 else 1;
    var count = start_count;

    while (pawns != 0) {
        const from = bitboard.popLsbUnchecked(&pawns);
        const from_idx: u6 = @intFromEnum(from);
        const rank = from.rank();

        const one_step: square.Square = @enumFromInt(if (side == .white) from_idx + 8 else from_idx - 8);
        if ((empty & bitboard.bit(one_step)) != 0) {
            if (rank == promotion_from_rank) {
                appendPromotions(moves, &count, from, one_step, false);
            } else {
                appendMove(moves, &count, move_mod.Move.init(from, one_step, .quiet));
                if (rank == start_rank) {
                    const two_step: square.Square = @enumFromInt(if (side == .white) from_idx + 16 else from_idx - 16);
                    if ((empty & bitboard.bit(two_step)) != 0) {
                        appendMove(moves, &count, move_mod.Move.init(from, two_step, .double_push));
                    }
                }
            }
        }

        const pawn_attacks = attacks.pawnAttacksFrom(side, from);
        var capture_targets = pawn_attacks & opponent_occ;
        while (capture_targets != 0) {
            const to = bitboard.popLsbUnchecked(&capture_targets);
            if (rank == promotion_from_rank) {
                appendPromotions(moves, &count, from, to, true);
            } else {
                appendMove(moves, &count, move_mod.Move.init(from, to, .capture));
            }
        }

        // The fused caller guarantees that no pawn of the side to move attacks
        // `pos.en_passant` (legal.canFuseLegality), so on that path this block
        // emits nothing.
        if (!masked and ep_mask != 0) {
            @branchHint(.unlikely);
            if ((pawn_attacks & ep_mask) != 0) {
                appendMove(moves, &count, move_mod.Move.init(from, ep.?, .en_passant));
            }
        }
    }
    return count;
}

fn generateTacticalPawnMoves(
    comptime side: types.Color,
    pos: *const position.Position,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    comptime masked: bool,
    forbidden: bitboard.Bitboard,
) usize {
    const opponent_occ = if (masked) pos.occupancyFor(side.other()) & ~forbidden else pos.occupancyFor(side.other());
    const empty = ~pos.occupied;
    const ep = if (!masked) pos.en_passant else null;
    const ep_mask: bitboard.Bitboard = if (ep) |ep_sq| bitboard.bit(ep_sq) else 0;
    const promo_push_sources = if (side == .white) ((empty >> 8) & RANK_7) else ((empty << 8) & RANK_2);
    const active_pawns = promo_push_sources | pawnCapturersTo(side, opponent_occ | ep_mask);
    var pawns = pos.pieceBitboard(side, .pawn) & active_pawns;
    if (pawns == 0) return start_count;

    const promotion_from_rank: u3 = if (side == .white) 6 else 1;
    var count = start_count;

    while (pawns != 0) {
        const from = bitboard.popLsbUnchecked(&pawns);
        const from_idx: u6 = @intFromEnum(from);
        const rank = from.rank();

        if (rank == promotion_from_rank) {
            const one_step: square.Square = @enumFromInt(if (side == .white) from_idx + 8 else from_idx - 8);
            if ((empty & bitboard.bit(one_step)) != 0) appendPromotions(moves, &count, from, one_step, false);
        }

        const pawn_attacks = attacks.pawnAttacksFrom(side, from);
        var capture_targets = pawn_attacks & opponent_occ;
        while (capture_targets != 0) {
            const to = bitboard.popLsbUnchecked(&capture_targets);
            if (rank == promotion_from_rank) {
                appendPromotions(moves, &count, from, to, true);
            } else {
                appendMove(moves, &count, move_mod.Move.init(from, to, .capture));
            }
        }

        // The fused caller guarantees that no pawn of the side to move attacks
        // `pos.en_passant` (legal.canFuseLegality), so on that path this block
        // emits nothing.
        if (!masked and ep_mask != 0) {
            @branchHint(.unlikely);
            if ((pawn_attacks & ep_mask) != 0) {
                appendMove(moves, &count, move_mod.Move.init(from, ep.?, .en_passant));
            }
        }
    }
    return count;
}

/// Pseudo-legal QUIET moves that give DIRECT check to the enemy king. No
/// captures or promotions (generateTactical covers those) and no discovered
/// checks — deliberate under-generation: every move generated IS a check, but
/// a slider stepping along its own existing check-ray can be missed. Safe for
/// qsearch, which only loses a rare extra candidate.
pub fn generateQuietChecks(pos: *const position.Position, list: *move_mod.MoveList) void {
    list.clear();
    switch (pos.side_to_move) {
        .white => generateQuietChecksFor(.white, pos, list),
        .black => generateQuietChecksFor(.black, pos, list),
    }
}

fn generateQuietChecksFor(comptime side: types.Color, pos: *const position.Position, list: *move_mod.MoveList) void {
    const enemy = side.other();
    var king_bb = pos.pieceBitboard(enemy, .king);
    const ksq = bitboard.popLsb(&king_bb) orelse return;
    const occ = pos.occupied;
    const empty = ~occ;
    const moves = &list.moves;
    var count: usize = 0;

    // Squares from which each piece type delivers check under CURRENT occupancy.
    // Filling `to` never blocks its own ray and emptying `from` only opens lines,
    // so every generated move checks; see the doc comment for the rare misses.
    var knights = pos.pieceBitboard(side, .knight);
    if (knights != 0) {
        const knight_checks = attacks.knightAttacksFrom(ksq) & empty;
        if (knight_checks != 0) {
            while (knights != 0) {
                const from = bitboard.popLsbUnchecked(&knights);
                var targets = attacks.knightAttacksFrom(from) & knight_checks;
                while (targets != 0) {
                    const to = bitboard.popLsbUnchecked(&targets);
                    appendMove(moves, &count, move_mod.Move.init(from, to, .quiet));
                }
            }
        }
    }

    var bishops = pos.pieceBitboard(side, .bishop);
    var rooks = pos.pieceBitboard(side, .rook);
    var queens = pos.pieceBitboard(side, .queen);
    const bishop_checks = if ((bishops | queens) != 0) attacks.bishopAttacksOnTheFly(ksq, occ) & empty else 0;
    const rook_checks = if ((rooks | queens) != 0) attacks.rookAttacksOnTheFly(ksq, occ) & empty else 0;

    if (bishops != 0 and bishop_checks != 0) {
        while (bishops != 0) {
            const from = bitboard.popLsbUnchecked(&bishops);
            var targets = attacks.bishopAttacksOnTheFly(from, occ) & bishop_checks;
            while (targets != 0) {
                const to = bitboard.popLsbUnchecked(&targets);
                appendMove(moves, &count, move_mod.Move.init(from, to, .quiet));
            }
        }
    }
    if (rooks != 0 and rook_checks != 0) {
        while (rooks != 0) {
            const from = bitboard.popLsbUnchecked(&rooks);
            var targets = attacks.rookAttacksOnTheFly(from, occ) & rook_checks;
            while (targets != 0) {
                const to = bitboard.popLsbUnchecked(&targets);
                appendMove(moves, &count, move_mod.Move.init(from, to, .quiet));
            }
        }
    }
    const queen_checks = bishop_checks | rook_checks;
    if (queens != 0 and queen_checks != 0) {
        while (queens != 0) {
            const from = bitboard.popLsbUnchecked(&queens);
            const from_attacks = attacks.bishopAttacksOnTheFly(from, occ) | attacks.rookAttacksOnTheFly(from, occ);
            var targets = from_attacks & queen_checks;
            while (targets != 0) {
                const to = bitboard.popLsbUnchecked(&targets);
                appendMove(moves, &count, move_mod.Move.init(from, to, .quiet));
            }
        }
    }

    // Pawn pushes landing on a checking square. A checking landing square is
    // never on the promotion rank (the king would have to stand off-board), so
    // these are always plain pushes.
    const my_pawns = pos.pieceBitboard(side, .pawn);
    if (my_pawns != 0) {
        const forward_delta: i8 = if (side == .white) 1 else -1;
        const start_rank: i8 = if (side == .white) 1 else 6;
        var pawn_targets = attacks.pawnAttacksFrom(enemy, ksq) & empty;
        while (pawn_targets != 0) {
            const to = bitboard.popLsbUnchecked(&pawn_targets);
            const from_rank_i: i8 = @as(i8, @intCast(to.rank())) - forward_delta;
            if (from_rank_i < 0 or from_rank_i > 7) continue;
            const from_sq = square.Square.fromCoords(to.file(), @intCast(from_rank_i));
            const from_mask = bitboard.bit(from_sq);
            if ((my_pawns & from_mask) != 0) {
                appendMove(moves, &count, move_mod.Move.init(from_sq, to, .quiet));
                continue;
            }
            const dbl_from_rank_i = from_rank_i - forward_delta;
            if (dbl_from_rank_i == start_rank and (empty & from_mask) != 0) {
                const dbl_from = square.Square.fromCoords(to.file(), @intCast(dbl_from_rank_i));
                if ((my_pawns & bitboard.bit(dbl_from)) != 0) {
                    appendMove(moves, &count, move_mod.Move.init(dbl_from, to, .double_push));
                }
            }
        }
    }
    list.count = count;
}

fn generateLeaperMoves(
    comptime side: types.Color,
    pos: *const position.Position,
    comptime piece_type: piece.PieceType,
    comptime attack_fn: fn (square.Square) bitboard.Bitboard,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    comptime masked: bool,
    forbidden: bitboard.Bitboard,
) usize {
    var pieces = pos.pieceBitboard(side, piece_type);
    if (pieces == 0) return start_count;
    const blocked = if (masked) pos.occupancyFor(side) | forbidden else pos.occupancyFor(side);
    const opp_occ = pos.occupancyFor(side.other());
    var count = start_count;

    while (pieces != 0) {
        const from = bitboard.popLsbUnchecked(&pieces);
        var targets = attack_fn(from) & ~blocked;
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            const flag: move_mod.MoveFlag = if ((opp_occ & bitboard.bit(to)) != 0) .capture else .quiet;
            appendMove(moves, &count, move_mod.Move.init(from, to, flag));
        }
    }
    return count;
}

fn generateTacticalLeaperMoves(
    comptime side: types.Color,
    pos: *const position.Position,
    comptime piece_type: piece.PieceType,
    comptime attack_fn: fn (square.Square) bitboard.Bitboard,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    comptime masked: bool,
    forbidden: bitboard.Bitboard,
) usize {
    var pieces = pos.pieceBitboard(side, piece_type);
    if (pieces == 0) return start_count;
    const opp_occ = if (masked) pos.occupancyFor(side.other()) & ~forbidden else pos.occupancyFor(side.other());
    var count = start_count;

    while (pieces != 0) {
        const from = bitboard.popLsbUnchecked(&pieces);
        var targets = attack_fn(from) & opp_occ;
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            appendMove(moves, &count, move_mod.Move.init(from, to, .capture));
        }
    }
    return count;
}

fn generateSliderMoves(
    comptime side: types.Color,
    pos: *const position.Position,
    comptime piece_type: piece.PieceType,
    comptime attack_fn: fn (square.Square, bitboard.Bitboard) bitboard.Bitboard,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    comptime masked: bool,
    forbidden: bitboard.Bitboard,
) usize {
    var pieces = pos.pieceBitboard(side, piece_type);
    if (pieces == 0) return start_count;
    const blocked = if (masked) pos.occupancyFor(side) | forbidden else pos.occupancyFor(side);
    const opp_occ = pos.occupancyFor(side.other());
    const occupied = pos.occupancy();
    var count = start_count;

    while (pieces != 0) {
        const from = bitboard.popLsbUnchecked(&pieces);
        var targets = attack_fn(from, occupied) & ~blocked;
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            const flag: move_mod.MoveFlag = if ((opp_occ & bitboard.bit(to)) != 0) .capture else .quiet;
            appendMove(moves, &count, move_mod.Move.init(from, to, flag));
        }
    }
    return count;
}

fn generateTacticalSliderMoves(
    comptime side: types.Color,
    pos: *const position.Position,
    comptime piece_type: piece.PieceType,
    comptime attack_fn: fn (square.Square, bitboard.Bitboard) bitboard.Bitboard,
    moves: *[move_mod.MAX_MOVES]move_mod.Move,
    start_count: usize,
    comptime masked: bool,
    forbidden: bitboard.Bitboard,
) usize {
    var pieces = pos.pieceBitboard(side, piece_type);
    if (pieces == 0) return start_count;
    const opp_occ = if (masked) pos.occupancyFor(side.other()) & ~forbidden else pos.occupancyFor(side.other());
    const occupied = pos.occupancy();
    var count = start_count;

    while (pieces != 0) {
        const from = bitboard.popLsbUnchecked(&pieces);
        var targets = attack_fn(from, occupied) & opp_occ;
        while (targets != 0) {
            const to = bitboard.popLsbUnchecked(&targets);
            appendMove(moves, &count, move_mod.Move.init(from, to, .capture));
        }
    }
    return count;
}

fn generateCastlingMoves(comptime side: types.Color, pos: *const position.Position, list: *move_mod.MoveList) void {
    if (side == .white) {
        if (pos.pieceAt(.e1) == .white_king and !attacks.isInCheck(pos, .white)) {
            if (pos.castling_rights.white_king_side and
                pos.pieceAt(.h1) == .white_rook and
                !pos.isSquareOccupied(.f1) and
                !pos.isSquareOccupied(.g1) and
                !attacks.isSquareAttacked(pos, .f1, .black) and
                !attacks.isSquareAttacked(pos, .g1, .black))
            {
                list.add(move_mod.Move.init(.e1, .g1, .castle));
            }
            if (pos.castling_rights.white_queen_side and
                pos.pieceAt(.a1) == .white_rook and
                !pos.isSquareOccupied(.b1) and
                !pos.isSquareOccupied(.c1) and
                !pos.isSquareOccupied(.d1) and
                !attacks.isSquareAttacked(pos, .d1, .black) and
                !attacks.isSquareAttacked(pos, .c1, .black))
            {
                list.add(move_mod.Move.init(.e1, .c1, .castle));
            }
        }
    } else {
        if (pos.pieceAt(.e8) == .black_king and !attacks.isInCheck(pos, .black)) {
            if (pos.castling_rights.black_king_side and
                pos.pieceAt(.h8) == .black_rook and
                !pos.isSquareOccupied(.f8) and
                !pos.isSquareOccupied(.g8) and
                !attacks.isSquareAttacked(pos, .f8, .white) and
                !attacks.isSquareAttacked(pos, .g8, .white))
            {
                list.add(move_mod.Move.init(.e8, .g8, .castle));
            }
            if (pos.castling_rights.black_queen_side and
                pos.pieceAt(.a8) == .black_rook and
                !pos.isSquareOccupied(.b8) and
                !pos.isSquareOccupied(.c8) and
                !pos.isSquareOccupied(.d8) and
                !attacks.isSquareAttacked(pos, .d8, .white) and
                !attacks.isSquareAttacked(pos, .c8, .white))
            {
                list.add(move_mod.Move.init(.e8, .c8, .castle));
            }
        }
    }
}

test "start position has 20 pseudo legal moves" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.startpos();
    var list = move_mod.MoveList.init();
    generate(&pos, &list);
    try std.testing.expectEqual(@as(usize, 20), list.count);
}

test "pseudo legal generator includes promotion choices" {
    var pos = position.Position.empty();
    pos.setPiece(.e1, .white_king);
    pos.setPiece(.e8, .black_king);
    pos.setPiece(.a7, .white_pawn);
    pos.side_to_move = .white;

    var list = move_mod.MoveList.init();
    generate(&pos, &list);

    var promotions: usize = 0;
    for (list.slice()) |mv| {
        if (mv.from == .a7 and mv.to == .a8 and mv.isPromotion()) promotions += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), promotions);
}

test "pseudo legal generator includes castling when path is clear and safe" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    var list = move_mod.MoveList.init();
    generate(&pos, &list);

    var found_short = false;
    var found_long = false;
    for (list.slice()) |mv| {
        if (mv.from == .e1 and mv.to == .g1 and mv.flag == .castle) found_short = true;
        if (mv.from == .e1 and mv.to == .c1 and mv.flag == .castle) found_long = true;
    }
    try std.testing.expect(found_short);
    try std.testing.expect(found_long);
}

test "tactical pseudo legal generator keeps captures and promotions only" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("4k3/P7/8/3pP3/8/8/8/4K3 w - d6 0 1");
    var list = move_mod.MoveList.init();
    generateTactical(&pos, &list);

    var found_quiet_promotion = false;
    var found_en_passant = false;
    for (list.slice()) |mv| {
        try std.testing.expect(mv.isCapture() or mv.isPromotion());
        if (mv.from == .a7 and mv.to == .a8 and mv.flag == .promo_queen) found_quiet_promotion = true;
        if (mv.from == .e5 and mv.to == .d6 and mv.flag == .en_passant) found_en_passant = true;
    }
    try std.testing.expect(found_quiet_promotion);
    try std.testing.expect(found_en_passant);
}
