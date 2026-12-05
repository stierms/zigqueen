const std = @import("std");
const attacks = @import("attacks.zig");
const bitboard = @import("../core/bitboard.zig");
const move_mod = @import("../core/move.zig");
const piece = @import("../core/piece.zig");
const position = @import("../core/position.zig");
const square = @import("../core/square.zig");
const types = @import("../core/types.zig");
const zobrist = @import("../core/zobrist.zig");

pub const StateInfo = struct {
    captured_piece: piece.Piece = .none,
    moved_piece: piece.Piece = .none,
    previous_en_passant: ?square.Square = null,
    previous_castling_rights: position.CastlingRights = .{},
    previous_halfmove_clock: u16 = 0,
    previous_fullmove_number: u16 = 1,
    previous_zobrist_key: u64 = 0,
    previous_sub_keys: [5]u64 = [_]u64{0} ** 5,
};

pub inline fn isIrreversibleMove(moving_piece: piece.Piece, mv: move_mod.Move) bool {
    const flag = @intFromEnum(mv.flag);
    return moving_piece.pieceType() == .pawn or
        flag == @intFromEnum(move_mod.MoveFlag.capture) or
        flag == @intFromEnum(move_mod.MoveFlag.en_passant) or
        flag >= @intFromEnum(move_mod.MoveFlag.promo_knight_capture);
}

/// Returns the position's NEW zobrist key. The value is live in a register at
/// the end of applyMove's xor chain; returning it lets hot callers (negamax /
/// qsearch move loops) feed their TT prefetches and repetition push
/// from the register instead of reloading `pos.zobrist_key` — a load that had
/// to wait on the store makeMove just issued (7.9% of negamax's middlegame
/// samples, ~5% endgame, at the post-make reload cluster 0x30de3f1..0x30de413).
pub fn makeMove(pos: *position.Position, mv: move_mod.Move, state: *StateInfo) align(64) u64 { // align(64): pins hot entry placement (layout stability, not call speed)
    const side = pos.side_to_move;
    const moving_piece = pos.pieceAt(mv.from);
    std.debug.assert(moving_piece != .none);

    state.moved_piece = moving_piece;
    state.previous_en_passant = pos.en_passant;
    state.previous_castling_rights = pos.castling_rights;
    state.previous_halfmove_clock = pos.halfmove_clock;
    state.previous_fullmove_number = pos.fullmove_number;
    state.previous_zobrist_key = pos.zobrist_key;
    state.previous_sub_keys = .{
        pos.sub_keys[0],
        pos.sub_keys[1],
        pos.sub_keys[2],
        pos.sub_keys[3],
        pos.sub_keys[4],
    };

    return applyMove(pos, mv, moving_piece, side, &state.captured_piece);
}

/// Clears a target that no legal en passant capture can use, with its key
/// (fp2-ground P7 / D3): a capturer pinned to its king (along the rank the
/// two pawns leave, or along a diagonal or file), or a check the capture
/// does not answer, leaves no target, so the position has the key it has
/// when reached without the double push and its repetitions are counted.
/// Cold: only after a double push beside an enemy pawn.
pub noinline fn dropIllegalEnPassant(pos: *position.Position) void {
    @branchHint(.cold);
    const ep = pos.en_passant orelse return;
    if (@import("legal.zig").enPassantLegal(pos)) return;
    pos.zobrist_key ^= zobrist.EN_PASSANT_FILE_KEYS[ep.file()];
    pos.en_passant = null;
}

/// The zobrist key `makeMove(pos, mv)` would produce, for prefetch hints only.
/// Exact for quiet moves, captures and double pushes that change no castling
/// right; castling, en passant, promotions and right-changing moves give a
/// near key, i.e. a wasted hint. Callers must never use it for anything but a
/// prefetch address, so it cannot change any search result.
pub inline fn prefetchKeyAfter(pos: *const position.Position, mv: move_mod.Move) u64 {
    const to = @intFromEnum(mv.to);
    const moving_row = zobrist.pieceSquareRow(@intFromEnum(pos.pieceAt(mv.from)));
    // Row 12 (Piece.none) is all zeros, so a quiet move's target adds nothing.
    const captured_row = zobrist.pieceSquareRow(@intFromEnum(pos.pieceAt(mv.to)));
    var key = pos.zobrist_key ^ zobrist.SIDE_TO_MOVE_KEY ^ moving_row[@intFromEnum(mv.from)] ^ moving_row[to] ^ captured_row[to];
    if (pos.en_passant) |ep| key ^= zobrist.EN_PASSANT_FILE_KEYS[ep.file()];
    if (mv.flag == .double_push and doublePushTargetCapturable(pos, pos.side_to_move, mv)) key ^= zobrist.EN_PASSANT_FILE_KEYS[mv.to.file()];
    return key;
}

/// Whether the target square a double push of `side` leaves behind can be
/// taken en passant, i.e. an enemy pawn stands beside the pushed pawn (the
/// squares a `side` pawn on the target would attack). Only then is the
/// target recorded: a target no pawn can use is not part of the position,
/// and recording it gave identical positions two keys (missed repetitions,
/// unshared TT entries; C-EP-KEY). Pseudo-legal; makeMove then drops a
/// target no legal capture can use (dropIllegalEnPassant), which
/// prefetchKeyAfter does not see (a wasted hint only).
pub inline fn doublePushTargetCapturable(pos: *const position.Position, side: types.Color, mv: move_mod.Move) bool {
    const target = betweenSquare(mv.from, mv.to);
    return (attacks.pawnAttacksFrom(side, target) & pos.pieceBitboard(side.other(), .pawn)) != 0;
}

pub fn makeMoveForLegality(pos: *position.Position, mv: move_mod.Move) void {
    const side = pos.side_to_move;
    const moving_piece = pos.pieceAt(mv.from);
    std.debug.assert(moving_piece != .none);

    switch (mv.flag) {
        .quiet, .double_push => movePieceWithoutHash(pos, moving_piece, mv.from, mv.to),
        .capture => {
            const captured_piece = pos.pieceAt(mv.to);
            removePieceWithoutHash(pos, captured_piece, mv.to);
            movePieceWithoutHash(pos, moving_piece, mv.from, mv.to);
        },
        .en_passant => {
            const capture_square = enPassantCapturedPawnSquare(side, mv.to);
            const captured_piece = pos.pieceAt(capture_square);
            removePieceWithoutHash(pos, captured_piece, capture_square);
            movePieceWithoutHash(pos, moving_piece, mv.from, mv.to);
        },
        .castle => {
            movePieceWithoutHash(pos, moving_piece, mv.from, mv.to);
            applyCastleRookMoveWithoutHash(pos, side, mv.to);
        },
        .promo_knight,
        .promo_bishop,
        .promo_rook,
        .promo_queen,
        => {
            removePieceWithoutHash(pos, moving_piece, mv.from);
            addPieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
        },
        .promo_knight_capture,
        .promo_bishop_capture,
        .promo_rook_capture,
        .promo_queen_capture,
        => {
            const captured_piece = pos.pieceAt(mv.to);
            removePieceWithoutHash(pos, captured_piece, mv.to);
            removePieceWithoutHash(pos, moving_piece, mv.from);
            addPieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
        },
    }
}

/// Apply `mv` to piece placement (`pieces`, `occupancies`, `occupied`, `mailbox`,
/// `king_squares`) and `side_to_move` ONLY — no Zobrist hashing, sub-keys,
/// castling rights, en passant, or clocks. Used by lazy NNUE accumulator
/// materialization (`eval/backend.zig`) when replaying a scratch board.
pub noinline fn makeMoveBoardOnly(pos: *position.Position, mv: move_mod.Move) void {
    const side = pos.side_to_move;
    const moving_piece = pos.pieceAt(mv.from);
    std.debug.assert(moving_piece != .none);

    if (@intFromEnum(mv.flag) < @intFromEnum(move_mod.MoveFlag.castle)) {
        const captured = pos.pieceAt(mv.to);
        std.debug.assert((captured != .none) == (mv.flag == .capture));
        removeIfAnyWithoutHashNoMailbox(pos, captured, mv.to);
        movePieceWithoutHashOntoCleared(pos, moving_piece, mv.from, mv.to);
    } else switch (mv.flag) {
        .quiet, .capture, .double_push => unreachable,
        .en_passant => {
            const capture_square = enPassantCapturedPawnSquare(side, mv.to);
            removePieceWithoutHash(pos, pos.pieceAt(capture_square), capture_square);
            movePieceWithoutHash(pos, moving_piece, mv.from, mv.to);
        },
        .castle => {
            movePieceWithoutHash(pos, moving_piece, mv.from, mv.to);
            applyCastleRookMoveWithoutHash(pos, side, mv.to);
        },
        .promo_knight,
        .promo_bishop,
        .promo_rook,
        .promo_queen,
        => {
            removePieceWithoutHash(pos, moving_piece, mv.from);
            addPieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
        },
        .promo_knight_capture,
        .promo_bishop_capture,
        .promo_rook_capture,
        .promo_queen_capture,
        => {
            removePieceWithoutHash(pos, pos.pieceAt(mv.to), mv.to);
            removePieceWithoutHash(pos, moving_piece, mv.from);
            addPieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
        },
    }
    pos.side_to_move = side.other();
}

/// Undo `mv` on piece placement and `side_to_move` ONLY (companion to
/// `makeMoveBoardOnly` for lazy NNUE accumulator materialization). Reads only
/// `state.moved_piece` and `state.captured_piece`.
pub noinline fn unmakeMoveBoardOnly(pos: *position.Position, mv: move_mod.Move, state: *const StateInfo) void {
    const side = pos.side_to_move.other();
    pos.side_to_move = side;

    if (@intFromEnum(mv.flag) < @intFromEnum(move_mod.MoveFlag.castle)) {
        undoNormalBranchless(pos, mv, state);
    } else switch (mv.flag) {
        .quiet, .capture, .double_push => unreachable,
        .en_passant => {
            movePieceWithoutHash(pos, state.moved_piece, mv.to, mv.from);
            restoreCaptured(pos, state.captured_piece, enPassantCapturedPawnSquare(side, mv.to));
        },
        .castle => {
            movePieceWithoutHash(pos, state.moved_piece, mv.to, mv.from);
            undoCastleRookMove(pos, side, mv.to);
        },
        .promo_knight,
        .promo_bishop,
        .promo_rook,
        .promo_queen,
        => {
            removePieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
            addPieceWithoutHash(pos, state.moved_piece, mv.from);
        },
        .promo_knight_capture,
        .promo_bishop_capture,
        .promo_rook_capture,
        .promo_queen_capture,
        => {
            removePieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
            addPieceWithoutHash(pos, state.moved_piece, mv.from);
            restoreCaptured(pos, state.captured_piece, mv.to);
        },
    }
}

pub fn unmakeMove(pos: *position.Position, mv: move_mod.Move, state: *const StateInfo) align(64) void { // align(64): pins hot entry placement (layout stability, not call speed)
    const side = pos.side_to_move.other();

    pos.side_to_move = side;
    pos.castling_rights = state.previous_castling_rights;
    pos.en_passant = state.previous_en_passant;
    pos.halfmove_clock = state.previous_halfmove_clock;
    pos.fullmove_number = state.previous_fullmove_number;

    if (@intFromEnum(mv.flag) < @intFromEnum(move_mod.MoveFlag.castle)) {
        // Quiet, capture and double push share one branch-free path: the
        // captured piece is .none unless the move captured (see undoNormalBranchless).
        undoNormalBranchless(pos, mv, state);
    } else switch (mv.flag) {
        .quiet, .capture, .double_push => unreachable,
        .en_passant => {
            movePieceWithoutHash(pos, state.moved_piece, mv.to, mv.from);
            restoreCaptured(pos, state.captured_piece, enPassantCapturedPawnSquare(side, mv.to));
        },
        .castle => {
            movePieceWithoutHash(pos, state.moved_piece, mv.to, mv.from);
            undoCastleRookMove(pos, side, mv.to);
        },
        .promo_knight,
        .promo_bishop,
        .promo_rook,
        .promo_queen,
        => {
            removePieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
            addPieceWithoutHash(pos, state.moved_piece, mv.from);
        },
        .promo_knight_capture,
        .promo_bishop_capture,
        .promo_rook_capture,
        .promo_queen_capture,
        => {
            removePieceWithoutHash(pos, promotedPiece(side, mv), mv.to);
            addPieceWithoutHash(pos, state.moved_piece, mv.from);
            restoreCaptured(pos, state.captured_piece, mv.to);
        },
    }

    pos.zobrist_key = state.previous_zobrist_key;
    inline for (0..5) |i| pos.sub_keys[i] = state.previous_sub_keys[i];
}

pub fn makeNullMove(pos: *position.Position, state: *StateInfo) void {
    const side = pos.side_to_move;

    state.captured_piece = .none;
    state.moved_piece = .none;
    state.previous_en_passant = pos.en_passant;
    state.previous_castling_rights = pos.castling_rights;
    state.previous_halfmove_clock = pos.halfmove_clock;
    state.previous_fullmove_number = pos.fullmove_number;
    state.previous_zobrist_key = pos.zobrist_key;

    if (pos.en_passant) |ep| pos.zobrist_key ^= zobrist.EN_PASSANT_FILE_KEYS[ep.file()];
    pos.en_passant = null;
    pos.halfmove_clock += 1;
    if (side == .black) pos.fullmove_number += 1;
    pos.side_to_move = side.other();
    pos.zobrist_key ^= zobrist.SIDE_TO_MOVE_KEY;
}

pub fn unmakeNullMove(pos: *position.Position, state: *const StateInfo) void {
    pos.side_to_move = pos.side_to_move.other();
    pos.castling_rights = state.previous_castling_rights;
    pos.en_passant = state.previous_en_passant;
    pos.halfmove_clock = state.previous_halfmove_clock;
    pos.fullmove_number = state.previous_fullmove_number;
    pos.zobrist_key = state.previous_zobrist_key;
}

fn applyMove(
    pos: *position.Position,
    mv: move_mod.Move,
    moving_piece: piece.Piece,
    side: types.Color,
    captured_piece: *piece.Piece,
) u64 {
    const opponent = side.other();

    if (pos.en_passant) |ep| pos.zobrist_key ^= zobrist.EN_PASSANT_FILE_KEYS[ep.file()];
    pos.en_passant = null;
    pos.side_to_move = opponent;

    // Branch-free clock updates: reset (all-zero mask) on an irreversible
    // move, else count; the full-move number steps after Black's move.
    const keep_clock: u16 = @intFromBool(!isIrreversibleMove(moving_piece, mv));
    pos.halfmove_clock = (pos.halfmove_clock +% 1) & (0 -% keep_clock);
    pos.fullmove_number += @intFromBool(side == .black);

    const flag = @intFromEnum(mv.flag);
    if (flag < @intFromEnum(move_mod.MoveFlag.castle)) {
        // Quiet, capture and double push share one branch-free path: the
        // target holds the captured piece, or .none for the two quiet kinds,
        // and removing .none changes nothing (removeIfAnyNoMailbox).
        const captured = pos.pieceAt(mv.to);
        std.debug.assert((captured != .none) == (mv.flag == .capture));
        captured_piece.* = captured;
        removeIfAnyNoMailbox(pos, captured, mv.to);
        movePieceOntoCleared(pos, moving_piece, mv.from, mv.to);
        if (flag == @intFromEnum(move_mod.MoveFlag.double_push)) {
            @branchHint(.unlikely);
            std.debug.assert(moving_piece == .white_pawn or moving_piece == .black_pawn);
            std.debug.assert(captured == .none);
            // A double pawn push never affects castling rights; finalize key
            // and drop an illegal en passant target here so the common tail
            // never needs to inspect `pos.en_passant` or `mv.flag`.
            pos.zobrist_key ^= zobrist.SIDE_TO_MOVE_KEY;
            if (doublePushTargetCapturable(pos, side, mv)) {
                const ep = betweenSquare(mv.from, mv.to);
                pos.en_passant = ep;
                pos.zobrist_key ^= zobrist.EN_PASSANT_FILE_KEYS[ep.file()];
                dropIllegalEnPassant(pos);
            }
            return pos.zobrist_key;
        }
    } else switch (mv.flag) {
        .quiet, .capture, .double_push => unreachable,
        .en_passant => {
            const capture_square = enPassantCapturedPawnSquare(side, mv.to);
            captured_piece.* = pos.pieceAt(capture_square);
            removePiece(pos, captured_piece.*, capture_square);
            movePiece(pos, moving_piece, mv.from, mv.to);
        },
        .castle => {
            captured_piece.* = .none;
            movePiece(pos, moving_piece, mv.from, mv.to);
            applyCastleRookMove(pos, side, mv.to);
        },
        .promo_knight,
        .promo_bishop,
        .promo_rook,
        .promo_queen,
        => {
            captured_piece.* = .none;
            removePiece(pos, moving_piece, mv.from);
            addPiece(pos, promotedPiece(side, mv), mv.to);
        },
        .promo_knight_capture,
        .promo_bishop_capture,
        .promo_rook_capture,
        .promo_queen_capture,
        => {
            captured_piece.* = pos.pieceAt(mv.to);
            removePiece(pos, captured_piece.*, mv.to);
            removePiece(pos, moving_piece, mv.from);
            addPiece(pos, promotedPiece(side, mv), mv.to);
        },
    }

    // Castling rights lost to this move (see KING_RIGHTS): the mover's, and a
    // rook captured on its home corner. An en passant capture takes a pawn,
    // which owns no right, so `mv.to` serves as its capture square here.
    // Once both sides have lost castling rights (most middlegame/endgame
    // subtrees), `rights == 0` stays constant and skips all five table loads
    // plus both castling Zobrist key loads.
    var key = pos.zobrist_key ^ zobrist.SIDE_TO_MOVE_KEY;
    const rights: u4 = @bitCast(pos.castling_rights);
    if (rights != 0) {
        const lost = KING_RIGHTS[@intFromEnum(moving_piece)] |
            (CORNER_RIGHT[@intFromEnum(mv.from)] & ROOK_RIGHTS[@intFromEnum(moving_piece)]) |
            (CORNER_RIGHT[@intFromEnum(mv.to)] & ROOK_RIGHTS[@intFromEnum(captured_piece.*)]);
        const new_rights = rights & ~lost;
        if (new_rights != rights) {
            pos.castling_rights = @bitCast(new_rights);
            key ^= zobrist.CASTLING_KEYS[rights] ^ zobrist.CASTLING_KEYS[new_rights];
        }
    }
    pos.zobrist_key = key;
    return key;
}

// Castling-right bits (`position.CastlingRights` as u4: white king side 1,
// white queen side 2, black king side 4, black queen side 8) that a piece can
// remove, indexed by `piece.Piece`. A king's move removes both of its side's
// rights wherever it starts. A rook removes the right of its own home corner
// when it leaves that corner or is captured on it: CORNER_RIGHT names the
// corner's right and ROOK_RIGHTS keeps it only for the rook of that side
// (a white rook on a8 removes nothing). Same rights as the per-piece
// switches these tables replaced, without their jump table.
const KING_RIGHTS = blk: {
    var table = [_]u4{0} ** 13;
    table[@intFromEnum(piece.Piece.white_king)] = 0b0011;
    table[@intFromEnum(piece.Piece.black_king)] = 0b1100;
    break :blk table;
};
const ROOK_RIGHTS = blk: {
    var table = [_]u4{0} ** 13;
    table[@intFromEnum(piece.Piece.white_rook)] = 0b0011;
    table[@intFromEnum(piece.Piece.black_rook)] = 0b1100;
    break :blk table;
};
const CORNER_RIGHT = blk: {
    var table = [_]u4{0} ** 64;
    table[@intFromEnum(square.Square.h1)] = 0b0001;
    table[@intFromEnum(square.Square.a1)] = 0b0010;
    table[@intFromEnum(square.Square.h8)] = 0b0100;
    table[@intFromEnum(square.Square.a8)] = 0b1000;
    break :blk table;
};

/// The square a double push passes: same file, middle rank, i.e. the mean of
/// the two indices (they differ by exactly 16).
fn betweenSquare(from: square.Square, to: square.Square) square.Square {
    std.debug.assert(((@as(u7, @intFromEnum(from)) + @intFromEnum(to)) & 1) == 0);
    return @enumFromInt(@as(u6, @intCast((@as(u7, @intFromEnum(from)) + @intFromEnum(to)) >> 1)));
}

/// The pawn an en passant capture to `destination` removes: one rank behind it
/// from the capturer's side (index - 8 for White, + 8 for Black).
fn enPassantCapturedPawnSquare(side: types.Color, destination: square.Square) square.Square {
    const index: u6 = @intFromEnum(destination);
    return @enumFromInt(switch (side) {
        .white => index - 8,
        .black => index + 8,
    });
}

fn applyCastleRookMove(pos: *position.Position, side: types.Color, king_destination: square.Square) void {
    switch (side) {
        .white => switch (king_destination) {
            .g1 => movePiece(pos, .white_rook, .h1, .f1),
            .c1 => movePiece(pos, .white_rook, .a1, .d1),
            else => unreachable,
        },
        .black => switch (king_destination) {
            .g8 => movePiece(pos, .black_rook, .h8, .f8),
            .c8 => movePiece(pos, .black_rook, .a8, .d8),
            else => unreachable,
        },
    }
}

fn applyCastleRookMoveWithoutHash(pos: *position.Position, side: types.Color, king_destination: square.Square) void {
    switch (side) {
        .white => switch (king_destination) {
            .g1 => movePieceWithoutHash(pos, .white_rook, .h1, .f1),
            .c1 => movePieceWithoutHash(pos, .white_rook, .a1, .d1),
            else => unreachable,
        },
        .black => switch (king_destination) {
            .g8 => movePieceWithoutHash(pos, .black_rook, .h8, .f8),
            .c8 => movePieceWithoutHash(pos, .black_rook, .a8, .d8),
            else => unreachable,
        },
    }
}

fn undoCastleRookMove(pos: *position.Position, side: types.Color, king_destination: square.Square) void {
    switch (side) {
        .white => switch (king_destination) {
            .g1 => movePieceWithoutHash(pos, .white_rook, .f1, .h1),
            .c1 => movePieceWithoutHash(pos, .white_rook, .d1, .a1),
            else => unreachable,
        },
        .black => switch (king_destination) {
            .g8 => movePieceWithoutHash(pos, .black_rook, .f8, .h8),
            .c8 => movePieceWithoutHash(pos, .black_rook, .d8, .a8),
            else => unreachable,
        },
    }
}

fn promotedPiece(side: types.Color, mv: move_mod.Move) piece.Piece {
    return piece.Piece.make(side, mv.promotionPieceType().?);
}

fn addPiece(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    const pi = @intFromEnum(p);
    const key = zobrist.pieceSquareRow(pi)[@intFromEnum(sq)];
    pos.zobrist_key ^= key;
    pos.sub_keys[zobrist.SUB_GROUP_A[pi]] ^= key;
    pos.sub_keys[zobrist.SUB_GROUP_B[pi]] ^= key;
    addPieceWithoutHash(pos, p, sq);
}

fn removePiece(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    const pi = @intFromEnum(p);
    const key = zobrist.pieceSquareRow(pi)[@intFromEnum(sq)];
    pos.zobrist_key ^= key;
    pos.sub_keys[zobrist.SUB_GROUP_A[pi]] ^= key;
    pos.sub_keys[zobrist.SUB_GROUP_B[pi]] ^= key;
    removePieceWithoutHash(pos, p, sq);
}

fn movePiece(pos: *position.Position, p: piece.Piece, from: square.Square, to: square.Square) void {
    std.debug.assert(p != .none);
    std.debug.assert(pos.pieceAt(from) == p);
    std.debug.assert(pos.pieceAt(to) == .none);

    const from_index = @intFromEnum(from);
    const to_index = @intFromEnum(to);
    const from_mask = @as(bitboard.Bitboard, 1) << from_index;
    const to_mask = @as(bitboard.Bitboard, 1) << to_index;
    const delta = from_mask | to_mask;
    const piece_index = @intFromEnum(p);
    const ci = pieceColorIndex(p);

    const key_row = zobrist.pieceSquareRow(piece_index);
    const key_delta = key_row[from_index] ^ key_row[to_index];
    pos.zobrist_key ^= key_delta;
    pos.sub_keys[zobrist.SUB_GROUP_A[piece_index]] ^= key_delta;
    pos.sub_keys[zobrist.SUB_GROUP_B[piece_index]] ^= key_delta;
    pieceSlot(pos, p).* ^= delta;
    pos.occupancies[ci] ^= delta;
    pos.occupied ^= delta;
    pos.mailbox[from_index] = .none;
    pos.mailbox[to_index] = p;
    updateKingSquareForMove(pos, p, to);
}

fn addPieceWithoutHash(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    std.debug.assert(p != .none);
    std.debug.assert(pos.pieceAt(sq) == .none);

    const mask = bitboard.bit(sq);
    const ci = pieceColorIndex(p);

    pieceSlot(pos, p).* |= mask;
    pos.occupancies[ci] |= mask;
    pos.occupied |= mask;
    pos.mailbox[@intFromEnum(sq)] = p;
    updateKingSquareForAdd(pos, p, sq);
}

fn removePieceWithoutHash(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    std.debug.assert(p != .none);
    std.debug.assert(pos.pieceAt(sq) == p);

    const mask = bitboard.bit(sq);
    const ci = pieceColorIndex(p);

    pieceSlot(pos, p).* &= ~mask;
    pos.occupancies[ci] &= ~mask;
    pos.occupied &= ~mask;
    pos.mailbox[@intFromEnum(sq)] = .none;
    updateKingSquareForRemove(pos, p);
}

fn movePieceWithoutHash(pos: *position.Position, p: piece.Piece, from: square.Square, to: square.Square) void {
    std.debug.assert(p != .none);
    std.debug.assert(pos.pieceAt(from) == p);
    std.debug.assert(pos.pieceAt(to) == .none);

    const from_mask = bitboard.bit(from);
    const to_mask = bitboard.bit(to);
    const delta = from_mask | to_mask;
    const ci = pieceColorIndex(p);

    pieceSlot(pos, p).* ^= delta;
    pos.occupancies[ci] ^= delta;
    pos.occupied ^= delta;
    pos.mailbox[@intFromEnum(from)] = .none;
    pos.mailbox[@intFromEnum(to)] = p;
    updateKingSquareForMove(pos, p, to);
}

fn restoreCaptured(pos: *position.Position, captured: piece.Piece, sq: square.Square) void {
    if (captured != .none) addPieceWithoutHash(pos, captured, sq);
}

/// `removePiece` for a piece that may be .none (then nothing changes: a zero
/// mask, the all-zero key row 12, and any valid bitboard slot), without a
/// branch on it. Omits writing `pos.mailbox[sq]` because the immediately
/// following `movePieceOntoCleared` overwrites `pos.mailbox[sq]`.
inline fn removeIfAnyNoMailbox(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    std.debug.assert(p != .white_king and p != .black_king);
    const sq_index = @intFromEnum(sq);
    const piece_index = @intFromEnum(p);
    const mask = (@as(bitboard.Bitboard, 1) << sq_index) & (0 -% @as(bitboard.Bitboard, @intFromBool(p != .none)));
    const cap_key = zobrist.pieceSquareRow(piece_index)[sq_index];
    pos.zobrist_key ^= cap_key;
    pos.sub_keys[zobrist.SUB_GROUP_A[piece_index]] ^= cap_key;
    pos.sub_keys[zobrist.SUB_GROUP_B[piece_index]] ^= cap_key;
    const flat: *[12]bitboard.Bitboard = @ptrCast(&pos.pieces);
    flat[@min(piece_index, 11)] &= ~mask;
    pos.occupancies[pieceColorIndex(p)] &= ~mask;
    pos.occupied &= ~mask;
}

/// `movePiece` when `to` has already been cleared from piece/occupancy bitboards
/// by `removeIfAnyNoMailbox` (mailbox[to] is overwritten directly here).
inline fn movePieceOntoCleared(pos: *position.Position, p: piece.Piece, from: square.Square, to: square.Square) void {
    std.debug.assert(p != .none);
    std.debug.assert(pos.pieceAt(from) == p);
    std.debug.assert((pos.occupied & bitboard.bit(to)) == 0);

    const from_index = @intFromEnum(from);
    const to_index = @intFromEnum(to);
    const from_mask = @as(bitboard.Bitboard, 1) << from_index;
    const to_mask = @as(bitboard.Bitboard, 1) << to_index;
    const delta = from_mask | to_mask;
    const piece_index = @intFromEnum(p);
    const ci = pieceColorIndex(p);

    const key_row = zobrist.pieceSquareRow(piece_index);
    const key_delta = key_row[from_index] ^ key_row[to_index];
    pos.zobrist_key ^= key_delta;
    pos.sub_keys[zobrist.SUB_GROUP_A[piece_index]] ^= key_delta;
    pos.sub_keys[zobrist.SUB_GROUP_B[piece_index]] ^= key_delta;
    pieceSlot(pos, p).* ^= delta;
    pos.occupancies[ci] ^= delta;
    pos.occupied ^= delta;
    pos.mailbox[from_index] = .none;
    pos.mailbox[to_index] = p;
    updateKingSquareForMove(pos, p, to);
}

/// `removeIfAnyNoMailbox` without updating Zobrist or sub-keys.
inline fn removeIfAnyWithoutHashNoMailbox(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    std.debug.assert(p != .white_king and p != .black_king);
    const sq_index = @intFromEnum(sq);
    const piece_index = @intFromEnum(p);
    const mask = (@as(bitboard.Bitboard, 1) << sq_index) & (0 -% @as(bitboard.Bitboard, @intFromBool(p != .none)));
    const flat: *[12]bitboard.Bitboard = @ptrCast(&pos.pieces);
    flat[@min(piece_index, 11)] &= ~mask;
    pos.occupancies[pieceColorIndex(p)] &= ~mask;
    pos.occupied &= ~mask;
}

/// `movePieceWithoutHash` when `to` has already been cleared from bitboards.
inline fn movePieceWithoutHashOntoCleared(pos: *position.Position, p: piece.Piece, from: square.Square, to: square.Square) void {
    std.debug.assert(p != .none);
    std.debug.assert(pos.pieceAt(from) == p);
    std.debug.assert((pos.occupied & bitboard.bit(to)) == 0);

    const from_mask = bitboard.bit(from);
    const to_mask = bitboard.bit(to);
    const delta = from_mask | to_mask;
    const ci = pieceColorIndex(p);

    pieceSlot(pos, p).* ^= delta;
    pos.occupancies[ci] ^= delta;
    pos.occupied ^= delta;
    pos.mailbox[@intFromEnum(from)] = .none;
    pos.mailbox[@intFromEnum(to)] = p;
    updateKingSquareForMove(pos, p, to);
}

/// Branch-free undo of quiet, capture, and double-push moves. Keeps the moved
/// and captured phases sequential so `unmakeMove` stays 0-push shrink-wrapped
/// on caller-saved registers, while eliminating the redundant intermediate
/// stores to `pos.occupied` and `pos.mailbox[to]`.
inline fn undoNormalBranchless(pos: *position.Position, mv: move_mod.Move, state: *const StateInfo) void {
    const moved = state.moved_piece;
    std.debug.assert(moved != .none);
    std.debug.assert(pos.pieceAt(mv.to) == moved);
    std.debug.assert(pos.pieceAt(mv.from) == .none);

    const to_index = @intFromEnum(mv.to);
    const from_index = @intFromEnum(mv.from);
    const to_mask = @as(bitboard.Bitboard, 1) << to_index;
    const from_mask = @as(bitboard.Bitboard, 1) << from_index;
    const delta = to_mask | from_mask;
    const flat: *[12]bitboard.Bitboard = @ptrCast(&pos.pieces);

    flat[@intFromEnum(moved)] ^= delta;
    pos.occupancies[pieceColorIndex(moved)] ^= delta;
    const occ_after_move = pos.occupied ^ delta;
    pos.mailbox[from_index] = moved;
    updateKingSquareForMove(pos, moved, mv.from);

    const captured = state.captured_piece;
    std.debug.assert(captured != .white_king and captured != .black_king);
    const cap_mask = to_mask & (0 -% @as(bitboard.Bitboard, @intFromBool(captured != .none)));
    flat[@min(@intFromEnum(captured), 11)] |= cap_mask;
    pos.occupancies[pieceColorIndex(captured)] |= cap_mask;
    pos.occupied = occ_after_move | cap_mask;
    pos.mailbox[to_index] = captured;
}

inline fn updateKingSquareForAdd(pos: *position.Position, p: piece.Piece, sq: square.Square) void {
    switch (p) {
        .white_king => pos.king_squares[@intFromEnum(types.Color.white)] = @intFromEnum(sq),
        .black_king => pos.king_squares[@intFromEnum(types.Color.black)] = @intFromEnum(sq),
        else => {},
    }
}

inline fn updateKingSquareForRemove(pos: *position.Position, p: piece.Piece) void {
    switch (p) {
        .white_king => pos.king_squares[@intFromEnum(types.Color.white)] = position.Position.KING_NONE,
        .black_king => pos.king_squares[@intFromEnum(types.Color.black)] = position.Position.KING_NONE,
        else => {},
    }
}

inline fn updateKingSquareForMove(pos: *position.Position, p: piece.Piece, to: square.Square) void {
    // True branchless single-byte update: eliminates both the previous
    // `[2]?Square` stack STLF stall (>55% of makeMove and >65% of unmakeMove)
    // and any branch mispredicts in king-active endgames.
    const slot = &pos.king_squares[pieceColorIndex(p)];
    const is_king: u8 = @intFromBool(p == .white_king) | @intFromBool(p == .black_king);
    const mask: u8 = 0 -% is_king;
    const cur = slot.*;
    slot.* = cur ^ ((cur ^ @as(u8, @intFromEnum(to))) & mask);
}

inline fn pieceColorIndex(p: piece.Piece) usize {
    return @intFromBool(@intFromEnum(p) >= 6);
}

/// The bitboard of piece `p`: `pieces[c][t]` is element `c * 6 + t` of the
/// contiguous [2][6] array, and that is exactly the `piece.Piece` encoding,
/// so the piece indexes it directly (no divide-by-6 split and re-multiply).
inline fn pieceSlot(pos: *position.Position, p: piece.Piece) *bitboard.Bitboard {
    std.debug.assert(@intFromEnum(p) < 12);
    const flat: *[12]bitboard.Bitboard = @ptrCast(&pos.pieces);
    return &flat[@intFromEnum(p)];
}

fn expectRoundTrip(fen_text: []const u8, mv: move_mod.Move) !void {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse(fen_text);
    const original = pos;
    var state = StateInfo{};
    _ = makeMove(&pos, mv, &state);
    unmakeMove(&pos, mv, &state);
    try std.testing.expect(position.Position.eql(&original, &pos));
}

fn findLegalMoveBySpec(pos: *const position.Position, from: square.Square, to: square.Square, flag: move_mod.MoveFlag) !move_mod.Move {
    const legal = @import("legal.zig");
    var list = move_mod.MoveList.init();
    legal.generate(pos, &list);
    for (list.slice()) |mv| {
        if (mv.from == from and mv.to == to and mv.flag == flag) return mv;
    }
    return error.MoveNotFound;
}

test "double push records and hashes the en passant target only when it can be used" {
    const fen = @import("../core/fen.zig");
    const zobrist_check = @import("../core/zobrist.zig");

    // Judge C repro: e4, then a knight shuffle back to the same position. The
    // key after the shuffle must equal the key right after e4 (it did not,
    // because only the first carried the unusable e3 target).
    var pos = try fen.startpos();
    var states: [5]StateInfo = undefined;
    const e4 = try findLegalMoveBySpec(&pos, .e2, .e4, .double_push);
    const after_e4 = makeMove(&pos, e4, &states[0]);
    try std.testing.expectEqual(@as(?square.Square, null), pos.en_passant);
    try std.testing.expectEqual(zobrist_check.hashPosition(&pos), after_e4);
    const shuffle = [_][2]square.Square{ .{ .g8, .f6 }, .{ .g1, .f3 }, .{ .f6, .g8 }, .{ .f3, .g1 } };
    for (shuffle, 1..) |pair, i| {
        const mv = try findLegalMoveBySpec(&pos, pair[0], pair[1], .quiet);
        _ = makeMove(&pos, mv, &states[i]);
    }
    try std.testing.expectEqual(after_e4, pos.zobrist_key);
    try std.testing.expectEqual(pos.zobrist_key, (try fen.parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 4 3")).zobrist_key);

    // An enemy pawn beside the pushed pawn: the target is real, both colours.
    var white_push = try fen.parse("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
    var state = StateInfo{};
    const key = makeMove(&white_push, try findLegalMoveBySpec(&white_push, .e2, .e4, .double_push), &state);
    try std.testing.expectEqual(@as(?square.Square, .e3), white_push.en_passant);
    try std.testing.expectEqual(zobrist_check.hashPosition(&white_push), key);
    var black_push = try fen.parse("4k3/2p5/8/1P6/8/8/8/4K3 b - - 0 1");
    _ = makeMove(&black_push, try findLegalMoveBySpec(&black_push, .c7, .c5, .double_push), &state);
    try std.testing.expectEqual(@as(?square.Square, .c6), black_push.en_passant);
    try std.testing.expectEqual(zobrist_check.hashPosition(&black_push), black_push.zobrist_key);
}

test "a double push beside a pinned pawn leaves no target, and its repetitions are counted" {
    const fen = @import("../core/fen.zig");
    const zobrist_check = @import("../core/zobrist.zig");
    const repetition = @import("../search/repetition.zig");
    // d4xe3 would open the fourth rank from h4 to the king on a4.
    var pos = try fen.parse("8/8/8/8/k2p3R/8/4P3/4K3 w - - 0 1");
    var states: [9]StateInfo = undefined;
    var history = repetition.History{};
    history.push(pos.zobrist_key);
    const line = [_][2]square.Square{ .{ .e2, .e4 }, .{ .a4, .a5 }, .{ .e1, .e2 }, .{ .a5, .a4 }, .{ .e2, .e1 }, .{ .a4, .a5 }, .{ .e1, .e2 }, .{ .a5, .a4 }, .{ .e2, .e1 } };
    for (line, 0..) |pair, i| {
        const flag: move_mod.MoveFlag = if (i == 0) .double_push else .quiet;
        const key = makeMove(&pos, try findLegalMoveBySpec(&pos, pair[0], pair[1], flag), &states[i]);
        try std.testing.expectEqual(zobrist_check.hashPosition(&pos), key);
        if (i == 0) {
            try std.testing.expectEqual(@as(?square.Square, null), pos.en_passant);
            try std.testing.expectEqual(key, (try fen.parse("8/8/8/8/k2pP2R/8/8/4K3 b - - 0 1")).zobrist_key);
        }
        history.push(key);
    }
    // The position after e2e4 has occurred three times: a claimable draw.
    try std.testing.expect(history.isClaimableCurrentRepetition(pos.halfmove_clock));

    // The same push with the capture legal (no rook on the fourth rank): the target stays.
    var free = try fen.parse("8/8/8/8/k2p4/8/4P3/4K2R w - - 0 1");
    const key = makeMove(&free, try findLegalMoveBySpec(&free, .e2, .e4, .double_push), &states[0]);
    try std.testing.expectEqual(@as(?square.Square, .e3), free.en_passant);
    try std.testing.expectEqual(zobrist_check.hashPosition(&free), key);
    try std.testing.expect(key != (try fen.parse("8/8/8/8/k2pP3/8/8/4K2R b - - 0 1")).zobrist_key);
}

test "prefetch key matches the made key for double pushes" {
    const fen = @import("../core/fen.zig");
    for ([_][]const u8{ "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "4k3/2p5/8/1P6/8/8/8/4K3 b - - 0 1", "4k3/2p5/8/8/8/8/8/4K3 b - - 0 1" }) |fen_text| {
        var pos = try fen.parse(fen_text);
        var list = move_mod.MoveList.init();
        @import("legal.zig").generate(&pos, &list);
        for (list.slice()) |mv| {
            if (mv.flag != .double_push) continue;
            const hinted = prefetchKeyAfter(&pos, mv);
            var state = StateInfo{};
            try std.testing.expectEqual(hinted, makeMove(&pos, mv, &state));
            unmakeMove(&pos, mv, &state);
        }
    }
}

test "quiet move round-trips exactly" {
    try expectRoundTrip("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", move_mod.Move.init(.e2, .e4, .double_push));
}

test "capture move round-trips exactly" {
    try expectRoundTrip("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", move_mod.Move.init(.e4, .d5, .capture));
}

test "castle move round-trips exactly" {
    try expectRoundTrip("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", move_mod.Move.init(.e1, .g1, .castle));
}

test "en passant move round-trips exactly" {
    try expectRoundTrip("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", move_mod.Move.init(.e5, .d6, .en_passant));
}

test "promotion capture round-trips exactly" {
    try expectRoundTrip("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", move_mod.Move.init(.a7, .b8, .promo_queen_capture));
}

test "null move round-trips exactly" {
    const fen = @import("../core/fen.zig");

    var pos = try fen.parse("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 7 12");
    const original = pos;
    var state = StateInfo{};

    makeNullMove(&pos, &state);
    try std.testing.expectEqual(types.Color.black, pos.side_to_move);
    try std.testing.expectEqual(@as(?square.Square, null), pos.en_passant);
    try std.testing.expectEqual(@as(u16, 8), pos.halfmove_clock);
    try std.testing.expectEqual(@as(u16, 12), pos.fullmove_number);

    unmakeNullMove(&pos, &state);
    try std.testing.expect(position.Position.eql(&original, &pos));
}

test "multi-move sequence make and unmake restores exact position" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.startpos();
    const original = pos;

    var moves: [4]move_mod.Move = undefined;
    var states: [4]StateInfo = undefined;

    moves[0] = try findLegalMoveBySpec(&pos, .e2, .e4, .double_push);
    _ = makeMove(&pos, moves[0], &states[0]);

    moves[1] = try findLegalMoveBySpec(&pos, .c7, .c5, .double_push);
    _ = makeMove(&pos, moves[1], &states[1]);

    moves[2] = try findLegalMoveBySpec(&pos, .g1, .f3, .quiet);
    _ = makeMove(&pos, moves[2], &states[2]);

    moves[3] = try findLegalMoveBySpec(&pos, .d7, .d6, .quiet);
    _ = makeMove(&pos, moves[3], &states[3]);

    var i: usize = moves.len;
    while (i > 0) {
        i -= 1;
        unmakeMove(&pos, moves[i], &states[i]);
    }

    try std.testing.expect(position.Position.eql(&original, &pos));
}

fn nextDeterministic(seed: *u64) u64 {
    seed.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = seed.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

test "deterministic legal sequence preserves hash integrity and round-trips" {
    const fen = @import("../core/fen.zig");
    const legal = @import("legal.zig");

    var pos = try fen.startpos();
    const original = pos;

    var moves: [128]move_mod.Move = undefined;
    var states: [128]StateInfo = undefined;
    var count: usize = 0;
    var seed: u64 = 0xC0FFEE_1234_5678;

    while (count < 64) {
        var list = move_mod.MoveList.init();
        legal.generate(&pos, &list);
        if (list.count == 0) break;

        const choice = @as(usize, @intCast(nextDeterministic(&seed) % list.count));
        const mv = list.slice()[choice];
        moves[count] = mv;
        _ = makeMove(&pos, mv, &states[count]);
        try std.testing.expectEqual(zobrist.hashPosition(&pos), pos.zobrist_key);
        try std.testing.expectEqual(zobrist.hashSubKeys(&pos), pos.sub_keys[0..5].*);
        count += 1;
    }

    while (count > 0) {
        count -= 1;
        unmakeMove(&pos, moves[count], &states[count]);
        try std.testing.expectEqual(zobrist.hashPosition(&pos), pos.zobrist_key);
        try std.testing.expectEqual(zobrist.hashSubKeys(&pos), pos.sub_keys[0..5].*);
    }

    try std.testing.expect(position.Position.eql(&original, &pos));
}

fn verifySubKeysWalk(pos: *position.Position, depth: u8) !void {
    try std.testing.expectEqual(zobrist.hashPosition(pos), pos.zobrist_key);
    try std.testing.expectEqual(zobrist.hashSubKeys(pos), pos.sub_keys[0..5].*);
    if (depth == 0) return;

    const legal = @import("legal.zig");
    var list = move_mod.MoveList.init();
    legal.generate(pos, &list);
    for (list.slice()) |mv| {
        var state: StateInfo = undefined;
        _ = makeMove(pos, mv, &state);
        try verifySubKeysWalk(pos, depth - 1);
        unmakeMove(pos, mv, &state);
        try std.testing.expectEqual(zobrist.hashPosition(pos), pos.zobrist_key);
        try std.testing.expectEqual(zobrist.hashSubKeys(pos), pos.sub_keys[0..5].*);
    }
}

test "incremental sub-hashes match full recomputation across perft trees and special moves" {
    const fen = @import("../core/fen.zig");
    const suites = [_]struct { fen: []const u8, depth: u8 }{
        .{ .fen = fen.STARTPOS_FEN, .depth = 3 },
        .{ .fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", .depth = 2 },
        .{ .fen = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", .depth = 2 },
        .{ .fen = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", .depth = 3 },
        .{ .fen = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", .depth = 2 },
    };
    for (suites) |suite| {
        var pos = try fen.parse(suite.fen);
        try verifySubKeysWalk(&pos, suite.depth);
    }
}

test "prefetchKeyAfter matches makeMove on quiet moves, captures and double pushes" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    var list = move_mod.MoveList.init();
    @import("legal.zig").generate(&pos, &list);
    var checked: usize = 0;
    for (list.slice()) |mv| {
        switch (mv.flag) {
            .quiet, .capture, .double_push => {},
            else => continue,
        }
        const moving = pos.pieceAt(mv.from);
        if (moving == .white_king or moving == .white_rook) continue;
        if (pos.pieceAt(mv.to) == .black_rook) continue;
        const predicted = prefetchKeyAfter(&pos, mv);
        var state: StateInfo = .{};
        const actual = makeMove(&pos, mv, &state);
        unmakeMove(&pos, mv, &state);
        try std.testing.expectEqual(actual, predicted);
        checked += 1;
    }
    try std.testing.expect(checked > 20);
}

test "makeMoveBoardOnly and unmakeMoveBoardOnly match full make/unmake piece placement" {
    const fen = @import("../core/fen.zig");
    const legal = @import("legal.zig");
    const fens = [_][]const u8{
        fen.STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/P7/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    };
    for (fens) |f| {
        const base = try fen.parse(f);
        var list = move_mod.MoveList.init();
        legal.generate(&base, &list);
        for (list.slice()) |mv| {
            var full = base;
            var board = base;
            var state: StateInfo = .{};
            _ = makeMove(&full, mv, &state);
            makeMoveBoardOnly(&board, mv);
            try std.testing.expectEqual(full.pieces, board.pieces);
            try std.testing.expectEqual(full.occupancies, board.occupancies);
            try std.testing.expectEqual(full.occupied, board.occupied);
            try std.testing.expectEqual(full.mailbox, board.mailbox);
            try std.testing.expectEqual(full.king_squares, board.king_squares);
            try std.testing.expectEqual(full.side_to_move, board.side_to_move);

            unmakeMove(&full, mv, &state);
            unmakeMoveBoardOnly(&board, mv, &state);
            try std.testing.expectEqual(base.pieces, board.pieces);
            try std.testing.expectEqual(base.occupancies, board.occupancies);
            try std.testing.expectEqual(base.occupied, board.occupied);
            try std.testing.expectEqual(base.mailbox, board.mailbox);
            try std.testing.expectEqual(base.king_squares, board.king_squares);
            try std.testing.expectEqual(base.side_to_move, board.side_to_move);
        }
    }
}
