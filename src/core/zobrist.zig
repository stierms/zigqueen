const position = @import("position.zig");
const square = @import("square.zig");
const types = @import("types.zig");
const piece = @import("piece.zig");

pub const PIECE_KEYS = initPieceKeys();
pub const PIECE_SQUARE_KEYS = initPieceSquareKeys();
pub const CASTLING_KEYS = initCastlingKeys();
pub const EN_PASSANT_FILE_KEYS = initEpFileKeys();
pub const SIDE_TO_MOVE_KEY = initSideToMoveKey();

/// Disjoint two-group slot routing for incremental sub-hash updates indexed by
/// `piece.Piece` (0..11 real pieces, 12 = .none whose key row is all zeros).
/// Every real piece updates exactly one colour/pawn slot (A: 0 pawn, 1 white
/// non-pawn, 2 black non-pawn) and at most one piece-class slot (B: 3 minor,
/// 4 major, 5 scratch sink for pawns/kings/.none). Two scalar XORs update all
/// five sub-hashes branch-free without extra Zobrist tables.
pub const SUB_GROUP_A = [13]u8{
    0, 1, 1, 1, 1, 1, // white: P -> pawn, N/B/R/Q/K -> white non-pawn
    0, 2, 2, 2, 2, 2, // black: p -> pawn, n/b/r/q/k -> black non-pawn
    5, // .none -> sink
};
pub const SUB_GROUP_B = [13]u8{
    5, 3, 3, 4, 4, 5, // white: N/B -> minor, R/Q -> major, P/K -> sink
    5, 3, 3, 4, 4, 5, // black: n/b -> minor, r/q -> major, p/k -> sink
    5, // .none -> sink
};

pub const SubHashes = [5]u64;

pub fn hashPosition(pos: *const position.Position) u64 {
    var key: u64 = 0;

    for (0..64) |idx| {
        const sq = square.Square.fromIndex(@intCast(idx));
        const p = pos.pieceAt(sq);
        if (p == .none) continue;
        key ^= PIECE_SQUARE_KEYS[@intFromEnum(p)][idx];
    }

    key ^= CASTLING_KEYS[castlingIndex(pos.castling_rights)];
    if (pos.en_passant) |ep| key ^= EN_PASSANT_FILE_KEYS[ep.file()];
    if (pos.side_to_move == .black) key ^= SIDE_TO_MOVE_KEY;
    return key;
}

/// Full recomputation of the five piece-class sub-hashes:
/// [0] pawn, [1] white non-pawn, [2] black non-pawn, [3] minor, [4] major.
pub fn hashSubKeys(pos: *const position.Position) SubHashes {
    var subs = [_]u64{0} ** 6;
    for (0..64) |idx| {
        const sq = square.Square.fromIndex(@intCast(idx));
        const p = pos.pieceAt(sq);
        if (p == .none) continue;
        const pi = @intFromEnum(p);
        const k = PIECE_SQUARE_KEYS[pi][idx];
        subs[SUB_GROUP_A[pi]] ^= k;
        subs[SUB_GROUP_B[pi]] ^= k;
    }
    return subs[0..5].*;
}

/// Initialize both `zobrist_key` and `sub_keys` on `pos` in one board scan.
pub fn initHashes(pos: *position.Position) void {
    var key: u64 = 0;
    var subs = [_]u64{0} ** 6;

    for (0..64) |idx| {
        const sq = square.Square.fromIndex(@intCast(idx));
        const p = pos.pieceAt(sq);
        if (p == .none) continue;
        const pi = @intFromEnum(p);
        const k = PIECE_SQUARE_KEYS[pi][idx];
        key ^= k;
        subs[SUB_GROUP_A[pi]] ^= k;
        subs[SUB_GROUP_B[pi]] ^= k;
    }

    key ^= CASTLING_KEYS[castlingIndex(pos.castling_rights)];
    if (pos.en_passant) |ep| key ^= EN_PASSANT_FILE_KEYS[ep.file()];
    if (pos.side_to_move == .black) key ^= SIDE_TO_MOVE_KEY;

    pos.zobrist_key = key;
    subs[5] = 0;
    pos.sub_keys = subs;
}

/// Address the piece-square table ROW, never copy it.
///
/// `PIECE_SQUARE_KEYS[i][j]` with a runtime `i` makes the first index produce a
/// `[64]u64` **value**: LLVM materialises the whole 512-byte row on the stack
/// (8x zmm load + 8x zmm store) and then does the 8-byte load out of it — which
/// additionally fails store-to-load forwarding. That was 7 sites and 112 zmm
/// moves inside `makeMove` alone. Handing out a `*const [64]u64` keeps the
/// access a single GEP into .rodata. Same defect class as the note on
/// `Position.pieceRow`.
pub inline fn pieceSquareRow(piece_index: usize) *const [64]u64 {
    return &PIECE_SQUARE_KEYS[piece_index];
}

pub inline fn castlingIndex(rights: position.CastlingRights) usize {
    return @as(u4, @bitCast(rights));
}

fn initPieceKeys() [2][6][64]u64 {
    @setEvalBranchQuota(20_000);
    var seed: u64 = 0x9E37_79B9_7F4A_7C15;
    var table: [2][6][64]u64 = undefined;
    for (0..2) |side| {
        for (0..6) |piece_type| {
            for (0..64) |sq| {
                table[side][piece_type][sq] = nextRandom(&seed);
            }
        }
    }
    return table;
}

fn initPieceSquareKeys() [13][64]u64 {
    @setEvalBranchQuota(20_000);
    var table = [_][64]u64{[_]u64{0} ** 64} ** 13;
    for (0..2) |side| {
        for (0..6) |piece_type| {
            const p = piece.Piece.make(@enumFromInt(side), @enumFromInt(piece_type));
            table[@intFromEnum(p)] = PIECE_KEYS[side][piece_type];
        }
    }
    return table;
}

fn initCastlingKeys() [16]u64 {
    @setEvalBranchQuota(20_000);
    var seed: u64 = 0x243F_6A88_85A3_08D3;
    var table: [16]u64 = undefined;
    for (0..16) |i| table[i] = nextRandom(&seed);
    return table;
}

fn initEpFileKeys() [8]u64 {
    @setEvalBranchQuota(20_000);
    var seed: u64 = 0x1319_8A2E_0370_7344;
    var table: [8]u64 = undefined;
    for (0..8) |i| table[i] = nextRandom(&seed);
    return table;
}

fn initSideToMoveKey() u64 {
    var seed: u64 = 0xA409_3822_299F_31D0;
    return nextRandom(&seed);
}

fn nextRandom(seed: *u64) u64 {
    seed.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = seed.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

test "zobrist distinguishes side to move" {
    const fen = @import("fen.zig");
    const white = try fen.parse("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const black = try fen.parse("4k3/8/8/8/8/8/8/4K3 b - - 0 1");
    try @import("std").testing.expect(white.zobrist_key != black.zobrist_key);
}
