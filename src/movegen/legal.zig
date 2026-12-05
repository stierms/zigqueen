const std = @import("std");
const attacks = @import("attacks.zig");
const bitboard = @import("../core/bitboard.zig");
const move_mod = @import("../core/move.zig");
const piece = @import("../core/piece.zig");
const position = @import("../core/position.zig");
const pseudo = @import("pseudo_legal.zig");
const make_unmake = @import("make_unmake.zig");
const square = @import("../core/square.zig");
const types = @import("../core/types.zig");

pub fn isSquareAttacked(pos: *const position.Position, target: square.Square, by: types.Color) bool {
    return attacks.isSquareAttacked(pos, target, by);
}

pub fn isInCheck(pos: *const position.Position, color: types.Color) bool {
    return attacks.isInCheck(pos, color);
}

const PinDirection = enum(u3) {
    north,
    south,
    east,
    west,
    north_east,
    north_west,
    south_east,
    south_west,
};

const PIN_RAYS = initPinRays();
const PIN_ROOK_RAYS = initPinRookRays();
const PIN_BISHOP_RAYS = initPinBishopRays();
/// BETWEEN[a][b]: the squares strictly between two squares on one rank, file
/// or diagonal; 0 when they share no line (or are equal or adjacent).
const BETWEEN = initBetween();
/// LINE[a][b]: every square of the rank, file or diagonal through two
/// distinct squares a and b; 0 when they share none. A target `to` of a piece
/// on `from` lies in LINE[king][from] exactly when isCollinear(king, from, to).
const LINE = initLine();

const LegalityContext = struct {
    side: types.Color,
    opponent: types.Color,
    occupied: bitboard.Bitboard,
    opponent_pawns: bitboard.Bitboard,
    opponent_knights: bitboard.Bitboard,
    opponent_bishops: bitboard.Bitboard,
    opponent_rooks: bitboard.Bitboard,
    opponent_queens: bitboard.Bitboard,
    opponent_king: bitboard.Bitboard,
    king_square: square.Square,
    king_mask: bitboard.Bitboard,
    in_check: bool,
    pinned: bitboard.Bitboard,
};

pub fn generate(pos: *const position.Position, list: *move_mod.MoveList) void {
    generateHinted(pos, list, null);
}

/// `generate` with the caller's already-known in-check status (search computes
/// isInCheck at every node BEFORE generating). `known_in_check` must equal
/// `isInCheck(pos, pos.side_to_move)` when non-null — the context then skips
/// recomputing the same attack query. Behavior-identical either way.
pub fn generateHinted(pos: *const position.Position, list: *move_mod.MoveList, known_in_check: ?bool) void {
    _ = generateHintedWithAttacked(pos, list, known_in_check);
}

/// Like `generateHinted`, and when not in check returns the full opponent
/// attack bitboard already computed for king-move legality. When `!in_check`,
/// no enemy slider has an unobstructed ray to our king, so removing our king
/// from occupancy does not alter any enemy slider's attacks and this bitboard
/// is bit-identical to `attacks.attackedSquares(pos, pos.side_to_move.other())`.
pub fn generateHintedWithAttacked(pos: *const position.Position, list: *move_mod.MoveList, known_in_check: ?bool) ?bitboard.Bitboard {
    // IN-CHECK path: with the side to move known to be in check (a true hint
    // implies a king on the board), emit legal evasions directly in one pass
    // (`pseudo.generateLegalEvasions`). Out-of-line so the hot not-in-check
    // fast path stays compact in L1I.
    if (known_in_check orelse false) {
        @branchHint(.cold);
        generateHintedInCheckCold(pos, list);
        return null;
    }
    // FUSED path (perf-r8; pins, castling and en passant since perf r3): not in
    // check, the legality context decides every move at the source
    // (pseudo.generateLegalPinned), so the generate-then-re-pack pass (54% of
    // this function's samples in r8) disappears. The context is built FIRST;
    // in check without a hint the fused evasion generator runs on the same ctx.
    if (pos.kingSquare(pos.side_to_move) != null) {
        var ctx: LegalityContext = undefined;
        initLegalityContext(pos, known_in_check, &ctx);
        if (!ctx.in_check) {
            return generateLegalNotInCheck(pos, list, &ctx);
        } else {
            @branchHint(.cold);
            generateUnhintedInCheckCold(pos, list, &ctx);
            return null;
        }
    } else {
        @branchHint(.cold);
        generateNoKingCold(pos, list, known_in_check);
        return null;
    }
}

noinline fn generateHintedInCheckCold(pos: *const position.Position, list: *move_mod.MoveList) void {
    @branchHint(.cold);
    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, true, &ctx);
    generateLegalInCheck(pos, list, &ctx);
}

noinline fn generateUnhintedInCheckCold(pos: *const position.Position, list: *move_mod.MoveList, ctx: *const LegalityContext) void {
    @branchHint(.cold);
    generateLegalInCheck(pos, list, ctx);
}

fn generateLegalInCheck(pos: *const position.Position, list: *move_mod.MoveList, ctx: *const LegalityContext) void {
    const targets = evasionTargets(ctx);
    // Impossible with a valid in-check hint (0 checkers); fall back to full filter.
    if (targets == ~@as(bitboard.Bitboard, 0)) {
        @branchHint(.cold);
        pseudo.generate(pos, list);
        filterGeneral(pos, list, ctx, false);
        return;
    }
    const non_king_allow = targets & ~ctx.opponent_king;
    const pinned: bitboard.Bitboard = if (non_king_allow != 0)
        computePinnedPieces(
            ctx.occupied,
            pos.occupancyFor(ctx.side),
            ctx.opponent_bishops | ctx.opponent_queens,
            ctx.opponent_rooks | ctx.opponent_queens,
            ctx.king_square,
        )
    else
        0;
    const EvasionFilter = struct {
        pos: *const position.Position,
        ctx: *const LegalityContext,
        occ_no_king: bitboard.Bitboard,

        pub inline fn kingSafe(self: @This(), to: square.Square) bool {
            return !attacks.isSquareAttackedByBitboards(
                to,
                self.ctx.opponent,
                self.occ_no_king,
                self.ctx.opponent_pawns,
                self.ctx.opponent_knights,
                self.ctx.opponent_bishops,
                self.ctx.opponent_rooks,
                self.ctx.opponent_queens,
                self.ctx.opponent_king,
            );
        }

        pub inline fn epAllows(self: @This(), mv: move_mod.Move) bool {
            std.debug.assert(mv.flag == .en_passant);
            return isLegalPseudoMove(self.pos, mv, .pawn, self.ctx);
        }
    };
    pseudo.generateLegalEvasions(
        pos,
        list,
        non_king_allow,
        pinned,
        ctx.opponent_king,
        EvasionFilter{
            .pos = pos,
            .ctx = ctx,
            .occ_no_king = ctx.occupied & ~ctx.king_mask,
        },
    );
}

noinline fn generateNoKingCold(pos: *const position.Position, list: *move_mod.MoveList, known_in_check: ?bool) void {
    @branchHint(.cold);
    pseudo.generate(pos, list);
    if (list.count == 0) return;
    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, known_in_check, &ctx);
    if (!ctx.in_check and ctx.pinned == 0) {
        filterGeneratedNoPins(pos, list, &ctx, false);
        return;
    }
    filterGeneral(pos, list, &ctx, false);
}

/// Legal moves of a side not in check, generated legal (pseudo.generateLegalPinned):
/// exactly the generate-then-filter list, in its order. Pins come from the
/// context; en passant and castling get the filter's full per-move check.
/// Returns the opponent attack bitboard (bit-identical to `attacks.attackedSquares`
/// whenever `!ctx.in_check`).
fn generateLegalNotInCheck(pos: *const position.Position, list: *move_mod.MoveList, ctx: *const LegalityContext) bitboard.Bitboard {
    std.debug.assert(!ctx.in_check);
    const Special = struct {
        pos: *const position.Position,
        ctx: *const LegalityContext,

        pub inline fn allows(self: @This(), mv: move_mod.Move) bool {
            std.debug.assert(mv.flag == .en_passant or mv.flag == .castle);
            const moving_type: piece.PieceType = if (mv.flag == .castle) .king else .pawn;
            return isLegalPseudoMove(self.pos, mv, moving_type, self.ctx);
        }
    };
    const opp_attacks = opponentAttacksKingRemoved(ctx);
    if (comptime std.debug.runtime_safety) {
        std.debug.assert(opp_attacks == attacks.attackedSquares(pos, ctx.opponent));
    }
    pseudo.generateLegalPinned(
        pos,
        list,
        ctx.opponent_king,
        opp_attacks,
        ctx.pinned,
        &LINE[@intFromEnum(ctx.king_square)],
        Special{ .pos = pos, .ctx = ctx },
    );
    return opp_attacks;
}

/// The squares a NON-KING, non-en-passant move must land on to possibly
/// resolve a check against `ctx.king_square`: with exactly one checker C, C
/// itself plus the squares strictly between C and the king (empty for a pawn,
/// knight or adjacent checker); with two or more checkers, none. Exact as a
/// rejection mask: a move landing elsewhere does not capture C (en passant is
/// excluded by the caller), does not fill a square of C's open line to the
/// king, and vacating its origin can only open lines, so C still attacks the
/// king and the legality filter rejects the move; under double check one
/// arrival square can neither capture nor block both checkers (two lines
/// through the king meet only at the king). The opponent king is counted as a
/// checker so that an illegal adjacent-kings input keeps a non-empty set, and
/// no checker at all (impossible with a correct hint) masks nothing.
fn evasionTargets(ctx: *const LegalityContext) bitboard.Bitboard {
    const king = ctx.king_square;
    const king_index = @intFromEnum(king);
    const occupied = ctx.occupied;
    const checkers = (attacks.pawnAttacksFromDirect(ctx.side, king) & ctx.opponent_pawns) |
        (attacks.knightAttacksDirect(king) & ctx.opponent_knights) |
        (attacks.kingAttacksDirect(king) & ctx.opponent_king) |
        (attacks.bishopAttacksDirect(king, occupied) & (ctx.opponent_bishops | ctx.opponent_queens)) |
        (attacks.rookAttacksDirect(king, occupied) & (ctx.opponent_rooks | ctx.opponent_queens));
    if (checkers == 0) return ~@as(bitboard.Bitboard, 0);
    if ((checkers & (checkers - 1)) != 0) return 0;
    const checker_index = @as(usize, @ctz(checkers));
    return checkers | BETWEEN[king_index][checker_index];
}

/// True when `initLegalityContext` may be built BEFORE generating: it needs a
/// king on the board (it unwraps `kingSquare`), and the fused generator only
/// covers positions in which no en passant and no castling move can be
/// generated. That depends on the MOVER alone (perf push 2026-10-08; the
/// test was "no en-passant square and no castling right at all"): the castling
/// generator needs one of the mover's own rights, and the en passant clause
/// needs a mover pawn attacking the square. The opponent's rights and an
/// en-passant square no mover pawn attacks emit nothing, so for those
/// positions the fused list equals generate-then-filter exactly as before.
inline fn canFuseLegality(pos: *const position.Position) bool {
    const side = pos.side_to_move;
    const rights: u4 = @bitCast(pos.castling_rights);
    const mover_rights: u4 = if (side == .white) 0b0011 else 0b1100;
    return (rights & mover_rights) == 0 and
        !enPassantCapturable(pos) and
        pos.kingSquare(side) != null;
}

/// True when the en-passant square exists AND a pawn of the side to move
/// attacks it, i.e. exactly when the generators emit an en passant move (the
/// squares from which a mover pawn attacks `ep` are the squares an opponent
/// pawn on `ep` would attack).
inline fn enPassantCapturable(pos: *const position.Position) bool {
    const ep = pos.en_passant orelse return false;
    const side = pos.side_to_move;
    return (attacks.pawnAttacksFrom(side.other(), ep) & pos.pieceBitboard(side, .pawn)) != 0;
}

/// Whether some en passant capture on the position's target is legal (not
/// only pseudo-legal: a pin, or a check the capture does not answer, forbids
/// it). False without a target. The rule for keeping a target
/// (make_unmake.dropIllegalEnPassant, fen.parse).
pub fn enPassantLegal(pos: *const position.Position) bool {
    const ep = pos.en_passant orelse return false;
    const side = pos.side_to_move;
    var from_set = attacks.pawnAttacksFrom(side.other(), ep) & pos.pieceBitboard(side, .pawn);
    while (from_set != 0) {
        const from = bitboard.popLsbUnchecked(&from_set);
        if (isLegalMove(pos, move_mod.Move.init(from, ep, .en_passant))) return true;
    }
    return false;
}

/// The fully general legality filter: in check, or pinned pieces present, or
/// special moves in the list.
fn filterGeneral(pos: *const position.Position, list: *move_mod.MoveList, ctx: *const LegalityContext, comptime tactical_only: bool) void {
    // `generated` is hoisted: `list.moves` and `list.count` live in the SAME
    // struct, so a store to `moves[write_index]` forces LLVM to reload
    // `list.count` on every iteration (`mov (%rbx),%rsi` in the r8 profile).
    // That put a store-to-load round trip on the loop-carried compare chain and
    // was the top cost of `generateHinted`. The bound cannot change inside the
    // loop, so reading it once is behavior-identical.
    const generated = list.count;
    var write_index: usize = 0;
    var read_index: usize = 0;
    while (read_index < generated) : (read_index += 1) {
        const mv = list.moves[read_index];
        if (std.debug.runtime_safety) {
            const moving_piece = pos.pieceAt(mv.from);
            std.debug.assert(moving_piece != .none);
            std.debug.assert(moving_piece.color().? == pos.side_to_move);
            if (tactical_only) std.debug.assert(mv.isCapture() or mv.isPromotion());
        }
        switch (legalityDispositionGenerated(mv, ctx)) {
            .accept => {},
            .reject => continue,
            .needs_full_check => {
                const moving_type = pos.pieceAt(mv.from).pieceType();
                if (!isLegalPseudoMove(pos, mv, moving_type, ctx)) continue;
            },
        }
        list.moves[write_index] = mv;
        write_index += 1;
    }
    list.count = write_index;
}

pub fn generateCapturesAndPromotions(pos: *const position.Position, list: *move_mod.MoveList) void {
    generateCapturesAndPromotionsHinted(pos, list, null);
}

/// See `generateHinted` for the `known_in_check` contract.
///
/// NOT fused, deliberately. The fused form needs the opponent's attack map up
/// front, but the TACTICAL generator only ever emits king CAPTURES — a rare
/// move — so the lazy filter below builds that map at a small fraction of nodes
/// while a fused version would build it at EVERY qsearch node. Measured: fusing
/// this one costs ~0.5%, whether the map is taken eagerly or the king block is
/// split off and filtered lazily.
pub fn generateCapturesAndPromotionsHinted(pos: *const position.Position, list: *move_mod.MoveList, known_in_check: ?bool) void {
    pseudo.generateTactical(pos, list);
    if (list.count == 0) return;
    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, known_in_check, &ctx);
    if (!ctx.in_check and ctx.pinned == 0) {
        // An en-passant square no mover pawn attacks yields no en passant
        // move, so the no-special filter is exact for it too.
        if (!enPassantCapturable(pos)) {
            filterGeneratedNoPinsNoSpecial(pos, list, &ctx, true);
        } else {
            filterGeneratedNoPins(pos, list, &ctx, true);
        }
        return;
    }
    filterGeneral(pos, list, &ctx, true);
}

/// No mover-capturable en passant, no mover castling right, no pins, not in
/// check (canFuseLegality and the caller): the ONLY moves that can be
/// illegal are king steps into an attacked square. Batch those: build the
/// opponent's attack map (with our king removed from occupancy, once, LAZILY)
/// and test each king destination with one AND. Exact: occupancy AT a
/// destination never blocks attacks TO it and a captured piece never attacks
/// its own square, so per-move occupancy fixups cannot change the verdict.
fn filterGeneratedNoPinsNoSpecial(pos: *const position.Position, list: *move_mod.MoveList, ctx: *const LegalityContext, comptime tactical_only: bool) void {
    var king_unsafe: bitboard.Bitboard = 0;
    var king_unsafe_ready = false;
    const generated = list.count; // hoisted; see generateHinted
    var write_index: usize = 0;
    var read_index: usize = 0;
    while (read_index < generated) : (read_index += 1) {
        const mv = list.moves[read_index];
        if (std.debug.runtime_safety) {
            const moving_piece = pos.pieceAt(mv.from);
            std.debug.assert(moving_piece != .none);
            std.debug.assert(moving_piece.color().? == pos.side_to_move);
            if (tactical_only) std.debug.assert(mv.isCapture() or mv.isPromotion());
        }
        if (capturesOpponentKing(mv, ctx)) continue;
        if (mv.from == ctx.king_square) {
            if (!king_unsafe_ready) {
                king_unsafe = opponentAttacksKingRemoved(ctx);
                king_unsafe_ready = true;
            }
            if ((bitboard.bit(mv.to) & king_unsafe) != 0) continue;
        }
        list.moves[write_index] = mv;
        write_index += 1;
    }
    list.count = write_index;
}

/// Legal quiet checking moves (direct checks only; see pseudo.generateQuietChecks).
pub fn generateQuietChecks(pos: *const position.Position, list: *move_mod.MoveList) void {
    generateQuietChecksHinted(pos, list, null);
}

/// See `generateHinted` for the `known_in_check` contract.
pub fn generateQuietChecksHinted(pos: *const position.Position, list: *move_mod.MoveList, known_in_check: ?bool) void {
    pseudo.generateQuietChecks(pos, list);
    if (list.count == 0) return;
    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, known_in_check, &ctx);
    const generated = list.count; // hoisted; see generateHinted

    var write_index: usize = 0;
    var read_index: usize = 0;
    while (read_index < generated) : (read_index += 1) {
        const mv = list.moves[read_index];
        switch (legalityDispositionGenerated(mv, &ctx)) {
            .accept => {},
            .reject => continue,
            .needs_full_check => {
                const moving_type = pos.pieceAt(mv.from).pieceType();
                if (!isLegalPseudoMove(pos, mv, moving_type, &ctx)) continue;
            },
        }
        list.moves[write_index] = mv;
        write_index += 1;
    }
    list.count = write_index;
}

/// Exact check predicate from attack geometry: does `mv` — a LEGAL move for
/// `pos.side_to_move` — give check to the opponent? Bit-identical to the
/// make/isInCheck/unmake oracle without mutating the position: build the
/// post-move occupancy and the mover's post-move piece bitboards with mask
/// ops, then run the standard is-square-attacked query against the enemy king
/// square. One query covers BOTH check kinds at once, because the slider legs
/// run over the TRUE post-move occupancy against the FULL post-move slider
/// sets:
///   - direct checks: the arrival square attacks the king under post-move
///     occupancy (including the castling rook's FINAL square and the promoted
///     piece's new type);
///   - discovered checks: vacating `from` (and, for en passant, the captured
///     pawn's square — BOTH emptied squares can open a ray) unblocks a slider
///     already aimed at the king.
/// Captured enemy pieces need no bitboard fixup: they cannot check their own
/// king, and their square stays occupied by the arriving piece in every case
/// except en passant, which is handled explicitly. The mover's king is passed
/// as empty — a king never delivers check, and after any LEGAL move the kings
/// are never adjacent.
pub fn givesCheck(pos: *const position.Position, mv: move_mod.Move) bool {
    const side = pos.side_to_move;
    const enemy_king_sq = pos.kingSquare(side.other()) orelse return false;

    const from_mask = bitboard.bit(mv.from);
    const to_mask = bitboard.bit(mv.to);

    var occupied = (pos.occupancy() & ~from_mask) | to_mask;
    var pawns = pos.pieceBitboard(side, .pawn);
    var knights = pos.pieceBitboard(side, .knight);
    var bishops = pos.pieceBitboard(side, .bishop);
    var rooks = pos.pieceBitboard(side, .rook);
    var queens = pos.pieceBitboard(side, .queen);

    switch (mv.flag) {
        .quiet, .double_push, .capture => {
            const delta = from_mask | to_mask;
            switch (pos.pieceAt(mv.from).pieceType()) {
                .pawn => pawns ^= delta,
                .knight => knights ^= delta,
                .bishop => bishops ^= delta,
                .rook => rooks ^= delta,
                .queen => queens ^= delta,
                .king => {}, // king moves can only check by discovery
                .none => unreachable,
            }
        },
        .en_passant => {
            occupied &= ~bitboard.bit(enPassantCapturedPawnSquare(side, mv.to));
            pawns ^= from_mask | to_mask;
        },
        .castle => {
            // mv.to is the KING destination; the rook hop derives from it.
            const rook_move = castleRookMove(side, mv.to);
            const rook_delta = bitboard.bit(rook_move.from) | bitboard.bit(rook_move.to);
            occupied ^= rook_delta;
            rooks ^= rook_delta;
        },
        .promo_knight,
        .promo_bishop,
        .promo_rook,
        .promo_queen,
        .promo_knight_capture,
        .promo_bishop_capture,
        .promo_rook_capture,
        .promo_queen_capture,
        => {
            pawns &= ~from_mask;
            switch (mv.promotionPieceType().?) {
                .knight => knights |= to_mask,
                .bishop => bishops |= to_mask,
                .rook => rooks |= to_mask,
                .queen => queens |= to_mask,
                else => unreachable,
            }
        },
    }

    return attacks.isSquareAttackedByBitboards(
        enemy_king_sq,
        side,
        occupied,
        pawns,
        knights,
        bishops,
        rooks,
        queens,
        0, // mover's king: never a checker (see doc comment)
    );
}

/// The module-level predicate, reachable from inside `CheckInfo` (whose own
/// `givesCheck` shadows the name).
const fullGivesCheck = givesCheck;

/// Per-node gives-check context (perf r12, lane S). `givesCheck` above rebuilds
/// five piece bitboards and re-runs the attack query for EVERY move it is asked
/// about; negamax asks at up to six pruning sites per quiet move plus once per
/// searched move (the child's in_check hint). This precomputes, ONCE per node,
/// the squares from which each mover piece type attacks the opponent's king and
/// the mover's discovered-check candidates (the sole blocker between a mover
/// slider and that king — the pin computation with the roles swapped), so an
/// ordinary move is answered by two bitboard tests.
///
/// EXACT relative to `givesCheck` and the make/isInCheck/unmake oracle (the
/// equivalence tests below run it beside `givesCheck` on every suite):
///   - direct check: the moved piece attacks the king from `to` iff `to` lies in
///     the king's attack set of that piece type under PRE-move occupancy. Slider
///     attack sets are symmetric in their endpoints, `to`'s own occupancy is
///     irrelevant (a set includes the first blocker square), and the vacated
///     `from` could only matter if it sat strictly between `to` and the king on
///     an otherwise open line — which would mean the mover already checked the
///     king before moving, impossible with the mover to move.
///   - discovered check: exactly when `from` is a discovered-check candidate and
///     `to` leaves the candidate's line to the king (`isCollinear`); a piece that
///     stays on the line keeps blocking (or checks directly, caught above). A
///     piece arriving on `to` can only BLOCK a mover slider, never unblock one,
///     and no mover slider checks the king before the move, so `to` cannot
///     change any other attacker's verdict.
///   - the mover's king never checks directly (matches `givesCheck`).
///   - castling, en passant and promotions change the geometry in ways these
///     masks do not encode (rook hop, two vacated squares, a new piece type
///     whose own line may run through the vacated `from`): they fall back to
///     `givesCheck`, exact for them. Rare moves, so the fallback costs nothing.
pub const CheckInfo = struct {
    ready: bool = false,
    has_king: bool = false,
    enemy_king: square.Square = .a1,
    /// Squares from which a mover of each piece type gives direct check, indexed
    /// by `piece.PieceType` (pawn, knight, bishop, rook, queen, then 0 for the
    /// king and the unused codes): one load instead of a type switch, whose
    /// jump table mispredicted 61% of the time (IBS, Zen 3).
    direct: [8]bitboard.Bitboard = [_]bitboard.Bitboard{0} ** 8,
    blockers: bitboard.Bitboard = 0,

    pub noinline fn init(pos: *const position.Position) CheckInfo {
        const side = pos.side_to_move;
        const enemy_king = pos.kingSquare(side.other()) orelse return .{ .ready = true };
        const occupied = pos.occupancy();
        const bishop_attacks = attacks.bishopAttacksOnTheFly(enemy_king, occupied);
        const rook_attacks = attacks.rookAttacksOnTheFly(enemy_king, occupied);
        return .{
            .ready = true,
            .has_king = true,
            .enemy_king = enemy_king,
            .direct = .{
                // Squares from which a MOVER pawn attacks the king = the squares an
                // opponent-coloured pawn standing on the king square would attack.
                attacks.pawnAttacksFrom(side.other(), enemy_king),
                attacks.knightAttacksFrom(enemy_king),
                bishop_attacks,
                rook_attacks,
                bishop_attacks | rook_attacks,
                0, // king
                0, // none
                0,
            },
            .blockers = computePinnedPieces(
                occupied,
                pos.occupancyFor(side),
                pos.pieceBitboard(side, .bishop) | pos.pieceBitboard(side, .queen),
                pos.pieceBitboard(side, .rook) | pos.pieceBitboard(side, .queen),
                enemy_king,
            ),
        };
    }

    /// Lazily builds the context on first use, then answers from it. (A
    /// variant that deferred the two slider lookups behind an empty-board ray
    /// test measured −0.2% on Zen 3 against this eager form's +1.5%: the
    /// extra per-query branches cost more than the lookups they skipped.)
    pub inline fn ensure(self: *CheckInfo, pos: *const position.Position) void {
        if (!self.ready) {
            @branchHint(.unlikely);
            self.* = init(pos);
        }
    }

    pub inline fn givesCheck(self: *const CheckInfo, pos: *const position.Position, mv: move_mod.Move) bool {
        return self.givesCheckWithType(pos, mv, pos.pieceAt(mv.from).pieceType());
    }

    pub inline fn givesCheckWithType(self: *const CheckInfo, pos: *const position.Position, mv: move_mod.Move, moving_type: piece.PieceType) bool {
        switch (mv.flag) {
            .quiet, .double_push, .capture => {
                if (!self.has_king) return false;
                std.debug.assert(moving_type != .none);
                const direct_squares = self.direct[@intFromEnum(moving_type)];
                if ((direct_squares & bitboard.bit(mv.to)) != 0) return true;
                if ((self.blockers & bitboard.bit(mv.from)) == 0) return false;
                return !isCollinear(self.enemy_king, mv.from, mv.to);
            },
            else => {
                @branchHint(.cold);
                return @call(.never_inline, fullGivesCheck, .{ pos, mv });
            },
        }
    }
};

fn filterGeneratedNoPins(pos: *const position.Position, list: *move_mod.MoveList, ctx: *const LegalityContext, comptime tactical_only: bool) void {
    const generated = list.count; // hoisted; see generateHinted

    var write_index: usize = 0;
    var read_index: usize = 0;
    while (read_index < generated) : (read_index += 1) {
        const mv = list.moves[read_index];
        if (std.debug.runtime_safety) {
            const moving_piece = pos.pieceAt(mv.from);
            std.debug.assert(moving_piece != .none);
            std.debug.assert(moving_piece.color().? == pos.side_to_move);
            if (tactical_only) std.debug.assert(mv.isCapture() or mv.isPromotion());
        }
        if (capturesOpponentKing(mv, ctx)) continue;
        if (mv.from == ctx.king_square or mv.flag == .en_passant or mv.flag == .castle) {
            const moving_type: piece.PieceType = if (mv.from == ctx.king_square) .king else pos.pieceAt(mv.from).pieceType();
            if (!isLegalPseudoMove(pos, mv, moving_type, ctx)) continue;
        }
        list.moves[write_index] = mv;
        write_index += 1;
    }
    list.count = write_index;
}

/// Every square attacked by the opponent with OUR king removed from occupancy
/// (x-ray through the king counts, exactly like the per-move query's
/// `occupied & ~from_mask` for king moves). Built from the context's cached
/// bitboards only.
fn opponentAttacksKingRemoved(ctx: *const LegalityContext) bitboard.Bitboard {
    const occ = ctx.occupied & ~ctx.king_mask;
    var attacked = attacks.pawnAttacksDirect(ctx.opponent, ctx.opponent_pawns);
    var knights = ctx.opponent_knights;
    while (knights != 0) {
        const sq = bitboard.popLsbUnchecked(&knights);
        attacked |= attacks.knightAttacksDirect(sq);
    }
    var bishop_like = ctx.opponent_bishops | ctx.opponent_queens;
    while (bishop_like != 0) {
        const sq = bitboard.popLsbUnchecked(&bishop_like);
        attacked |= attacks.bishopAttacksDirect(sq, occ);
    }
    var rook_like = ctx.opponent_rooks | ctx.opponent_queens;
    while (rook_like != 0) {
        const sq = bitboard.popLsbUnchecked(&rook_like);
        attacked |= attacks.rookAttacksDirect(sq, occ);
    }
    var opp_king = ctx.opponent_king;
    while (opp_king != 0) {
        const sq = bitboard.popLsbUnchecked(&opp_king);
        attacked |= attacks.kingAttacksDirect(sq);
    }
    return attacked;
}

pub fn isLegalMove(pos: *const position.Position, mv: move_mod.Move) bool {
    const moving_piece = pos.pieceAt(mv.from);
    if (moving_piece == .none) return false;
    if (moving_piece.color().? != pos.side_to_move) return false;
    if (!isPseudoLegalMove(pos, mv)) return false;

    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, null, &ctx);
    const moving_type = moving_piece.pieceType();
    return switch (legalityDisposition(mv, moving_type, &ctx)) {
        .accept => true,
        .reject => false,
        .needs_full_check => isLegalPseudoMove(pos, mv, moving_type, &ctx),
    };
}

/// Pseudo-legality of an ARBITRARY move (a hash-table move, say) WITHOUT
/// generating: true iff `pseudo.generate` would emit exactly this move (same
/// from, to and flag). Mirrors the generators clause by clause — pawn pushes,
/// double pushes, captures, en passant, promotions, castling with its full
/// generator-side conditions, and the leaper/slider target sets including
/// pseudo captures of the opponent king (the legality layer rejects those, as
/// it does for generated moves). `known_in_check`, when non-null, must equal
/// `isInCheck(pos, pos.side_to_move)` and only spares the castling clause its
/// attack query. The exhaustive test below checks every (from, to, flag)
/// encoding against list containment on the whole suite (perf r12, lane S).
pub fn isPseudoLegalMoveFast(pos: *const position.Position, mv: move_mod.Move, known_in_check: ?bool) bool {
    const side = pos.side_to_move;
    const moving_piece = pos.pieceAt(mv.from);
    if (moving_piece == .none or moving_piece.color().? != side) return false;
    const moving_type = moving_piece.pieceType();
    const to_mask = bitboard.bit(mv.to);
    const opp_occ = pos.occupancyFor(side.other());
    const forward: i8 = if (side == .white) 1 else -1;
    const start_rank: u3 = if (side == .white) 1 else 6;
    const promotion_from_rank: u3 = if (side == .white) 6 else 1;
    switch (mv.flag) {
        .castle => return castlingMoveIsGenerated(pos, mv, known_in_check),
        .en_passant => {
            if (moving_type != .pawn) return false;
            const ep_square = pos.en_passant orelse return false;
            if (ep_square != mv.to) return false;
            return (attacks.pawnAttacksFrom(side, mv.from) & to_mask) != 0;
        },
        .double_push => {
            if (moving_type != .pawn or mv.from.rank() != start_rank) return false;
            const one_step = square.Square.fromCoords(mv.from.file(), @intCast(@as(i8, mv.from.rank()) + forward));
            const two_step = square.Square.fromCoords(mv.from.file(), @intCast(@as(i8, mv.from.rank()) + 2 * forward));
            return mv.to == two_step and !pos.isSquareOccupied(one_step) and !pos.isSquareOccupied(two_step);
        },
        .quiet, .capture => {
            const wants_capture = mv.flag == .capture;
            if (moving_type == .pawn) {
                if (mv.from.rank() == promotion_from_rank) return false; // those moves carry promotion flags
                if (wants_capture) return (attacks.pawnAttacksFrom(side, mv.from) & opp_occ & to_mask) != 0;
                const one_step_rank = @as(i8, mv.from.rank()) + forward;
                if (one_step_rank < 0 or one_step_rank >= 8) return false;
                const one_step = square.Square.fromCoords(mv.from.file(), @intCast(one_step_rank));
                return mv.to == one_step and !pos.isSquareOccupied(one_step);
            }
            const targets = switch (moving_type) {
                .knight => attacks.knightAttacksFrom(mv.from),
                .bishop => attacks.bishopAttacksOnTheFly(mv.from, pos.occupancy()),
                .rook => attacks.rookAttacksOnTheFly(mv.from, pos.occupancy()),
                .queen => attacks.queenAttacksOnTheFly(mv.from, pos.occupancy()),
                .king => attacks.kingAttacksFrom(mv.from),
                else => unreachable,
            };
            if ((targets & to_mask) == 0) return false;
            if ((pos.occupancyFor(side) & to_mask) != 0) return false;
            return ((opp_occ & to_mask) != 0) == wants_capture;
        },
        .promo_knight, .promo_bishop, .promo_rook, .promo_queen => {
            if (moving_type != .pawn or mv.from.rank() != promotion_from_rank) return false;
            const one_step = square.Square.fromCoords(mv.from.file(), @intCast(@as(i8, mv.from.rank()) + forward));
            return mv.to == one_step and !pos.isSquareOccupied(one_step);
        },
        .promo_knight_capture, .promo_bishop_capture, .promo_rook_capture, .promo_queen_capture => {
            if (moving_type != .pawn or mv.from.rank() != promotion_from_rank) return false;
            return (attacks.pawnAttacksFrom(side, mv.from) & opp_occ & to_mask) != 0;
        },
    }
}

/// The castling clause of `isPseudoLegalMoveFast`: exactly the conditions
/// `pseudo.generateCastlingMoves` tests before emitting the move.
fn castlingMoveIsGenerated(pos: *const position.Position, mv: move_mod.Move, known_in_check: ?bool) bool {
    const side = pos.side_to_move;
    const king_from: square.Square = if (side == .white) .e1 else .e8;
    if (mv.from != king_from) return false;
    if (pos.pieceAt(king_from) != piece.Piece.make(side, .king)) return false;
    const in_check = known_in_check orelse attacks.isInCheck(pos, side);
    if (in_check) return false;
    const opponent = side.other();
    const rook = piece.Piece.make(side, .rook);
    if (side == .white) {
        if (mv.to == .g1) {
            return pos.castling_rights.white_king_side and pos.pieceAt(.h1) == rook and
                !pos.isSquareOccupied(.f1) and !pos.isSquareOccupied(.g1) and
                !attacks.isSquareAttacked(pos, .f1, opponent) and !attacks.isSquareAttacked(pos, .g1, opponent);
        }
        if (mv.to == .c1) {
            return pos.castling_rights.white_queen_side and pos.pieceAt(.a1) == rook and
                !pos.isSquareOccupied(.b1) and !pos.isSquareOccupied(.c1) and !pos.isSquareOccupied(.d1) and
                !attacks.isSquareAttacked(pos, .d1, opponent) and !attacks.isSquareAttacked(pos, .c1, opponent);
        }
        return false;
    }
    if (mv.to == .g8) {
        return pos.castling_rights.black_king_side and pos.pieceAt(.h8) == rook and
            !pos.isSquareOccupied(.f8) and !pos.isSquareOccupied(.g8) and
            !attacks.isSquareAttacked(pos, .f8, opponent) and !attacks.isSquareAttacked(pos, .g8, opponent);
    }
    if (mv.to == .c8) {
        return pos.castling_rights.black_queen_side and pos.pieceAt(.a8) == rook and
            !pos.isSquareOccupied(.b8) and !pos.isSquareOccupied(.c8) and !pos.isSquareOccupied(.d8) and
            !attacks.isSquareAttacked(pos, .d8, opponent) and !attacks.isSquareAttacked(pos, .c8, opponent);
    }
    return false;
}

/// `isLegalMove` without generating: true iff `generate` would emit `mv`.
/// Same legality layer as the generated path (`legalityDisposition` +
/// `isLegalPseudoMove`), so the verdict is identical to list containment.
/// `known_in_check` (when non-null) must equal `isInCheck(pos, pos.side_to_move)`.
pub fn isLegalMoveHinted(pos: *const position.Position, mv: move_mod.Move, known_in_check: ?bool) bool {
    if (!isPseudoLegalMoveFast(pos, mv, known_in_check)) return false;
    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, known_in_check, &ctx);
    const moving_type = pos.pieceAt(mv.from).pieceType();
    return switch (legalityDisposition(mv, moving_type, &ctx)) {
        .accept => true,
        .reject => false,
        .needs_full_check => isLegalPseudoMove(pos, mv, moving_type, &ctx),
    };
}

pub fn playMoveCopy(pos: *const position.Position, mv: move_mod.Move) position.Position {
    var next = pos.*;
    make_unmake.makeMoveForLegality(&next, mv);
    return next;
}

fn isPseudoLegalMove(pos: *const position.Position, target: move_mod.Move) bool {
    var pseudo_moves = move_mod.MoveList.init();
    pseudo.generate(pos, &pseudo_moves);
    for (pseudo_moves.slice()) |mv| {
        if (mv == target) return true;
    }
    return false;
}

inline fn isLegalPseudoMove(pos: *const position.Position, mv: move_mod.Move, moving_type: piece.PieceType, ctx: *const LegalityContext) bool {
    const from_mask = bitboard.bit(mv.from);
    const to_mask = bitboard.bit(mv.to);

    var occupied = ctx.occupied & ~from_mask;
    var opponent_pawns = ctx.opponent_pawns;
    var opponent_knights = ctx.opponent_knights;
    var opponent_bishops = ctx.opponent_bishops;
    var opponent_rooks = ctx.opponent_rooks;
    var opponent_queens = ctx.opponent_queens;
    var opponent_king = ctx.opponent_king;
    var king_square = if (moving_type == .king) mv.to else ctx.king_square;

    switch (mv.flag) {
        .quiet, .double_push => occupied |= to_mask,
        .capture => {
            const captured_piece = pos.pieceAt(mv.to);
            std.debug.assert(captured_piece != .none);
            removeCapturedFromBitboards(
                &opponent_pawns,
                &opponent_knights,
                &opponent_bishops,
                &opponent_rooks,
                &opponent_queens,
                &opponent_king,
                captured_piece,
                mv.to,
            );
            occupied |= to_mask;
        },
        .en_passant => {
            const capture_square = enPassantCapturedPawnSquare(ctx.side, mv.to);
            const capture_mask = bitboard.bit(capture_square);
            opponent_pawns &= ~capture_mask;
            occupied &= ~capture_mask;
            occupied |= to_mask;
        },
        .castle => {
            occupied |= to_mask;
            const rook_move = castleRookMove(ctx.side, mv.to);
            occupied &= ~bitboard.bit(rook_move.from);
            occupied |= bitboard.bit(rook_move.to);
            king_square = mv.to;
        },
        .promo_knight, .promo_bishop, .promo_rook, .promo_queen => occupied |= to_mask,
        .promo_knight_capture, .promo_bishop_capture, .promo_rook_capture, .promo_queen_capture => {
            const captured_piece = pos.pieceAt(mv.to);
            std.debug.assert(captured_piece != .none);
            removeCapturedFromBitboards(
                &opponent_pawns,
                &opponent_knights,
                &opponent_bishops,
                &opponent_rooks,
                &opponent_queens,
                &opponent_king,
                captured_piece,
                mv.to,
            );
            occupied |= to_mask;
        },
    }

    return !attacks.isSquareAttackedByBitboards(
        king_square,
        ctx.opponent,
        occupied,
        opponent_pawns,
        opponent_knights,
        opponent_bishops,
        opponent_rooks,
        opponent_queens,
        opponent_king,
    );
}

const LegalityDisposition = enum {
    accept,
    reject,
    needs_full_check,
};

inline fn legalityDisposition(mv: move_mod.Move, moving_type: piece.PieceType, ctx: *const LegalityContext) LegalityDisposition {
    if (capturesOpponentKing(mv, ctx)) return .reject;
    if (ctx.in_check) return .needs_full_check;
    if (moving_type == .king) return .needs_full_check;
    if (mv.flag == .en_passant or mv.flag == .castle) return .needs_full_check;
    return legalityDispositionPinned(mv, ctx);
}

inline fn legalityDispositionGenerated(mv: move_mod.Move, ctx: *const LegalityContext) LegalityDisposition {
    if (capturesOpponentKing(mv, ctx)) return .reject;
    if (ctx.in_check) return .needs_full_check;
    const from_mask = bitboard.bit(mv.from);
    const flag = mv.flag;
    if (flag != .en_passant and flag != .castle and (from_mask & (ctx.pinned | ctx.king_mask)) == 0) return .accept;
    if ((from_mask & ctx.king_mask) != 0) return .needs_full_check;
    if (flag == .en_passant or flag == .castle) return .needs_full_check;
    return legalityDispositionPinnedFromMask(mv, ctx, from_mask);
}

inline fn legalityDispositionPinned(mv: move_mod.Move, ctx: *const LegalityContext) LegalityDisposition {
    return legalityDispositionPinnedFromMask(mv, ctx, bitboard.bit(mv.from));
}

inline fn capturesOpponentKing(mv: move_mod.Move, ctx: *const LegalityContext) bool {
    return (bitboard.bit(mv.to) & ctx.opponent_king) != 0;
}

inline fn legalityDispositionPinnedFromMask(mv: move_mod.Move, ctx: *const LegalityContext, from_mask: bitboard.Bitboard) LegalityDisposition {
    if ((ctx.pinned & from_mask) == 0) return .accept;
    if (moveStaysOnPinLine(ctx.king_square, mv.from, mv.to)) return .accept;
    return .reject;
}

inline fn moveStaysOnPinLine(king_square: square.Square, from: square.Square, to: square.Square) bool {
    return isCollinear(king_square, from, to);
}

/// Whether `c` lies on the rank, file or diagonal through the distinct
/// squares `a` and `b` (every caller passes a king and another piece): one
/// LINE lookup instead of the file/rank/diagonal arithmetic it replaced
/// (`isCollinearByCoords`, the test reference).
pub inline fn isCollinear(a: square.Square, b: square.Square, c: square.Square) bool {
    std.debug.assert(a != b);
    return (lineMask(a, b) & bitboard.bit(c)) != 0;
}

/// Every square of the rank, file or diagonal through two distinct squares
/// `a` and `b`; 0 when they share no line (or are equal).
pub inline fn lineMask(a: square.Square, b: square.Square) bitboard.Bitboard {
    const row: *const [64]bitboard.Bitboard = &LINE[@intFromEnum(a)];
    return row[@intFromEnum(b)];
}

fn isCollinearByCoords(a: square.Square, b: square.Square, c: square.Square) bool {
    if (a.file() == b.file() and b.file() == c.file()) return true;
    if (a.rank() == b.rank() and b.rank() == c.rank()) return true;

    const af: i8 = @intCast(a.file());
    const ar: i8 = @intCast(a.rank());
    const bf: i8 = @intCast(b.file());
    const br: i8 = @intCast(b.rank());
    const cf: i8 = @intCast(c.file());
    const cr: i8 = @intCast(c.rank());

    return (af - ar == bf - br and bf - br == cf - cr) or
        (af + ar == bf + br and bf + br == cf + cr);
}

test "LINE collinearity equals the coordinate test for distinct squares" {
    for (0..64) |a| {
        for (0..64) |b| {
            if (a == b) continue;
            for (0..64) |c| {
                const sa = square.Square.fromIndex(@intCast(a));
                const sb = square.Square.fromIndex(@intCast(b));
                const sc = square.Square.fromIndex(@intCast(c));
                try std.testing.expectEqual(isCollinearByCoords(sa, sb, sc), isCollinear(sa, sb, sc));
            }
        }
    }
}

/// Fills `ctx` through an out-pointer instead of returning by value: the sret
/// return built the struct with scalar stores in a local temp and immediately
/// re-copied it with 64-byte vector loads — a store-forward stall that was 82%
/// of this function's samples in the endgame profile. `known_in_check`, when
/// non-null, must equal `isInCheck(pos, pos.side_to_move)` and skips the
/// duplicate attack query (search already computed it for the node).
fn initLegalityContext(pos: *const position.Position, known_in_check: ?bool, ctx: *LegalityContext) void {
    switch (pos.side_to_move) {
        .white => initLegalityContextFor(.white, pos, known_in_check, ctx),
        .black => initLegalityContextFor(.black, pos, known_in_check, ctx),
    }
}

fn initLegalityContextFor(comptime side: types.Color, pos: *const position.Position, known_in_check: ?bool, ctx: *LegalityContext) void {
    const opponent = side.other();
    const occupied = pos.occupancy();
    const opponent_pawns = pos.pieceBitboard(opponent, .pawn);
    const opponent_knights = pos.pieceBitboard(opponent, .knight);
    const opponent_bishops = pos.pieceBitboard(opponent, .bishop);
    const opponent_rooks = pos.pieceBitboard(opponent, .rook);
    const opponent_queens = pos.pieceBitboard(opponent, .queen);
    const opponent_king = pos.pieceBitboard(opponent, .king);
    const king_square = pos.kingSquare(side).?;
    const in_check = known_in_check orelse attacks.isSquareAttackedByBitboards(
        king_square,
        opponent,
        occupied,
        opponent_pawns,
        opponent_knights,
        opponent_bishops,
        opponent_rooks,
        opponent_queens,
        opponent_king,
    );

    ctx.* = .{
        .side = side,
        .opponent = opponent,
        .occupied = occupied,
        .opponent_pawns = opponent_pawns,
        .opponent_knights = opponent_knights,
        .opponent_bishops = opponent_bishops,
        .opponent_rooks = opponent_rooks,
        .opponent_queens = opponent_queens,
        .opponent_king = opponent_king,
        .king_square = king_square,
        .king_mask = bitboard.bit(king_square),
        .in_check = in_check,
        .pinned = if (in_check) 0 else computePinnedPieces(
            occupied,
            pos.occupancyFor(side),
            opponent_bishops | opponent_queens,
            opponent_rooks | opponent_queens,
            king_square,
        ),
    };
}

/// Pieces of `side` pinned to their own king by enemy sliders: the only
/// piece between the king and an enemy bishop/rook/queen on that line
/// (either colour's view, unlike the legality context, which is the side to
/// move's). 0 without a king. Used by the pin-aware SEE.
pub fn pinnedPieces(pos: *const position.Position, side: types.Color) bitboard.Bitboard {
    return switch (side) {
        .white => pinnedPiecesFor(.white, pos),
        .black => pinnedPiecesFor(.black, pos),
    };
}

/// Comptime-side specialization of `pinnedPieces` so `see.Pins.init` folds both
/// colour offsets into constant struct displacements with no stack round-trip.
pub inline fn pinnedPiecesFor(comptime side: types.Color, pos: *const position.Position) bitboard.Bitboard {
    const king_square = pos.kingSquare(side) orelse return 0;
    const enemy = comptime side.other();
    const enemy_queens = pos.pieceBitboard(enemy, .queen);
    return computePinnedPieces(
        pos.occupancy(),
        pos.occupancyFor(side),
        pos.pieceBitboard(enemy, .bishop) | enemy_queens,
        pos.pieceBitboard(enemy, .rook) | enemy_queens,
        king_square,
    );
}

fn computePinnedPieces(
    occupied: bitboard.Bitboard,
    own_occ: bitboard.Bitboard,
    enemy_bishop_like: bitboard.Bitboard,
    enemy_rook_like: bitboard.Bitboard,
    king_square: square.Square,
) bitboard.Bitboard {
    // From the snipers instead of the rays: an enemy slider on a line of its
    // kind through the king pins the one piece between them when that piece
    // is the only one there and is ours. On each ray this is the per-ray test
    // (first blocker ours, next blocker such a slider; a farther slider on
    // the same ray has two pieces in between), without the ray walk's three
    // data-dependent exits per ray; only the sniper loop branches.
    const king_index = @intFromEnum(king_square);
    var snipers = (PIN_ROOK_RAYS[king_index] & enemy_rook_like) | (PIN_BISHOP_RAYS[king_index] & enemy_bishop_like);
    var pinned: bitboard.Bitboard = 0;
    while (snipers != 0) {
        const sniper = bitboard.popLsbUnchecked(&snipers);
        const between = BETWEEN[king_index][@intFromEnum(sniper)] & occupied;
        const single = @intFromBool(between != 0) & @intFromBool((between & (between -% 1)) == 0);
        pinned |= between & own_occ & (0 -% @as(bitboard.Bitboard, single));
    }
    return pinned;
}

/// The per-ray form `computePinnedPieces` replaced (differential test reference).
fn computePinnedPiecesByRays(
    occupied: bitboard.Bitboard,
    own_occ: bitboard.Bitboard,
    enemy_bishop_like: bitboard.Bitboard,
    enemy_rook_like: bitboard.Bitboard,
    king_square: square.Square,
) bitboard.Bitboard {
    const king_index = @intFromEnum(king_square);
    var pinned: bitboard.Bitboard = 0;
    if ((enemy_rook_like & PIN_ROOK_RAYS[king_index]) != 0) {
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_rook_like, king_index, .east);
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_rook_like, king_index, .west);
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_rook_like, king_index, .north);
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_rook_like, king_index, .south);
    }
    if ((enemy_bishop_like & PIN_BISHOP_RAYS[king_index]) != 0) {
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_bishop_like, king_index, .north_east);
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_bishop_like, king_index, .north_west);
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_bishop_like, king_index, .south_east);
        pinned |= pinnedAlongRay(occupied, own_occ, enemy_bishop_like, king_index, .south_west);
    }
    return pinned;
}

inline fn pinnedAlongRay(
    occupied: bitboard.Bitboard,
    own_occ: bitboard.Bitboard,
    enemy_sliders: bitboard.Bitboard,
    king_index: u6,
    comptime direction: PinDirection,
) bitboard.Bitboard {
    const blockers = PIN_RAYS[king_index][@intFromEnum(direction)] & occupied;
    if (blockers == 0) return 0;

    const candidate = firstBlocker(blockers, direction);
    const candidate_mask = bitboard.bit(candidate);
    if ((own_occ & candidate_mask) == 0) return 0;

    const beyond_candidate = PIN_RAYS[@intFromEnum(candidate)][@intFromEnum(direction)] & occupied;
    if (beyond_candidate == 0) return 0;
    const pinner = firstBlocker(beyond_candidate, direction);
    return if ((enemy_sliders & bitboard.bit(pinner)) != 0) candidate_mask else 0;
}

inline fn firstBlocker(blockers: bitboard.Bitboard, comptime direction: PinDirection) square.Square {
    return switch (direction) {
        .north, .east, .north_east, .north_west => bitboard.lsb(blockers).?,
        .south, .west, .south_east, .south_west => bitboard.msb(blockers).?,
    };
}

fn initPinRays() [64][8]bitboard.Bitboard {
    @setEvalBranchQuota(20_000);
    var table = [_][8]bitboard.Bitboard{[_]bitboard.Bitboard{0} ** 8} ** 64;
    for (0..64) |idx| {
        const from = square.Square.fromIndex(@intCast(idx));
        table[idx][@intFromEnum(PinDirection.north)] = rayMask(from, 0, 1);
        table[idx][@intFromEnum(PinDirection.south)] = rayMask(from, 0, -1);
        table[idx][@intFromEnum(PinDirection.east)] = rayMask(from, 1, 0);
        table[idx][@intFromEnum(PinDirection.west)] = rayMask(from, -1, 0);
        table[idx][@intFromEnum(PinDirection.north_east)] = rayMask(from, 1, 1);
        table[idx][@intFromEnum(PinDirection.north_west)] = rayMask(from, -1, 1);
        table[idx][@intFromEnum(PinDirection.south_east)] = rayMask(from, 1, -1);
        table[idx][@intFromEnum(PinDirection.south_west)] = rayMask(from, -1, -1);
    }
    return table;
}

fn initBetween() [64][64]bitboard.Bitboard {
    @setEvalBranchQuota(200_000);
    var table = [_][64]bitboard.Bitboard{[_]bitboard.Bitboard{0} ** 64} ** 64;
    for (0..64) |from| {
        for (0..8) |direction| {
            const ray = PIN_RAYS[from][direction];
            var rest = ray;
            while (rest != 0) {
                const to = @ctz(rest);
                rest &= rest - 1;
                table[from][to] = ray & ~PIN_RAYS[to][direction] & ~(@as(bitboard.Bitboard, 1) << to);
            }
        }
    }
    return table;
}

fn initLine() [64][64]bitboard.Bitboard {
    @setEvalBranchQuota(200_000);
    var table = [_][64]bitboard.Bitboard{[_]bitboard.Bitboard{0} ** 64} ** 64;
    // Opposite directions in PinDirection order (north, south, east, west,
    // north_east, north_west, south_east, south_west).
    const opposite = [8]usize{ 1, 0, 3, 2, 7, 6, 5, 4 };
    for (0..64) |from| {
        for (0..8) |direction| {
            const line = PIN_RAYS[from][direction] | PIN_RAYS[from][opposite[direction]] | (@as(bitboard.Bitboard, 1) << from);
            var rest = PIN_RAYS[from][direction];
            while (rest != 0) {
                const to = @ctz(rest);
                rest &= rest - 1;
                table[from][to] = line;
            }
        }
    }
    return table;
}

fn initPinRookRays() [64]bitboard.Bitboard {
    var table = [_]bitboard.Bitboard{0} ** 64;
    for (0..64) |idx| {
        table[idx] = PIN_RAYS[idx][@intFromEnum(PinDirection.north)] |
            PIN_RAYS[idx][@intFromEnum(PinDirection.south)] |
            PIN_RAYS[idx][@intFromEnum(PinDirection.east)] |
            PIN_RAYS[idx][@intFromEnum(PinDirection.west)];
    }
    return table;
}

fn initPinBishopRays() [64]bitboard.Bitboard {
    var table = [_]bitboard.Bitboard{0} ** 64;
    for (0..64) |idx| {
        table[idx] = PIN_RAYS[idx][@intFromEnum(PinDirection.north_east)] |
            PIN_RAYS[idx][@intFromEnum(PinDirection.north_west)] |
            PIN_RAYS[idx][@intFromEnum(PinDirection.south_east)] |
            PIN_RAYS[idx][@intFromEnum(PinDirection.south_west)];
    }
    return table;
}

fn rayMask(from: square.Square, file_delta: i8, rank_delta: i8) bitboard.Bitboard {
    var file: i8 = @intCast(from.file());
    var rank: i8 = @intCast(from.rank());
    var mask: bitboard.Bitboard = 0;
    while (true) {
        file += file_delta;
        rank += rank_delta;
        if (file < 0 or file >= 8 or rank < 0 or rank >= 8) break;
        mask |= bitboard.bit(square.Square.fromCoords(@intCast(file), @intCast(rank)));
    }
    return mask;
}

const CastleRookMove = struct {
    from: square.Square,
    to: square.Square,
};

fn castleRookMove(side: types.Color, king_destination: square.Square) CastleRookMove {
    return switch (side) {
        .white => switch (king_destination) {
            .g1 => .{ .from = .h1, .to = .f1 },
            .c1 => .{ .from = .a1, .to = .d1 },
            else => unreachable,
        },
        .black => switch (king_destination) {
            .g8 => .{ .from = .h8, .to = .f8 },
            .c8 => .{ .from = .a8, .to = .d8 },
            else => unreachable,
        },
    };
}

fn enPassantCapturedPawnSquare(side: types.Color, destination: square.Square) square.Square {
    const index: u6 = @intFromEnum(destination);
    return @enumFromInt(switch (side) {
        .white => index - 8,
        .black => index + 8,
    });
}

fn removeCapturedFromBitboards(
    pawns: *bitboard.Bitboard,
    knights: *bitboard.Bitboard,
    bishops: *bitboard.Bitboard,
    rooks: *bitboard.Bitboard,
    queens: *bitboard.Bitboard,
    kings: *bitboard.Bitboard,
    captured_piece: piece.Piece,
    sq: square.Square,
) void {
    const mask = ~bitboard.bit(sq);
    switch (captured_piece.pieceType()) {
        .pawn => pawns.* &= mask,
        .knight => knights.* &= mask,
        .bishop => bishops.* &= mask,
        .rook => rooks.* &= mask,
        .queen => queens.* &= mask,
        .king => kings.* &= mask,
        .none => unreachable,
    }
}

fn testContainsMove(list: *const move_mod.MoveList, target: move_mod.Move) bool {
    for (list.slice()) |mv| {
        if (mv == target) return true;
    }
    return false;
}

test "start position has 20 legal moves" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.startpos();
    var list = move_mod.MoveList.init();
    generate(&pos, &list);
    try std.testing.expectEqual(@as(usize, 20), list.count);
}

test "legal generator rejects pseudo captures of the opponent king" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("6k1/5Q2/6K1/8/8/8/8/8 w - - 0 1");

    var legal_moves = move_mod.MoveList.init();
    generate(&pos, &legal_moves);
    try std.testing.expect(!testContainsMove(&legal_moves, move_mod.Move.init(.f7, .g8, .capture)));

    var tactical_moves = move_mod.MoveList.init();
    generateCapturesAndPromotions(&pos, &tactical_moves);
    try std.testing.expect(!testContainsMove(&tactical_moves, move_mod.Move.init(.f7, .g8, .capture)));
}

test "legal generator filters pinned rook moves that expose king" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1");
    var list = move_mod.MoveList.init();
    generate(&pos, &list);

    for (list.slice()) |mv| {
        try std.testing.expect(!(mv.from == .e2 and mv.to == .d2));
    }
}

test "en passant legality rejects discovered self-check" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    var list = move_mod.MoveList.init();
    generate(&pos, &list);

    for (list.slice()) |mv| {
        try std.testing.expect(!(mv.from == .e5 and mv.to == .d6 and mv.flag == .en_passant));
    }
}

test "playMoveCopy handles castling rook relocation" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const next = playMoveCopy(&pos, move_mod.Move.init(.e1, .g1, .castle));

    try std.testing.expectEqual(piece.Piece.white_king, next.pieceAt(.g1));
    try std.testing.expectEqual(piece.Piece.white_rook, next.pieceAt(.f1));
    try std.testing.expectEqual(piece.Piece.none, next.pieceAt(.e1));
    try std.testing.expectEqual(piece.Piece.none, next.pieceAt(.h1));
}

fn isLegalMoveReference(pos: *const position.Position, mv: move_mod.Move) bool {
    const moving_piece = pos.pieceAt(mv.from);
    if (moving_piece == .none) return false;
    if (moving_piece.color().? != pos.side_to_move) return false;

    const next = playMoveCopy(pos, mv);
    return !isInCheck(&next, pos.side_to_move);
}

fn generateReference(pos: *const position.Position, list: *move_mod.MoveList) void {
    var pseudo_moves = move_mod.MoveList.init();
    pseudo.generate(pos, &pseudo_moves);

    list.clear();
    for (pseudo_moves.slice()) |mv| {
        if (isLegalMoveReference(pos, mv)) list.add(mv);
    }
}

test "optimized legal generation matches reference ordering on representative positions" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        "rn1qkbnr/pbpppppp/8/1p6/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1",
        // No-pins/no-special king-map path: x-ray retreat along the attacker's
        // ray, a defended capture, and plain endgame king walks.
        "4k3/8/8/8/r3K3/8/8/8 w - - 0 1",
        "4k3/8/5b2/8/3q4/4K3/8/8 w - - 0 1",
        "8/2k5/3p4/p2P1p2/P2P1P2/8/8/4K3 w - - 0 1",
        "8/8/4k3/8/4K3/8/8/8 w - - 0 1",
    };

    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        var actual = move_mod.MoveList.init();
        var expected = move_mod.MoveList.init();
        generate(&pos, &actual);
        generateReference(&pos, &expected);

        try std.testing.expectEqual(expected.count, actual.count);
        for (expected.slice(), 0..) |mv, idx| {
            try std.testing.expectEqual(mv, actual.slice()[idx]);
        }
    }
}

test "tactical legal generation matches filtered full legal moves on representative positions" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        fen.STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/P7/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };

    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        try std.testing.expect(!isInCheck(&pos, pos.side_to_move));

        var actual = move_mod.MoveList.init();
        var full = move_mod.MoveList.init();
        generateCapturesAndPromotions(&pos, &actual);
        generate(&pos, &full);

        var expected = move_mod.MoveList.init();
        for (full.slice()) |mv| {
            if (mv.isCapture() or mv.isPromotion()) expected.add(mv);
        }

        try std.testing.expectEqual(expected.count, actual.count);
        for (actual.slice()) |mv| {
            try std.testing.expect(mv.isCapture() or mv.isPromotion());
        }
        for (expected.slice(), 0..) |mv, idx| {
            try std.testing.expectEqual(mv, actual.slice()[idx]);
        }
    }
}

test "generateQuietChecks: every move is a legal quiet direct check" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "3k4/8/8/8/8/8/4R3/3K4 w - - 0 1",
        "4k3/8/8/3q4/8/5N2/3P4/3K4 b - - 0 1",
        "8/3k4/1p1p2p1/pP1P2Pp/P2K3P/8/4N3/8 w - - 0 1",
    };
    for (fens) |f| {
        var pos = try fen.parse(f);
        var checks = move_mod.MoveList.init();
        generateQuietChecks(&pos, &checks);
        var all = move_mod.MoveList.init();
        generate(&pos, &all);
        for (checks.slice()) |mv| {
            // quiet flag only
            try std.testing.expect(mv.flag == .quiet or mv.flag == .double_push);
            // present in the full legal list
            var found = false;
            for (all.slice()) |lm| {
                if (lm == mv) found = true;
            }
            try std.testing.expect(found);
            // actually gives check
            var state: make_unmake.StateInfo = undefined;
            _ = make_unmake.makeMove(&pos, mv, &state);
            const gives = isInCheck(&pos, pos.side_to_move);
            make_unmake.unmakeMove(&pos, mv, &state);
            try std.testing.expect(gives);
        }
    }
}

test "generateQuietChecks finds rook checks in a simple endgame" {
    const fen = @import("../core/fen.zig");
    var pos = try fen.parse("3k4/8/8/8/8/8/4R3/3K4 w - - 0 1");
    var checks = move_mod.MoveList.init();
    generateQuietChecks(&pos, &checks);
    // Re8+ (rank) and Rd2+ (file) at minimum
    try std.testing.expect(checks.count >= 2);
}

/// givesCheck must equal the make/isInCheck/unmake oracle for EVERY legal move.
fn expectGivesCheckMatchesOracle(pos: *position.Position) !void {
    var list = move_mod.MoveList.init();
    generate(pos, &list);
    const info = CheckInfo.init(pos);
    for (list.slice()) |mv| {
        const predicted = givesCheck(pos, mv);
        const predicted_info = info.givesCheck(pos, mv);
        var state = make_unmake.StateInfo{};
        _ = make_unmake.makeMove(pos, mv, &state);
        const actual = isInCheck(pos, pos.side_to_move);
        make_unmake.unmakeMove(pos, mv, &state);
        if (predicted != actual or predicted_info != actual) {
            var buf: [5]u8 = undefined;
            std.debug.print("givesCheck mismatch: move {s} predicted {} info {} oracle {}\n", .{ mv.toUci(&buf), predicted, predicted_info, actual });
            return error.TestUnexpectedResult;
        }
    }
}

test "givesCheck matches make/unmake oracle on every legal move of a diverse suite" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        // Broad middlegame / classic perft positions (castling, EP, promos, pins).
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        // Castling delivers check with the rook's FINAL square (all four flavors).
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
        "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
        "4k2r/8/8/8/8/8/8/5K2 b k - 0 1",
        "r3k3/8/8/8/8/8/8/3K4 b q - 0 1",
        // Castling available both sides, no check involved.
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        // EP opens the captured pawn's file but the capturer RE-BLOCKS it on
        // d6 — must read as NO check.
        "3k4/8/8/3pP3/8/8/8/3RK3 w - d6 0 1",
        // EP discovered check through the CAPTURED pawn's square (a2-g8
        // diagonal opens at d5; the capturer lands off-ray on d6).
        "6k1/8/8/3pP3/8/8/B7/4K3 w - d6 0 1",
        // EP discovered check through the capturer's FROM square (diagonal ray).
        "7k/8/8/3pP3/8/8/1B6/4K3 w - d6 0 1",
        // EP horizontal discovery: BOTH vacated squares sit on the rook's rank.
        "8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1",
        // Same shape for black: exd3 e.p. opens h4-a4 through e4 AND d4.
        "8/8/8/8/K2Pp2r/8/8/6k1 b - d3 0 1",
        // EP capture that is itself a direct pawn check.
        "8/2k5/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/3Pp3/8/2K5/8 b - d3 0 1",
        // EP illegal by horizontal pin (other moves still exercised).
        "8/8/8/K2pP2q/8/8/8/6k1 w - d6 0 1",
        // Promotions: all four pieces, checking (Q/B hit d7) and non-checking.
        "8/3kP3/8/8/8/8/8/4K3 w - - 0 1",
        // Capture-promotions with check along rank 8 (Q/R) and without (N/B).
        "3n3k/4P3/8/8/8/8/8/4K3 w - - 0 1",
        // Pure DISCOVERED promotion check: b8=any vacates b7, opening Ra7-h7.
        "8/RP5k/8/8/8/8/8/4K3 w - - 0 1",
        // Capture-promotion with the same discovery.
        "2n5/RP5k/8/8/8/8/8/4K3 w - - 0 1",
        // Black capture-promotion along rank 1.
        "4k3/8/8/8/8/8/6p1/4K2R b K - 0 1",
        // Double check: Bf6+ is direct bishop + discovered rook on the d-file.
        "3k4/8/8/8/3B4/8/8/3RK3 w - - 0 1",
        // King move discovers its own rook's check.
        "4k3/8/8/8/8/8/4K3/4R3 w - - 0 1",
        // Slider direct checks on all rays, black to move.
        "3q3k/8/8/8/8/8/8/K7 b - - 0 1",
        // Knight checks (Nb3+/Nc2+ from d4), black to move.
        "k7/8/8/8/3n4/8/8/K7 b - - 0 1",
        // Pawn checks including a checking double push (d2-d4+).
        "8/8/8/4k3/8/8/3PK3/8 w - - 0 1",
        // Pinned rook: pin-restricted legal moves.
        "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1",
        // Mover in check: evasions only (block, capture, king walk).
        "4k3/8/8/8/7b/8/8/4K3 w - - 0 1",
        // Endgame gate position + bare kings.
        "8/2k5/3p4/p2P1p2/P2P1P2/8/8/4K3 w - - 0 1",
        "8/8/4k3/8/4K3/8/8/8 w - - 0 1",
    };
    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        try expectGivesCheckMatchesOracle(&pos);
    }
}

fn walkGivesCheckEquivalence(pos: *position.Position, depth: usize) !void {
    var list = move_mod.MoveList.init();
    generate(pos, &list);
    const info = CheckInfo.init(pos);
    for (list.slice()) |mv| {
        const predicted = givesCheck(pos, mv);
        const predicted_info = info.givesCheck(pos, mv);
        var state = make_unmake.StateInfo{};
        _ = make_unmake.makeMove(pos, mv, &state);
        const actual = isInCheck(pos, pos.side_to_move);
        if (predicted != actual or predicted_info != actual) {
            make_unmake.unmakeMove(pos, mv, &state);
            var buf: [5]u8 = undefined;
            std.debug.print("givesCheck walk mismatch: move {s} predicted {} info {} oracle {}\n", .{ mv.toUci(&buf), predicted, predicted_info, actual });
            return error.TestUnexpectedResult;
        }
        if (depth > 1) try walkGivesCheckEquivalence(pos, depth - 1);
        make_unmake.unmakeMove(pos, mv, &state);
    }
}

test "givesCheck matches oracle across a 3-ply walk of rich positions" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    };
    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        try walkGivesCheckEquivalence(&pos, 3);
    }
}

/// Every (from, to, flag) encoding — 64 x 64 x 13 — against list containment:
/// the fast pseudo-legality test must equal `pseudo.generate` membership and
/// the hinted legality test must equal `generate` membership, with and without
/// the in-check hint.
fn expectFastLegalityMatchesLists(pos: *position.Position) !void {
    var pseudo_list = move_mod.MoveList.init();
    pseudo.generate(pos, &pseudo_list);
    var legal_list = move_mod.MoveList.init();
    generate(pos, &legal_list);
    const in_check = isInCheck(pos, pos.side_to_move);
    var from_index: u7 = 0;
    while (from_index < 64) : (from_index += 1) {
        var to_index: u7 = 0;
        while (to_index < 64) : (to_index += 1) {
            var flag_index: u5 = 0;
            while (flag_index <= @intFromEnum(move_mod.MoveFlag.promo_queen_capture)) : (flag_index += 1) {
                const mv = move_mod.Move.init(square.Square.fromIndex(@intCast(from_index)), square.Square.fromIndex(@intCast(to_index)), @enumFromInt(flag_index));
                const in_pseudo = testContainsMove(&pseudo_list, mv);
                const in_legal = testContainsMove(&legal_list, mv);
                if (isPseudoLegalMoveFast(pos, mv, null) != in_pseudo or isPseudoLegalMoveFast(pos, mv, in_check) != in_pseudo or
                    isLegalMoveHinted(pos, mv, null) != in_legal or isLegalMoveHinted(pos, mv, in_check) != in_legal)
                {
                    var buf: [5]u8 = undefined;
                    std.debug.print("fast legality mismatch: move {s} flag {d} pseudo {} legal {}\n", .{ mv.toUci(&buf), flag_index, in_pseudo, in_legal });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
}

test "fast pseudo-legality and hinted legality match the generators on every encoding of the diverse suite" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
        "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
        "4k2r/8/8/8/8/8/8/5K2 b k - 0 1",
        "r3k3/8/8/8/8/8/8/3K4 b q - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b - - 0 1",
        "3k4/8/8/3pP3/8/8/8/3RK3 w - d6 0 1",
        "6k1/8/8/3pP3/8/8/B7/4K3 w - d6 0 1",
        "8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1",
        "8/8/8/8/K2Pp2r/8/8/6k1 b - d3 0 1",
        "8/2k5/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/3Pp3/8/2K5/8 b - d3 0 1",
        "8/8/8/K2pP2q/8/8/8/6k1 w - d6 0 1",
        "8/3kP3/8/8/8/8/8/4K3 w - - 0 1",
        "3n3k/4P3/8/8/8/8/8/4K3 w - - 0 1",
        "8/RP5k/8/8/8/8/8/4K3 w - - 0 1",
        "2n5/RP5k/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/6p1/4K2R b K - 0 1",
        "3k4/8/8/8/3B4/8/8/3RK3 w - - 0 1",
        "4k3/8/8/8/8/8/4K3/4R3 w - - 0 1",
        "3q3k/8/8/8/8/8/8/K7 b - - 0 1",
        "k7/8/8/8/3n4/8/8/K7 b - - 0 1",
        "8/8/8/4k3/8/8/3PK3/8 w - - 0 1",
        "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1",
        "4k3/8/8/8/7b/8/8/4K3 w - - 0 1",
        "8/2k5/3p4/p2P1p2/P2P1P2/8/8/4K3 w - - 0 1",
        "8/8/4k3/8/4K3/8/8/8 w - - 0 1",
        // Castling with the transit square attacked / the king in check / rook missing.
        "4k3/8/8/8/8/8/5r2/4K2R w K - 0 1",
        "4k3/8/8/8/8/8/4r3/4K2R w K - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w KQ - 0 1",
        "r3k2r/8/8/8/8/8/8/2R1K2R b kq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3KR2 b kq - 0 1",
    };
    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        try expectFastLegalityMatchesLists(&pos);
    }
}

fn walkFastLegality(pos: *position.Position, depth: usize) !void {
    try expectFastLegalityMatchesLists(pos);
    if (depth == 0) return;
    var list = move_mod.MoveList.init();
    generate(pos, &list);
    for (list.slice()) |mv| {
        var state = make_unmake.StateInfo{};
        _ = make_unmake.makeMove(pos, mv, &state);
        try walkFastLegality(pos, depth - 1);
        make_unmake.unmakeMove(pos, mv, &state);
    }
}

test "fast legality matches the generators across a 2-ply walk of rich positions" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    };
    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        try walkFastLegality(&pos, 2);
    }
}

/// The in-check path of `generateHinted` (true hint) against the
/// make/isInCheck reference generator and the unhinted generator: identical
/// content AND order at every in-check node.
fn expectEvasionGenerationMatches(pos: *position.Position) !void {
    if (!isInCheck(pos, pos.side_to_move)) return;
    var hinted = move_mod.MoveList.init();
    generateHinted(pos, &hinted, true);
    var reference = move_mod.MoveList.init();
    generateReference(pos, &reference);
    var unhinted = move_mod.MoveList.init();
    generate(pos, &unhinted);
    try std.testing.expectEqual(reference.count, hinted.count);
    try std.testing.expectEqual(reference.count, unhinted.count);
    for (reference.slice(), 0..) |mv, idx| {
        try std.testing.expectEqual(mv, hinted.slice()[idx]);
        try std.testing.expectEqual(mv, unhinted.slice()[idx]);
    }
}

fn walkEvasionGeneration(pos: *position.Position, depth: usize, checked: *usize) !void {
    if (isInCheck(pos, pos.side_to_move)) {
        try expectEvasionGenerationMatches(pos);
        checked.* += 1;
    }
    if (depth == 0) return;
    var list = move_mod.MoveList.init();
    generate(pos, &list);
    for (list.slice()) |mv| {
        var state = make_unmake.StateInfo{};
        _ = make_unmake.makeMove(pos, mv, &state);
        try walkEvasionGeneration(pos, depth - 1, checked);
        make_unmake.unmakeMove(pos, mv, &state);
    }
}

test "in-check hinted generation matches the reference generator in content and order" {
    const fen = @import("../core/fen.zig");
    // Direct in-check cases: en passant capturing the checking pawn, block by a
    // single and a double push, block and capture by promotion, double check,
    // knight and pawn checkers, a pinned would-be blocker.
    const direct = [_][]const u8{
        "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1",
        "4k3/8/8/b7/8/8/1PP5/4K3 w - - 0 1",
        "K1r4k/1P6/8/8/8/8/8/8 w - - 0 1",
        "3k4/8/5B2/8/8/8/8/3RK3 b - - 0 1",
        "k7/8/1N6/8/8/8/8/K7 b - - 0 1",
        "8/8/8/4k3/3P4/8/8/4K3 b - - 0 1",
        "4k3/8/8/8/1b6/8/3N4/4K2r w - - 0 1",
        "4r1k1/8/8/8/8/8/3B4/4K3 w - - 0 1",
        "4k3/8/8/8/7b/8/8/4K3 w - - 0 1",
    };
    var checked: usize = 0;
    for (direct) |fen_text| {
        var pos = try fen.parse(fen_text);
        try std.testing.expect(isInCheck(&pos, pos.side_to_move));
        try expectEvasionGenerationMatches(&pos);
        checked += 1;
    }
    const walks = [_][]const u8{
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    };
    for (walks) |fen_text| {
        var pos = try fen.parse(fen_text);
        try walkEvasionGeneration(&pos, 3, &checked);
    }
    try std.testing.expect(checked > 1000);
}

fn expectGenerationMatchesReference(pos: *position.Position) !void {
    var reference = move_mod.MoveList.init();
    generateReference(pos, &reference);
    var unhinted = move_mod.MoveList.init();
    generate(pos, &unhinted);
    var hinted = move_mod.MoveList.init();
    generateHinted(pos, &hinted, isInCheck(pos, pos.side_to_move));
    try std.testing.expectEqual(reference.count, unhinted.count);
    try std.testing.expectEqual(reference.count, hinted.count);
    for (reference.slice(), 0..) |mv, idx| {
        try std.testing.expectEqual(mv, unhinted.slice()[idx]);
        try std.testing.expectEqual(mv, hinted.slice()[idx]);
    }
    // The tactical generator against the filtered full legal list.
    var tactical = move_mod.MoveList.init();
    generateCapturesAndPromotionsHinted(pos, &tactical, isInCheck(pos, pos.side_to_move));
    if (!isInCheck(pos, pos.side_to_move)) {
        var expected = move_mod.MoveList.init();
        for (reference.slice()) |mv| {
            if (mv.isCapture() or mv.isPromotion()) expected.add(mv);
        }
        try std.testing.expectEqual(expected.count, tactical.count);
        for (expected.slice(), 0..) |mv, idx| try std.testing.expectEqual(mv, tactical.slice()[idx]);
    }
}

fn walkGenerationReference(pos: *position.Position, depth: usize) !void {
    try expectGenerationMatchesReference(pos);
    if (depth == 0) return;
    var list = move_mod.MoveList.init();
    generate(pos, &list);
    for (list.slice()) |mv| {
        var state = make_unmake.StateInfo{};
        _ = make_unmake.makeMove(pos, mv, &state);
        try walkGenerationReference(pos, depth - 1);
        make_unmake.unmakeMove(pos, mv, &state);
    }
}

test "fused generation with opponent-only castling rights or an uncapturable en-passant square matches the reference" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        // Mover without rights, opponent with rights (both colours).
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R4RK1 w kq - 0 1",
        "r4rk1/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQ - 0 1",
        // An en-passant square a mover pawn attacks (the uncapturable ones
        // follow below).
        "4k3/8/8/2Pp4/8/8/8/4K3 w - d6 0 1",
        // Pins with opponent-only rights (fused context, general filter).
        "r3k2r/8/8/8/1b6/8/3N4/4K3 w kq - 0 1",
    };
    for (fens) |fen_text| {
        var pos = try fen.parse(fen_text);
        try expectGenerationMatchesReference(&pos);
    }
    // fen.parse drops an en-passant target no pawn can use (C-EP-KEY), so the
    // uncapturable case is built by hand: d6 set after the double push d7d5
    // with no white pawn beside it. canFuseLegality must look at
    // enPassantCapturable, not at the bare square: without castling rights
    // the first position takes the fused path.
    const uncapturable = [_][]const u8{
        "4k3/8/8/3p4/8/8/8/4K3 w - - 0 1",
        "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    };
    for (uncapturable, 0..) |fen_text, idx| {
        var pos = try fen.parse(fen_text);
        pos.en_passant = .d6;
        @import("../core/zobrist.zig").initHashes(&pos);
        try std.testing.expect(pos.en_passant != null and !enPassantCapturable(&pos));
        if (idx == 0) try std.testing.expect(canFuseLegality(&pos));
        try expectGenerationMatchesReference(&pos);
    }
    const walks = [_][]const u8{
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    for (walks) |fen_text| {
        var pos = try fen.parse(fen_text);
        try walkGenerationReference(&pos, 3);
    }
}

test "sniper pin computation matches the per-ray walk" {
    var prng = std.Random.DefaultPrng.init(0x9e37_79b9);
    const rand = prng.random();
    for (0..20_000) |trial| {
        // Sparse to dense boards; the king square is never occupied by others.
        const density: u6 = @intCast(1 + trial % 5);
        var occupied: bitboard.Bitboard = 0;
        for (0..density) |_| occupied |= rand.int(u64) & rand.int(u64);
        const king: square.Square = @enumFromInt(rand.uintLessThan(u8, 64));
        occupied &= ~bitboard.bit(king);
        const own = occupied & rand.int(u64);
        const enemy = occupied & ~own;
        const bishop_like = enemy & rand.int(u64);
        const rook_like = enemy & (rand.int(u64) | bishop_like & rand.int(u64));
        const all = occupied | bitboard.bit(king);
        try std.testing.expectEqual(
            computePinnedPiecesByRays(all, own, bishop_like, rook_like, king),
            computePinnedPieces(all, own, bishop_like, rook_like, king),
        );
    }
}

/// generate-then-filter, the form `generateHinted`'s legality-fused paths
/// replace (differential test reference).
fn generateByFilter(pos: *const position.Position, list: *move_mod.MoveList) void {
    pseudo.generate(pos, list);
    if (list.count == 0) return;
    var ctx: LegalityContext = undefined;
    initLegalityContext(pos, null, &ctx);
    filterGeneral(pos, list, &ctx, false);
}

test "legality-fused generation equals generate-then-filter, content and order" {
    const fen = @import("../core/fen.zig");
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "4k3/8/8/2KpP2r/8/8/8/8 w - d6 0 1",
        "4k3/4r3/8/4P3/3pP3/8/4K3/4R3 b - e3 0 1",
        "r3k2r/8/8/8/3q4/8/8/R3K2R w KQkq - 0 1",
        "2kr1bnr/ppp2ppp/q1n5/4p3/2PP2b1/5N2/PP1BBPPP/RN1QK2R w KQ - 3 9",
    };
    var prng = std.Random.DefaultPrng.init(0x7e57_9e11);
    const rand = prng.random();
    for (fens) |text| {
        var pos = try fen.parse(text);
        // A random walk from each position covers pins, castling and en passant states.
        var states: [40]@import("make_unmake.zig").StateInfo = undefined;
        for (0..40) |ply| {
            var fused = move_mod.MoveList.init();
            var filtered = move_mod.MoveList.init();
            generateHinted(&pos, &fused, null);
            generateByFilter(&pos, &filtered);
            try std.testing.expectEqualSlices(move_mod.Move, filtered.slice(), fused.slice());
            if (filtered.count == 0) break;
            const mv = filtered.moves[rand.uintLessThan(usize, filtered.count)];
            _ = make_unmake.makeMove(&pos, mv, &states[ply]);
        }
    }
}
