const std = @import("std");
const runtime = @import("../util/search_runtime.zig");
const types = @import("../core/types.zig");

pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 20;
const LOW_TIME_THRESHOLD_MS: u64 = 1_000;
const SUDDEN_DEATH_DIVISOR: u64 = 24;
const SUDDEN_DEATH_NO_INCREMENT_DIVISOR: u64 = 28;
const LOW_TIME_DIVISOR: u64 = 32;

/// TM arc r1 (2026-08-06): the phase and signal mechanisms below are env-gated
/// and DEFAULT OFF. Knob reference lives in docs/archive/TIME_MANAGEMENT.md.
///
/// Gates (booleans, set =1 to enable, =0 to disable):
///   ZQ_TM_CLAMP  — DEFAULT ON since 2026-09-30: clamp optimum (and thus the
///                  returned maximum) to the remaining-clock hard cap. Without
///                  it a plan can exceed the clock in two regimes: the last
///                  move before a time control (movestogo 1 plans 130% of the
///                  remaining clock at the shipped spend level) and
///                  increment-heavy low clocks (100ms left + 1s inc plans
///                  255ms). ZQ_TM_CLAMP=0 recovers the 6.0.0–6.3.0 plans.
///   ZQ_TM_PHASE  — game-phase soft-budget ramp keyed on the full-move clock.
///   ZQ_TM_NF     — soft-limit scaling by node-fraction of the best root move.
///   ZQ_TM_BM     — soft-limit scaling by best-move stability streak.
///   ZQ_TM_SC     — soft-limit scaling by score-trend stability.
///
/// Spend-level knob (r2): ZQ_TM_OPT_PCT — uniform percent scale on the soft
/// (optimum) budget; DEFAULT 130 (shipped); 100 = legacy v5.8.3 spend.
///
/// Hard-budget shape (r6 lane 1): ZQ_TM_MAX_GROWTH_PCT / ZQ_TM_MAX_FRAC_DIV —
/// instability-armed burst headroom on the sudden-death maximum; DEFAULT
/// 300 / 6 (was 50 / 8). Set 50 / 8 to recover the pre-r6 1.5x ceiling
/// bit-for-bit.
pub const TmConfig = struct {
    /// ZQ_TM_CLAMP: no plan may exceed the remaining clock (see above).
    clamp_fix: bool = true,

    /// ZQ_TM_OPT_PCT (r2 spend-level knob): uniform percent scale on the soft
    /// (optimum) budget, applied with the phase ramp BEFORE the low-time
    /// emergency caps (safety clamps always win); the maximum budget inherits
    /// the raise through its optimum-derived formula but stays under the
    /// remaining/8 fraction cap and the hard cap. 100 = bit-identical legacy.
    /// Motivation: v5.8.3 anchor games spend 82.7% of the available clock vs
    /// the field's 89.4%, gap concentrated in the opening.
    /// DEFAULT 130 (SHIPPED 2026-08-07, user call): +9.9/+7.3/+9.0 vs v5.8.3
    /// at 8s/20s/60s — significant at both ends, no negative tendency
    /// anywhere; the only surviving mechanism of TM arc r1/r2. Set
    /// ZQ_TM_OPT_PCT=100 to recover legacy spend exactly.
    opt_pct: u32 = 130,

    /// ZQ_TM_MAX_GROWTH_PCT / ZQ_TM_MAX_FRAC_DIV (r6 lane 1, burst headroom):
    /// the HARD (maximum) sudden-death budget as a percentage of the soft one
    /// and as a fraction of the remaining clock:
    ///   maximum = min(optimum + max(optimum*growth/100, inc/2),
    ///                 remaining/frac_div + inc/2,
    ///                 hard_cap)
    /// The head shipped 50 / 8, i.e. a hard budget of exactly 1.5x the soft one:
    /// the binary instability gate (best move changed OR |dscore| >= 80cp) makes
    /// the search keep going, and it then hits that ceiling. Measured on 178
    /// replayed r3 gauntlet games (12,973 of our moves, warm TT, simulated
    /// 20+0.2 clock, r6 lane 1): the 1.5x ceiling BINDS on 14.3% of moves, and
    /// on 11.4% the last completed iteration had just changed its best move or
    /// lost >= 30cp — the search wanted more depth exactly where the position
    /// was moving. Field reference (r3 gauntlet, 121,100 of our moves at 180+1,
    /// past the book): burst capacity t/(remaining/20 + inc) p99 1.42x, max
    /// 1.65x, 0.000% of moves above 2x, while every top-5 opponent bursts to
    /// p99 3-4x on 3-5% of moves.
    /// 300 / 6 gives an effective ceiling of ~2.5-3.1x the soft budget (the
    /// clock fraction binds first, and it tightens as the clock runs down, so
    /// the burst shrinks in time trouble). The Controller starts at the legacy
    /// 50 / 8 ceiling and the ID loop arms this value only for the iteration
    /// after a completed best-move change or >=30cp score drop. Set 50 / 8 to
    /// recover the head's budgets bit-for-bit.
    max_growth_pct: u32 = 300,
    max_fraction_divisor: u32 = 6,

    /// ZQ_TM_PHASE: enable the game-phase ramp. The soft (optimum) budget is
    /// multiplied by a hyperbolic decay over the full-move clock m:
    ///   pct(m) = min + (max - min) * H / (H + (m - 1))
    /// so move 1 gets max%, the factor passes halfway to min at move H+1, and
    /// decays toward min% in long games. Applied BEFORE the low-time emergency
    /// caps, so the safety clamps always win.
    phase: bool = false,
    /// ZQ_TM_PHASE_MAX_PCT: ramp value at move 1 (percent of base optimum).
    phase_max_pct: u32 = 140,
    /// ZQ_TM_PHASE_MIN_PCT: asymptotic late-game floor (percent).
    phase_min_pct: u32 = 80,
    /// ZQ_TM_PHASE_HALF: full-move count after move 1 at which the ramp has
    /// decayed halfway from max to min.
    phase_half_moves: u32 = 24,

    /// ZQ_TM_NF: node-fraction signal. Higher fraction of the last iteration's
    /// root nodes under the best move = easier decision = spend less:
    ///   pct = nf_base_pct - nf_slope_pct * fraction   (fraction in [0,1])
    nf: bool = false,
    /// ZQ_TM_NF_BASE_PCT: factor at fraction 0 (all nodes elsewhere).
    nf_base_pct: u32 = 145,
    /// ZQ_TM_NF_SLOPE_PCT: linear cut across the full [0,1] fraction range.
    nf_slope_pct: u32 = 65,

    /// ZQ_TM_BM: best-move stability signal. streak = consecutive completed
    /// iterations with the same best move (1 = it just changed):
    ///   pct = max(bm_min_pct, bm_max_pct - bm_step_pct * (streak - 1))
    /// While enabled it REPLACES the binary same-best-move stability gate.
    bm: bool = false,
    /// ZQ_TM_BM_MAX_PCT: factor right after a best-move change.
    bm_max_pct: u32 = 130,
    /// ZQ_TM_BM_MIN_PCT: floor for long-stable best moves.
    bm_min_pct: u32 = 85,
    /// ZQ_TM_BM_STEP_PCT: cut per additional stable iteration.
    bm_step_pct: u32 = 6,

    /// ZQ_TM_SC: score-trend signal. A falling score vs the previous iteration
    /// extends the budget; a flat/rising score uses sc_stable_pct:
    ///   drop > 0:  pct = 100 + min(drop_cp * sc_drop_pct / 10, sc_max_pct)
    ///   otherwise: pct = sc_stable_pct
    /// While enabled it REPLACES the binary +/-80cp stability window.
    sc: bool = false,
    /// ZQ_TM_SC_DROP_PCT: extra percent per 10cp of score drop.
    sc_drop_pct_per_10cp: u32 = 4,
    /// ZQ_TM_SC_MAX_PCT: cap on the score-drop extension (extra percent).
    sc_max_extra_pct: u32 = 60,
    /// ZQ_TM_SC_STABLE_PCT: factor when the score held or rose (100 = neutral;
    /// below 100 converts confirmed stability into saved time).
    sc_stable_pct: u32 = 100,

    /// ZQ_TM_SIG_MIN_PCT / ZQ_TM_SIG_MAX_PCT: clamp on the combined
    /// (multiplicative) signal factor.
    sig_min_pct: u32 = 40,
    sig_max_pct: u32 = 250,

    /// ZQ_TM_V2: TM v2 clock model and soft stop (docs/research/
    /// TM_V2_DESIGN_2026-10-13.md, step 2). Struct default off; the engine
    /// process turns it on (`loadTmConfigFromEnv`), and ZQ_TM_V2=0 restores
    /// exactly the 6.4.0 plans and stops. Clock searches only; movetime, depth and
    /// node limits are unchanged. With an increment the target is
    ///   T = inc + (R - reserve) / horizon - overhead   (>= floor% of inc)
    /// so the full increment is spent and the clock settles at an explicit
    /// reserve instead of the ~20 increments the legacy plan strands. The
    /// hard budget lets one move draw on that reserve:
    ///   M = min(T * burst%, T + share% * (R - inc - 4*overhead - T)).
    /// Without increment T = (R - overhead) / horizon0 and the share is
    /// share0%. With movestogo the horizon is min(movestogo, horizon) and the
    /// period's safety margin replaces the reserve.
    v2: bool = false,
    /// ZQ_TM_V2_H / ZQ_TM_V2_H0: planning horizon in moves with / without an
    /// increment (our T1 gauntlet front-loads like the field at ~24; the
    /// log-return optimum on our game lengths is 21-31 after move 60).
    v2_horizon_inc: u32 = 24,
    v2_horizon_noinc: u32 = 28,
    /// ZQ_TM_V2_RES: reserve target in percent of the increment (1000 = 10
    /// increments; the 6.4.0 T1 games end with a median 28).
    v2_reserve_inc_pct: u32 = 1000,
    /// ZQ_TM_V2_BLEND: with an increment and no movestogo, plan with a
    /// horizon and reserve that follow the increment (`v2HorizonInc`,
    /// `v2ReserveIncPct`): 24 moves and 1000 % up to 100 ms, 18 moves and
    /// 500 % from 400 ms on, linear in between. Struct default off (the
    /// planner tests keep their configurations); the engine process turns it
    /// on, and ZQ_TM_V2_BLEND=0 keeps the fixed values. An explicit
    /// ZQ_TM_V2_H keeps the horizon fixed and an explicit ZQ_TM_V2_RES the
    /// reserve, each on its own (`applyV2IncBlend`).
    v2_blend_horizon: bool = false,
    v2_blend_reserve: bool = false,
    /// ZQ_TM_V2_PH: with an increment and no movestogo, plan the upper part
    /// of the bank (the clock above the reserve) with a horizon that follows
    /// the full-move number (`v2HorizonAt`, `v2BankShare`): this increment's
    /// horizon (`v2HorizonInc`) up to move `v2_phase_from_move`, the late
    /// horizon from move `v2_phase_to_move` on, linear between as an exact
    /// fraction. The first `v2_phase_keep_pct` percent of the increment of
    /// the bank are always planned with the increment's horizon.
    /// Motive (c3750 gauntlet of 454cbf316, 3,256 games at 86.349+0.72): with
    /// the fixed horizon of 18 we end the game with a median 20.6 s on the
    /// clock (the 22-engine field: 7.5 s), because the stable classes stop at
    /// half the target and the clock settles where that half equals the
    /// increment, at reserve + horizon * increment; at moves 25-55 we spend
    /// 17-25 % less a move than Stockfish 19 and Triumviratus 8.0. The shape
    /// spends that standing clock in the late middlegame. Up to move 20, and
    /// at any move while the bank is no larger than the kept part, the plan
    /// is the fixed horizon's, bit for bit: a clock that is already short is
    /// never planned shorter. (A shape over the whole bank, 18 to 8, doubled
    /// the moves played under 6 s in a replay of the gauntlet's contested
    /// games, 12.5 a game against 6.1, and in a first true-clock run sat at
    /// 3-5 s from move 45 on; over the bank above 12 increments, 18 to 5, the
    /// replay gives 7.2 with five sixths of the time moved to moves 20-49.)
    /// Struct default off (the planner tests keep their configurations); the
    /// engine process turns it on (`applyV2Phase`): the late horizon then
    /// goes from this increment's horizon at 100 ms or less (no shape: 8+0.08
    /// and 10+0.10 plans are unchanged) to `v2_phase_horizon_late` at 400 ms
    /// or more. ZQ_TM_V2_PH=0 turns it off, and so does an explicit
    /// ZQ_TM_V2_H, whatever ZQ_TM_V2_PH says: a horizon set by hand stays
    /// fixed.
    /// A position whose FEN restarts the move counter plans with the fixed
    /// horizon for longer: the conservative side.
    v2_phase: bool = false,
    /// With `v2_phase_explicit` the four values below apply at any increment
    /// (ZQ_TM_V2_PH_OPEN / _LATE / _FROM / _TO set in the environment, each
    /// at most `V2_PHASE_MAX`); without it `v2_phase_horizon_open` is unused
    /// (the opening horizon is `v2HorizonInc`).
    v2_phase_explicit: bool = false,
    v2_phase_horizon_open: u32 = 18,
    v2_phase_horizon_late: u32 = 5,
    v2_phase_from_move: u32 = 20,
    v2_phase_to_move: u32 = 45,
    /// ZQ_TM_V2_PH_KEEP: the part of the bank the shape leaves alone, in
    /// percent of the increment (1200: twelve increments, 8.64 s at 0.72 s).
    /// 0 shapes the whole bank.
    v2_phase_keep_pct: u32 = 1200,
    /// ZQ_TM_V2_PH_CAP: the most the shaped part adds to one move's target,
    /// in percent of the increment, unless the opening horizon alone plans
    /// more from it. At 86.349+0.72 the cap seldom binds (the replay moves by
    /// a tenth of a percent); with a large clock on a small increment
    /// (10 min + 1 s) it leaves the plan at the fixed horizon's instead of
    /// emptying the clock over moves 30-55.
    v2_phase_cap_pct: u32 = 400,
    /// ZQ_TM_V2_FLOOR: lower bound on T while the clock is under the reserve,
    /// percent of the increment.
    v2_floor_inc_pct: u32 = 40,
    /// ZQ_TM_V2_BURST: hard budget at most this percent of T.
    v2_burst_pct: u32 = 500,
    /// ZQ_TM_V2_SHARE / ZQ_TM_V2_SHARE0: percent of the clock above the
    /// target one move may draw, with / without an increment.
    v2_share_inc_pct: u32 = 40,
    v2_share_noinc_pct: u32 = 15,
    /// ZQ_TM_V2_MTG_SPARE: with movestogo, plan the period for this many
    /// moves more than the control requires. 0 is the 6.5.0 plan: the clock
    /// is divided by the moves to go, and the last move before the control
    /// gets all of it as target and as hard budget (down to the safety
    /// margin); in 80 games at 40/60 that left 60 ms on the clock three
    /// times. With 1 (default since 2026-11-11, docs/research/
    /// roadmap-20261111/clock.md) the clock is divided by the moves to go
    /// plus one, so the last move is planned like the others (half of the
    /// clock at most), every move's burst is the usual share of the rest,
    /// and about one average move's time is carried into the next period:
    /// on every control in use the unspent time is not lost.
    ///
    /// The bound this gives, in whole milliseconds, for a clock R above 1 s.
    /// Let U = R - Move Overhead * (moves to go + 2), not below zero (moves
    /// to go taken as 1 to 50). Then
    ///   hard budget <= max(1, floor(0.7 * U)),
    /// so at least 30 % of R is left after any move of the period, the last
    /// one included, whatever the increment. The 1 is the planner's floor:
    /// where the margin uses the clock up (U of 0 or 1) target and hard
    /// budget are both 1 ms. At or under 1 s this rule does not apply: the
    /// low-clock planner (`planMovesToGo`, unchanged) plans the move. Without
    /// increment its hard budget is at most 3/32 of the clock less one Move
    /// Overhead, but not below its own floors of 1 ms each for the target
    /// and its half (a 10 ms clock gets 1 and 2 ms); with an increment it
    /// may plan the whole clock less the overhead. These are bounds on the
    /// budget, not on the wall clock, which the search reads every 1024
    /// nodes.
    v2_mtg_spare_moves: u32 = 1,
    /// ZQ_TM_V2_FORCED: target percent when the root has one legal move.
    v2_forced_pct: u32 = 25,
    /// ZQ_TM_V2_C3: TM v2 step 3, graded stop urgency (design doc, "Step 3
    /// spec"). Struct default off; the engine process turns it on, and
    /// ZQ_TM_V2_C3=0 restores step 2's yes/no soft arm exactly. On a v2 clock
    /// search every completed iteration re-arms the soft deadline at
    ///   T * clamp(K * u(streak), floor, burst / T)
    /// where streak counts the completed iterations since the best move last
    /// changed or the score jumped >= 80 cp, and u is the factor of its
    /// streak class (`v2_c3_class_permille`).
    /// The root's fail-low/challenger disarm and the forced-move 25 % target
    /// (with step 2's arm) are unchanged. Low-clock guard (`c3LowClock`):
    /// when a move that ran to the burst cap would leave less than the
    /// reserve target, the multiplier is capped at 1.0 for that move.
    v2_c3: bool = false,
    /// ZQ_TM_V2_C3_K: the level K in percent, on every class. 120 matches
    /// step 2's spend near 1M nodes per move (about 20+0.2 on a Zen 3 core) in the
    /// warm-hash policy simulation (vot/FIT-WARM.md). Deadlines at the
    /// default floor: streak 0 -> the burst cap, 1-3 -> 3.4 T, 4-11 -> 1.7 T,
    /// 12-19 -> 0.77 T, 20 and more -> the floor (0.5 T).
    v2_c3_k_pct: u32 = 120,
    /// ZQ_TM_V2_C3_U: the urgency u of the six streak classes (streak 0 /
    /// 1-3 / 4-11 / 12-19 / 20-29 / >= 30), in permille, six comma-separated
    /// values. The soft deadline of a class is T * K * u, between the floor
    /// and the hard budget. The fitted table (`C3_CLASS_PERMILLE`).
    v2_c3_class_permille: [C3_CLASS_COUNT]u32 = C3_CLASS_PERMILLE,
    /// ZQ_TM_V2_C3_FLOOR: lowest soft deadline of any class, percent of T.
    /// 50: the classes of streak 20 and more stop at half the target. They
    /// hold 21 % of the moves at 10+0.1, 65 % at 60+0.6 and 75 % at 40/60, so
    /// the engine uses about 80 % of its clock at the longer controls. That
    /// is not idle time: a fuller clock keeps every later target and burst
    /// larger. Raising the floor to 77 % (tested 2026-11-11, docs/research/
    /// roadmap-20261111/clock.md) spent the clock and lost 9.5 Elo at 60+0.6
    /// in self-play and against the pool.
    v2_c3_floor_pct: u32 = 50,
    /// ZQ_TM_V2_C3_NF: modulate TM v2 C3 soft urgency by the root best move's
    /// subtree-node fraction (`best_move_nodes / total_root_nodes`, depth >= 8).
    /// Default off: external 6-engine timed validation on Zen 3 (600g paired @
    /// 12+0.12) measured +19.1 [+4.2, +34.0] Elo vs 095_PGO with NF off vs
    /// +15.1 (1550/800) and +8.7 (1350/700). Kept opt-in via ZQ_TM_V2_C3_NF=1.
    v2_c3_nf: bool = false,
    v2_c3_nf_base_permille: u32 = 1350,
    v2_c3_nf_slope_permille: u32 = 700,
    v2_c3_nf_min_depth: u16 = 8,
    /// ZQ_TM_TRACE: emit `info string tm ...` lines (plan, each completed
    /// iteration, stop) for clock audits and the value-of-time dataset.
    trace: bool = false,

    pub fn signalsEnabled(self: TmConfig) bool {
        return self.nf or self.bm or self.sc;
    }
};

pub fn loadTmConfigFromEnv() TmConfig {
    const a = std.heap.page_allocator;
    var cfg = TmConfig{};
    cfg.clamp_fix = envFlag(a, "ZQ_TM_CLAMP") orelse cfg.clamp_fix;
    cfg.opt_pct = envU32(a, "ZQ_TM_OPT_PCT") orelse cfg.opt_pct;
    cfg.max_growth_pct = envU32(a, "ZQ_TM_MAX_GROWTH_PCT") orelse cfg.max_growth_pct;
    cfg.max_fraction_divisor = envU32(a, "ZQ_TM_MAX_FRAC_DIV") orelse cfg.max_fraction_divisor;
    cfg.phase = envFlag(a, "ZQ_TM_PHASE") orelse cfg.phase;
    cfg.phase_max_pct = envU32(a, "ZQ_TM_PHASE_MAX_PCT") orelse cfg.phase_max_pct;
    cfg.phase_min_pct = envU32(a, "ZQ_TM_PHASE_MIN_PCT") orelse cfg.phase_min_pct;
    cfg.phase_half_moves = envU32(a, "ZQ_TM_PHASE_HALF") orelse cfg.phase_half_moves;
    cfg.nf = envFlag(a, "ZQ_TM_NF") orelse cfg.nf;
    cfg.nf_base_pct = envU32(a, "ZQ_TM_NF_BASE_PCT") orelse cfg.nf_base_pct;
    cfg.nf_slope_pct = envU32(a, "ZQ_TM_NF_SLOPE_PCT") orelse cfg.nf_slope_pct;
    cfg.bm = envFlag(a, "ZQ_TM_BM") orelse cfg.bm;
    cfg.bm_max_pct = envU32(a, "ZQ_TM_BM_MAX_PCT") orelse cfg.bm_max_pct;
    cfg.bm_min_pct = envU32(a, "ZQ_TM_BM_MIN_PCT") orelse cfg.bm_min_pct;
    cfg.bm_step_pct = envU32(a, "ZQ_TM_BM_STEP_PCT") orelse cfg.bm_step_pct;
    cfg.sc = envFlag(a, "ZQ_TM_SC") orelse cfg.sc;
    cfg.sc_drop_pct_per_10cp = envU32(a, "ZQ_TM_SC_DROP_PCT") orelse cfg.sc_drop_pct_per_10cp;
    cfg.sc_max_extra_pct = envU32(a, "ZQ_TM_SC_MAX_PCT") orelse cfg.sc_max_extra_pct;
    cfg.sc_stable_pct = envU32(a, "ZQ_TM_SC_STABLE_PCT") orelse cfg.sc_stable_pct;
    cfg.sig_min_pct = envU32(a, "ZQ_TM_SIG_MIN_PCT") orelse cfg.sig_min_pct;
    cfg.sig_max_pct = envU32(a, "ZQ_TM_SIG_MAX_PCT") orelse cfg.sig_max_pct;
    // Process default since the 6.5 merge (2026-10-15): the engine runs TM v2
    // unless ZQ_TM_V2=0 (6.4.0 plans). The struct default stays legacy so the
    // planner tests keep their explicit configurations.
    cfg.v2 = envFlag(a, "ZQ_TM_V2") orelse true;
    cfg.v2_horizon_inc = @max(1, envU32(a, "ZQ_TM_V2_H") orelse cfg.v2_horizon_inc);
    cfg.v2_horizon_noinc = @max(1, envU32(a, "ZQ_TM_V2_H0") orelse cfg.v2_horizon_noinc);
    cfg.v2_reserve_inc_pct = envU32(a, "ZQ_TM_V2_RES") orelse cfg.v2_reserve_inc_pct;
    // Process default since 2026-12-01 (F1 Stage B): the increment blend is on
    // unless ZQ_TM_V2_BLEND=0; a horizon or reserve set explicitly stays fixed.
    applyV2IncBlend(&cfg, envFlag(a, "ZQ_TM_V2_BLEND") orelse true, envPresent(a, "ZQ_TM_V2_H"), envPresent(a, "ZQ_TM_V2_RES"));
    // Process default: the move shape is on with the blend unless
    // ZQ_TM_V2_PH=0 or an explicit ZQ_TM_V2_H fixes the horizon; any of
    // ZQ_TM_V2_PH_OPEN / _LATE / _FROM / _TO makes the shape explicit (it
    // then applies at every increment).
    applyV2Phase(&cfg, envFlag(a, "ZQ_TM_V2_PH"), envFlag(a, "ZQ_TM_V2_BLEND") orelse true, envPresent(a, "ZQ_TM_V2_H"));
    cfg.v2_phase_explicit = envPresent(a, "ZQ_TM_V2_PH_OPEN") or envPresent(a, "ZQ_TM_V2_PH_LATE") or
        envPresent(a, "ZQ_TM_V2_PH_FROM") or envPresent(a, "ZQ_TM_V2_PH_TO");
    cfg.v2_phase_horizon_open = std.math.clamp(envU32(a, "ZQ_TM_V2_PH_OPEN") orelse cfg.v2_phase_horizon_open, 1, V2_PHASE_MAX);
    cfg.v2_phase_horizon_late = std.math.clamp(envU32(a, "ZQ_TM_V2_PH_LATE") orelse cfg.v2_phase_horizon_late, 1, V2_PHASE_MAX);
    cfg.v2_phase_from_move = @min(envU32(a, "ZQ_TM_V2_PH_FROM") orelse cfg.v2_phase_from_move, V2_PHASE_MAX);
    cfg.v2_phase_to_move = @min(envU32(a, "ZQ_TM_V2_PH_TO") orelse cfg.v2_phase_to_move, V2_PHASE_MAX);
    cfg.v2_phase_keep_pct = envU32(a, "ZQ_TM_V2_PH_KEEP") orelse cfg.v2_phase_keep_pct;
    cfg.v2_phase_cap_pct = envU32(a, "ZQ_TM_V2_PH_CAP") orelse cfg.v2_phase_cap_pct;
    cfg.v2_floor_inc_pct = envU32(a, "ZQ_TM_V2_FLOOR") orelse cfg.v2_floor_inc_pct;
    cfg.v2_burst_pct = @max(100, envU32(a, "ZQ_TM_V2_BURST") orelse cfg.v2_burst_pct);
    cfg.v2_share_inc_pct = @min(100, envU32(a, "ZQ_TM_V2_SHARE") orelse cfg.v2_share_inc_pct);
    cfg.v2_share_noinc_pct = @min(100, envU32(a, "ZQ_TM_V2_SHARE0") orelse cfg.v2_share_noinc_pct);
    cfg.v2_forced_pct = @min(100, envU32(a, "ZQ_TM_V2_FORCED") orelse cfg.v2_forced_pct);
    cfg.v2_mtg_spare_moves = @min(8, envU32(a, "ZQ_TM_V2_MTG_SPARE") orelse cfg.v2_mtg_spare_moves);
    // Process default since the 6.5 merge (2026-10-15): TM v2 runs with C3
    // unless ZQ_TM_V2_C3=0 (step 2) or ZQ_TM_V2=0 (legacy). The struct
    // default stays off so the planner tests keep their configurations.
    cfg.v2_c3 = envFlag(a, "ZQ_TM_V2_C3") orelse true;
    cfg.v2_c3_k_pct = envU32(a, "ZQ_TM_V2_C3_K") orelse cfg.v2_c3_k_pct;
    envU32List(a, "ZQ_TM_V2_C3_U", &cfg.v2_c3_class_permille);
    cfg.v2_c3_floor_pct = envU32(a, "ZQ_TM_V2_C3_FLOOR") orelse cfg.v2_c3_floor_pct;
    cfg.v2_c3_nf = envFlag(a, "ZQ_TM_V2_C3_NF") orelse cfg.v2_c3_nf;
    cfg.v2_c3_nf_base_permille = envU32(a, "ZQ_TM_V2_C3_NF_BASE") orelse cfg.v2_c3_nf_base_permille;
    cfg.v2_c3_nf_slope_permille = envU32(a, "ZQ_TM_V2_C3_NF_SLOPE") orelse cfg.v2_c3_nf_slope_permille;
    cfg.trace = envFlag(a, "ZQ_TM_TRACE") orelse cfg.trace;
    return cfg;
}

/// Process-wide snapshot frozen at first Engine construction or cold getter.
/// Engine-less tools/tests use the same acquire/release initialization boundary.
pub fn tmConfig() TmConfig {
    return @import("startup.zig").tmConfig();
}

fn envU32(allocator: std.mem.Allocator, name: []const u8) ?u32 {
    const text = std.process.getEnvVarOwned(allocator, name) catch return null;
    defer allocator.free(text);
    return std.fmt.parseInt(u32, std.mem.trim(u8, text, " \t\r\n"), 10) catch null;
}

/// Comma-separated list of exactly `out.len` values; anything else leaves
/// `out` untouched.
fn envU32List(allocator: std.mem.Allocator, name: []const u8, out: []u32) void {
    const text = std.process.getEnvVarOwned(allocator, name) catch return;
    defer allocator.free(text);
    var parsed: [16]u32 = undefined;
    if (out.len > parsed.len) return;
    var count: usize = 0;
    var parts = std.mem.splitScalar(u8, std.mem.trim(u8, text, " \t\r\n"), ',');
    while (parts.next()) |part| {
        if (count == out.len) return;
        parsed[count] = std.fmt.parseInt(u32, std.mem.trim(u8, part, " \t"), 10) catch return;
        count += 1;
    }
    if (count != out.len) return;
    @memcpy(out, parsed[0..out.len]);
}

/// Whether `name` is set in the environment at all (any value).
fn envPresent(allocator: std.mem.Allocator, name: []const u8) bool {
    return std.process.hasEnvVar(allocator, name) catch false;
}

/// The increment blend's switches from the environment: on with `blend`,
/// except for a horizon or a reserve set explicitly (ZQ_TM_V2_H,
/// ZQ_TM_V2_RES), which then stays at its set value.
fn applyV2IncBlend(cfg: *TmConfig, blend: bool, explicit_horizon: bool, explicit_reserve: bool) void {
    cfg.v2_blend_horizon = blend and !explicit_horizon;
    cfg.v2_blend_reserve = blend and !explicit_reserve;
}

/// TM v2 increment blend (`TmConfig.v2_blend_horizon`/`v2_blend_reserve`):
/// the plan's horizon and reserve go from (24 moves, 1000 % of the
/// increment) at an increment of 100 ms or less to (18, 500 %) at 400 ms or
/// more, linearly in the increment between, in whole moves and percent.
const V2_BLEND_LOW_INC_MS: u64 = 100;
const V2_BLEND_SPAN_MS: u64 = 300;
const V2_BLEND_HORIZON_LOW: u64 = 24;
const V2_BLEND_HORIZON_HIGH: u64 = 18;
const V2_BLEND_RESERVE_LOW_PCT: u64 = 1000;
const V2_BLEND_RESERVE_HIGH_PCT: u64 = 500;

fn v2BlendStep(increment_ms: u64) u64 {
    return @min(increment_ms -| V2_BLEND_LOW_INC_MS, V2_BLEND_SPAN_MS);
}

/// The planning horizon with an increment and no movestogo.
pub fn v2HorizonInc(cfg: TmConfig, increment_ms: u64) u64 {
    if (!cfg.v2_blend_horizon) return cfg.v2_horizon_inc;
    return V2_BLEND_HORIZON_LOW - @divTrunc((V2_BLEND_HORIZON_LOW - V2_BLEND_HORIZON_HIGH) * v2BlendStep(increment_ms), V2_BLEND_SPAN_MS);
}

/// The reserve target in percent of the increment (no movestogo).
pub fn v2ReserveIncPct(cfg: TmConfig, increment_ms: u64) u64 {
    if (!cfg.v2_blend_reserve) return cfg.v2_reserve_inc_pct;
    return V2_BLEND_RESERVE_LOW_PCT - @divTrunc((V2_BLEND_RESERVE_LOW_PCT - V2_BLEND_RESERVE_HIGH_PCT) * v2BlendStep(increment_ms), V2_BLEND_SPAN_MS);
}

/// Largest horizon and move number the move shape takes from the
/// environment: `v2HorizonAt`'s products then stay far inside u64.
pub const V2_PHASE_MAX: u32 = 1024;

/// The move shape's switch from the environment: on with `flag`, by default
/// with the increment blend, and never beside a horizon set explicitly
/// (ZQ_TM_V2_H), which stays fixed.
fn applyV2Phase(cfg: *TmConfig, flag: ?bool, blend: bool, explicit_horizon: bool) void {
    cfg.v2_phase = (flag orelse blend) and !explicit_horizon;
}

/// A planning horizon in moves as the exact fraction `num / den`.
pub const Horizon = struct {
    num: u64,
    den: u64,

    /// `ms` divided by the horizon, rounded down.
    pub fn share(self: Horizon, ms: u64) u64 {
        return @intCast(@as(u128, ms) * self.den / self.num);
    }
};

/// The planning horizon with an increment and no movestogo at full-move
/// number `fullmove_number`. Without the move shape (`TmConfig.v2_phase`) it
/// is `v2HorizonInc`. With it the horizon is the opening horizon up to move
/// `v2_phase_from_move`, the late horizon from move `v2_phase_to_move` on and
/// linear between, kept as a fraction so that it changes with every move.
/// The opening horizon is `v2HorizonInc` (so the plan up to
/// `v2_phase_from_move` is the unshaped one), and the late horizon follows
/// the increment like the blend: the opening horizon at 100 ms or less (no
/// shape), `v2_phase_horizon_late` at 400 ms or more. With
/// `v2_phase_explicit` both are the configured values at any increment.
pub fn v2HorizonAt(cfg: TmConfig, increment_ms: u64, fullmove_number: u16) Horizon {
    if (!cfg.v2_phase) return .{ .num = v2HorizonInc(cfg, increment_ms), .den = 1 };
    const open: u64 = if (cfg.v2_phase_explicit)
        std.math.clamp(cfg.v2_phase_horizon_open, 1, V2_PHASE_MAX)
    else
        @max(1, v2HorizonInc(cfg, increment_ms));
    const late_full: u64 = std.math.clamp(cfg.v2_phase_horizon_late, 1, V2_PHASE_MAX);
    // In 1/V2_BLEND_SPAN_MS moves: the late horizon at this increment.
    const blend_step: u64 = if (cfg.v2_phase_explicit) V2_BLEND_SPAN_MS else v2BlendStep(increment_ms);
    const open_scaled = open * V2_BLEND_SPAN_MS;
    const late_scaled = (open_scaled + late_full * blend_step) -| (open * blend_step);
    const from: u64 = @min(cfg.v2_phase_from_move, V2_PHASE_MAX);
    const to: u64 = @max(@min(cfg.v2_phase_to_move, V2_PHASE_MAX), from + 1);
    const span = to - from;
    const moved: u64 = @min(@as(u64, fullmove_number) -| from, span);
    // open + (late - open) * moved / span, over the common denominator.
    const num = (open_scaled * (span - moved) + late_scaled * moved);
    return .{ .num = @max(1, num), .den = span * V2_BLEND_SPAN_MS };
}

/// The part of the bank `above_ms` (the clock above the reserve) planned for
/// the move at `fullmove_number`, with an increment and no movestogo. Without
/// the move shape, up to move `v2_phase_from_move`, and wherever the shaped
/// horizon equals the opening one (an increment of 100 ms or less), this is
/// the bank divided by the opening horizon in one division: the unshaped
/// plan, bit for bit. Otherwise the first `v2_phase_keep_pct` percent of the
/// increment are divided by the opening horizon and only the rest by the
/// shaped one, so a bank no larger than the kept part is planned as before;
/// and the shaped part gives at most `v2_phase_cap_pct` percent of the
/// increment, or what the opening horizon gives if that is more.
pub fn v2BankShare(cfg: TmConfig, increment_ms: u64, fullmove_number: u16, above_ms: u64) u64 {
    const open = v2HorizonAt(cfg, increment_ms, 0);
    if (!cfg.v2_phase) return open.share(above_ms);
    const now = v2HorizonAt(cfg, increment_ms, fullmove_number);
    // Same configuration and increment: same denominator.
    if (now.num == open.num) return open.share(above_ms);
    const keep = increment_ms *| cfg.v2_phase_keep_pct / 100;
    const cap = increment_ms *| cfg.v2_phase_cap_pct / 100;
    const rest = above_ms -| keep;
    const shaped = @min(now.share(rest), @max(open.share(rest), cap));
    return open.share(@min(above_ms, keep)) + shaped;
}

fn envFlag(allocator: std.mem.Allocator, name: []const u8) ?bool {
    const parsed = envU32(allocator, name) orelse return null;
    return parsed != 0;
}

/// Largest clock, increment or movetime the planner works with (about 34
/// years). UCI accepts any u64; larger values saturate here so the pool,
/// percentage and nanosecond arithmetic below cannot wrap.
pub const MAX_PLAN_INPUT_MS: u64 = 1 << 40;

pub const Plan = struct {
    optimum_ms: u64,
    maximum_ms: u64,
};

/// `low_clock` is a TM v2 C3 start state only: disarmed, and this move's C3
/// deadline may not stretch past the target (`c3LowClock`). The first
/// completed iteration replaces it with `armed`; until then it acts exactly
/// like `disarmed`.
/// `fixed` is a `go movetime` search: one deadline, the movetime less the
/// move overhead. Nothing arms, scales or projects it; the search runs until
/// it (or to a depth, node or mate limit given beside it).
pub const SoftStop = enum(u8) { off, armed, disarmed, low_clock, fixed };

pub const Limits = struct {
    depth: ?u16 = null,
    node_limit: ?u64 = null,
    optimum_budget_ns: ?u64 = null,
    /// Live Controller deadline. Sudden-death clock searches start with the
    /// legacy 50/8 ceiling; the engine may replace it with the stored wider
    /// ceiling only after a completed unstable iteration.
    maximum_budget_ns: ?u64 = null,
    wider_maximum_budget_ns: ?u64 = null,
    /// UCI `go mate N`: stop once a completed iteration proves a mate in N
    /// moves or fewer; 0 = not requested. Other limits still apply; alone it
    /// searches to the depth ceiling. A plain u16 on purpose: it sits in this
    /// struct's existing padding, so the search context keeps its layout.
    mate_in_moves: u16 = 0,
    /// Preserve the UCI `go infinite` intent after GoLimits is converted so
    /// search policy cannot treat the request like a finite depth-64 search.
    infinite: bool = false,
    /// TM v2 soft stop. `off` keeps the legacy controller exactly. In TM v2
    /// clock searches the optimum becomes an in-search deadline that only
    /// applies while `armed` (after a stable completed iteration, or any
    /// completed iteration under C3, and until the root reports a fail-low
    /// or a challenger). One byte in the
    /// existing padding: the search context keeps its layout.
    soft: SoftStop = .off,

    pub fn hasFiniteLimit(self: Limits) bool {
        return !self.infinite and (self.depth != null or
            self.node_limit != null or
            self.optimum_budget_ns != null or
            self.maximum_budget_ns != null);
    }
};

pub const GoLimits = struct {
    depth: ?u16 = null,
    movetime_ms: ?u64 = null,
    node_limit: ?u64 = null,
    wtime_ms: ?u64 = null,
    btime_ms: ?u64 = null,
    winc_ms: u64 = 0,
    binc_ms: u64 = 0,
    movestogo: ?u32 = null,
    /// `go mate N`; 0 = not requested.
    mate_in_moves: u16 = 0,
    infinite: bool = false,

    pub fn hasExplicitLimit(self: GoLimits) bool {
        return self.depth != null or
            self.movetime_ms != null or
            self.node_limit != null or
            self.wtime_ms != null or
            self.btime_ms != null or
            self.mate_in_moves != 0 or
            self.infinite;
    }

    pub fn plan(self: GoLimits, side: types.Color, move_overhead_ms: u64, fullmove_number: u16) ?Plan {
        return self.planWithConfig(tmConfig(), side, move_overhead_ms, fullmove_number);
    }

    pub fn planWithConfig(self: GoLimits, cfg: TmConfig, side: types.Color, move_overhead_ms: u64, fullmove_number: u16) ?Plan {
        if (self.infinite) return null;

        if (self.movetime_ms) |raw_ms| {
            // Exact per-move budget: neither the phase ramp nor the clamp fix
            // applies (there is no clock to protect or redistribute). The
            // answer has to reach the GUI within the movetime, so the search
            // has the movetime less the move overhead; the overhead never
            // takes more than half of a short movetime. No soft part: time
            // that is not used is lost (Limits.soft = .fixed).
            // Typed: @min with a comptime-known bound narrows to u41.
            const ms: u64 = @min(raw_ms, MAX_PLAN_INPUT_MS);
            const budget_ms = @max(@as(u64, 1), ms - @min(move_overhead_ms, ms / 2));
            return .{ .optimum_ms = budget_ms, .maximum_ms = budget_ms };
        }

        const remaining: u64 = @min(switch (side) {
            .white => self.wtime_ms,
            .black => self.btime_ms,
        } orelse return null, MAX_PLAN_INPUT_MS);
        const increment: u64 = @min(switch (side) {
            .white => self.winc_ms,
            .black => self.binc_ms,
        }, MAX_PLAN_INPUT_MS);
        const hard_cap = @max(@as(u64, 1), if (remaining > move_overhead_ms) remaining - move_overhead_ms else 1);
        const phase_pct: u64 = if (cfg.phase) phaseFactorPct(cfg, fullmove_number) else 100;
        // r2 spend-level scale composes with the phase ramp; 100 * 100 / 100
        // keeps the legacy value exactly (bit-identity at defaults).
        const spend_pct: u64 = phase_pct * @max(@as(u64, 1), cfg.opt_pct) / 100;

        if (cfg.v2 and remaining > LOW_TIME_THRESHOLD_MS) {
            return planV2(cfg, remaining, increment, move_overhead_ms, self.movestogo, hard_cap, fullmove_number);
        }

        if (self.movestogo) |moves_to_go| {
            return planMovesToGo(cfg, remaining, increment, move_overhead_ms, moves_to_go, hard_cap, spend_pct);
        }

        return planSuddenDeath(cfg, remaining, increment, move_overhead_ms, hard_cap, spend_pct);
    }

    /// True when planWithConfig took the TM v2 path for this side's clock
    /// (above the shared low-time threshold, where legacy safety planning
    /// still applies).
    fn usesV2Plan(self: GoLimits, side: types.Color) bool {
        const remaining = switch (side) {
            .white => self.wtime_ms,
            .black => self.btime_ms,
        } orelse return false;
        return remaining > LOW_TIME_THRESHOLD_MS;
    }

    pub fn toControllerLimits(self: GoLimits, side: types.Color, move_overhead_ms: u64, fullmove_number: u16) Limits {
        var limits = Limits{
            .depth = self.depth,
            .node_limit = self.node_limit,
            .mate_in_moves = self.mate_in_moves,
            .infinite = self.infinite,
        };

        const cfg = tmConfig();
        if (self.planWithConfig(cfg, side, move_overhead_ms, fullmove_number)) |timing| {
            limits.optimum_budget_ns = timing.optimum_ms * std.time.ns_per_ms;
            limits.maximum_budget_ns = timing.maximum_ms * std.time.ns_per_ms;

            // A movetime is one deadline and nothing else.
            if (self.movetime_ms != null) {
                limits.soft = .fixed;
                return limits;
            }

            // TM v2 clock searches have one hard budget (the reserve-funded
            // burst cap) and a soft deadline armed by the search itself.
            if (cfg.v2 and self.usesV2Plan(side)) {
                limits.wider_maximum_budget_ns = limits.maximum_budget_ns;
                limits.soft = .disarmed;
                if (cfg.v2_c3) {
                    const remaining: u64 = @min((if (side == .white) self.wtime_ms else self.btime_ms).?, MAX_PLAN_INPUT_MS);
                    const increment: u64 = @min(if (side == .white) self.winc_ms else self.binc_ms, MAX_PLAN_INPUT_MS);
                    limits.soft = v2InitialSoft(cfg, remaining, increment, self.movestogo, timing.maximum_ms);
                }
                return limits;
            }

            // Moves-to-go retains its single deadline.
            // Only sudden-death clock searches store a second, instability-
            // armed ceiling; their live Controller deadline starts at 50/8.
            if (self.movestogo == null) {
                var legacy_cfg = cfg;
                legacy_cfg.max_growth_pct = 50;
                legacy_cfg.max_fraction_divisor = 8;
                const legacy = self.planWithConfig(legacy_cfg, side, move_overhead_ms, fullmove_number).?;
                limits.maximum_budget_ns = legacy.maximum_ms * std.time.ns_per_ms;
                limits.wider_maximum_budget_ns = timing.maximum_ms * std.time.ns_per_ms;
            }
        }

        return limits;
    }
};

/// Game-phase ramp factor (percent) for full-move number m:
///   pct(m) = min + (max - min) * H / (H + (m - 1))
/// Move 1 gets max%, the halfway point sits at move H+1, late game decays
/// toward min%. The clock naturally re-normalizes overspend/underspend (each
/// move re-divides the REMAINING time), so this redistributes thinking time
/// toward the opening/early middlegame rather than spending extra overall.
pub fn phaseFactorPct(cfg: TmConfig, fullmove_number: u16) u64 {
    const m: u64 = @max(1, fullmove_number);
    const h: u64 = @max(1, cfg.phase_half_moves);
    const max_pct: u64 = cfg.phase_max_pct;
    const min_pct: u64 = @min(cfg.phase_min_pct, max_pct);
    const span = max_pct - min_pct;
    return min_pct + span * h / (h + (m - 1));
}

/// Default (clamped) return path vs ZQ_TM_CLAMP=0. The unclamped form raises
/// maximum up to optimum even when optimum overshot the remaining-clock hard
/// cap (the 6.0.0–6.3.0 flag-risk defect); the clamp lowers optimum instead so
/// no budget ever exceeds hard_cap.
fn finishPlan(cfg: TmConfig, optimum_ms: u64, maximum_ms: u64, hard_cap: u64) Plan {
    if (cfg.clamp_fix) {
        const capped_maximum = @max(@as(u64, 1), @min(maximum_ms, hard_cap));
        const capped_optimum = @max(@as(u64, 1), @min(optimum_ms, capped_maximum));
        return .{ .optimum_ms = capped_optimum, .maximum_ms = capped_maximum };
    }
    return .{ .optimum_ms = optimum_ms, .maximum_ms = @max(optimum_ms, maximum_ms) };
}

/// TM v2 step 2 clock model; see `TmConfig.v2`. All terms saturate at zero;
/// the shared `finishPlan` clamp keeps both budgets under the hard cap.
fn planV2(cfg: TmConfig, remaining: u64, increment: u64, move_overhead_ms: u64, movestogo: ?u32, hard_cap: u64, fullmove_number: u16) Plan {
    var target: u64 = undefined;
    var bank: u64 = undefined;
    var share_pct: u64 = undefined;
    if (movestogo) |raw_mtg| {
        const mtg: u64 = std.math.clamp(raw_mtg, 1, 50);
        const longest: u64 = if (increment > 0) cfg.v2_horizon_inc else cfg.v2_horizon_noinc;
        const horizon: u64 = @min(mtg, longest);
        const safety = move_overhead_ms * (mtg + 2);
        const pool = (remaining + increment * (horizon - 1)) -| safety;
        const spare: u64 = cfg.v2_mtg_spare_moves;
        // The pool divided by the moves it has to last for: the moves to go,
        // plus the spare ones, up to the longest horizon.
        target = pool / @min(mtg + spare, @max(horizon, longest));
        // Future increments are not on the clock yet: never plan more than
        // half of what is (review finding). The 6.5.0 plan exempts the last
        // move of the period.
        if (mtg >= 2 or spare > 0) target = @min(target, (remaining -| safety) / 2);
        bank = (remaining -| safety) -| target;
        share_pct = if (spare == 0) @max(cfg.v2_share_inc_pct, 100 / horizon) else cfg.v2_share_inc_pct;
    } else if (increment > 0) {
        const reserve = increment * v2ReserveIncPct(cfg, increment) / 100;
        const above = remaining -| reserve;
        const below = reserve -| remaining;
        // Under the reserve the cut is the opening horizon's at every move.
        const cut = v2HorizonAt(cfg, increment, 0).share(below);
        target = ((increment + v2BankShare(cfg, increment, fullmove_number, above)) -| cut) -| move_overhead_ms;
        target = @max(target, increment * cfg.v2_floor_inc_pct / 100);
        // The increment arrives after the move: never plan more than half of
        // what is on the clock now (inc >> remaining would otherwise plan the
        // whole clock).
        target = @min(target, (remaining -| move_overhead_ms) / 2);
        bank = (remaining -| (increment + 4 * move_overhead_ms)) -| target;
        share_pct = cfg.v2_share_inc_pct;
    } else {
        target = (remaining -| move_overhead_ms) / cfg.v2_horizon_noinc;
        bank = remaining -| target;
        share_pct = cfg.v2_share_noinc_pct;
    }
    target = @max(@as(u64, 1), target);
    const maximum = @min(target * cfg.v2_burst_pct / 100, target + bank * share_pct / 100);
    return finishPlan(cfg, target, @max(target, maximum), hard_cap);
}

fn planMovesToGo(cfg: TmConfig, remaining: u64, increment: u64, move_overhead_ms: u64, moves_to_go: u32, hard_cap: u64, spend_pct: u64) Plan {
    const mtg = std.math.clamp(moves_to_go, 1, 50);
    const reserve = move_overhead_ms * (@as(u64, mtg) + 2);
    const future_increment = increment * (@as(u64, mtg) - 1);
    const time_pool = if (remaining + future_increment > reserve)
        remaining + future_increment - reserve
    else
        1;

    var optimum_ms = @max(@as(u64, 1), time_pool / mtg);
    // Phase/spend scale on the raw optimum; the low-time emergency cap below
    // still applies afterwards, so safety clamps always win.
    optimum_ms = @max(@as(u64, 1), optimum_ms * spend_pct / 100);
    if (remaining <= LOW_TIME_THRESHOLD_MS) {
        const safe_remaining = @max(@as(u64, 1), if (remaining > move_overhead_ms) remaining - move_overhead_ms else 1);
        const emergency_cap = @max(@as(u64, 1), safe_remaining / 16 + increment / 4);
        optimum_ms = @min(optimum_ms, emergency_cap);
    }

    var maximum_ms = optimum_ms + @max(@as(u64, 1), optimum_ms / 2);
    maximum_ms = @min(maximum_ms, hard_cap);
    return finishPlan(cfg, optimum_ms, maximum_ms, hard_cap);
}

fn planSuddenDeath(cfg: TmConfig, remaining: u64, increment: u64, move_overhead_ms: u64, hard_cap: u64, spend_pct: u64) Plan {
    const safe_remaining = @max(@as(u64, 1), if (remaining > move_overhead_ms) remaining - move_overhead_ms else 1);
    const divisor: u64 = if (remaining <= LOW_TIME_THRESHOLD_MS)
        LOW_TIME_DIVISOR
    else if (increment == 0)
        SUDDEN_DEATH_NO_INCREMENT_DIVISOR
    else
        SUDDEN_DEATH_DIVISOR;

    var optimum_ms = safe_remaining / divisor;
    optimum_ms += increment / 4;
    // Phase/spend scale on the raw optimum; the low-time emergency cap below
    // still applies afterwards, so safety clamps always win.
    optimum_ms = optimum_ms * spend_pct / 100;
    optimum_ms = @max(@as(u64, 1), optimum_ms);

    if (remaining <= LOW_TIME_THRESHOLD_MS) {
        const emergency_cap = @max(@as(u64, 1), safe_remaining / 16 + increment / 4);
        optimum_ms = @min(optimum_ms, emergency_cap);
    }

    // Burst headroom applies only while there is a clock to burst from; inside
    // the low-time regime the legacy 1.5x ceiling stands (safety clamps win).
    const growth_pct: u64 = if (remaining <= LOW_TIME_THRESHOLD_MS) 50 else cfg.max_growth_pct;
    const fraction_divisor: u64 = if (remaining <= LOW_TIME_THRESHOLD_MS) 8 else @max(@as(u64, 1), cfg.max_fraction_divisor);
    const growth_margin = @max(@as(u64, 1), @max(optimum_ms * growth_pct / 100, increment / 2));
    const fraction_cap = @max(@as(u64, 1), safe_remaining / fraction_divisor + increment / 2);
    var maximum_ms = optimum_ms + growth_margin;
    maximum_ms = @min(maximum_ms, fraction_cap);
    maximum_ms = @min(maximum_ms, hard_cap);

    return finishPlan(cfg, optimum_ms, maximum_ms, hard_cap);
}

/// Per-iteration inputs for the three-signal soft-limit scaler. All values are
/// deterministic functions of the completed iteration (no wall clock), so the
/// scaler is unit-testable and fixed-depth searches remain bit-identical.
pub const SignalInputs = struct {
    /// Permille of the last iteration's root nodes spent under the current
    /// best move. null = unavailable (no hints recorded).
    best_move_node_permille: ?u32 = null,
    /// Consecutive completed iterations (including this one) with the same
    /// best move; 1 means the best move just changed (or first iteration).
    best_move_streak: u32 = 1,
    /// Score drop vs the previous iteration in cp (positive = current score is
    /// LOWER, i.e. the position is deteriorating). null = no previous iteration.
    score_drop_cp: ?i32 = null,
};

/// Combined multiplicative soft-limit factor in percent (100 = neutral).
/// Each enabled signal contributes one factor; the product is clamped to
/// [sig_min_pct, sig_max_pct]. With no signal enabled this returns 100.
pub fn signalScalePct(cfg: TmConfig, sig: SignalInputs) u32 {
    var total: u64 = 100;

    // Node-fraction: concentrated root effort = easy decision = spend less.
    if (cfg.nf) {
        if (sig.best_move_node_permille) |permille| {
            const p: u64 = @min(permille, 1000);
            const cut = @as(u64, cfg.nf_slope_pct) * p / 1000;
            const nf_pct = if (cfg.nf_base_pct > cut) @as(u64, cfg.nf_base_pct) - cut else 1;
            total = total * nf_pct / 100;
        }
    }

    // Best-move stability: a fresh change extends, a long streak shrinks.
    if (cfg.bm) {
        const streak: u64 = @max(1, sig.best_move_streak);
        const cut = @as(u64, cfg.bm_step_pct) * (streak - 1);
        const floor: u64 = cfg.bm_min_pct;
        const bm_pct = if (@as(u64, cfg.bm_max_pct) > cut + floor)
            @as(u64, cfg.bm_max_pct) - cut
        else
            floor;
        total = total * bm_pct / 100;
    }

    // Score trend: a falling score extends; flat/rising uses the stable knob.
    if (cfg.sc) {
        if (sig.score_drop_cp) |drop_raw| {
            const sc_pct: u64 = if (drop_raw > 0) blk: {
                const drop: u64 = @intCast(@min(drop_raw, 10_000));
                break :blk 100 + @min(drop * cfg.sc_drop_pct_per_10cp / 10, cfg.sc_max_extra_pct);
            } else cfg.sc_stable_pct;
            total = total * sc_pct / 100;
        }
    }

    const lo: u64 = @max(1, cfg.sig_min_pct);
    const hi: u64 = @max(lo, cfg.sig_max_pct);
    return @intCast(std.math.clamp(total, lo, hi));
}

/// TM v2 C3 urgency u, in permille, for `streak` completed iterations since
/// the best move last changed or the score jumped >= 80 cp: the relative
/// chance that one more doubling of the search changes the move, fitted on
/// our own warm-hash value-of-time traces (artifacts/research/
/// tm-v2-2026-10-13/vot/FIT-WARM.md). Warm hash stretches the streak, so
/// the long-streak range keeps three classes.
pub fn c3UrgencyPermille(streak: u32) u32 {
    return C3_CLASS_PERMILLE[c3ClassIndex(streak)];
}

pub const C3_CLASS_COUNT = 6;

/// The warm-hash fit of 2026-10-14: the relative chance that a doubling of
/// the search changes the move, by streak class. On 9,000 traced positions
/// of 2026-11-11 the move changed in the next 41 % of time at rates of 27 /
/// 13 / 7 / 3.6 / 1.1 / 0.1 % for the six classes, and no reshaping of the
/// table beat it in the replay (docs/research/roadmap-20261111/clock.md).
pub const C3_CLASS_PERMILLE = [C3_CLASS_COUNT]u32{ 5540, 2870, 1410, 640, 360, 80 };

/// Streak class: 0 / 1-3 / 4-11 / 12-19 / 20-29 / >= 30 completed iterations
/// since the best move last changed or the score jumped.
pub fn c3ClassIndex(streak: u32) usize {
    if (streak == 0) return 0;
    if (streak <= 3) return 1;
    if (streak <= 11) return 2;
    if (streak <= 19) return 3;
    if (streak <= 29) return 4;
    return 5;
}

/// TM v2 C3 low-clock guard. C3 may stretch its deadline past the target T
/// only while even a move that runs to the hard budget M leaves at least
/// step 2's reserve target on the clock once the increment arrives:
///   guarded  <=>  remaining + increment - M < reserve target.
/// A guarded move keeps C3's classes but caps the multiplier at 1.0, so it
/// never plans past T (the root's fail-low/challenger disarm can still run
/// to M, as in step 2). Only increment controls without movestogo have a
/// reserve target; the others are never guarded.
pub fn c3LowClock(cfg: TmConfig, remaining_ms: u64, increment_ms: u64, movestogo: ?u32, maximum_ms: u64) bool {
    if (movestogo != null or increment_ms == 0) return false;
    const reserve = increment_ms * v2ReserveIncPct(cfg, increment_ms) / 100;
    return remaining_ms + increment_ms < reserve + maximum_ms;
}

/// Start state of a TM v2 clock search's soft deadline: step 2's `disarmed`,
/// or C3's `low_clock` when the guard applies.
pub fn v2InitialSoft(cfg: TmConfig, remaining_ms: u64, increment_ms: u64, movestogo: ?u32, maximum_ms: u64) SoftStop {
    if (cfg.v2_c3 and c3LowClock(cfg, remaining_ms, increment_ms, movestogo, maximum_ms)) return .low_clock;
    return .disarmed;
}

/// TM v2 C3 soft deadline: target * clamp(K * u, floor, burst / target), in
/// ns, the floor in percent of the target.
/// Wide arithmetic: the planner saturates inputs at MAX_PLAN_INPUT_MS.
pub fn c3NodeFracPermille(cfg: *const TmConfig, depth: u16, best_move_node_permille: ?u32) u32 {
    if (!cfg.v2_c3_nf or depth < cfg.v2_c3_nf_min_depth) return 1000;
    const frac = @min(best_move_node_permille orelse return 1000, 1000);
    const cut = (@as(u64, cfg.v2_c3_nf_slope_permille) * frac) / 1000;
    const raw: u64 = if (cfg.v2_c3_nf_base_permille > cut) cfg.v2_c3_nf_base_permille - cut else 500;
    return @intCast(std.math.clamp(raw, 500, 1600));
}

pub fn c3SoftDeadlineFlooredNs(target_ns: u64, burst_ns: u64, k_pct: u32, u_permille: u32, floor_pct: u32) u64 {
    const scaled = @as(u128, target_ns) * k_pct * u_permille / 100_000;
    const floor = @as(u128, target_ns) * floor_pct / 100;
    return @intCast(@min(@max(scaled, floor), burst_ns));
}

pub const StopNowReason = enum {
    external,
    node_limit,
    maximum_budget,
    soft_budget,
};

/// Audit D (U-STOP-D1) backstop: the first iteration's hold (of the clock and
/// of a stop request) ends after this many nodes, a multiple of the 1024-node
/// clock-check interval. Depth 1
/// of an ordinary position costs far fewer (at most 1,281 nodes in a census of
/// 71,975 opening and game positions). An impossible dense-queen board can
/// need millions or never finish; it then answers at the later of its planned
/// deadline and this many nodes (some milliseconds). The planned deadline
/// stays inside the remaining clock less the move overhead, or the movetime.
pub const FIRST_ITERATION_CLOCK_HOLD_NODES: u64 = 4096;

pub const Controller = struct {
    stop_flag: *const std.atomic.Value(bool),
    limits: Limits,
    legacy_maximum_budget_ns: ?u64 = null,
    timer: ?runtime.Timer = null,
    /// U-STOP-D1: neither the clock nor a stop request may end the search
    /// (holdClockUntilFirstIteration). Kept out of Limits, whose size is pinned.
    clock_held: bool = false,
    /// ZQ_TM_TRACE: the root reports every change of what the running pass
    /// proves about the incumbent (`info string tm verdict ...`), so a trace
    /// shows the move an interruption at any node would have played.
    trace_verdicts: bool = false,

    pub fn init(stop_flag: *const std.atomic.Value(bool), limits: Limits) Controller {
        return .{
            .stop_flag = stop_flag,
            .limits = limits,
            .legacy_maximum_budget_ns = limits.maximum_budget_ns,
            .timer = runtime.Timer.start() catch null,
        };
    }

    /// Select the deadline for the next iteration. The engine calls this only
    /// after a completed iteration, so an unfinished iteration can never arm
    /// its own extra headroom.
    pub fn setWiderMaximumArmed(self: *Controller, armed: bool) void {
        self.limits.maximum_budget_ns = if (armed)
            self.limits.wider_maximum_budget_ns orelse self.legacy_maximum_budget_ns
        else
            self.legacy_maximum_budget_ns;
    }

    pub fn elapsedNs(self: *Controller) u64 {
        if (self.timer) |*timer| return timer.read();
        return 0;
    }

    /// Audit D (U-STOP-D1): neither the clock nor a stop request ends the
    /// search before the first iteration completes, so the move played is a
    /// searched one and not the first generated move (a 1 ms cap, a zero or
    /// negative clock, the first `go` of a process, or a `stop`, `position`,
    /// `quit` or end of input directly behind the `go` used to stop at node
    /// 0). Depth 1 costs up to about 200 nodes on ordinary positions. The hold
    /// is bounded: from FIRST_ITERATION_CLOCK_HOLD_NODES nodes on, a stop
    /// request and the planned hard deadline apply again. Node limits end the
    /// search at once throughout; the soft deadline is never armed before a
    /// completed iteration. The limits, the hard deadline included, are not
    /// touched.
    pub fn holdClockUntilFirstIteration(self: *Controller) void {
        self.clock_held = true;
    }

    /// The first iteration is still protected at this node count.
    pub inline fn firstIterationHeld(self: *const Controller, nodes: u64) bool {
        return self.clock_held and nodes < FIRST_ITERATION_CLOCK_HOLD_NODES;
    }

    /// The engine ends the hold at every completed iteration, before any
    /// iteration-end stop decision.
    pub fn releaseClockHold(self: *Controller) void {
        self.clock_held = false;
    }

    pub fn stopReasonNow(self: *Controller, nodes: u64) ?StopNowReason {
        if (self.stop_flag.load(.acquire)) {
            if (!self.firstIterationHeld(nodes)) return .external;
        }
        if (self.limits.node_limit) |limit| {
            if (nodes >= limit) return .node_limit;
        }
        // The wall-clock read (clock_gettime) is ~4% of search time when done every
        // node; throttle it to every 1024 nodes. node_limit + external stop stay exact
        // every node; the time deadline can overshoot by <=1023 nodes (<~1ms at our
        // nps), which is negligible vs any move budget. Fixed-nodes search is unaffected.
        if (nodes & 1023 != 0) return null;
        if (self.firstIterationHeld(nodes)) return null;
        if (self.limits.maximum_budget_ns) |budget_ns| {
            if (self.elapsedNs() >= budget_ns) return .maximum_budget;
        }
        // TM v2: the soft deadline, only while the search is stable.
        if (self.limits.soft == .armed) {
            if (self.limits.optimum_budget_ns) |soft_ns| {
                if (self.elapsedNs() >= soft_ns) return .soft_budget;
            }
        }
        return null;
    }

    /// TM v2: the soft deadline is live only while the search is stable.
    pub fn softMode(self: *const Controller) bool {
        return switch (self.limits.soft) {
            .off, .fixed => false,
            .armed, .disarmed, .low_clock => true,
        };
    }

    /// A `go movetime` search: only its one deadline ends it.
    pub fn fixedBudget(self: *const Controller) bool {
        return self.limits.soft == .fixed;
    }

    pub fn setSoftArmed(self: *Controller, armed: bool) void {
        if (!self.softMode()) return;
        self.limits.soft = if (armed) .armed else .disarmed;
    }

    /// Root evidence of trouble (the incumbent failed low, or another move
    /// beat it): keep searching until a completed iteration is stable again
    /// or the hard budget runs out. No-op outside TM v2.
    pub fn disarmSoft(self: *Controller) void {
        if (self.limits.soft == .armed) self.limits.soft = .disarmed;
    }

    /// TM v2: scale the soft target (one legal root move).
    pub fn scaleSoftTarget(self: *Controller, pct: u32) void {
        if (!self.softMode()) return;
        if (self.limits.optimum_budget_ns) |soft_ns| {
            self.limits.optimum_budget_ns = @max(@as(u64, 1), soft_ns / 100 * pct + (soft_ns % 100) * pct / 100);
        }
    }

    /// TM v2 C3, at a completed iteration: arm the soft deadline of this
    /// iteration's streak class against the plan's target, with the class
    /// table, level and floor of `cfg`. The root may disarm it again
    /// (fail-low, challenger) until the next completed iteration. `capped`
    /// (low-clock guard) limits the deadline to the target instead of the
    /// hard budget. Returns u in permille; no-op outside TM v2.
    pub fn armUrgencyWith(self: *Controller, cfg: *const TmConfig, target_ns: u64, streak: u32, capped: bool) u32 {
        return self.armUrgencyWithNodeFrac(cfg, target_ns, streak, capped, 0, null);
    }

    pub fn armUrgencyWithNodeFrac(
        self: *Controller,
        cfg: *const TmConfig,
        target_ns: u64,
        streak: u32,
        capped: bool,
        depth: u16,
        best_move_node_permille: ?u32,
    ) u32 {
        const base_u = cfg.v2_c3_class_permille[c3ClassIndex(streak)];
        const nf = c3NodeFracPermille(cfg, depth, best_move_node_permille);
        const u: u32 = @intCast((@as(u64, base_u) * nf) / 1000);
        if (!self.softMode()) return u;
        const ceiling_ns = if (capped) target_ns else (self.limits.maximum_budget_ns orelse std.math.maxInt(u64));
        self.limits.optimum_budget_ns = c3SoftDeadlineFlooredNs(target_ns, ceiling_ns, cfg.v2_c3_k_pct, u, cfg.v2_c3_floor_pct);
        self.limits.soft = .armed;
        return u;
    }

    pub fn shouldStopNow(self: *Controller, nodes: u64) bool {
        return self.stopReasonNow(nodes) != null;
    }
};

// Limits is embedded in the search context. Its size is part of that context's
// layout, which hot-path timing has proved sensitive to.
test "TM v2 spends the full increment and settles at the explicit reserve" {
    const cfg = TmConfig{ .v2 = true };
    const inc: u64 = 8_000;
    const overhead: u64 = DEFAULT_MOVE_OVERHEAD_MS;
    const reserve = inc * cfg.v2_reserve_inc_pct / 100;

    // At the reserve the target is the increment (less the overhead).
    const at_reserve = (GoLimits{ .btime_ms = reserve, .binc_ms = inc }).planWithConfig(cfg, .black, overhead, 90).?;
    try std.testing.expectEqual(inc - overhead, at_reserve.optimum_ms);
    // Above it the surplus is spread over the horizon.
    const r: u64 = 163_800;
    const above = (GoLimits{ .btime_ms = r, .binc_ms = inc }).planWithConfig(cfg, .black, overhead, 93).?;
    try std.testing.expectEqual(inc + (r - reserve) / cfg.v2_horizon_inc - overhead, above.optimum_ms);
    // Near the reserve the legacy plan banks three quarters of the increment
    // and spends less (higher up the two plans cross: legacy front-loads).
    const legacy_at_reserve = (GoLimits{ .btime_ms = reserve, .binc_ms = inc }).planWithConfig(.{}, .black, overhead, 90).?;
    try std.testing.expect(at_reserve.optimum_ms > legacy_at_reserve.optimum_ms);
    // The hard budget may draw on the reserve: well above the legacy ceiling.
    const legacy = (GoLimits{ .btime_ms = r, .binc_ms = inc }).planWithConfig(.{}, .black, overhead, 93).?;
    try std.testing.expect(above.maximum_ms > legacy.maximum_ms);
    try std.testing.expect(above.maximum_ms <= above.optimum_ms * cfg.v2_burst_pct / 100);
    // Under the reserve the target shrinks but keeps its floor.
    const low = (GoLimits{ .btime_ms = 2 * inc, .binc_ms = inc }).planWithConfig(cfg, .black, overhead, 120).?;
    try std.testing.expect(low.optimum_ms < inc - overhead);
    try std.testing.expect(low.optimum_ms >= inc * cfg.v2_floor_inc_pct / 100);
}

test "TM v2 budgets never invert or exceed the clock" {
    const cfg = TmConfig{ .v2 = true };
    const incs = [_]u64{ 0, 80, 600, 1_000, 8_000 };
    const mtgs = [_]?u32{ null, 1, 2, 5, 40 };
    for (incs) |inc| {
        for (mtgs) |mtg| {
            var remaining: u64 = 1_001;
            while (remaining < 20_000_000) : (remaining = remaining * 5 / 4 + 7) {
                const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = inc, .movestogo = mtg };
                const plan = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 40).?;
                try std.testing.expect(plan.optimum_ms >= 1);
                try std.testing.expect(plan.optimum_ms <= plan.maximum_ms);
                try std.testing.expect(plan.maximum_ms <= remaining - DEFAULT_MOVE_OVERHEAD_MS);
            }
        }
    }
}

test "TM v2 never plans an increment that has not arrived" {
    const cfg = TmConfig{ .v2 = true };
    // Review findings (step 2): inc >> remaining made T equal the hard cap,
    // with and without movestogo (the last move of a period may use it all).
    for ([_]u64{ 1_100, 1_500, 3_000, 10_000 }) |remaining| {
        for ([_]?u32{ null, 2, 5, 40 }) |mtg| {
            const plan = (GoLimits{ .wtime_ms = remaining, .winc_ms = 2 * remaining, .movestogo = mtg }).planWithConfig(cfg, .white, 20, 50).?;
            try std.testing.expect(plan.optimum_ms <= (remaining - 20) / 2);
            try std.testing.expect(plan.maximum_ms <= remaining - 20);
        }
    }
}

test "TM v2 leaves low clocks, movetime and the default to the legacy planner" {
    const v2 = TmConfig{ .v2 = true };
    const legacy = TmConfig{};
    const scramble = GoLimits{ .wtime_ms = 900, .winc_ms = 100 };
    try std.testing.expectEqual(scramble.planWithConfig(legacy, .white, 20, 60).?, scramble.planWithConfig(v2, .white, 20, 60).?);
    const fixed = GoLimits{ .movetime_ms = 5_000 };
    try std.testing.expectEqual(fixed.planWithConfig(legacy, .white, 20, 1).?, fixed.planWithConfig(v2, .white, 20, 1).?);
    // ZQ_TM_V2 unset: the default config is the legacy planner.
    try std.testing.expect(!(TmConfig{}).v2);
}

test "TM v2 soft deadline fires only while armed" {
    var stop_flag = std.atomic.Value(bool).init(false);
    var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = 1, .maximum_budget_ns = std.math.maxInt(u64), .soft = .disarmed });
    try std.testing.expect(controller.softMode());
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(1024));
    controller.setSoftArmed(true);
    try std.testing.expectEqual(@as(?StopNowReason, .soft_budget), controller.stopReasonNow(1024));
    controller.disarmSoft();
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(1024));
    controller.setSoftArmed(true);
    controller.scaleSoftTarget(25);
    try std.testing.expectEqual(@as(?u64, 1), controller.limits.optimum_budget_ns);

    // Legacy controllers never arm.
    var legacy = Controller.init(&stop_flag, .{ .optimum_budget_ns = 1, .maximum_budget_ns = std.math.maxInt(u64) });
    try std.testing.expect(!legacy.softMode());
    legacy.setSoftArmed(true);
    legacy.scaleSoftTarget(25);
    try std.testing.expectEqual(@as(?StopNowReason, null), legacy.stopReasonNow(1024));
    try std.testing.expectEqual(@as(?u64, 1), legacy.limits.optimum_budget_ns);
}

test "TM v2 C3 urgency follows the fitted streak classes" {
    // vot/FIT-WARM.md: relative P(the move changes on doubling) under warm
    // hash 5.54 / 2.87 / 1.41 / 0.64 / 0.36 / 0.08 for streak 0 / 1-3 /
    // 4-11 / 12-19 / 20-29 / >= 30.
    const expected = [_]struct { streak: u32, u: u32 }{
        .{ .streak = 0, .u = 5540 }, .{ .streak = 1, .u = 2870 },  .{ .streak = 3, .u = 2870 },
        .{ .streak = 4, .u = 1410 }, .{ .streak = 11, .u = 1410 }, .{ .streak = 12, .u = 640 },
        .{ .streak = 19, .u = 640 }, .{ .streak = 20, .u = 360 },  .{ .streak = 29, .u = 360 },
        .{ .streak = 30, .u = 80 },  .{ .streak = 254, .u = 80 },
    };
    for (expected) |case| try std.testing.expectEqual(case.u, c3UrgencyPermille(case.streak));
    // ZQ_TM_V2_C3 unset: step 2's yes/no arm.
    try std.testing.expect(!(TmConfig{}).v2_c3);
}

test "TM v2 C3 deadline is the target times K u, between the floor and the burst" {
    const t: u64 = 4_000 * std.time.ns_per_ms;
    const burst = 5 * t;
    // K 120 %: streak 1-3 gives 3.444 T, 4-11 1.692 T.
    try std.testing.expectEqual(t * 3444 / 1000, c3SoftDeadlineFlooredNs(t, burst, 120, 2870, 77));
    try std.testing.expectEqual(t * 1692 / 1000, c3SoftDeadlineFlooredNs(t, burst, 120, 1410, 77));
    // Streaks of 12 and more ask for 0.768, 0.432 and 0.096 T and get the 0.77 T floor.
    try std.testing.expectEqual(t * 77 / 100, c3SoftDeadlineFlooredNs(t, burst, 120, 640, 77));
    try std.testing.expectEqual(t * 77 / 100, c3SoftDeadlineFlooredNs(t, burst, 120, 360, 77));
    try std.testing.expectEqual(t * 77 / 100, c3SoftDeadlineFlooredNs(t, burst, 120, 80, 77));
    // 6.5.0's floor of half the target: class 12-19 keeps its own 0.768 T.
    try std.testing.expectEqual(t * 768 / 1000, c3SoftDeadlineFlooredNs(t, burst, 120, 640, 50));
    try std.testing.expectEqual(t / 2, c3SoftDeadlineFlooredNs(t, burst, 120, 360, 50));
    // Never past the burst cap (streak 0 asks for 6.648 T).
    try std.testing.expectEqual(burst, c3SoftDeadlineFlooredNs(t, burst, 120, 5540, 77));
    try std.testing.expectEqual(2 * t, c3SoftDeadlineFlooredNs(t, 2 * t, 120, 2870, 77));
    // Saturated planner inputs cannot wrap.
    const huge = MAX_PLAN_INPUT_MS * std.time.ns_per_ms;
    try std.testing.expectEqual(huge, c3SoftDeadlineFlooredNs(huge, huge, 1_000, 5540, 77));
    try std.testing.expectEqual(huge / 100 * 77 + (huge % 100) * 77 / 100, c3SoftDeadlineFlooredNs(huge, 5 * huge, 120, 80, 77));
}

test "TM v2 C3 class table, level and floor come from the configuration" {
    var stop_flag = std.atomic.Value(bool).init(false);
    const t: u64 = 4_000 * std.time.ns_per_ms;
    var cfg = TmConfig{};
    cfg.v2_c3_k_pct = 100;
    cfg.v2_c3_class_permille = .{ 3000, 2000, 1400, 1000, 850, 600 };
    cfg.v2_c3_floor_pct = 70;
    const Case = struct { streak: u32, permille: u64 };
    const cases = [_]Case{
        .{ .streak = 0, .permille = 3000 }, .{ .streak = 1, .permille = 2000 },  .{ .streak = 3, .permille = 2000 },
        .{ .streak = 4, .permille = 1400 }, .{ .streak = 11, .permille = 1400 }, .{ .streak = 12, .permille = 1000 },
        .{ .streak = 20, .permille = 850 }, .{ .streak = 29, .permille = 850 },
        // the last class asks for 0.6 T and is lifted to the 0.7 T floor
         .{ .streak = 30, .permille = 700 },
    };
    for (cases) |case| {
        var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = 5 * t, .soft = .disarmed });
        _ = controller.armUrgencyWith(&cfg, t, case.streak, false);
        try std.testing.expectEqual(SoftStop.armed, controller.limits.soft);
        try std.testing.expectEqual(@as(?u64, t * case.permille / 1000), controller.limits.optimum_budget_ns);
    }
    // Under the low-clock guard no class plans past the target.
    var guarded = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = 5 * t, .soft = .low_clock });
    _ = guarded.armUrgencyWith(&cfg, t, 0, true);
    try std.testing.expectEqual(@as(?u64, t), guarded.limits.optimum_budget_ns);
    // The defaults are 6.5.0's: K 120 with the fitted table and a floor of half the target.
    const defaults = TmConfig{};
    try std.testing.expectEqual(C3_CLASS_PERMILLE, defaults.v2_c3_class_permille);
    try std.testing.expectEqual(@as(u32, 120), defaults.v2_c3_k_pct);
    try std.testing.expectEqual(@as(u32, 50), defaults.v2_c3_floor_pct);
    var by_default = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = 5 * t, .soft = .disarmed });
    try std.testing.expectEqual(@as(u32, 1410), by_default.armUrgencyWith(&defaults, t, 7, false));
    try std.testing.expectEqual(@as(?u64, t * 1692 / 1000), by_default.limits.optimum_budget_ns);
    _ = by_default.armUrgencyWith(&defaults, t, 15, false);
    try std.testing.expectEqual(@as(?u64, t * 768 / 1000), by_default.limits.optimum_budget_ns);
    for ([_]u32{ 20, 29, 30, 200 }) |streak| {
        _ = by_default.armUrgencyWith(&defaults, t, streak, false);
        try std.testing.expectEqual(@as(?u64, t / 2), by_default.limits.optimum_budget_ns);
    }
    _ = by_default.armUrgencyWith(&defaults, t, 0, false);
    try std.testing.expectEqual(@as(?u64, 5 * t), by_default.limits.optimum_budget_ns);
    // A higher floor is a configuration: at 77 % every streak of 12 and more gets 0.77 T.
    var raised = TmConfig{};
    raised.v2_c3_floor_pct = 77;
    var other = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = 5 * t, .soft = .disarmed });
    for ([_]u32{ 12, 19, 20, 30 }) |streak| {
        _ = other.armUrgencyWith(&raised, t, streak, false);
        try std.testing.expectEqual(@as(?u64, t * 77 / 100), other.limits.optimum_budget_ns);
    }
}

test "TM v2 with movestogo: a spare move keeps part of the clock at the control" {
    const overhead: u64 = DEFAULT_MOVE_OVERHEAD_MS;
    const remaining: u64 = 5_000;
    const last = GoLimits{ .wtime_ms = remaining, .movestogo = 1 };
    const usable = remaining - 3 * overhead;
    // 6.5.0 (no spare move): target and hard budget are the whole clock above the safety margin.
    const full = last.planWithConfig(.{ .v2 = true, .v2_mtg_spare_moves = 0 }, .white, overhead, 48).?;
    try std.testing.expectEqual(usable, full.optimum_ms);
    try std.testing.expectEqual(usable, full.maximum_ms);
    // One spare move (the default): half of it as target, 40 % of the rest as burst, 30 % kept.
    const spare = TmConfig{ .v2 = true };
    try std.testing.expectEqual(@as(u32, 1), spare.v2_mtg_spare_moves);
    const keep = last.planWithConfig(spare, .white, overhead, 48).?;
    try std.testing.expectEqual(usable / 2, keep.optimum_ms);
    try std.testing.expectEqual(usable / 2 + (usable - usable / 2) * 40 / 100, keep.maximum_ms);
    // Every move of a period: the clock above the margin over the moves to go
    // plus one (28 at most without increment), and at least 30 % of it left
    // after a move that runs to its hard budget.
    for ([_]u32{ 1, 2, 3, 5, 12, 27, 28, 40 }) |mtg| {
        var clock: u64 = 1_001;
        while (clock < 2_000_000) : (clock = clock * 3 / 2 + 11) {
            const limits = GoLimits{ .wtime_ms = clock, .movestogo = mtg };
            const plan = limits.planWithConfig(spare, .white, overhead, 30).?;
            const above = clock - overhead * (mtg + 2);
            try std.testing.expectEqual(@max(@as(u64, 1), above / @min(@as(u64, mtg) + 1, 28)), plan.optimum_ms);
            try std.testing.expect(plan.maximum_ms <= above * 7 / 10 + 1);
            try std.testing.expect(clock - plan.maximum_ms >= clock * 3 / 10);
            // From 28 moves to go on, the 6.5.0 plan is unchanged.
            if (mtg >= 28) try std.testing.expectEqual(limits.planWithConfig(.{ .v2 = true, .v2_mtg_spare_moves = 0 }, .white, overhead, 30).?, plan);
        }
    }
    // With an increment the divisor is capped at the increment horizon.
    const inc = GoLimits{ .wtime_ms = 60_000, .winc_ms = 500, .movestogo = 10 };
    const inc_plan = inc.planWithConfig(spare, .white, overhead, 30).?;
    try std.testing.expectEqual((60_000 + 500 * 9 - overhead * 12) / 11, inc_plan.optimum_ms);
}

test "TM v2 C3 re-arms the graded deadline at every completed iteration" {
    var stop_flag = std.atomic.Value(bool).init(false);
    const t: u64 = 2;
    var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = std.math.maxInt(u64), .soft = .disarmed });
    const cfg = TmConfig{};
    // A completed iteration arms its class's deadline, whatever the legacy gate said
    // (streak 30: the floor of half the target).
    try std.testing.expectEqual(@as(u32, 80), controller.armUrgencyWith(&cfg, t, 30, false));
    try std.testing.expectEqual(SoftStop.armed, controller.limits.soft);
    try std.testing.expectEqual(@as(?u64, 1), controller.limits.optimum_budget_ns);
    try std.testing.expectEqual(@as(?StopNowReason, .soft_budget), controller.stopReasonNow(1024));
    // Root trouble disarms it until the next completed iteration ...
    controller.disarmSoft();
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(1024));
    // ... which re-arms at its own class (streak 0 after a change): 2 ns * 6.648.
    try std.testing.expectEqual(@as(u32, 5540), controller.armUrgencyWith(&cfg, t, 0, false));
    try std.testing.expectEqual(SoftStop.armed, controller.limits.soft);
    try std.testing.expectEqual(@as(?u64, 13), controller.limits.optimum_budget_ns);
    // A far deadline does not fire.
    _ = controller.armUrgencyWith(&cfg, std.math.maxInt(u64) / 8, 0, false);
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(1024));

    // Legacy controllers never arm.
    var legacy = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = std.math.maxInt(u64) });
    _ = legacy.armUrgencyWith(&cfg, t, 30, false);
    try std.testing.expectEqual(SoftStop.off, legacy.limits.soft);
    try std.testing.expectEqual(@as(?u64, t), legacy.limits.optimum_budget_ns);
    try std.testing.expectEqual(@as(?StopNowReason, null), legacy.stopReasonNow(1024));
}

test "TM v2 C3 low-clock guard keeps step 2's reserve after a full burst" {
    const cfg = TmConfig{ .v2 = true, .v2_c3 = true };
    const inc: u64 = 200;
    const reserve = inc * cfg.v2_reserve_inc_pct / 100;
    // 20+0.2 at the default overhead: R 2800 plans T 213 / burst 1065, so a
    // full burst would leave 1935 < 2000 after the increment; R 2900 plans
    // 217 / 1085 and leaves 2015.
    const low = (GoLimits{ .wtime_ms = 2_800, .winc_ms = inc }).planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 60).?;
    try std.testing.expectEqual(@as(u64, 1065), low.maximum_ms);
    try std.testing.expect(c3LowClock(cfg, 2_800, inc, null, low.maximum_ms));
    const ok = (GoLimits{ .wtime_ms = 2_900, .winc_ms = inc }).planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 60).?;
    try std.testing.expectEqual(@as(u64, 1085), ok.maximum_ms);
    try std.testing.expect(!c3LowClock(cfg, 2_900, inc, null, ok.maximum_ms));
    // Exactly at the reserve after a full burst is not guarded.
    try std.testing.expect(!c3LowClock(cfg, reserve + 1_000 - inc, inc, null, 1_000));
    try std.testing.expect(c3LowClock(cfg, reserve + 999 - inc, inc, null, 1_000));
    // Over the v2 range the guard switches off exactly once as the clock grows.
    var flips: u32 = 0;
    var previous = true;
    var remaining: u64 = 1_001;
    while (remaining < 60_000) : (remaining += 1) {
        const plan = (GoLimits{ .wtime_ms = remaining, .winc_ms = inc }).planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 60).?;
        const guarded = c3LowClock(cfg, remaining, inc, null, plan.maximum_ms);
        if (guarded != previous) flips += 1;
        previous = guarded;
    }
    try std.testing.expectEqual(@as(u32, 1), flips);
    try std.testing.expect(!previous);
    // No reserve target without an increment or with movestogo: never guarded.
    try std.testing.expect(!c3LowClock(cfg, 1_001, 0, null, 900));
    try std.testing.expect(!c3LowClock(cfg, 1_001, inc, 2, 900));
}

test "TM v2 increment blend: 24 moves and 1000 % to 100 ms, 18 and 500 % from 400 ms, monotone between" {
    const fixed = TmConfig{ .v2 = true, .v2_c3 = true };
    var blend = fixed;
    applyV2IncBlend(&blend, true, false, false);
    // F1 Stage A's environment (ZQ_TM_V2_H=18 ZQ_TM_V2_RES=500), fixed.
    var stage_a = fixed;
    stage_a.v2_horizon_inc = 18;
    stage_a.v2_reserve_inc_pct = 500;
    // The struct default keeps the blend off.
    try std.testing.expect(!(TmConfig{}).v2_blend_horizon and !(TmConfig{}).v2_blend_reserve);
    try std.testing.expectEqual(@as(u64, 24), v2HorizonInc(fixed, 600));
    try std.testing.expectEqual(@as(u64, 1000), v2ReserveIncPct(fixed, 600));
    // Endpoints and a midpoint, exact.
    for ([_]u64{ 1, 50, 80, 100 }) |inc| {
        try std.testing.expectEqual(@as(u64, 24), v2HorizonInc(blend, inc));
        try std.testing.expectEqual(@as(u64, 1000), v2ReserveIncPct(blend, inc));
    }
    for ([_]u64{ 400, 600, 720, 8_000, MAX_PLAN_INPUT_MS }) |inc| {
        try std.testing.expectEqual(@as(u64, 18), v2HorizonInc(blend, inc));
        try std.testing.expectEqual(@as(u64, 500), v2ReserveIncPct(blend, inc));
    }
    try std.testing.expectEqual(@as(u64, 21), v2HorizonInc(blend, 250));
    try std.testing.expectEqual(@as(u64, 750), v2ReserveIncPct(blend, 250));
    // Monotone (never rising) and inside the endpoints across the ramp.
    var previous_horizon: u64 = 24;
    var previous_reserve: u64 = 1000;
    var inc: u64 = 100;
    while (inc <= 400) : (inc += 1) {
        const horizon = v2HorizonInc(blend, inc);
        const reserve = v2ReserveIncPct(blend, inc);
        try std.testing.expect(horizon <= previous_horizon and horizon >= 18);
        try std.testing.expect(reserve <= previous_reserve and reserve >= 500);
        previous_horizon = horizon;
        previous_reserve = reserve;
    }
    const Clock = struct { inc: u64, base: u64, same_as: enum { fixed, stage_a } };
    for ([_]Clock{
        // 8+0.08 and 10+0.10: byte-identical to the fixed plan.
        .{ .inc = 80, .base = 8_000, .same_as = .fixed },
        .{ .inc = 100, .base = 10_000, .same_as = .fixed },
        // 60+0.60 and 86.349+0.720: exactly Stage A's plan.
        .{ .inc = 600, .base = 60_000, .same_as = .stage_a },
        .{ .inc = 720, .base = 86_349, .same_as = .stage_a },
    }) |clock| {
        const reference = if (clock.same_as == .fixed) fixed else stage_a;
        var remaining: u64 = 1_001;
        while (remaining <= 3 * clock.base) : (remaining = remaining * 9 / 8 + 1) {
            const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = clock.inc };
            const plan = limits.planWithConfig(blend, .white, DEFAULT_MOVE_OVERHEAD_MS, 30).?;
            try std.testing.expectEqual(limits.planWithConfig(reference, .white, DEFAULT_MOVE_OVERHEAD_MS, 30).?, plan);
            // The C3 low-clock guard reads the same reserve.
            try std.testing.expectEqual(c3LowClock(reference, remaining, clock.inc, null, plan.maximum_ms), c3LowClock(blend, remaining, clock.inc, null, plan.maximum_ms));
            try std.testing.expectEqual(v2InitialSoft(reference, remaining, clock.inc, null, plan.maximum_ms), v2InitialSoft(blend, remaining, clock.inc, null, plan.maximum_ms));
        }
    }
    // At 60+0.6 the blend does change the plan and the guard against the fixed values.
    const sixty = GoLimits{ .wtime_ms = 30_000, .winc_ms = 600 };
    try std.testing.expect(!std.meta.eql(sixty.planWithConfig(fixed, .white, DEFAULT_MOVE_OVERHEAD_MS, 30).?, sixty.planWithConfig(blend, .white, DEFAULT_MOVE_OVERHEAD_MS, 30).?));
    try std.testing.expect(c3LowClock(fixed, 5_000, 600, null, 2_000) and !c3LowClock(blend, 5_000, 600, null, 2_000));
    // Movestogo and no increment: untouched, at any increment.
    for ([_]u64{ 0, 80, 250, 600, 720 }) |any_inc| {
        for ([_]?u32{ 1, 2, 10, 40 }) |mtg| {
            var remaining: u64 = 1_001;
            while (remaining < 400_000) : (remaining = remaining * 5 / 4 + 3) {
                const limits = GoLimits{ .btime_ms = remaining, .binc_ms = any_inc, .movestogo = mtg };
                try std.testing.expectEqual(limits.planWithConfig(fixed, .black, DEFAULT_MOVE_OVERHEAD_MS, 30).?, limits.planWithConfig(blend, .black, DEFAULT_MOVE_OVERHEAD_MS, 30).?);
                try std.testing.expectEqual(c3LowClock(fixed, remaining, any_inc, mtg, 900), c3LowClock(blend, remaining, any_inc, mtg, 900));
            }
        }
    }
    var remaining: u64 = 1_001;
    while (remaining < 400_000) : (remaining = remaining * 5 / 4 + 3) {
        const limits = GoLimits{ .wtime_ms = remaining };
        try std.testing.expectEqual(limits.planWithConfig(fixed, .white, DEFAULT_MOVE_OVERHEAD_MS, 30).?, limits.planWithConfig(blend, .white, DEFAULT_MOVE_OVERHEAD_MS, 30).?);
        try std.testing.expect(!c3LowClock(blend, remaining, 0, null, 900));
    }
}

test "TM v2 increment blend: an explicit horizon or reserve stays as set, each on its own" {
    var cfg = TmConfig{ .v2 = true, .v2_c3 = true };
    applyV2IncBlend(&cfg, true, false, false);
    try std.testing.expect(cfg.v2_blend_horizon and cfg.v2_blend_reserve);
    // ZQ_TM_V2_H set (here to 30): the horizon stays 30, the reserve blends.
    cfg.v2_horizon_inc = 30;
    applyV2IncBlend(&cfg, true, true, false);
    try std.testing.expectEqual(@as(u64, 30), v2HorizonInc(cfg, 600));
    try std.testing.expectEqual(@as(u64, 500), v2ReserveIncPct(cfg, 600));
    // ZQ_TM_V2_RES set (here to 800): the reserve stays 800, the horizon blends.
    cfg = TmConfig{ .v2 = true, .v2_c3 = true, .v2_reserve_inc_pct = 800 };
    applyV2IncBlend(&cfg, true, false, true);
    try std.testing.expectEqual(@as(u64, 18), v2HorizonInc(cfg, 600));
    try std.testing.expectEqual(@as(u64, 800), v2ReserveIncPct(cfg, 600));
    try std.testing.expect(c3LowClock(cfg, 5_000, 600, null, 2_000)); // 5000 + 600 < 4800 + 2000
    // Both set, or ZQ_TM_V2_BLEND=0: the fixed values.
    applyV2IncBlend(&cfg, true, true, true);
    try std.testing.expect(!cfg.v2_blend_horizon and !cfg.v2_blend_reserve);
    applyV2IncBlend(&cfg, false, false, false);
    try std.testing.expect(!cfg.v2_blend_horizon and !cfg.v2_blend_reserve);
    try std.testing.expectEqual(@as(u64, 24), v2HorizonInc(cfg, 600));
}

test "TM v2 C3 low-clock guard starts only C3 searches capped" {
    const on = TmConfig{ .v2 = true, .v2_c3 = true };
    const off = TmConfig{ .v2 = true };
    // C3 off: always step 2's start state, guarded clock or not.
    try std.testing.expectEqual(SoftStop.disarmed, v2InitialSoft(off, 2_800, 200, null, 1_065));
    try std.testing.expectEqual(SoftStop.disarmed, v2InitialSoft(on, 2_900, 200, null, 1_085));
    try std.testing.expectEqual(SoftStop.low_clock, v2InitialSoft(on, 2_800, 200, null, 1_065));
    // The capped start state behaves as disarmed until the first completed iteration.
    var stop_flag = std.atomic.Value(bool).init(false);
    var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = 1, .maximum_budget_ns = std.math.maxInt(u64), .soft = .low_clock });
    try std.testing.expect(controller.softMode());
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(1024));
    controller.disarmSoft();
    try std.testing.expectEqual(SoftStop.low_clock, controller.limits.soft);
}

test "TM v2 C3 capped deadline never stretches past the target" {
    var stop_flag = std.atomic.Value(bool).init(false);
    const t: u64 = 4_000 * std.time.ns_per_ms;
    var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = t, .maximum_budget_ns = 5 * t, .soft = .low_clock });
    const cfg = TmConfig{};
    // Streak 0 asks for 6.648 T: the burst cap uncapped, the target capped.
    _ = controller.armUrgencyWith(&cfg, t, 0, false);
    try std.testing.expectEqual(@as(?u64, 5 * t), controller.limits.optimum_budget_ns);
    _ = controller.armUrgencyWith(&cfg, t, 0, true);
    try std.testing.expectEqual(@as(?u64, t), controller.limits.optimum_budget_ns);
    try std.testing.expectEqual(SoftStop.armed, controller.limits.soft);
    _ = controller.armUrgencyWith(&cfg, t, 6, true);
    try std.testing.expectEqual(@as(?u64, t), controller.limits.optimum_budget_ns);
    // Below 1.0 the class still applies: 12-19 gives 0.768 T, 30+ the floor.
    _ = controller.armUrgencyWith(&cfg, t, 12, true);
    try std.testing.expectEqual(@as(?u64, t * 768 / 1000), controller.limits.optimum_budget_ns);
    _ = controller.armUrgencyWith(&cfg, t, 30, true);
    try std.testing.expectEqual(@as(?u64, t / 2), controller.limits.optimum_budget_ns);
}

test "limits keep their size" {
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(Limits));
}

test "controller stops at node limit" {
    var stop_flag = std.atomic.Value(bool).init(false);
    var controller = Controller.init(&stop_flag, .{ .node_limit = 8 });

    try std.testing.expect(!controller.shouldStopNow(7));
    try std.testing.expect(controller.shouldStopNow(8));
}

test "the first-iteration clock hold keeps the hard deadline and ends at its node budget" {
    // Judge D finding A: the hold must not depend on anything restoring the
    // deadline. Soft stopping disarmed and a large optimum: only the hard
    // budget (long expired) can stop this search.
    var stop_flag = std.atomic.Value(bool).init(false);
    var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = std.time.ns_per_hour, .maximum_budget_ns = 1, .soft = .disarmed });
    controller.holdClockUntilFirstIteration();
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(0));
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(FIRST_ITERATION_CLOCK_HOLD_NODES - 1024));
    // The backstop: from the hold's node budget on, the deadline applies.
    try std.testing.expectEqual(@as(?StopNowReason, .maximum_budget), controller.stopReasonNow(FIRST_ITERATION_CLOCK_HOLD_NODES));
    try std.testing.expectEqual(@as(?u64, 1), controller.limits.maximum_budget_ns);
    // A completed iteration ends the hold: the next clock check stops.
    controller.releaseClockHold();
    try std.testing.expectEqual(@as(?StopNowReason, .maximum_budget), controller.stopReasonNow(1024));

    // Node limits stay ahead of the hold; a stop request waits with the clock
    // (the next test).
    var limited = Controller.init(&stop_flag, .{ .node_limit = 1, .maximum_budget_ns = 1 });
    limited.holdClockUntilFirstIteration();
    try std.testing.expectEqual(@as(?StopNowReason, .node_limit), limited.stopReasonNow(1));
}

test "a stop request waits for the first iteration, up to the hold's node budget" {
    // A `stop`, `position`, `quit` or end of input directly behind `go` sets
    // the flag before the search has visited a node. The move answered must
    // still be a searched one.
    var stop_flag = std.atomic.Value(bool).init(true);
    var controller = Controller.init(&stop_flag, .{ .optimum_budget_ns = std.time.ns_per_hour, .maximum_budget_ns = std.time.ns_per_hour, .soft = .disarmed });
    // Without the hold (any later iteration) a stop request ends the search at once.
    try std.testing.expectEqual(@as(?StopNowReason, .external), controller.stopReasonNow(0));
    controller.holdClockUntilFirstIteration();
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(0));
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(1));
    try std.testing.expectEqual(@as(?StopNowReason, null), controller.stopReasonNow(FIRST_ITERATION_CLOCK_HOLD_NODES - 1));
    // The backstop: a first iteration that does not finish is stopped there.
    try std.testing.expectEqual(@as(?StopNowReason, .external), controller.stopReasonNow(FIRST_ITERATION_CLOCK_HOLD_NODES));
    // A completed iteration ends the hold: the request applies at the next node.
    controller.releaseClockHold();
    try std.testing.expectEqual(@as(?StopNowReason, .external), controller.stopReasonNow(1));
    // A node limit is exact even under a held stop request.
    var limited = Controller.init(&stop_flag, .{ .node_limit = 1 });
    limited.holdClockUntilFirstIteration();
    try std.testing.expectEqual(@as(?StopNowReason, .node_limit), limited.stopReasonNow(1));
}

test "opt_pct: default ships 130, 100 recovers legacy exactly" {
    const base = GoLimits{ .wtime_ms = 60_000, .winc_ms = 600 };
    const legacy = base.planWithConfig(.{ .opt_pct = 100 }, .white, 20, 10).?;
    const at130 = base.planWithConfig(.{ .opt_pct = 130 }, .white, 20, 10).?;
    try std.testing.expectEqual(legacy.optimum_ms * 130 / 100, at130.optimum_ms);
    // r6 lane 1: at a comfortable clock the hard budget is the clock fraction,
    // not an optimum multiple, so the spend level no longer moves the ceiling.
    try std.testing.expect(at130.maximum_ms >= legacy.maximum_ms);
    try std.testing.expect(at130.maximum_ms >= at130.optimum_ms * 5 / 2);

    // The shipped default IS 130.
    const default_plan = base.planWithConfig(.{}, .white, 20, 10).?;
    try std.testing.expectEqual(at130.optimum_ms, default_plan.optimum_ms);
    try std.testing.expectEqual(at130.maximum_ms, default_plan.maximum_ms);

    // Low-clock emergency cap still wins over a raised spend level:
    // optimum may never exceed safe_remaining/16 + inc/4 in the low-time regime.
    const scramble = GoLimits{ .wtime_ms = 800, .winc_ms = 100 };
    const hot = scramble.planWithConfig(.{ .opt_pct = 200 }, .white, 20, 60).?;
    const emergency_cap: u64 = (800 - 20) / 16 + 100 / 4;
    try std.testing.expect(hot.optimum_ms <= emergency_cap);
}

test "go limits compute sudden-death plan with wider hard headroom" {
    const limits = GoLimits{
        .wtime_ms = 30_000,
        .winc_ms = 1_000,
    };

    const plan = limits.planWithConfig(.{ .opt_pct = 100 }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 1_499), plan.optimum_ms);
    // 29_980/6 + 500: the clock fraction binds before the 4x optimum multiple.
    try std.testing.expectEqual(@as(u64, 5_496), plan.maximum_ms);

    // 50 / 8 recovers the pre-r6 ceiling (optimum + optimum/2) exactly.
    const legacy_ceiling = TmConfig{ .opt_pct = 100, .max_growth_pct = 50, .max_fraction_divisor = 8 };
    const legacy = limits.planWithConfig(legacy_ceiling, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 1_499), legacy.optimum_ms);
    try std.testing.expectEqual(@as(u64, 2_248), legacy.maximum_ms);
}

test "burst headroom stays inside the clock and stands down in time trouble" {
    // Comfortable clock: the hard budget is 2-4x the soft one, never more than
    // the remaining/6 fraction and never past the remaining-clock hard cap.
    const cases = [_]GoLimits{
        .{ .wtime_ms = 180_000, .winc_ms = 1_000 },
        .{ .wtime_ms = 60_000, .winc_ms = 600 },
        .{ .wtime_ms = 20_000, .winc_ms = 200 },
        .{ .wtime_ms = 8_000, .winc_ms = 80 },
        .{ .wtime_ms = 3_000, .winc_ms = 100 },
        .{ .wtime_ms = 30_000, .winc_ms = 0 },
    };
    for (cases) |limits| {
        const plan = limits.planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 20).?;
        const remaining = limits.wtime_ms.?;
        const safe = remaining - DEFAULT_MOVE_OVERHEAD_MS;
        try std.testing.expect(plan.maximum_ms >= plan.optimum_ms * 2);
        try std.testing.expect(plan.maximum_ms <= plan.optimum_ms * 4);
        try std.testing.expect(plan.maximum_ms <= safe / 6 + limits.winc_ms / 2);
        try std.testing.expect(plan.maximum_ms <= safe);
    }

    // Low-time regime (<= 1s left): the legacy 1.5x ceiling still applies, so
    // the scramble behaviour is bit-identical to the head (values pinned). The
    // last case is the increment-heavy one the clamp protects: 100 - 20 = 80.
    const scramble = [_]struct { limits: GoLimits, optimum: u64, maximum: u64 }{
        .{ .limits = .{ .wtime_ms = 1_000, .winc_ms = 100 }, .optimum = 71, .maximum = 121 },
        .{ .limits = .{ .wtime_ms = 500, .winc_ms = 50 }, .optimum = 35, .maximum = 60 },
        .{ .limits = .{ .wtime_ms = 100, .winc_ms = 1_000 }, .optimum = 80, .maximum = 80 },
    };
    for (scramble) |case| {
        const plan = case.limits.planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 60).?;
        try std.testing.expectEqual(case.optimum, plan.optimum_ms);
        try std.testing.expectEqual(case.maximum, plan.maximum_ms);
    }
}

test "go limits compute moves-to-go plan with wider hard headroom" {
    const limits = GoLimits{
        .wtime_ms = 30_000,
        .winc_ms = 1_000,
        .movestogo = 40,
    };

    const plan = limits.planWithConfig(.{ .opt_pct = 100 }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 1_704), plan.optimum_ms);
    try std.testing.expectEqual(@as(u64, 2_556), plan.maximum_ms);
}

test "go limits keep some safety margin under short time controls" {
    const limits = GoLimits{
        .wtime_ms = 500,
        .winc_ms = 50,
    };

    const plan = limits.planWithConfig(.{ .opt_pct = 100 }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 27), plan.optimum_ms);
    try std.testing.expectEqual(@as(u64, 52), plan.maximum_ms);
}

test "go limits keep short moves-to-go plans on low time" {
    const limits = GoLimits{
        .wtime_ms = 500,
        .winc_ms = 50,
        .movestogo = 10,
    };

    const plan = limits.planWithConfig(.{ .opt_pct = 100 }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 42), plan.optimum_ms);
    try std.testing.expectEqual(@as(u64, 63), plan.maximum_ms);
}

// PINNED DEFECT of the unclamped planner (ZQ_TM_CLAMP=0, the 6.0.0–6.3.0
// default): with 100ms on the clock and a 1s increment, the sudden-death plan
// lets the unclamped increment/4 optimum term drag `maximum` to 252ms — past
// the 80ms remaining-clock hard cap. Spending it forfeits on time; the
// increment lands only AFTER the move is played.
test "unclamped sudden-death budget exceeds the clock at increment-heavy low time" {
    const limits = GoLimits{
        .wtime_ms = 100,
        .winc_ms = 1_000,
    };

    const plan = limits.planWithConfig(.{ .opt_pct = 100, .clamp_fix = false }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 252), plan.optimum_ms);
    try std.testing.expectEqual(@as(u64, 252), plan.maximum_ms); // > 80ms hard cap
}

test "clamp fix keeps sudden-death budgets inside the remaining clock" {
    const cfg = TmConfig{ .clamp_fix = true };
    const limits = GoLimits{
        .wtime_ms = 100,
        .winc_ms = 1_000,
    };

    const plan = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 80), plan.maximum_ms); // hard cap: 100 - 20 overhead
    try std.testing.expectEqual(@as(u64, 80), plan.optimum_ms);
}

test "clamp fix keeps moves-to-go budgets inside the remaining clock" {
    const cfg = TmConfig{ .clamp_fix = true };
    const limits = GoLimits{
        .wtime_ms = 100,
        .winc_ms = 1_000,
        .movestogo = 40,
    };

    const legacy = limits.planWithConfig(.{ .clamp_fix = false }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 255), legacy.maximum_ms); // pinned defect, > 80ms cap

    const fixed = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 80), fixed.maximum_ms);
    try std.testing.expectEqual(@as(u64, 80), fixed.optimum_ms);
}

test "clamp fix leaves comfortable-clock plans unchanged" {
    const cfg = TmConfig{ .clamp_fix = true };
    const cases = [_]GoLimits{
        .{ .wtime_ms = 30_000, .winc_ms = 1_000 },
        .{ .wtime_ms = 30_000, .winc_ms = 0 },
        .{ .wtime_ms = 30_000, .winc_ms = 1_000, .movestogo = 40 },
        .{ .wtime_ms = 500, .winc_ms = 50 },
        .{ .wtime_ms = 500, .winc_ms = 50, .movestogo = 10 },
        .{ .wtime_ms = 60_000, .winc_ms = 600 },
        .{ .wtime_ms = 8_000, .winc_ms = 80 },
    };
    for (cases) |limits| {
        const legacy = limits.planWithConfig(.{ .clamp_fix = false }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
        const fixed = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
        try std.testing.expectEqual(legacy.optimum_ms, fixed.optimum_ms);
        try std.testing.expectEqual(legacy.maximum_ms, fixed.maximum_ms);
    }
}

// The last move before a time control. At the shipped 130% spend level the
// unclamped planner budgets (remaining - 3 * overhead) * 1.3 for it, soft and
// hard alike: 12.9s on a 10s clock. The refill arrives only after the move.
test "moves-to-go 1 never plans past the remaining clock" {
    const clocks = [_]u64{ 1_500, 2_000, 10_000, 45_000, 900_000 };
    for (clocks) |remaining| {
        const limits = GoLimits{ .wtime_ms = remaining, .movestogo = 1 };
        const unclamped = limits.planWithConfig(.{ .clamp_fix = false }, .white, DEFAULT_MOVE_OVERHEAD_MS, 40).?;
        try std.testing.expect(unclamped.maximum_ms > remaining); // pinned defect

        const plan = limits.planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 40).?;
        try std.testing.expectEqual(remaining - DEFAULT_MOVE_OVERHEAD_MS, plan.maximum_ms);
        try std.testing.expect(plan.optimum_ms <= plan.maximum_ms);
    }
}

// The clamp acts exactly where the unclamped plan is past the remaining clock,
// and nowhere else. Three regimes reach that: movestogo 1; an increment clock
// below one increment; and moves-to-go with an increment, where the pooled
// future increments can outweigh a short clock. Everywhere else the two
// planners agree, so the default changes no other budget.
test "clamp changes a plan only where the unclamped plan is past the clock" {
    const on = TmConfig{};
    const off = TmConfig{ .clamp_fix = false };
    const increments = [_]u64{ 0, 80, 200, 600, 1_000, 2_000, 8_000, 10_000 };
    const overheads = [_]u64{ 0, 20, 100, 1_000 };
    const moves_to_go = [_]?u32{ null, 1, 2, 3, 10, 40, 60 };
    var changed: usize = 0;
    for (overheads) |overhead| {
        for (increments) |inc| {
            for (moves_to_go) |mtg| {
                var remaining: u64 = 30;
                while (remaining <= 1_000_000) : (remaining += @max(@as(u64, 7), remaining / 9)) {
                    const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = inc, .movestogo = mtg };
                    const hard_cap = @max(@as(u64, 1), if (remaining > overhead) remaining - overhead else 1);
                    const a = limits.planWithConfig(on, .white, overhead, 30).?;
                    const b = limits.planWithConfig(off, .white, overhead, 30).?;
                    try std.testing.expect(a.maximum_ms <= hard_cap);
                    try std.testing.expect(a.optimum_ms <= a.maximum_ms);
                    if (b.maximum_ms <= hard_cap) {
                        try std.testing.expectEqual(b.optimum_ms, a.optimum_ms);
                        try std.testing.expectEqual(b.maximum_ms, a.maximum_ms);
                    } else {
                        changed += 1;
                        // Sudden death: only a clock shorter than its own
                        // increment (plus the overhead) is ever affected.
                        if (mtg == null) try std.testing.expect(remaining < inc + overhead + 2);
                        // Without an increment only the last move before
                        // the control is.
                        if (inc == 0) try std.testing.expectEqual(@as(?u32, 1), mtg);
                    }
                }
            }
        }
    }
    try std.testing.expect(changed != 0);
}

test "absurd clock values saturate instead of wrapping" {
    const huge = std.math.maxInt(u64);
    const movetime = (GoLimits{ .movetime_ms = 18_446_744_073_710 }).planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(MAX_PLAN_INPUT_MS - DEFAULT_MOVE_OVERHEAD_MS, movetime.maximum_ms);
    const sudden = (GoLimits{ .wtime_ms = huge, .winc_ms = huge }).planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expect(sudden.optimum_ms <= sudden.maximum_ms);
    try std.testing.expect(sudden.maximum_ms <= MAX_PLAN_INPUT_MS);
    const pooled = (GoLimits{ .wtime_ms = huge, .winc_ms = huge, .movestogo = 50 }).planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expect(pooled.maximum_ms <= MAX_PLAN_INPUT_MS);
    const limits = (GoLimits{ .wtime_ms = huge, .winc_ms = huge }).toControllerLimits(.white, DEFAULT_MOVE_OVERHEAD_MS, 1);
    try std.testing.expect(limits.maximum_budget_ns.? >= limits.optimum_budget_ns.?);
}

test "phase factor decays hyperbolically from max toward min" {
    const cfg = TmConfig{ .phase = true }; // defaults: max 140, min 80, half 24
    const cases = [_]struct { m: u16, pct: u64 }{
        .{ .m = 1, .pct = 140 },
        .{ .m = 10, .pct = 123 },
        .{ .m = 25, .pct = 110 }, // half+1: halfway from 140 to 80
        .{ .m = 49, .pct = 100 }, // neutral crossing
        .{ .m = 97, .pct = 92 },
        .{ .m = 400, .pct = 83 }, // approaching the 80 floor
    };
    for (cases) |case| {
        try std.testing.expectEqual(case.pct, phaseFactorPct(cfg, case.m));
    }
    // Monotone non-increasing over the whole clock.
    var m: u16 = 2;
    while (m <= 200) : (m += 1) {
        try std.testing.expect(phaseFactorPct(cfg, m) <= phaseFactorPct(cfg, m - 1));
    }
    // Degenerate config (min > max) collapses to max, never traps.
    const inverted = TmConfig{ .phase = true, .phase_max_pct = 90, .phase_min_pct = 120 };
    try std.testing.expectEqual(@as(u64, 90), phaseFactorPct(inverted, 1));
    try std.testing.expectEqual(@as(u64, 90), phaseFactorPct(inverted, 60));
}

test "phase ramp scales sudden-death optimum by game progress" {
    const cfg = TmConfig{ .phase = true, .opt_pct = 100 };
    const limits = GoLimits{
        .wtime_ms = 30_000,
        .winc_ms = 1_000,
    };

    // Move 1: 140% of the base 1499ms optimum. The hard budget is the
    // remaining/6 clock fraction (5_496ms) for every phase here.
    const early = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 2_098), early.optimum_ms);
    try std.testing.expectEqual(@as(u64, 5_496), early.maximum_ms);

    // Move 49: neutral crossing — identical to the un-ramped plan.
    const neutral = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 49).?;
    try std.testing.expectEqual(@as(u64, 1_499), neutral.optimum_ms);
    try std.testing.expectEqual(@as(u64, 5_496), neutral.maximum_ms);

    // Move 200: late game shrinks toward the floor.
    const late = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 200).?;
    try std.testing.expectEqual(@as(u64, 1_289), late.optimum_ms);
    try std.testing.expectEqual(@as(u64, 5_156), late.maximum_ms);
}

test "phase ramp never overrides the low-time emergency cap" {
    const limits = GoLimits{
        .wtime_ms = 200,
        .winc_ms = 1_000,
    };

    // Base optimum 255ms would ramp to 357ms at move 1, but the low-time
    // emergency cap (180/16 + 250 = 261ms) still binds. Shown unclamped: the
    // cap itself is past this 180ms clock, which the default clamp then cuts.
    const unclamped = limits.planWithConfig(.{ .phase = true, .clamp_fix = false }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 261), unclamped.optimum_ms);
    const plan = limits.planWithConfig(.{ .phase = true }, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(@as(u64, 180), plan.optimum_ms);
}

test "go movetime: the budget is the whole movetime less the move overhead" {
    // UCI: "search exactly x mseconds". The answer has to be with the GUI by
    // then, so the search has the movetime less the move overhead (which
    // never takes more than half of a short movetime), and it has all of
    // that: there is no clock to save the rest for.
    const plain = (GoLimits{ .movetime_ms = 1_000 }).planWithConfig(.{}, .white, 20, 1).?;
    try std.testing.expectEqual(@as(u64, 980), plain.maximum_ms);
    try std.testing.expectEqual(@as(u64, 980), plain.optimum_ms);
    const slow_gui = (GoLimits{ .movetime_ms = 1_000 }).planWithConfig(.{}, .white, 200, 1).?;
    try std.testing.expectEqual(@as(u64, 800), slow_gui.maximum_ms);
    try std.testing.expectEqual(@as(u64, 800), slow_gui.optimum_ms);
    const short = (GoLimits{ .movetime_ms = 30 }).planWithConfig(.{}, .white, 20, 1).?;
    try std.testing.expectEqual(@as(u64, 15), short.maximum_ms);
    const none = (GoLimits{ .movetime_ms = 0 }).planWithConfig(.{}, .white, 20, 1).?;
    try std.testing.expectEqual(@as(u64, 1), none.maximum_ms);
    // The same with TM v2 and with a clock given beside it.
    const beside = (GoLimits{ .movetime_ms = 1_000, .wtime_ms = 60_000, .winc_ms = 600 }).planWithConfig(.{ .v2 = true }, .white, 20, 1).?;
    try std.testing.expectEqual(plain, beside);
}

test "phase ramp leaves movetime budgets alone" {
    const cfg = TmConfig{ .phase = true };
    const limits = GoLimits{ .movetime_ms = 1_000 };

    const ramped = limits.planWithConfig(cfg, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    const base = limits.planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    try std.testing.expectEqual(base.optimum_ms, ramped.optimum_ms);
    try std.testing.expectEqual(base.maximum_ms, ramped.maximum_ms);
}

test "phase ramp off is bit-identical across the full-move clock" {
    const limits = GoLimits{
        .wtime_ms = 30_000,
        .winc_ms = 1_000,
    };
    const base = limits.planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, 1).?;
    const moves = [_]u16{ 1, 2, 15, 40, 90, 300 };
    for (moves) |m| {
        const p = limits.planWithConfig(.{}, .white, DEFAULT_MOVE_OVERHEAD_MS, m).?;
        try std.testing.expectEqual(base.optimum_ms, p.optimum_ms);
        try std.testing.expectEqual(base.maximum_ms, p.maximum_ms);
    }
}

test "tm config defaults keep every signal mechanism off" {
    const cfg = TmConfig{};
    try std.testing.expect(cfg.clamp_fix); // safety clamp, not a signal
    try std.testing.expect(!cfg.phase);
    try std.testing.expect(!cfg.signalsEnabled());
    // Shipped levels: r2 spend 130, r6 burst headroom 300/6.
    try std.testing.expectEqual(@as(u32, 130), cfg.opt_pct);
    try std.testing.expectEqual(@as(u32, 300), cfg.max_growth_pct);
    try std.testing.expectEqual(@as(u32, 6), cfg.max_fraction_divisor);
}

test "signal scale is neutral with no signal enabled" {
    const sig = SignalInputs{ .best_move_node_permille = 900, .best_move_streak = 9, .score_drop_cp = 300 };
    try std.testing.expectEqual(@as(u32, 100), signalScalePct(.{}, sig));
}

test "node-fraction signal shrinks with concentrated root effort" {
    const cfg = TmConfig{ .nf = true }; // base 145, slope 65
    const cases = [_]struct { permille: ?u32, pct: u32 }{
        .{ .permille = 0, .pct = 145 },
        .{ .permille = 300, .pct = 126 },
        .{ .permille = 700, .pct = 100 },
        .{ .permille = 1000, .pct = 80 },
        .{ .permille = null, .pct = 100 }, // unavailable = neutral
    };
    for (cases) |case| {
        try std.testing.expectEqual(case.pct, signalScalePct(cfg, .{ .best_move_node_permille = case.permille }));
    }
}

test "best-move stability signal decays from fresh-change boost to floor" {
    const cfg = TmConfig{ .bm = true }; // max 130, step 6, min 85
    const cases = [_]struct { streak: u32, pct: u32 }{
        .{ .streak = 1, .pct = 130 },
        .{ .streak = 4, .pct = 112 },
        .{ .streak = 8, .pct = 88 },
        .{ .streak = 10, .pct = 85 },
        .{ .streak = 60, .pct = 85 },
    };
    for (cases) |case| {
        try std.testing.expectEqual(case.pct, signalScalePct(cfg, .{ .best_move_streak = case.streak }));
    }
}

test "score-trend signal extends on drops and honours the stable knob" {
    const cfg = TmConfig{ .sc = true }; // 4%/10cp, +60 cap, stable 100
    const cases = [_]struct { drop: ?i32, pct: u32 }{
        .{ .drop = null, .pct = 100 }, // first iteration = neutral
        .{ .drop = -30, .pct = 100 }, // rising score = stable knob (default neutral)
        .{ .drop = 0, .pct = 100 },
        .{ .drop = 50, .pct = 120 },
        .{ .drop = 200, .pct = 160 }, // capped at +60
        .{ .drop = 5_000, .pct = 160 },
    };
    for (cases) |case| {
        try std.testing.expectEqual(case.pct, signalScalePct(cfg, .{ .score_drop_cp = case.drop }));
    }

    const saver = TmConfig{ .sc = true, .sc_stable_pct = 90 };
    try std.testing.expectEqual(@as(u32, 90), signalScalePct(saver, .{ .score_drop_cp = -10 }));
}

test "signals combine multiplicatively and clamp" {
    const cfg = TmConfig{ .nf = true, .bm = true, .sc = true };
    // 80% (frac 1.0) * 85% (streak 10) * 160% (drop 200) = 108%.
    try std.testing.expectEqual(@as(u32, 108), signalScalePct(cfg, .{
        .best_move_node_permille = 1000,
        .best_move_streak = 10,
        .score_drop_cp = 200,
    }));

    // Product below the floor clamps to sig_min_pct.
    const shrinker = TmConfig{ .nf = true, .bm = true, .sc = true, .sc_stable_pct = 50 };
    try std.testing.expectEqual(@as(u32, 40), signalScalePct(shrinker, .{
        .best_move_node_permille = 1000,
        .best_move_streak = 10,
        .score_drop_cp = 0,
    }));

    // Product above the ceiling clamps to sig_max_pct.
    const booster = TmConfig{ .nf = true, .bm = true, .sc = true, .nf_base_pct = 200, .bm_max_pct = 200, .sig_max_pct = 250 };
    try std.testing.expectEqual(@as(u32, 250), signalScalePct(booster, .{
        .best_move_node_permille = 0,
        .best_move_streak = 1,
        .score_drop_cp = 500,
    }));
}

test "go limit conversion carries node limits and deadlines" {
    const limits = GoLimits{ .depth = 4, .node_limit = 128, .movetime_ms = 20 };
    const converted = limits.toControllerLimits(.white, DEFAULT_MOVE_OVERHEAD_MS, 1);
    try std.testing.expectEqual(@as(?u16, 4), converted.depth);
    try std.testing.expectEqual(@as(?u64, 128), converted.node_limit);
    try std.testing.expect(converted.optimum_budget_ns != null);
    try std.testing.expect(converted.maximum_budget_ns != null);
    // A movetime is a fixed budget: one deadline, never armed or scaled.
    try std.testing.expectEqual(SoftStop.fixed, converted.soft);
    try std.testing.expectEqual(converted.maximum_budget_ns, converted.optimum_budget_ns);
    var stop_flag = std.atomic.Value(bool).init(false);
    var controller = Controller.init(&stop_flag, converted);
    try std.testing.expect(!controller.softMode() and controller.fixedBudget());
    controller.setSoftArmed(true);
    controller.scaleSoftTarget(25);
    _ = controller.armUrgencyWith(&TmConfig{ .v2 = true, .v2_c3 = true }, 1, 30, false);
    try std.testing.expectEqual(SoftStop.fixed, controller.limits.soft);
    try std.testing.expectEqual(converted.optimum_budget_ns, controller.limits.optimum_budget_ns);
    // A clock beside the movetime changes nothing.
    const beside = (GoLimits{ .movetime_ms = 20, .wtime_ms = 60_000, .winc_ms = 600 }).toControllerLimits(.white, DEFAULT_MOVE_OVERHEAD_MS, 1);
    try std.testing.expectEqual(SoftStop.fixed, beside.soft);
    try std.testing.expectEqual(converted.maximum_budget_ns, beside.maximum_budget_ns);
    try std.testing.expectEqual(@as(?u64, null), beside.wider_maximum_budget_ns);
}

test "TM v2 C3 node-fraction multiplier stays neutral below min depth and scales monotonically" {
    const off = TmConfig{ .v2 = true, .v2_c3 = true, .v2_c3_nf = false };
    try std.testing.expectEqual(@as(u32, 1000), c3NodeFracPermille(&off, 12, 950));
    const on = TmConfig{ .v2 = true, .v2_c3 = true, .v2_c3_nf = true };
    try std.testing.expectEqual(@as(u32, 1000), c3NodeFracPermille(&on, 7, 950));
    try std.testing.expectEqual(@as(u32, 1000), c3NodeFracPermille(&on, 12, null));
    try std.testing.expectEqual(@as(u32, 1000), c3NodeFracPermille(&on, 12, 500));
    const easy = c3NodeFracPermille(&on, 12, 950);
    const contested = c3NodeFracPermille(&on, 12, 150);
    try std.testing.expect(easy < 1000);
    try std.testing.expect(contested > 1000);
    try std.testing.expect(easy >= 500 and contested <= 1600);
}

test "go infinite remains marked as unlimited after conversion" {
    const converted = (GoLimits{ .infinite = true }).toControllerLimits(.white, DEFAULT_MOVE_OVERHEAD_MS, 1);
    try std.testing.expect(converted.infinite);
    try std.testing.expect(!converted.hasFiniteLimit());
}

test "TM v2 move shape: off is the blend's horizon; at 100 ms and less no shape; 18 to 5 over moves 20 to 45 from 400 ms" {
    const fixed = TmConfig{ .v2 = true, .v2_c3 = true };
    var blend = fixed;
    applyV2IncBlend(&blend, true, false, false);
    var shaped = blend;
    applyV2Phase(&shaped, null, true, false);
    try std.testing.expect(shaped.v2_phase and !blend.v2_phase and !(TmConfig{}).v2_phase);

    // Off: the fraction is the blend's whole horizon.
    for ([_]u64{ 0, 80, 100, 250, 400, 720 }) |inc| {
        for ([_]u16{ 1, 9, 30, 45, 200 }) |move| {
            const h = v2HorizonAt(blend, inc, move);
            try std.testing.expectEqual(v2HorizonInc(blend, inc), h.num);
            try std.testing.expectEqual(@as(u64, 1), h.den);
        }
    }
    // At an increment of 100 ms or less the shaped share is the blend's,
    // exactly, at every move number.
    for ([_]u64{ 1, 80, 100 }) |inc| {
        for ([_]u16{ 0, 1, 9, 10, 11, 27, 44, 45, 46, 300, std.math.maxInt(u16) }) |move| {
            var ms: u64 = 0;
            while (ms < 400_000) : (ms = ms * 7 / 5 + 13) {
                try std.testing.expectEqual(ms / 24, v2HorizonAt(shaped, inc, move).share(ms));
            }
        }
    }
    // From 400 ms on: the blend's 18 moves up to move 20, 5 from move 45,
    // between them the straight line (64 / 5 at move 30, 359 / 25 at 27).
    for ([_]u64{ 400, 600, 720, 8_000, MAX_PLAN_INPUT_MS }) |inc| {
        for ([_]u16{ 0, 1, 9, 10, 19, 20 }) |move| {
            var ms: u64 = 0;
            while (ms < 400_000) : (ms = ms * 7 / 5 + 13) {
                try std.testing.expectEqual(ms / 18, v2HorizonAt(shaped, inc, move).share(ms));
            }
        }
        for ([_]u16{ 45, 46, 120, std.math.maxInt(u16) }) |move| try std.testing.expectEqual(@as(u64, 240_000 / 5), v2HorizonAt(shaped, inc, move).share(240_000));
        try std.testing.expectEqual(@as(u64, 256_000 * 5 / 64), v2HorizonAt(shaped, inc, 30).share(256_000));
        const mid = v2HorizonAt(shaped, inc, 27);
        // 18 - 13 * 7 / 25 = 359 / 25 moves.
        try std.testing.expectEqual(@as(u64, 359 * 300), mid.num);
        try std.testing.expectEqual(@as(u64, 25 * 300), mid.den);
        // The share never falls from one move to the next.
        var previous: u64 = 0;
        var move: u16 = 1;
        while (move <= 60) : (move += 1) {
            const share = v2HorizonAt(shaped, inc, move).share(1_000_000);
            try std.testing.expect(share >= previous);
            previous = share;
        }
    }
    // Between 100 and 400 ms both ends follow the increment: at 250 ms the
    // blend's horizon is 21 moves and the late one 21 - 16 / 2 = 13.
    try std.testing.expectEqual(@as(u64, 160_000 / 21), v2HorizonAt(shaped, 250, 20).share(160_000));
    try std.testing.expectEqual(@as(u64, 130_000 / 13), v2HorizonAt(shaped, 250, 45).share(130_000));
}

test "TM v2 move shape: the kept part of the bank and the cap on the shaped part" {
    const fixed = TmConfig{ .v2 = true, .v2_c3 = true };
    var blend = fixed;
    applyV2IncBlend(&blend, true, false, false);
    var shaped = blend;
    applyV2Phase(&shaped, null, true, false);
    const inc: u64 = 720;
    const keep: u64 = 12 * inc;
    const cap: u64 = 4 * inc;

    // Off, up to move 20, and at 100 ms or less: one division by the
    // increment's horizon, at any bank.
    var bank: u64 = 0;
    while (bank < 2_000_000) : (bank = bank * 6 / 5 + 7) {
        for ([_]u16{ 0, 1, 20, 33, 45, 300 }) |move| {
            try std.testing.expectEqual(bank / 18, v2BankShare(blend, inc, move, bank));
            try std.testing.expectEqual(bank / 24, v2BankShare(shaped, 100, move, bank));
            if (move <= 20) try std.testing.expectEqual(bank / 18, v2BankShare(shaped, inc, move, bank));
        }
    }
    // A bank no larger than the kept part: the fixed horizon's share at
    // every move.
    bank = 0;
    while (bank <= keep) : (bank += 37) {
        for ([_]u16{ 21, 30, 45, 200 }) |move| try std.testing.expectEqual(bank / 18, v2BankShare(shaped, inc, move, bank));
    }
    // Above it: the kept part over 18, the rest over the shaped horizon.
    try std.testing.expectEqual(keep / 18 + (16_400 - keep) / 5, v2BankShare(shaped, inc, 45, 16_400));
    try std.testing.expectEqual(keep / 18 + (30_000 - keep) * 5 / 64, v2BankShare(shaped, inc, 30, 30_000));
    // The cap: at most four increments from the shaped part...
    try std.testing.expectEqual(keep / 18 + cap, v2BankShare(shaped, inc, 45, keep + 5 * cap));
    try std.testing.expectEqual(keep / 18 + cap, v2BankShare(shaped, inc, 45, keep + 17 * cap));
    // ...unless the fixed horizon alone gives more: then exactly that.
    try std.testing.expectEqual(keep / 18 + (40 * cap) / 18, v2BankShare(shaped, inc, 45, keep + 40 * cap));
    // Never less than the fixed horizon's share (to the millisecond lost by
    // dividing the two parts apart), never falling as the bank or the move
    // number grows.
    for ([_]u16{ 21, 27, 30, 44, 45, 90 }) |move| {
        var previous: u64 = 0;
        bank = 0;
        while (bank < 3_000_000) : (bank = bank * 21 / 20 + 11) {
            const share = v2BankShare(shaped, inc, move, bank);
            try std.testing.expect(share + 1 >= bank / 18);
            try std.testing.expect(share >= previous);
            try std.testing.expect(share >= v2BankShare(shaped, inc, move - 1, bank));
            previous = share;
        }
    }
    // Whole-bank shape (keep 0) and no cap, as the first true-clock run had it.
    var whole = shaped;
    whole.v2_phase_keep_pct = 0;
    whole.v2_phase_cap_pct = std.math.maxInt(u32);
    whole.v2_phase_horizon_late = 8;
    try std.testing.expectEqual(@as(u64, 16_400 / 8), v2BankShare(whole, inc, 45, 16_400));
    try std.testing.expectEqual(MAX_PLAN_INPUT_MS / 8, v2BankShare(whole, MAX_PLAN_INPUT_MS, 45, MAX_PLAN_INPUT_MS));
}

test "TM v2 move shape: plans at 86.349+0.720, the low-increment plans and the other clock kinds unchanged" {
    const fixed = TmConfig{ .v2 = true, .v2_c3 = true };
    var blend = fixed;
    applyV2IncBlend(&blend, true, false, false);
    var shaped = blend;
    applyV2Phase(&shaped, null, true, false);
    const overhead = DEFAULT_MOVE_OVERHEAD_MS;

    // The full c3750 clock: T = inc + (R - reserve) / horizon - overhead.
    // Up to move 20 the whole plan is the blend's.
    const full = GoLimits{ .wtime_ms = 86_349, .winc_ms = 720 };
    try std.testing.expectEqual(@as(u64, 720 + (86_349 - 3_600) / 18 - 20), full.planWithConfig(shaped, .white, overhead, 9).?.optimum_ms);
    for ([_]u64{ 400, 720, 1_000, 12_000 }) |inc| {
        for ([_]u16{ 1, 9, 20 }) |move| {
            var remaining: u64 = 1_001;
            while (remaining <= 400_000) : (remaining = remaining * 9 / 8 + 1) {
                const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = inc };
                try std.testing.expectEqual(limits.planWithConfig(blend, .white, overhead, move).?, limits.planWithConfig(shaped, .white, overhead, move).?);
            }
        }
    }
    // Move 30 at a 30 s clock: twelve increments of the bank over 18, the
    // rest over 64 / 5.
    const middle = GoLimits{ .wtime_ms = 30_000, .winc_ms = 720 };
    try std.testing.expectEqual(@as(u64, 720 + 8_640 / 18 + (26_400 - 8_640) * 5 / 64 - 20), middle.planWithConfig(shaped, .white, overhead, 30).?.optimum_ms);
    try std.testing.expectEqual(@as(u64, 720 + (30_000 - 3_600) / 18 - 20), middle.planWithConfig(blend, .white, overhead, 30).?.optimum_ms);
    // Move 30 at a 60 s clock: the rest would give more than four
    // increments and is capped there.
    const capped = GoLimits{ .wtime_ms = 60_000, .winc_ms = 720 };
    try std.testing.expectEqual(@as(u64, 720 + 8_640 / 18 + 4 * 720 - 20), capped.planWithConfig(shaped, .white, overhead, 30).?.optimum_ms);
    try std.testing.expectEqual(@as(u64, 720 + (60_000 - 3_600) / 18 - 20), capped.planWithConfig(blend, .white, overhead, 30).?.optimum_ms);
    // Move 45 at a 20 s clock: the rest over 5.
    const late = GoLimits{ .btime_ms = 20_000, .binc_ms = 720 };
    try std.testing.expectEqual(@as(u64, 720 + 8_640 / 18 + (16_400 - 8_640) / 5 - 20), late.planWithConfig(shaped, .black, overhead, 45).?.optimum_ms);
    try std.testing.expectEqual(@as(u64, 720 + (20_000 - 3_600) / 18 - 20), late.planWithConfig(blend, .black, overhead, 45).?.optimum_ms);
    // A clock of the reserve plus twelve increments or less, under the
    // reserve too: the whole plan is the blend's at every move.
    for ([_]u64{ 400, 720, 1_000 }) |inc| {
        for ([_]u16{ 21, 30, 45, 80, 300 }) |move| {
            var remaining: u64 = 1_001;
            while (remaining <= inc * 5 + inc * 12) : (remaining += 53) {
                const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = inc };
                try std.testing.expectEqual(limits.planWithConfig(blend, .white, overhead, move).?, limits.planWithConfig(shaped, .white, overhead, move).?);
            }
        }
    }
    // A large clock on a small increment (10 min + 1 s at move 45): capped,
    // the fixed horizon's plan to the millisecond of the split division.
    const long = GoLimits{ .wtime_ms = 400_000, .winc_ms = 1_000 };
    const long_shaped = long.planWithConfig(shaped, .white, overhead, 45).?.optimum_ms;
    const long_blend = long.planWithConfig(blend, .white, overhead, 45).?.optimum_ms;
    try std.testing.expect(long_shaped + 1 >= long_blend and long_shaped <= long_blend);

    for ([_]u16{ 1, 9, 27, 45, 90 }) |move| {
        // 8+0.08 and 10+0.10: the plan, the low-clock guard and the start
        // state of the soft deadline are the blend's.
        for ([_][2]u64{ .{ 8_000, 80 }, .{ 10_000, 100 } }) |clock| {
            var remaining: u64 = 1_001;
            while (remaining <= 3 * clock[0]) : (remaining = remaining * 9 / 8 + 1) {
                const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = clock[1] };
                const plan = limits.planWithConfig(shaped, .white, overhead, move).?;
                try std.testing.expectEqual(limits.planWithConfig(blend, .white, overhead, move).?, plan);
                try std.testing.expectEqual(v2InitialSoft(blend, remaining, clock[1], null, plan.maximum_ms), v2InitialSoft(shaped, remaining, clock[1], null, plan.maximum_ms));
            }
        }
        // Movestogo, no increment and the low clock: untouched at any increment.
        for ([_]u64{ 0, 80, 250, 720 }) |inc| {
            var remaining: u64 = 1;
            while (remaining < 400_000) : (remaining = remaining * 5 / 4 + 3) {
                for ([_]?u32{ 1, 12, 40 }) |mtg| {
                    const limits = GoLimits{ .btime_ms = remaining, .binc_ms = inc, .movestogo = mtg };
                    try std.testing.expectEqual(limits.planWithConfig(blend, .black, overhead, move).?, limits.planWithConfig(shaped, .black, overhead, move).?);
                }
                if (inc == 0 or remaining <= LOW_TIME_THRESHOLD_MS) {
                    const limits = GoLimits{ .wtime_ms = remaining, .winc_ms = inc };
                    try std.testing.expectEqual(limits.planWithConfig(blend, .white, overhead, move).?, limits.planWithConfig(shaped, .white, overhead, move).?);
                }
            }
        }
    }
}

test "TM v2 move shape: an explicit horizon stays fixed, the switch and explicit shape values" {
    var cfg = TmConfig{ .v2 = true, .v2_c3 = true };
    // Default: on with the blend.
    applyV2Phase(&cfg, null, true, false);
    try std.testing.expect(cfg.v2_phase);
    applyV2Phase(&cfg, null, false, false);
    try std.testing.expect(!cfg.v2_phase);
    applyV2Phase(&cfg, false, true, false);
    try std.testing.expect(!cfg.v2_phase);
    applyV2Phase(&cfg, true, false, false);
    try std.testing.expect(cfg.v2_phase);
    // ZQ_TM_V2_H set: no shape, whatever ZQ_TM_V2_PH says.
    cfg.v2_horizon_inc = 12;
    applyV2IncBlend(&cfg, true, true, false);
    applyV2Phase(&cfg, true, true, true);
    try std.testing.expect(!cfg.v2_phase);
    try std.testing.expectEqual(@as(u64, 12), v2HorizonAt(cfg, 720, 45).num);
    try std.testing.expectEqual(@as(u64, 1), v2HorizonAt(cfg, 720, 45).den);
    // Explicit shape values apply at every increment.
    var explicit = TmConfig{ .v2 = true, .v2_c3 = true, .v2_phase = true, .v2_phase_explicit = true, .v2_phase_horizon_open = 20, .v2_phase_horizon_late = 10, .v2_phase_from_move = 12, .v2_phase_to_move = 32 };
    try std.testing.expectEqual(@as(u64, 60_000 / 20), v2HorizonAt(explicit, 50, 12).share(60_000));
    try std.testing.expectEqual(@as(u64, 60_000 / 15), v2HorizonAt(explicit, 50, 22).share(60_000));
    try std.testing.expectEqual(@as(u64, 60_000 / 10), v2HorizonAt(explicit, 50, 32).share(60_000));
    // Values beyond the bound are taken at the bound: no overflow, a
    // positive horizon.
    explicit.v2_phase_horizon_open = std.math.maxInt(u32);
    explicit.v2_phase_horizon_late = std.math.maxInt(u32);
    explicit.v2_phase_from_move = 0;
    explicit.v2_phase_to_move = std.math.maxInt(u32);
    const huge = v2HorizonAt(explicit, MAX_PLAN_INPUT_MS, std.math.maxInt(u16));
    try std.testing.expect(huge.num > 0 and huge.den > 0);
    try std.testing.expectEqual(MAX_PLAN_INPUT_MS / V2_PHASE_MAX, huge.share(MAX_PLAN_INPUT_MS));
    // A degenerate span (to <= from) steps from the opening to the late horizon.
    explicit = TmConfig{ .v2 = true, .v2_phase = true, .v2_phase_explicit = true, .v2_phase_horizon_open = 20, .v2_phase_horizon_late = 10, .v2_phase_from_move = 30, .v2_phase_to_move = 5 };
    try std.testing.expectEqual(@as(u64, 60_000 / 20), v2HorizonAt(explicit, 720, 30).share(60_000));
    try std.testing.expectEqual(@as(u64, 60_000 / 10), v2HorizonAt(explicit, 720, 31).share(60_000));
}
