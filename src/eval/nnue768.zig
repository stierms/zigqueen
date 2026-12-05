//! Runtime inference for a bullet-trained pure NNUE with the standard Chess768
//! feature set: `(768 -> HIDDEN) x2 -> 1`, square-clipped-ReLU (screlu).
//!
//! This is a from-scratch (full-refresh) evaluator: it recomputes both
//! perspective accumulators from the board each call. The math mirrors bullet's
//! documented quantised inference (numpy-validated) so a net trained by
//! `examples/zq768*.rs` evaluates identically here.
//!
//! HIDDEN is a runtime property read from the file header, so a single binary
//! loads 256-, 512- or any-width nets up to MAX_HIDDEN. Weights are stored as
//! flat slices ([feature*hidden + h] row-major) allocated per net.
//!
//! Model file formats (little-endian), produced by a converter from bullet's
//! `quantised.bin`:
//!   `ZQB1` (single output bucket):
//!     magic "ZQB1"; u32 inputs(=768); u32 hidden; i32 scale; i32 qa; i32 qb;
//!     i16 feature_weights[inputs*hidden] (row-major [feature][hidden]);
//!     i16 feature_bias[hidden]; i16 output_weights[2*hidden]; i16 output_bias.
//!   `ZQB2` (N material-count output buckets, bullet `MaterialCount<N>`):
//!     magic "ZQB2"; u32 inputs(=768); u32 hidden; u32 buckets; i32 scale; i32 qa; i32 qb;
//!     i16 feature_weights[inputs*hidden]; i16 feature_bias[hidden];
//!     i16 output_weights[buckets*2*hidden] (bucket-major, contiguous per bucket);
//!     i16 output_biases[buckets].
//!   The output bucket is `(piece_count - 2) / ceil(32/buckets)` (matches bullet).
//!   ZQB1 is the buckets=1 special case (bucket always 0).
//!   `ZQB3` (king-bucketed, horizontally-mirrored HalfKA, bullet `ChessBucketsMirrored`):
//!     magic "ZQB3"; u32 inputs(=768*king_buckets); u32 hidden; u32 buckets(material);
//!     u32 king_buckets; u32 mirror(0/1); i32 scale; i32 qa; i32 qb; u8 table[64];
//!     i16 feature_weights[inputs*hidden]; i16 feature_bias[hidden];
//!     i16 output_weights[buckets*2*hidden]; i16 output_biases[buckets].
//!   `table[king_square]` -> king bucket (expanded 64-entry, matches bullet's mirror
//!   expansion). Per perspective P with own-king raw square ksq:
//!     flip = mirror && (ksq&7)>3 ? 7 : 0 ;  bucket = table[ksq]
//!     feat = 768*bucket + ((own?0:384) + 64*piece_type + (relsq ^ flip))
//!   where relsq = sq (white perspective) or sq^56 (black). ZQB1/ZQB2 are the
//!   king_buckets=1, mirror=0, all-zero-table special case (feat reduces to Chess768).
//!   `ZQB4` (multi-layer "layerstack", bullet `4_multi_layer.rs`): narrow accumulator
//!   feeds crelu+pairwise_mul -> l1 -> screlu -> l2 -> screlu -> l3 -> scalar.
//!     magic "ZQB4"; u32 inputs(=768*king_buckets); u32 hidden; u32 buckets(=1);
//!     u32 king_buckets; u32 mirror(0/1); u32 l2_size; u32 l3_size; i32 scale; i32 qa;
//!     i32 qb; u8 table[64]; i16 l0w[inputs*hidden]; i16 l0b[hidden];
//!     i8 l1w[l2_size*hidden]; f32 l1b[l2_size]; f32 l2w[l3_size*l2_size];
//!     f32 l2b[l3_size]; f32 l3w[l3_size]; f32 l3b. l0w input-major, l1/l2/l3
//!     output-major [out][in]. Forward: crelu(x)=clamp(x,0,1); pairwise out[i]=
//!     in[i]*in[i+h/2]; screlu(x)=clamp(x,0,1)^2; eval(cp)=l3_out*scale.

const std = @import("std");
const pair_permutation = @import("pair_permutation.zig");
const builtin = @import("builtin");
/// Windows x64: the hot NNUE kernels below use the SysV ABI, where xmm6-15 (and
/// rsi/rdi) are caller-saved. Under the Win64 ABI every kernel call saved and
/// restored ten xmm registers; with SysV the Win64 caller saves them once.
/// Elsewhere this is the default convention (no codegen change).
const kernel_sysv = builtin.os.tag == .windows and builtin.cpu.arch == .x86_64;
const kernel_cc: std.builtin.CallingConvention = if (kernel_sysv) .{ .x86_64_sysv = .{} } else .auto;
const position = @import("../core/position.zig");
const bitboard = @import("../core/bitboard.zig");
const types = @import("../core/types.zig");
const piece = @import("../core/piece.zig");
const square = @import("../core/square.zig");
const move_mod = @import("../core/move.zig");
const make_unmake = @import("../movegen/make_unmake.zig");
const threats_mod = @import("threats.zig");
const fullthreats_mod = @import("fullthreats.zig");
const pawnpairs_mod = @import("pawnpairs.zig");
const attacks = @import("../movegen/attacks.zig");
const hugealloc = @import("../util/hugealloc.zig");
const shared_blob_mod = @import("../util/shared_blob.zig");

/// Allocate a 64-byte-aligned weight block, 2MB-huge-page backed when the OS
/// grants it (multi-MB blocks like feature_weights/threat_w8 are random-access
/// per active feature row -- the same dTLB story as the TT). Records HOW the
/// block was allocated into `method` so `freeWeights` can mirror it.
fn allocWeights(
    comptime T: type,
    allocator: std.mem.Allocator,
    n: usize,
    method: *hugealloc.Method,
) std.mem.Allocator.Error![]align(64) T {
    const backed = try hugealloc.allocAligned(T, .@"64", allocator, n);
    method.* = backed.method;
    return backed.items;
}

fn freeWeights(comptime T: type, allocator: std.mem.Allocator, items: []align(64) T, method: hugealloc.Method) void {
    hugealloc.freeAligned(T, .@"64", allocator, .{ .items = items, .method = method });
}

pub const MAGIC = "ZQB1"; // single output bucket
pub const MAGIC2 = "ZQB2"; // N material-count output buckets
pub const MAGIC3 = "ZQB3"; // king-bucketed, mirrored HalfKA
pub const MAGIC4 = "ZQB4"; // multi-layer layerstack (narrow accumulator + l1/l2/l3)
pub const MAGIC5 = "ZQB5"; // HalfKA + lean threats + seeded PSQT material head
pub const MAGIC6 = "ZQB6"; // ZQB5 with the threat weight block stored i8 (halves threat row bytes)
pub const MAGIC7 = "ZQB7"; // ZQB6 with the PSQT head bucketed alongside the output buckets
pub const MAGIC8 = "ZQB8"; // threats stack (ZQB6 FT + PSQT head) + SFNNv5 layerstack readout
/// ZQB9: byte-identical body layout to ZQB8, but the threat block is the v6 FULL-threats
/// space (docs/V6_THREATS_SPEC.md r2): threat_inputs MUST be exactly 60,144
/// (fullthreats.NUM_FULLTHREAT_FEATURES) — any other value is rejected. Loads with
/// `full_threats = true`; evaluation full-refreshes via `evaluateFull9` (the search-side
/// incremental path is docs/V6_INCREMENTAL_DESIGN.md, not wired yet).
pub const MAGIC9 = "ZQB9";
/// ZQBA: a complete ZQB9 plus the pawn-pair block PP1
/// (docs/research/B3_PAWN_PAIRS_DESIGN_2026-09-30.md): header adds u32
/// pawn_inputs (1,488) and u32 pawn_layout (2) after threat_inputs; the body
/// appends i8 pawn_w8[pawn_inputs*hidden] and f32 pawn_psqtw[pawn_inputs].
pub const MAGIC_A = "ZQBA";
/// ZQBB: ZQBA upgraded with bucketed PSQT (`psqt_buckets`, e.g. 8) and a
/// zero-death symmetric dual-activation + skip head:
///   L1: hidden -> l2_size (i8 QAT), t = clamp(z1, -1, 1), a1 = [t, t^2]
///   L2: 2*l2_size -> l3_size (f32), u = clamp(z2, -1, 1), a2 = [u, u^2, t]
///   L3: 2*l3_size + l2_size -> 1 (f32), eval = (L3 + psqt[bucket]) * scale.
pub const MAGIC_B = "ZQBB";
/// ZQBC: v3 split-width asymmetric FT (Block A = HalfKA+PP1+FullThreats60k,
/// Block B = HalfKA+PP1 only, up to 32 king buckets), rounded pairwise
/// activation `(a*b + 128) >> 8`, QB=128 L1 PosSkip head, and hybrid PSQT
/// (8-bucket HalfKA+PP1 Q11/Q12 + 1-bucket shared Threat Q20).
pub const MAGIC_C = "ZQBC";
/// Pawn-pair rows of a ZQBA net (PP1); 0 for every other format.
pub const MAX_PAWN_INPUTS: usize = pawnpairs_mod.NUM_FEATURES;
/// Chess768 per-king-bucket input block (2 colors * 6 piece types * 64 squares).
/// HalfKA nets have `768 * king_buckets` total inputs; `768` is the bucket stride.
pub const INPUTS: usize = 768;
/// Largest hidden width supported; bounds the per-ply incremental accumulators
/// carried in the search stack and the finny-refresh entries. 1600 = 1536 + 64
/// (64B-aligned, covers ZQBC h=1536 plus the 15 inline HalfKA outlier scratch
/// lanes), keeping `FinnyTable` inside Zen 3's 512 KB L2 cache and
/// `SearchContext` inside a single 2 MB huge page.
pub const MAX_HIDDEN: usize = 1600;
/// Largest output-bucket count supported.
pub const MAX_BUCKETS: usize = 16;
/// Largest king-bucket count supported (input side, HalfKA). Bounds the feature
/// table and the widest feature-weight matrix (32 for ZQBC full half-board).
pub const MAX_KING_BUCKETS: usize = 32;
/// Widest feature-input dimension = 768 * MAX_KING_BUCKETS.
pub const MAX_INPUTS: usize = INPUTS * MAX_KING_BUCKETS;
/// Lean threat feature count (ZQB5-8): attacker(10) x target_sq(64) x attacked_rel(12) = 7680.
pub const MAX_THREAT_INPUTS: usize = threats_mod.NUM_THREAT_FEATURES;
/// Full threat feature count (ZQB9 only): the frozen v6 space, exactly 60,144. The lean
/// constant stays the bound for ZQB5-8 buffers (Accumulator.tw/tb, finny tbits); ZQB9's
/// full-refresh path uses its own fullthreats.PerspBits scratch instead.
pub const MAX_FULL_THREAT_INPUTS: usize = fullthreats_mod.NUM_FULLTHREAT_FEATURES;
/// Portable SIMD width for the hot accumulator/output loops. `@Vector` lowers to
/// the target's best vector ISA (AVX-512/AVX2/SSE/NEON) with a scalar fallback, so
/// this stays portable; integer SIMD is bit-exact, so eval output is unchanged.
const VEC: usize = std.simd.suggestVectorLength(i32) orelse 8;
/// SIMD width for the i16 accumulator add/sub loop (twice the i32 width).
/// 512-bit (32 lanes) whenever the target has 512-bit AVX-512BW registers
/// (nnue-exact-20260924): the AVX-512 release target, x86-64-v4, carries LLVM's
/// prefer-256-bit tuning, so suggestVectorLength reports 256-bit lanes there
/// although these kernels were sized for the 32-lane width the native Zen build
/// gets. Every VEC16 kernel is lane-wise integer arithmetic (wrapping add/sub,
/// min/max, mul, shift, widen/narrow) with exact tails, so the width changes no
/// value. LLVM backend only: the self-hosted (Debug) backend keeps its width.
const VEC16: usize = if (has_avx512bw_512 and builtin.zig_backend == .stage2_llvm)
    32
else
    std.simd.suggestVectorLength(i16) orelse 16;
/// u64 lanes of the bitset skip-scan in applyThreatBitsetDeltaInto, widened for
/// the same reason (chunked equality tests only; word and bit order unchanged).
const VEC64: usize = if (has_avx512bw_512 and builtin.zig_backend == .stage2_llvm)
    8
else
    std.simd.suggestVectorLength(u64) orelse 2;

/// Largest inner-layer widths supported (ZQB4 layerstack l2/l3). Our first net is
/// 16/32; keep generous headroom for re-tunes without a format change.
pub const MAX_L2: usize = 64;
pub const MAX_L3: usize = 64;

const header1_bytes = MAGIC.len + @sizeOf(u32) * 2 + @sizeOf(i32) * 3; // ZQB1
const header2_bytes = MAGIC2.len + @sizeOf(u32) * 3 + @sizeOf(i32) * 3; // ZQB2 (+u32 buckets)
// ZQB3: inputs,hidden,buckets,king_buckets,mirror (5 u32) + scale,qa,qb (3 i32) + u8[64] table.
const header3_bytes = MAGIC3.len + @sizeOf(u32) * 5 + @sizeOf(i32) * 3 + 64;
// ZQB4: inputs,hidden,buckets,king_buckets,mirror,l2_size,l3_size (7 u32) + scale,qa,qb (3 i32) + u8[64].
const header4_bytes = MAGIC4.len + @sizeOf(u32) * 7 + @sizeOf(i32) * 3 + 64;
// ZQB5: inputs,hidden,buckets,king_buckets,mirror,threat_inputs (6 u32) + scale,qa,qb (3 i32) + u8[64].
const header5_bytes = MAGIC5.len + @sizeOf(u32) * 6 + @sizeOf(i32) * 3 + 64;
const header6_bytes = header5_bytes; // ZQB6: identical header fields, i8 threat block in the body
const header7_bytes = header5_bytes; // ZQB7: identical header fields, bucketed PSQT in the body
// ZQB8: inputs,hidden,buckets,king_buckets,mirror,l2,l3,threat_inputs (8 u32) + scale,qa,qb + table.
const header8_bytes = MAGIC8.len + @sizeOf(u32) * 8 + @sizeOf(i32) * 3 + 64;
const header9_bytes = header8_bytes; // ZQB9: identical header fields, full-threat block in the body
// ZQBA: ZQB9's fields + pawn_inputs, pawn_layout (2 u32) before scale.
const headerA_bytes = header9_bytes + @sizeOf(u32) * 2;
// ZQBB: ZQBA's fields + psqt_buckets (1 u32) before scale.
const headerB_bytes = headerA_bytes + @sizeOf(u32);
// ZQBC: magic(4) + 11 u32 (version, ft_a, ft_b, kb, threat, pawn, buckets, l1, l2, psqt_buckets, flags)
// + 4 i32 (scale, qa, qb, reserved) + 32 u8 half-board king-bucket table = 96 bytes.
const headerC_bytes = MAGIC_C.len + @sizeOf(u32) * 11 + @sizeOf(i32) * 4 + 32;

pub const LoadError = error{ InvalidMagic, UnsupportedShape, TruncatedFile } || std.mem.Allocator.Error;

pub const EvalV3Fn = *const fn (
    net: *const Net,
    bucket: usize,
    us: *const [MAX_HIDDEN]i16,
    them: *const [MAX_HIDDEN]i16,
    psqt: i64,
    scale_percent: u16,
) callconv(kernel_cc) i32;

pub const Net = struct {
    scale: i32,
    qa: i32,
    qb: i32,
    hidden: usize,
    /// Threat feature-transformer output width (`== hidden` for ZQB5..ZQBB,
    /// `== ft_a < hidden` for ZQBC split-width asymmetric FT where Block B
    /// `[threat_hidden..hidden)` carries HalfKA + PP1 with zero threats).
    threat_hidden: usize = 0,
    buckets: usize, // output material buckets (1 for ZQB1)
    king_buckets: usize = 1, // input king buckets (1 = Chess768, no king-relativity)
    mirror: bool = false, // horizontal (file) mirroring of features by king file
    table: [64]u8 = [_]u8{0} ** 64, // king square -> king bucket (all-zero for Chess768)
    feature_weights: []align(64) i16, // (768*king_buckets)*hidden, row-major [feature*hidden + h]
    // Compact bit-exact HalfKA representation for large ZQBC nets: dense clamped i8
    // rows with an inline 64-byte outlier tail (`stride = h + 64`, 15 branchless
    // `(col, rem)` slots + 4-byte overflow descriptor) on the same 2 MB huge page,
    // plus a tiny L1-resident overflow slice (~9 KB for ZQBC v3) for the ~2.2% of
    // rows with >15 outliers. When active, `feature_weights` is freed at load time.
    feature_weights_i8: []align(64) i8 = &.{},
    halfka_row_stride: usize = 0, // h + HALFKA_TAIL_BYTES when feature_weights_i8 is active
    halfka_out_packed: []u32 = &.{}, // cold overflow entries: (col_u16 | (rem_i16 << 16))
    feature_bias: []i16, // hidden
    output_weights: []align(64) i16, // buckets*2*hidden, bucket-major (bucket b at [b*2h ..][0..2h])
    output_biases: []i16, // buckets

    // Threats (ZQB5): lean threat features share the accumulator (feature rows live at
    // [inputs + threat_idx], added like HalfKA rows). The PSQT material head is a linear
    // scalar summed over the stm features and added to the readout. Unused for ZQB1/2/3/4.
    threats: bool = false,
    threat_inputs: usize = 0,
    // ZQB9: the threat block is the v6 FULL-threats space (60,144 features,
    // fullthreats.zig) instead of the lean 7,680 set. Only the full-refresh
    // `evaluateFull9` path serves it in Block A; the incremental machinery
    // (Accumulator.tw/tb, directThreatDelta, finny tbits) is lean-only until the
    // Block B accumulator lands (docs/V6_INCREMENTAL_DESIGN.md).
    full_threats: bool = false,
    // PSQT material head, quantized to Q20 fixed-point at load (file stores raw f32):
    // integer adds are exact/associative (no f32->f64 convert per toggle, no FP dep
    // chain) and sub-cp vs the f64 math (quantization ~1e-6 * scale). Scalars sum in
    // i64 (|w| <= ~16 -> 2^24 per feature; ~100 active features pushes past i32).
    // Layout [feat * psqt_buckets + b]: a feature's per-bucket weights are contiguous
    // (one cache line for 8 buckets), so the incremental maintenance of all bucket
    // scalars per change/toggle is a short streaming loop. psqt_buckets == 1 for
    // ZQB5/ZQB6 (single shared head); == output buckets for ZQB7 (SF-style: the
    // anchor is bucketed WITH the readout so per-phase material lives in the head,
    // not in threat-entangled readout corrections — the w1024+b8 collapse lesson).
    psqtw: []i32 = &.{}, // (inputs + threat_inputs) * psqt_buckets, Q20
    // Packed 16-byte/feature 8-bucket PSQT for ZQBB (Q12 when max|w|<=7.5, Q11 when <=15.5):
    // halves memory footprint (2.36 MB -> 1.18 MB), 64-byte aligned (zero cache-line splits),
    // and lets RowSink.sumPsqt accumulate with two YMM i32 registers (vpmovsxwd) instead of four i64.
    psqtw16: []align(64) i16 = &.{},
    psqtb: []i64 = &.{}, // psqt_buckets entries, Q(psqt_q) (or Q20 when threat_psqt_shared)
    psqt_buckets: usize = 1,
    psqt_q: u6 = PSQT_Q,
    /// True for ZQBB/ZQBC hybrid PSQT: HalfKA PSQT (and PP1 PSQT when
    /// `pawn_psqt_bucketed` is set) is 8-bucket Q12/Q11 packed in `psqtw16`,
    /// while Threat PSQT is 1-bucket Q20 in `psqtw`.
    threat_psqt_shared: bool = false,
    /// True for ZQBC hybrid PSQT: PP1 pawn-pair PSQT is 8-bucket Q12/Q11 in
    /// `psqtw16[(inputs + p) * 8 ..]` (accumulated into `psqt_tw/tb[0..8]`),
    /// while 1-bucket Q20 Threat PSQT lives in `psqtw[0..threat_inputs]`
    /// (accumulated into `psqt_tw/tb[8]`).
    pawn_psqt_bucketed: bool = false,
    // ZQB6: threat rows stored i8 (separate from the i16 HalfKA feature_weights, which
    // then hold ONLY the HalfKA rows). Empty for ZQB5 (threat rows live in
    // feature_weights at [inputs + idx], i16). len != 0 selects the i8 kernels.
    threat_w8: []align(64) i8 = &.{}, // threat_inputs*threat_hidden, row-major
    // ZQBA: pawn-pair rows (PP1), i8 like threat_w8, row-major [idx*hidden + h].
    // Their PSQT weights follow the threat block in psqtw
    // ([inputs + threat_inputs + idx]). pawn_inputs == 0: no pawn block.
    pawn_inputs: usize = 0,
    pawn_w8: []align(64) i8 = &.{},

    // Multi-layer (ZQB4) layerstack. The narrow accumulator (feature_weights/bias)
    // feeds crelu+pairwise_mul -> l1 -> screlu -> l2 -> screlu -> l3 -> scalar. The
    // layer weights are dequantised to f32 at load (l1 from i8/qb; l2/l3 already f32),
    // output-major [out][in]. Empty/unused for ZQB1/2/3 (output_weights path instead).
    multilayer: bool = false,
    /// True for ZQBB/ZQBC: symmetric dual-activation `[t, t^2]` (or bipolar SCReLU
    /// `[p^2, n^2]` when `bipolar_head` is set, or PosSkip when `posskip_head` is set).
    dual_head: bool = false,
    /// True for ZQBB with hdr[11] bit 10 (`0x400`): Bipolar SCReLU
    /// `[clamp(z,0,1)^2, clamp(-z,0,1)^2]` + `L1->L3` linear skip `t = clamp(z1,-1,1)`.
    bipolar_head: bool = false,
    /// True for ZQBB/ZQBC positive-only dual-act + linear-skip head (`0x600`):
    /// `c1=clamp(z1,0,1)`, `a1=[c1, c1^2]`, `a2=[clamp(z2,0,1)^2, c1]`.
    posskip_head: bool = false,
    /// True for ZQBC flag `0x800`: rounded pairwise activation `((a * b) + 128) >> 8`
    /// (bit-exact with `vpmulhrsw(a << 7, b)` and CUDA `roundf(a*b/256)`).
    rounded_pairwise: bool = false,
    /// How many values of the layers after the first were below TAIL_FLUSH in
    /// the file and were read as zero (readTailF32); bench reports it.
    tail_flushed: u32 = 0,
    l2_size: usize = 0, // l1 output width (== l2 input)
    l3_size: usize = 0, // l2 output width (== l3 input)
    l1_weights: []align(64) i8 = &.{}, // [l2_size*hidden], output-major; raw i8 (scale qb) for a vpdpbusd dot
    // Optional AVX2-only private layout. Serialized and reference weights stay intact.
    l1_byte_weights: []align(64) i8 = &.{},
    l1_permutations: [MAX_BUCKETS]pair_permutation.Permutation = [_]pair_permutation.Permutation{.{}} ** MAX_BUCKETS,
    // Optional row-blocked private copy for the blocked l1 finisher kernels
    // (initL1Blocked): the VNNI build blocks l1_weights, the AVX2 build blocks
    // l1_byte_weights. Empty = the row-major kernels above serve every bucket.
    l1_blocked: []align(64) i8 = &.{},
    // AVX2 fused activation+l1 (initL1Fused): a row-blocked copy of the
    // SERIALIZED (column-unpermuted) l1 weights, rows reordered per bucket so
    // that the rows with a nonzero weight lead (l1_residual: rows, slot), with
    // every lane group that fails the grouped-kernel bound zeroed, those groups'
    // weights as exact i16 residual pairs (l1_res_w), and per bucket the residual
    // groups' byte offsets (l1_residual). Empty = not built; the activation pass
    // + finisher serve.
    l1_fused: []align(64) i8 = &.{},
    l1_res_w: []align(64) i16 = &.{},
    l1_residual: [MAX_BUCKETS]L1Residual = [_]L1Residual{.{}} ** MAX_BUCKETS,
    l1_dual_residual: [MAX_BUCKETS]DualL1Residual = [_]DualL1Residual{.{}} ** MAX_BUCKETS,
    // AVX2 builds: the running CPU has AVX-VNNI (VEX vpdpbusd on ymm), so the
    // fused l1 multiplies with it instead of vpmaddubsw + vpmaddwd (initL1Fused).
    l1_avxvnni: bool = false,
    // Direct per-bucket V3 fused AVX2/AVX-VNNI entry points populated at load
    // time so evaluateFull9Incremental avoids the multi-format dispatch tree.
    eval_v3_fn: [MAX_BUCKETS]?EvalV3Fn = [_]?EvalV3Fn{null} ** MAX_BUCKETS,
    // Output bucket per piece count (0..64), filled at load from bucketIndex so
    // the per-eval lookup replaces its two runtime divisions (same values).
    bucket_of_count: [65]u8 = [_]u8{0} ** 65,
    // Precomputed `256.0 / (qb * qa^2)` so the fused/hot readout avoids a
    // per-eval float division (`vdivss`).
    l1_dequant: f32 = 0,
    l1_bias: []f32 = &.{}, // [l2_size]
    l2_weights: []f32 = &.{}, // [l3_size*l2_size], output-major
    // ZQB8: transposed copy built at load ([k*l3n + k3]) so l2 vectorizes over OUTPUTS
    // (broadcast-FMA; no per-row horizontal reduces / scalar screlu chains).
    l2_weights_t: []align(64) f32 = &.{},
    // ZQBB/ZQBC Dual16 compacted interleaved L2 weights ([bucket][kk][0..2][l2_w]):
    // pre-permuted into `info.order[0..live]` with linear/quadratic (or pos/neg)
    // halves adjacent (zero runtime `order[kk]` gather, zero 2 KB stride jumps).
    l2_weights_ord: []align(64) f32 = &.{},
    l2_bias: []f32 = &.{}, // [l3_size]
    l3_weights: []f32 = &.{}, // [l3_size]
    l3_bias: []f32 = &.{}, // [buckets]

    /// How each align(64) weight block was allocated (2MB huge pages vs heap).
    /// Frees MUST mirror the method; every Net constructor must set this
    /// (allocator.create applies no field defaults).
    weight_methods: WeightMethods = .{},
    /// Set by net_share.share once every slice above points into a
    /// cross-process read-only blob; `destroy` then releases the blob
    /// instead of freeing the slices. Null = private weights.
    shared_blob: ?*shared_blob_mod.Blob = null,

    pub const WeightMethods = struct {
        feature_weights: hugealloc.Method = .heap,
        feature_weights_i8: hugealloc.Method = .heap,
        output_weights: hugealloc.Method = .heap,
        threat_w8: hugealloc.Method = .heap,
        pawn_w8: hugealloc.Method = .heap,
        l1_weights: hugealloc.Method = .heap,
        l2_weights_t: hugealloc.Method = .heap,
    };

    /// Free the weights (or release the shared blob) and the net itself
    /// (allocated by loadFromBytes).
    pub fn destroy(self: *Net, allocator: std.mem.Allocator) void {
        if (self.shared_blob) |blob| {
            shared_blob_mod.release(blob);
            allocator.destroy(blob);
        } else {
            self.freeWeightSlices(allocator);
        }
        allocator.destroy(self);
    }

    /// Free the privately allocated weight slices (not the Net). Used by
    /// `destroy` and by net_share.share after the blob replaced them.
    pub fn freeWeightSlices(self: *Net, allocator: std.mem.Allocator) void {
        std.debug.assert(self.shared_blob == null);
        freeWeights(i16, allocator, self.feature_weights, self.weight_methods.feature_weights);
        freeWeights(i8, allocator, self.feature_weights_i8, self.weight_methods.feature_weights_i8);
        allocator.free(self.halfka_out_packed);
        allocator.free(self.feature_bias);
        freeWeights(i16, allocator, self.output_weights, self.weight_methods.output_weights);
        allocator.free(self.output_biases);
        if (self.threats) {
            allocator.free(self.psqtw);
            allocator.free(self.psqtw16);
            allocator.free(self.psqtb);
        }
        freeWeights(i8, allocator, self.threat_w8, self.weight_methods.threat_w8);
        freeWeights(i8, allocator, self.pawn_w8, self.weight_methods.pawn_w8);
        if (self.multilayer) {
            freeWeights(i8, allocator, self.l1_weights, self.weight_methods.l1_weights);
            freeWeights(f32, allocator, self.l2_weights_t, self.weight_methods.l2_weights_t);
            allocator.free(self.l1_bias);
            allocator.free(self.l2_weights);
            allocator.free(self.l2_bias);
            allocator.free(self.l3_weights);
            allocator.free(self.l3_bias);
        }
        allocator.free(self.l1_byte_weights);
        allocator.free(self.l1_blocked);
        allocator.free(self.l1_fused);
        allocator.free(self.l1_res_w);
        allocator.free(self.l2_weights_ord);
    }

    /// Output bucket index from total piece count, matching bullet's
    /// `MaterialCount<N>`: divisor = ceil(32/N), bucket = (pieces - 2) / divisor.
    pub fn bucketIndex(self: *const Net, piece_count: usize) usize {
        if (self.buckets <= 1) return 0;
        const divisor = (32 + self.buckets - 1) / self.buckets; // ceil(32/buckets)
        const b = (piece_count -| 2) / divisor;
        return @min(b, self.buckets - 1);
    }

    /// `bucketIndex` through the load-time table (identical values for every
    /// count a board can have); falls back to the division for larger inputs.
    pub inline fn bucketOf(self: *const Net, piece_count: usize) usize {
        if (piece_count < self.bucket_of_count.len) return self.bucket_of_count[piece_count];
        return self.bucketIndex(piece_count);
    }

    /// Fill `bucket_of_count` from `bucketIndex` (call once `buckets` is set).
    pub fn initBucketTable(self: *Net) void {
        for (&self.bucket_of_count, 0..) |*b, n| b.* = @intCast(self.bucketIndex(n));
    }
};

pub fn isBulletFile(header: []const u8) bool {
    if (header.len < MAGIC.len) return false;
    const m = header[0..MAGIC.len];
    return std.mem.eql(u8, m, MAGIC) or std.mem.eql(u8, m, MAGIC2) or std.mem.eql(u8, m, MAGIC3) or std.mem.eql(u8, m, MAGIC4) or std.mem.eql(u8, m, MAGIC5) or std.mem.eql(u8, m, MAGIC6) or std.mem.eql(u8, m, MAGIC7) or std.mem.eql(u8, m, MAGIC8) or std.mem.eql(u8, m, MAGIC9) or std.mem.eql(u8, m, MAGIC_A) or std.mem.eql(u8, m, MAGIC_B) or std.mem.eql(u8, m, MAGIC_C);
}

/// Largest legal file (MAX_INPUTS wide HalfKA, MAX_HIDDEN), plus slack for the
/// 64-byte pad bullet appends to its checkpoint.
fn maxFileBytes() usize {
    // Widest lean-threat net (ZQB1-8): HalfKA(MAX_INPUTS) + threats(MAX_THREAT_INPUTS)
    // feature rows + the PSQT f32 block.
    const widest_feat = MAX_INPUTS + MAX_THREAT_INPUTS;
    const widest_i16 = widest_feat * MAX_HIDDEN + MAX_HIDDEN + MAX_BUCKETS * 2 * MAX_HIDDEN + MAX_BUCKETS;
    const psqt_bytes = (widest_feat + 1) * MAX_BUCKETS * @sizeOf(f32); // ZQB7: per-bucket PSQT columns
    const lean = header5_bytes + widest_i16 * @sizeOf(i16) + psqt_bytes + 4096;
    // Widest ZQB9/ZQBA/ZQBB: HalfKA i16 rows + bucketed dual-head layerstacks +
    // 60,144-row i8 threats + 1,488-row i8 pawn pairs + bucketed PSQT.
    const full_feat = MAX_INPUTS + MAX_FULL_THREAT_INPUTS + MAX_PAWN_INPUTS;
    const dual_l2_in = 2 * MAX_L2;
    const dual_l3_in = 2 * MAX_L3 + MAX_L2;
    const layer_bytes = MAX_BUCKETS * (MAX_L2 * MAX_HIDDEN) +
        MAX_BUCKETS * (MAX_L2 + MAX_L3 * dual_l2_in + MAX_L3 + dual_l3_in + 1) * @sizeOf(f32);
    const full = headerB_bytes + (MAX_INPUTS * MAX_HIDDEN + MAX_HIDDEN) * @sizeOf(i16) + layer_bytes +
        (MAX_FULL_THREAT_INPUTS + MAX_PAWN_INPUTS) * MAX_HIDDEN +
        (full_feat + 1) * MAX_BUCKETS * @sizeOf(f32) + 4096;
    return @max(lean, full);
}

pub fn loadFile(allocator: std.mem.Allocator, path: []const u8) !*Net {
    const bytes = try std.fs.cwd().readFileAlloc(allocator, path, maxFileBytes());
    defer allocator.free(bytes);
    return loadFromBytes(allocator, bytes);
}

/// PTQ noise simulator (probe instrument, env-gated): snap the i16 HalfKA rows
/// to the i8-storage grid (value = i8 * 2, i.e. QA~127 granularity) in place at
/// load. Simulates EXACTLY the rounding noise of an i8 feature transformer with
/// none of the format/kernel work — a fixed-nodes A/B against the unsnapped net
/// then measures the pure eval cost of i8 storage. ZQ_FT_I8_SIM=1 enables.
fn maybeSimFtI8(net: *Net) void {
    const v = std.process.getEnvVarOwned(std.heap.page_allocator, "ZQ_FT_I8_SIM") catch return;
    defer std.heap.page_allocator.free(v);
    if (v.len == 0 or v[0] != '1') return;
    var clipped: usize = 0;
    for (net.feature_weights) |*w| {
        const half = @divTrunc(@as(i32, w.*) + (if (w.* >= 0) @as(i32, 1) else @as(i32, -1)), 2); // round half away
        const q = std.math.clamp(half, -127, 127);
        if (half != q) clipped += 1;
        w.* = @intCast(q * 2);
    }
    std.debug.print("ZQ_FT_I8_SIM: snapped {d} halfka weights to i8 grid ({d} clipped)\n", .{ net.feature_weights.len, clipped });
}

pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !*Net {
    const net = try loadFromBytesInner(allocator, bytes);
    maybeSimFtI8(net);
    if (comptime L1_FUSED_AVX2) {
        if (!cpuHasAvxVnni()) permuteFtColumnsForAvx2L1(net, allocator);
    }
    initHalfkaI8(net, allocator);
    initL1BytePairs(net, allocator);
    initL1Blocked(net, allocator);
    initL1Fused(net, allocator);
    return net;
}

/// Deterministic load-time FT column-pair permutation (`P_A`, `P_B`) for ZQBC v3
/// split-width nets on non-VNNI AVX2 CPUs (e.g. Zen 3). Permuting paired columns
/// `(j, j + half)` within Block A (`[0..ft_a)`) and Block B (`[ft_a..h)`) across
/// `feature_weights`, `feature_bias`, `pawn_w8`, `threat_w8`, and matching L1
/// columns `(j, h/2 + j)` across all buckets simultaneously is 100% bit-exact
/// (column-independent FT adds, identical pairwise products, exact integer i32
/// L1 dot products) and collapses Zen 3 64B `vpmaddubsw` overflow residuals by
/// ~99.8% (531 -> <=1 ops across all 8 buckets on the default net).
fn permuteFtColumnsForAvx2L1(net: *Net, allocator: std.mem.Allocator) void {
    if (!net.full_threats or !net.dual_head or !net.posskip_head or !net.rounded_pairwise) return;
    if (net.l2_size != DUAL16_L1 or net.l3_size != DUAL_L2) return;
    const h = net.hidden;
    const ft_a = net.threat_hidden;
    if (ft_a == 0 or ft_a >= h) return;
    const ft_b = h - ft_a;
    if (h % 128 != 0 or ft_a % 128 != 0 or ft_b % 128 != 0) return;
    const inputs = net.king_buckets * INPUTS;
    if (net.feature_weights.len != inputs * h or net.feature_bias.len != h) return;
    if (net.pawn_w8.len != net.pawn_inputs * h or net.threat_w8.len != net.threat_inputs * ft_a) return;
    if (net.l1_weights.len != net.buckets * DUAL16_L1 * h) return;
    if (net.buckets == 0 or net.buckets > MAX_BUCKETS) return;

    var total_live: usize = 0;
    for (0..net.buckets) |b| total_live += net.l1_dual_residual[b].live;
    if (total_live == 0) return;

    const max_x: i32 = (@as(i32, net.qa) * net.qa + 128) >> 8;
    const safe_lim: i16 = @intCast(if (max_x > 0) @min(@divTrunc(32767, max_x), 129) else 128);

    const ha = ft_a / 2;
    const hb = ft_b / 2;
    const half = h / 2;
    const m_rows = 2 * total_live;
    const m_vecs = (m_rows + 15) / 16;
    const m_pad = m_vecs * 16;

    const max_n = @max(ha, hb);
    const pos_cols = allocator.alignedAlloc(i16, .@"32", max_n * m_pad) catch return;
    defer allocator.free(pos_cols);
    const neg_cols = allocator.alignedAlloc(i16, .@"32", max_n * m_pad) catch return;
    defer allocator.free(neg_cols);

    var perm_a: [MAX_HIDDEN / 2]u16 = undefined;
    var perm_b: [MAX_HIDDEN / 2]u16 = undefined;
    for (0..ha) |j| perm_a[j] = @intCast(j);
    for (0..hb) |j| perm_b[j] = @intCast(j);

    // Solve Block A (us [0..ha) and them [half..half+ha) jointly).
    fillBlockConstraints(net, 0, half, ha, m_pad, pos_cols[0 .. ha * m_pad], neg_cols[0 .. ha * m_pad]);
    const changed_a = solveFtBlockPerm(allocator, pos_cols[0 .. ha * m_pad], neg_cols[0 .. ha * m_pad], ha, m_vecs, safe_lim, perm_a[0..ha]);

    // Solve Block B (us [ha..half) and them [half+ha..h) jointly).
    fillBlockConstraints(net, ha, half + ha, hb, m_pad, pos_cols[0 .. hb * m_pad], neg_cols[0 .. hb * m_pad]);
    const changed_b = solveFtBlockPerm(allocator, pos_cols[0 .. hb * m_pad], neg_cols[0 .. hb * m_pad], hb, m_vecs, safe_lim, perm_b[0..hb]);

    if (!changed_a and !changed_b) return;

    var tmp16: [MAX_HIDDEN]i16 = undefined;
    var tmp8: [MAX_HIDDEN]i8 = undefined;

    for (0..inputs) |f| {
        permuteRowSplit(i16, net.feature_weights[f * h ..][0..h], tmp16[0..h], ft_a, perm_a[0..ha], perm_b[0..hb]);
    }
    permuteRowSplit(i16, net.feature_bias[0..h], tmp16[0..h], ft_a, perm_a[0..ha], perm_b[0..hb]);
    for (0..net.pawn_inputs) |p| {
        permuteRowSplit(i8, net.pawn_w8[p * h ..][0..h], tmp8[0..h], ft_a, perm_a[0..ha], perm_b[0..hb]);
    }
    if (changed_a) {
        for (0..net.threat_inputs) |t| {
            const row = net.threat_w8[t * ft_a ..][0..ft_a];
            @memcpy(tmp8[0..ft_a], row);
            for (0..ha) |j| {
                const src: usize = perm_a[j];
                row[j] = tmp8[src];
                row[ha + j] = tmp8[ha + src];
            }
        }
    }
    for (0..net.buckets * DUAL16_L1) |r| {
        const row = net.l1_weights[r * h ..][0..h];
        @memcpy(tmp8[0..h], row);
        for (0..ha) |j| {
            const src: usize = perm_a[j];
            row[j] = tmp8[src];
            row[half + j] = tmp8[half + src];
        }
        for (0..hb) |j| {
            const src: usize = perm_b[j];
            row[ha + j] = tmp8[ha + src];
            row[half + ha + j] = tmp8[half + ha + src];
        }
    }
}

fn fillBlockConstraints(
    net: *const Net,
    us_off: usize,
    them_off: usize,
    n: usize,
    m_pad: usize,
    pos_cols: []i16,
    neg_cols: []i16,
) void {
    @memset(pos_cols, 0);
    @memset(neg_cols, 0);
    const h = net.hidden;
    var m: usize = 0;
    for (0..net.buckets) |b| {
        const info = &net.l1_dual_residual[b];
        for (0..info.live) |s| {
            const orig: usize = info.order[s];
            const row = net.l1_weights[(b * DUAL16_L1 + orig) * h ..][0..h];
            for (0..n) |j| {
                const wu: i16 = row[us_off + j];
                const wt: i16 = row[them_off + j];
                const base = j * m_pad;
                pos_cols[base + m] = @max(wu, 0);
                neg_cols[base + m] = @max(-wu, 0);
                pos_cols[base + m + 1] = @max(wt, 0);
                neg_cols[base + m + 1] = @max(-wt, 0);
            }
            m += 2;
        }
    }
}

fn permuteRowSplit(
    comptime T: type,
    row: []T,
    tmp: []T,
    ft_a: usize,
    perm_a: []const u16,
    perm_b: []const u16,
) void {
    const ha = perm_a.len;
    const hb = perm_b.len;
    @memcpy(tmp, row);
    for (0..ha) |j| {
        const src: usize = perm_a[j];
        row[j] = tmp[src];
        row[ha + j] = tmp[ha + src];
    }
    for (0..hb) |j| {
        const src: usize = perm_b[j];
        row[ft_a + j] = tmp[ft_a + src];
        row[ft_a + hb + j] = tmp[ft_a + hb + src];
    }
}

const PermGroupBad = struct { ovf: u32, ex: u32 };

inline fn evalGroupBadVec(gp: [*]const i16, gn: [*]const i16, m_vecs: usize, lim: @Vector(16, i16)) PermGroupBad {
    const zero16: @Vector(16, i16) = @splat(0);
    var ovf: u32 = 0;
    var ex_v: @Vector(16, i32) = @splat(0);
    for (0..m_vecs) |v| {
        const pv: @Vector(16, i16) = (gp + v * 16)[0..16].*;
        const nv: @Vector(16, i16) = (gn + v * 16)[0..16].*;
        ovf += @popCount(@as(u16, @bitCast(pv > lim))) + @popCount(@as(u16, @bitCast(nv > lim)));
        ex_v += @as(@Vector(16, i32), @max(pv - lim, zero16)) + @as(@Vector(16, i32), @max(nv - lim, zero16));
    }
    return .{ .ovf = ovf, .ex = @intCast(@reduce(.Add, ex_v)) };
}

fn solveFtBlockPerm(
    allocator: std.mem.Allocator,
    pos_cols: []const i16,
    neg_cols: []const i16,
    n: usize,
    m_vecs: usize,
    safe_lim: i16,
    perm_out: []u16,
) bool {
    const ng = n / 4;
    const m_pad = m_vecs * 16;
    const lim: @Vector(16, i16) = @splat(safe_lim);
    const zero16: @Vector(16, i16) = @splat(0);

    // Measure baseline violations under the identity layout (fusedGroupColumns).
    var orig_ovf: u32 = 0;
    var orig_ex: u32 = 0;
    for (0..ng) |g| {
        const cols = fusedGroupColumns(g / 16, g % 16);
        const p0 = pos_cols.ptr + cols[0] * m_pad;
        const p1 = pos_cols.ptr + cols[1] * m_pad;
        const p2 = pos_cols.ptr + cols[2] * m_pad;
        const p3 = pos_cols.ptr + cols[3] * m_pad;
        const n0 = neg_cols.ptr + cols[0] * m_pad;
        const n1 = neg_cols.ptr + cols[1] * m_pad;
        const n2 = neg_cols.ptr + cols[2] * m_pad;
        const n3 = neg_cols.ptr + cols[3] * m_pad;
        var ex_v: @Vector(16, i32) = @splat(0);
        for (0..m_vecs) |v| {
            const o = v * 16;
            const sp: @Vector(16, i16) = @as(@Vector(16, i16), (p0 + o)[0..16].*) + @as(@Vector(16, i16), (p1 + o)[0..16].*) + @as(@Vector(16, i16), (p2 + o)[0..16].*) + @as(@Vector(16, i16), (p3 + o)[0..16].*);
            const sn: @Vector(16, i16) = @as(@Vector(16, i16), (n0 + o)[0..16].*) + @as(@Vector(16, i16), (n1 + o)[0..16].*) + @as(@Vector(16, i16), (n2 + o)[0..16].*) + @as(@Vector(16, i16), (n3 + o)[0..16].*);
            orig_ovf += @popCount(@as(u16, @bitCast(sp > lim))) + @popCount(@as(u16, @bitCast(sn > lim)));
            ex_v += @as(@Vector(16, i32), @max(sp - lim, zero16)) + @as(@Vector(16, i32), @max(sn - lim, zero16));
        }
        orig_ex += @intCast(@reduce(.Add, ex_v));
    }
    if (orig_ovf == 0) return false;

    const g_pos = allocator.alignedAlloc(i16, .@"32", ng * m_pad) catch return false;
    defer allocator.free(g_pos);
    const g_neg = allocator.alignedAlloc(i16, .@"32", ng * m_pad) catch return false;
    defer allocator.free(g_neg);
    @memset(g_pos, 0);
    @memset(g_neg, 0);

    var order: [MAX_HIDDEN / 2]u16 = undefined;
    var scores: [MAX_HIDDEN / 2]i64 = undefined;
    for (0..n) |j| {
        order[j] = @intCast(j);
        const pc = pos_cols[j * m_pad ..][0..m_pad];
        const nc = neg_cols[j * m_pad ..][0..m_pad];
        var sum: i64 = 0;
        var mx: i16 = 0;
        for (0..m_pad) |m| {
            const a = pc[m] + nc[m];
            sum += a;
            if (a > mx) mx = a;
        }
        scores[j] = sum + 8 * @as(i64, mx);
    }
    const SortCtx = struct {
        sc: *const [MAX_HIDDEN / 2]i64,
        fn lessThan(ctx: @This(), a: u16, b: u16) bool {
            const sa = ctx.sc[a];
            const sb = ctx.sc[b];
            if (sa != sb) return sa > sb;
            return a < b;
        }
    };
    std.mem.sort(u16, order[0..n], SortCtx{ .sc = &scores }, SortCtx.lessThan);

    var groups: [MAX_HIDDEN / 8][4]u16 = undefined;
    var g_sz = [_]u8{0} ** (MAX_HIDDEN / 8);

    // Greedy bin-pack: assign heaviest columns first minimizing (ovf, excess, quadratic margin).
    for (order[0..n]) |j_u16| {
        const j: usize = j_u16;
        const pj = pos_cols.ptr + j * m_pad;
        const nj = neg_cols.ptr + j * m_pad;
        var best_g: usize = 0;
        var best_ovf: u32 = std.math.maxInt(u32);
        var best_ex: u32 = std.math.maxInt(u32);
        var best_quad: i64 = std.math.maxInt(i64);
        var best_sz: u8 = 255;

        for (0..ng) |g| {
            if (g_sz[g] == 4) continue;
            const gp = g_pos.ptr + g * m_pad;
            const gn = g_neg.ptr + g * m_pad;
            var ovf: u32 = 0;
            var ex_v: @Vector(16, i32) = @splat(0);
            var q_v: @Vector(16, i32) = @splat(0);
            for (0..m_vecs) |v| {
                const o = v * 16;
                const np = @as(@Vector(16, i16), (gp + o)[0..16].*) + @as(@Vector(16, i16), (pj + o)[0..16].*);
                const nn = @as(@Vector(16, i16), (gn + o)[0..16].*) + @as(@Vector(16, i16), (nj + o)[0..16].*);
                ovf += @popCount(@as(u16, @bitCast(np > lim))) + @popCount(@as(u16, @bitCast(nn > lim)));
                ex_v += @as(@Vector(16, i32), @max(np - lim, zero16)) + @as(@Vector(16, i32), @max(nn - lim, zero16));
                const np32: @Vector(16, i32) = np;
                const nn32: @Vector(16, i32) = nn;
                q_v += np32 * np32 + nn32 * nn32;
            }
            const ex: u32 = @intCast(@reduce(.Add, ex_v));
            const quad: i64 = @reduce(.Add, @as(@Vector(16, i64), q_v));
            const better = if (ovf != best_ovf)
                ovf < best_ovf
            else if (ex != best_ex)
                ex < best_ex
            else if (quad != best_quad)
                quad < best_quad
            else
                g_sz[g] < best_sz;
            if (better) {
                best_g = g;
                best_ovf = ovf;
                best_ex = ex;
                best_quad = quad;
                best_sz = g_sz[g];
            }
        }
        groups[best_g][g_sz[best_g]] = j_u16;
        g_sz[best_g] += 1;
        const gp = g_pos.ptr + best_g * m_pad;
        const gn = g_neg.ptr + best_g * m_pad;
        for (0..m_vecs) |v| {
            const o = v * 16;
            (gp + o)[0..16].* = @as(@Vector(16, i16), (gp + o)[0..16].*) + @as(@Vector(16, i16), (pj + o)[0..16].*);
            (gn + o)[0..16].* = @as(@Vector(16, i16), (gn + o)[0..16].*) + @as(@Vector(16, i16), (nj + o)[0..16].*);
        }
    }

    // Bounded 2-swap polish targeting any remaining violating groups.
    var base_pa: [MAX_BUCKETS * DUAL16_L1 * 2 + 16]i16 align(32) = undefined;
    var base_na: [MAX_BUCKETS * DUAL16_L1 * 2 + 16]i16 align(32) = undefined;
    if (m_pad <= base_pa.len) {
        for (0..8) |_| {
            var improved = false;
            for (0..ng) |ga| {
                const gpa = g_pos.ptr + ga * m_pad;
                const gna = g_neg.ptr + ga * m_pad;
                var bad_a = evalGroupBadVec(gpa, gna, m_vecs, lim);
                if (bad_a.ovf == 0) continue;
                for (0..4) |sa| {
                    const ja: usize = groups[ga][sa];
                    const pa = pos_cols.ptr + ja * m_pad;
                    const na_p = neg_cols.ptr + ja * m_pad;
                    for (0..m_vecs) |v| {
                        const o = v * 16;
                        base_pa[o..][0..16].* = @as(@Vector(16, i16), (gpa + o)[0..16].*) - @as(@Vector(16, i16), (pa + o)[0..16].*);
                        base_na[o..][0..16].* = @as(@Vector(16, i16), (gna + o)[0..16].*) - @as(@Vector(16, i16), (na_p + o)[0..16].*);
                    }
                    var found = false;
                    var best_gb: usize = 0;
                    var best_sb: usize = 0;
                    var best_ovf: u32 = std.math.maxInt(u32);
                    var best_ex: u32 = std.math.maxInt(u32);
                    for (0..ng) |gb| {
                        if (gb == ga) continue;
                        const gpb = g_pos.ptr + gb * m_pad;
                        const gnb = g_neg.ptr + gb * m_pad;
                        const bad_b = evalGroupBadVec(gpb, gnb, m_vecs, lim);
                        const old_ovf = bad_a.ovf + bad_b.ovf;
                        const old_ex = bad_a.ex + bad_b.ex;
                        for (0..4) |sb| {
                            const jb: usize = groups[gb][sb];
                            const pb = pos_cols.ptr + jb * m_pad;
                            const nb_p = neg_cols.ptr + jb * m_pad;
                            var novf: u32 = 0;
                            var ex_v: @Vector(16, i32) = @splat(0);
                            for (0..m_vecs) |v| {
                                const o = v * 16;
                                const npa = @as(@Vector(16, i16), base_pa[o..][0..16].*) + @as(@Vector(16, i16), (pb + o)[0..16].*);
                                const nna = @as(@Vector(16, i16), base_na[o..][0..16].*) + @as(@Vector(16, i16), (nb_p + o)[0..16].*);
                                const npb = @as(@Vector(16, i16), (gpb + o)[0..16].*) - @as(@Vector(16, i16), (pb + o)[0..16].*) + @as(@Vector(16, i16), (pa + o)[0..16].*);
                                const nnb = @as(@Vector(16, i16), (gnb + o)[0..16].*) - @as(@Vector(16, i16), (nb_p + o)[0..16].*) + @as(@Vector(16, i16), (na_p + o)[0..16].*);
                                novf += @popCount(@as(u16, @bitCast(npa > lim))) + @popCount(@as(u16, @bitCast(nna > lim))) +
                                    @popCount(@as(u16, @bitCast(npb > lim))) + @popCount(@as(u16, @bitCast(nnb > lim)));
                                ex_v += @as(@Vector(16, i32), @max(npa - lim, zero16)) + @as(@Vector(16, i32), @max(nna - lim, zero16)) +
                                    @as(@Vector(16, i32), @max(npb - lim, zero16)) + @as(@Vector(16, i32), @max(nnb - lim, zero16));
                            }
                            if (novf > old_ovf) continue;
                            const nex: u32 = @intCast(@reduce(.Add, ex_v));
                            if (novf < old_ovf or nex < old_ex) {
                                if (!found or novf < best_ovf or (novf == best_ovf and nex < best_ex)) {
                                    found = true;
                                    best_gb = gb;
                                    best_sb = sb;
                                    best_ovf = novf;
                                    best_ex = nex;
                                }
                            }
                        }
                    }
                    if (found) {
                        const jb: usize = groups[best_gb][best_sb];
                        const pb = pos_cols.ptr + jb * m_pad;
                        const nb_p = neg_cols.ptr + jb * m_pad;
                        const gpb = g_pos.ptr + best_gb * m_pad;
                        const gnb = g_neg.ptr + best_gb * m_pad;
                        groups[ga][sa] = @intCast(jb);
                        groups[best_gb][best_sb] = @intCast(ja);
                        for (0..m_vecs) |v| {
                            const o = v * 16;
                            (gpa + o)[0..16].* = @as(@Vector(16, i16), base_pa[o..][0..16].*) + @as(@Vector(16, i16), (pb + o)[0..16].*);
                            (gna + o)[0..16].* = @as(@Vector(16, i16), base_na[o..][0..16].*) + @as(@Vector(16, i16), (nb_p + o)[0..16].*);
                            (gpb + o)[0..16].* = @as(@Vector(16, i16), (gpb + o)[0..16].*) - @as(@Vector(16, i16), (pb + o)[0..16].*) + @as(@Vector(16, i16), (pa + o)[0..16].*);
                            (gnb + o)[0..16].* = @as(@Vector(16, i16), (gnb + o)[0..16].*) - @as(@Vector(16, i16), (nb_p + o)[0..16].*) + @as(@Vector(16, i16), (na_p + o)[0..16].*);
                        }
                        bad_a = evalGroupBadVec(gpa, gna, m_vecs, lim);
                        improved = true;
                        if (bad_a.ovf == 0) break;
                    }
                }
            }
            if (!improved) break;
        }
    }

    var final_ovf: u32 = 0;
    var final_ex: u32 = 0;
    for (0..ng) |g| {
        const b = evalGroupBadVec(g_pos.ptr + g * m_pad, g_neg.ptr + g * m_pad, m_vecs, lim);
        final_ovf += b.ovf;
        final_ex += b.ex;
    }
    if (final_ovf > orig_ovf or (final_ovf == orig_ovf and final_ex >= orig_ex)) return false;

    for (0..ng) |g| {
        const cols = fusedGroupColumns(g / 16, g % 16);
        for (0..4) |s| perm_out[cols[s]] = groups[g][s];
    }
    return true;
}

const HALFKA_INLINE_OUTLIERS: usize = 15;
const HALFKA_FAST_SLOTS: usize = 7;
const HALFKA_HI_FLAG: u32 = 0x8000_0000;
const HALFKA_TAIL_BYTES: usize = (HALFKA_INLINE_OUTLIERS + 1) * @sizeOf(u32); // 64 bytes (1 cache line)

/// Bit-exact load-time HalfKA compaction for ZQBC nets: split each i16 HalfKA
/// weight `w` into `q = clamp(w, -128, 127)` plus an inline 64-byte outlier tail
/// directly at `row + h` (15 branchless `(col, rem)` slots padded with dummy
/// scratch lanes `col = h + s, rem = 0` inside `[h..MAX_HIDDEN)`, plus a 4-byte
/// descriptor in `tail[15]`: bit 31 = `has_hi` iff count > 7 so the fast path
/// runs only 7 RMWs when `tail[15] == 0`, bits 0..30 = `(ovf_start << 10) | ovf_len`
/// indexing `halfka_out_packed` for rows with >15 outliers). Releases the
/// 75.5 MB i16 `feature_weights` block on success.
fn initHalfkaI8(net: *Net, allocator: std.mem.Allocator) void {
    if (!net.full_threats or !net.pawn_psqt_bucketed or net.threat_w8.len == 0) return;
    const h = net.hidden;
    const inputs = net.king_buckets * INPUTS;
    if (net.feature_weights.len != inputs * h or h % 64 != 0 or h + HALFKA_INLINE_OUTLIERS > MAX_HIDDEN) return;

    var total_ovf: usize = 0;
    for (0..inputs) |f| {
        const src_row = net.feature_weights[f * h ..][0..h];
        var cnt: usize = 0;
        for (src_row) |w| {
            if (w < -128 or w > 127) cnt += 1;
        }
        if (cnt > HALFKA_INLINE_OUTLIERS) {
            const ovf_len = cnt - HALFKA_INLINE_OUTLIERS;
            if (ovf_len > 0x3FF) return;
            total_ovf += ovf_len;
        }
    }
    if (total_ovf > 0x1FFFFF) return;

    const stride = h + HALFKA_TAIL_BYTES;
    var method: hugealloc.Method = .heap;
    const fw8 = allocWeights(i8, allocator, inputs * stride, &method) catch return;
    const ovf_buf = allocator.alloc(u32, total_ovf) catch {
        freeWeights(i8, allocator, fw8, method);
        return;
    };

    var cursor: u32 = 0;
    for (0..inputs) |f| {
        const src_row = net.feature_weights[f * h ..][0..h];
        const dst_base = fw8[f * stride ..][0..stride];
        const dst_w = dst_base[0..h];
        const tail: *[HALFKA_INLINE_OUTLIERS + 1]u32 = @ptrCast(@alignCast(dst_base[h .. h + HALFKA_TAIL_BYTES].ptr));
        for (0..HALFKA_INLINE_OUTLIERS) |s| {
            tail[s] = @intCast(h + s); // dummy scratch lane (rem = 0, distinct per slot -> zero STLF chain)
        }
        tail[HALFKA_INLINE_OUTLIERS] = 0;

        var n_inline: usize = 0;
        const ovf_start = cursor;
        for (src_row, 0..) |w, c| {
            const q: i8 = @intCast(std.math.clamp(w, -128, 127));
            dst_w[c] = q;
            const rem: i16 = w -% @as(i16, q);
            if (rem != 0) {
                const packed_entry: u32 = @as(u32, @intCast(c)) | (@as(u32, @as(u16, @bitCast(rem))) << 16);
                if (n_inline < HALFKA_INLINE_OUTLIERS) {
                    tail[n_inline] = packed_entry;
                    n_inline += 1;
                } else {
                    ovf_buf[cursor] = packed_entry;
                    cursor += 1;
                }
            }
        }
        const ovf_len: u32 = cursor - ovf_start;
        const ovf_desc: u32 = if (ovf_len != 0) (ovf_start << 10) | ovf_len else 0;
        tail[HALFKA_INLINE_OUTLIERS] = ovf_desc | (if (n_inline > HALFKA_FAST_SLOTS) HALFKA_HI_FLAG else 0);
    }
    std.debug.assert(cursor == total_ovf);

    freeWeights(i16, allocator, net.feature_weights, net.weight_methods.feature_weights);
    net.feature_weights = &.{};
    net.weight_methods.feature_weights = .heap;
    net.feature_weights_i8 = fw8;
    net.weight_methods.feature_weights_i8 = method;
    net.halfka_row_stride = stride;
    net.halfka_out_packed = ovf_buf;
}

// Optional acceleration: allocation failure or an unrepairable bucket keeps
// the original exact kernel. Only the small readout tensor is copied at load.
fn initL1BytePairs(net: *Net, allocator: std.mem.Allocator) void {
    if (comptime !has_avx2 or has_avx512vnni or builtin.zig_backend != .stage2_llvm) return;
    if (!net.full_threats or net.hidden % 32 != 0 or net.l2_size % 4 != 0) return;
    const copy = allocator.alignedAlloc(i8, .@"64", net.l1_weights.len) catch return;
    @memcpy(copy, net.l1_weights);
    const stride = net.hidden * net.l2_size;
    for (0..net.buckets) |bucket| {
        const slice = copy[bucket * stride ..][0..stride];
        // Prefer the four-byte lane proof (grouped kernel); it also implies pair
        // safety. On failure restore the untouched weights before the pair repair.
        const grouped = pair_permutation.repairGrouped(slice, net.hidden, net.l2_size);
        if (grouped.ready) {
            net.l1_permutations[bucket] = grouped;
        } else {
            @memcpy(slice, net.l1_weights[bucket * stride ..][0..stride]);
            net.l1_permutations[bucket] = pair_permutation.repair(slice, net.hidden, net.l2_size);
        }
    }
    net.l1_byte_weights = copy;
}

/// Rows per group of the row-blocked l1 finisher (nnue-exact-20260924), fixed by
/// the build ISA: 16 on AVX-512 VNNI (16 zmm vpdpbusd chains share one
/// activation load), 8 on AVX2 (8 ymm grouped chains fit its 16 registers),
/// 0 = not compiled (other targets and the self-hosted Debug backend).
const L1_BLOCK_ROWS: usize = if (builtin.zig_backend != .stage2_llvm)
    0
else if (has_avx512vnni)
    16
else if (has_avx2)
    8
else
    0;
/// Activation bytes per blocked kernel step (one zmm / two ymm chunks).
const L1_BLOCK_SPAN: usize = 64;

// Optional acceleration (nnue-exact-20260924): a row-blocked private copy of the
// l1 weights for l1DotsVnni16 / l1DotsGroup8. Any shape it does not cover (or an
// allocation failure) leaves l1_blocked empty and the row-major kernels serve.
// The VNNI build blocks the serialized weights (vpdpbusd never saturates); the
// AVX2 build blocks the grouped-permuted private copy, and finishMultiActivated
// uses it only for buckets whose four-byte lane proof succeeded.
fn initL1Blocked(net: *Net, allocator: std.mem.Allocator) void {
    if (comptime L1_BLOCK_ROWS == 0) return;
    if (!net.full_threats or net.hidden % L1_BLOCK_SPAN != 0 or net.l2_size % L1_BLOCK_ROWS != 0) return;
    const src: []const i8 = if (comptime has_avx512vnni) net.l1_weights else net.l1_byte_weights;
    if (src.len == 0 or src.len != net.buckets * net.l2_size * net.hidden) return;
    const copy = allocator.alignedAlloc(i8, .@"64", src.len) catch return;
    if (comptime has_avx512vnni) {
        if (net.dual_head and net.l2_size == DUAL16_L1) {
            const use_perm64 = net.l3_size == DUAL_L2 or net.l3_size == DUAL_L2_64;
            const h = net.hidden;
            const stride = DUAL16_L1 * h;
            const flat = allocator.alignedAlloc(i8, .@"64", stride) catch {
                allocator.free(copy);
                return;
            };
            defer allocator.free(flat);
            @memset(copy, 0);
            for (0..net.buckets) |b| {
                const info = &net.l1_dual_residual[b];
                const rows: usize = info.rows;
                const live: usize = info.live;
                const bsrc = src[b * stride ..][0..stride];
                @memset(flat[0 .. rows * h], 0);
                for (0..live) |s| {
                    const orig: usize = info.order[s];
                    @memcpy(flat[s * h ..][0..h], bsrc[orig * h ..][0..h]);
                }
                const dst = copy[b * stride ..][0 .. rows * h];
                switch (rows) {
                    inline 8, 12, 14, DUAL16_L1 => |r| if (use_perm64)
                        blockL1WeightsPerm64(r, dst, flat[0 .. r * h], r, h)
                    else
                        blockL1Weights(r, dst, flat[0 .. r * h], r, h),
                    else => unreachable,
                }
            }
            net.l1_blocked = copy;
            return;
        }
    }
    blockL1Weights(L1_BLOCK_ROWS, copy, src, net.buckets * net.l2_size, net.hidden);
    net.l1_blocked = copy;
}

/// Residual lane groups per bucket the AVX2 fused l1 accepts (a637 needs 0-10).
const L1_RES_MAX: usize = 16;
/// ZQBB hot dual-head shapes (L1=8/16/32, L2=32 or L2=64 for L1=16) and residual lane-group cap.
const DUAL_L1: usize = 32;
const DUAL16_L1: usize = 16;
const DUAL8_L1: usize = 8;
const DUAL_L2: usize = 32;
const DUAL_L2_64: usize = 64;
/// Maximum 4-byte residual lane groups per bucket for AVX2 dual-head L1 (`1536 / 4 = 384`,
/// covering QB=128 nets like ZQBC v3 even on B0 without falling back to unfused).
const DUAL_RES_MAX: usize = 384;

pub const DualL1Residual = struct {
    ok: bool = false,
    count: u16 = 0,
    /// For Dual16 minimal split-half residuals (`count == n_both + n_p0 + n_p1`):
    /// `off[0..n_both]` apply to both halves (`d0` and `d1`, 32 i16/entry),
    /// `off[n_both..n_both+n_p0]` apply only to `d0` (rows 0..7, 16 i16/entry),
    /// `off[n_both+n_p0..count]` apply only to `d1` (rows 8..15, 16 i16/entry).
    n_both: u16 = 0,
    n_p0: u16 = 0,
    n_p1: u16 = 0,
    /// Offset (in `i16` elements) of this bucket's packed residual weights inside `net.l1_res_w`.
    res_off: u32 = 0,
    rows: u8 = 0,
    /// Exact number of live (non-dead) L1 rows in compacted order (<= rows <= 16).
    live: u8 = 0,
    /// True iff non-trailing dead rows were compacted (live != live_end), so
    /// fused/blocked L1 kernels use `order[0..live]` and L3 skip restores original
    /// lanes via `slot`.
    compacted: bool = false,
    /// `order[slot_idx] = orig_row` (ascending on `0..live`, then dead rows `live..16`).
    order: [DUAL16_L1]u8 = identityOrder16(),
    /// `slot[orig_row] = compacted_slot` (`0..live-1` live, `live..15` dead).
    slot: [DUAL16_L1]i32 = identitySlots(),
    /// Bucket `l1_bias` in compacted slot order (`0.0` for dead slots `live..16`).
    l1_bias_ord: [DUAL16_L1]f32 = [_]f32{0.0} ** DUAL16_L1,
    off: [2 * DUAL_RES_MAX]u16 = undefined,
};

fn identityOrder16() [DUAL16_L1]u8 {
    var a: [DUAL16_L1]u8 = undefined;
    for (&a, 0..) |*v, j| v.* = @intCast(j);
    return a;
}

/// Compact dead L1 rows of every Dual16 bucket to the end while keeping live
/// rows in their exact original ascending order. For PosSkip (`clamp(z1, 0, 1)`),
/// any row with all-zero weights and `l1_bias <= 0.0` produces exact `+0.0` for
/// every input; for sym/bipolar (`clamp(z1, -1, 1)`), requires `l1_bias == 0.0`.
fn initDual16RowCompaction(net: *Net, allocator: std.mem.Allocator) void {
    const h = net.hidden;
    for (0..net.buckets) |b| {
        if (net.l2_size != DUAL16_L1) {
            net.l1_dual_residual[b].rows = @intCast(net.l2_size);
            net.l1_dual_residual[b].live = @intCast(net.l2_size);
            continue;
        }
        var info: DualL1Residual = .{};
        var live: usize = 0;
        var live_end: usize = 0;
        for (0..DUAL16_L1) |r| {
            const row = net.l1_weights[(b * DUAL16_L1 + r) * h ..][0..h];
            const bias = net.l1_bias[b * DUAL16_L1 + r];
            const dead_bias = if (net.posskip_head) bias <= 0.0 else bias == 0.0;
            if (std.mem.allEqual(i8, row, 0) and dead_bias) continue;
            info.order[live] = @intCast(r);
            info.slot[r] = @intCast(live);
            info.l1_bias_ord[live] = bias;
            live += 1;
            live_end = r + 1;
        }
        var dead_pos = live;
        for (0..DUAL16_L1) |r| {
            const row = net.l1_weights[(b * DUAL16_L1 + r) * h ..][0..h];
            const bias = net.l1_bias[b * DUAL16_L1 + r];
            const dead_bias = if (net.posskip_head) bias <= 0.0 else bias == 0.0;
            if (!(std.mem.allEqual(i8, row, 0) and dead_bias)) continue;
            info.order[dead_pos] = @intCast(r);
            info.slot[r] = @intCast(dead_pos);
            info.l1_bias_ord[dead_pos] = 0.0;
            dead_pos += 1;
        }
        std.debug.assert(dead_pos == DUAL16_L1);
        info.live = @intCast(live);
        info.rows = if (live <= 8) 8 else if (live <= 12) 12 else if (live <= 14) 14 else DUAL16_L1;
        info.compacted = live != live_end;
        net.l1_dual_residual[b] = info;
    }
    if (net.l2_size == DUAL16_L1 and (net.l3_size == DUAL_L2 or net.l3_size == DUAL_L2_64)) {
        const l2_w = net.l3_size;
        const l2_in = 2 * DUAL16_L1;
        const total = net.buckets * l2_in * l2_w;
        if (net.l2_weights_t.len == total) {
            if (net.l2_weights_ord.len != 0) {
                allocator.free(net.l2_weights_ord);
                net.l2_weights_ord = &.{};
            }
            const ord_w = allocator.alignedAlloc(f32, .@"64", total) catch return;
            @memset(ord_w, 0.0);
            for (0..net.buckets) |b| {
                const info = &net.l1_dual_residual[b];
                const src = net.l2_weights_t[b * l2_in * l2_w ..];
                const dst = ord_w[b * l2_in * l2_w ..];
                for (0..info.live) |kk| {
                    const orig: usize = info.order[kk];
                    @memcpy(dst[(2 * kk) * l2_w ..][0..l2_w], src[orig * l2_w ..][0..l2_w]);
                    @memcpy(dst[(2 * kk + 1) * l2_w ..][0..l2_w], src[(DUAL16_L1 + orig) * l2_w ..][0..l2_w]);
                }
            }
            net.l2_weights_ord = ord_w;
        }
    }
}

/// One bucket's residual groups for the AVX2 fused l1: `ok` = the bucket's fused
/// copy is valid (at most L1_RES_MAX residual groups); `off[k]` = the byte offsets
/// in the l1 input of residual group k's two column pairs (low chunk, high chunk).
/// The bucket's fused copy (and its residual pairs) holds the l1 rows in a
/// load-time order with every row that has a nonzero weight first: `rows` (4, 8,
/// 12 or 16) = the leading rows the fused kernels multiply (every later row is
/// all zero, so its dot is exactly 0), and `slot[j]` = the position of l1 row j
/// in that order (identity when rows == 16).
pub const L1Residual = struct {
    ok: bool = false,
    count: u8 = 0,
    rows: u8 = HOT_L2,
    slot: [HOT_L2]i32 = identitySlots(),
    off: [L1_RES_MAX][2]u16 = undefined,
};

fn identitySlots() [HOT_L2]i32 {
    var a: [HOT_L2]i32 = undefined;
    for (&a, 0..) |*v, j| v.* = @intCast(j);
    return a;
}

/// The fused row count for a bucket with `live` rows that have a nonzero weight:
/// the smallest kernel shape (4, 8, 12 or 16 rows) covering them.
fn fusedRowCount(live: usize) u8 {
    return if (live <= 4) 4 else if (live <= 8) 8 else if (live <= 12) 12 else HOT_L2;
}

/// AVX2 fused activation + l1 (l1FusedAvx2): x86-64-v3 LLVM builds without
/// VNNI, the HOT_L2 x HOT_L3 shape, hidden % 128 == 0.
const L1_FUSED_AVX2: bool = builtin.zig_backend == .stage2_llvm and has_avx2 and !has_avx512vnni;

/// Byte index inside a 32-byte chunk after AVX2 in-lane `vpackuswb` (swaps
/// 8-byte blocks 1 and 2: [0..7, 16..23, 8..15, 24..31]). Involution that
/// preserves every 2-byte (`vpmaddubsw`) and 4-byte (`vpdpbusd`) lane.
inline fn perm32Offset(c: usize) usize {
    const r = c & 31;
    return (c & ~@as(usize, 31)) | (if (r < 8 or r >= 24) r else r ^ 24);
}

/// The four l1 input columns that share one i16 lane in the grouped AVX2 kernel
/// (pair_permutation's groupColumns): lane `lane` of the 64-byte block `blk`.
fn fusedGroupColumns(blk: usize, lane: usize) [4]usize {
    return .{ blk * 64 + 2 * lane, blk * 64 + 2 * lane + 1, blk * 64 + 32 + 2 * lane, blk * 64 + 32 + 2 * lane + 1 };
}

// Optional acceleration: the fused copy is built only where the grouped bound
// can be met by moving at most L1_RES_MAX groups per bucket into the exact
// residual; any other bucket (or an allocation failure) keeps the existing path.
fn initL1Fused(net: *Net, allocator: std.mem.Allocator) void {
    if (comptime !L1_FUSED_AVX2) return;
    if (net.dual_head) {
        if (net.l2_size == DUAL8_L1 and net.l3_size == DUAL_L2) {
            initL1FusedDual(DUAL8_L1, net, allocator);
        } else if (net.l2_size == DUAL16_L1 and (net.l3_size == DUAL_L2 or net.l3_size == DUAL_L2_64)) {
            initL1FusedDual(DUAL16_L1, net, allocator);
        } else if (net.l2_size == DUAL_L1 and net.l3_size == DUAL_L2) {
            initL1FusedDual(DUAL_L1, net, allocator);
        }
        return;
    }
    if (!net.full_threats or net.hidden % 128 != 0 or net.l2_size != HOT_L2 or net.l3_size != HOT_L3) return;
    const h = net.hidden;
    const stride = HOT_L2 * h;
    if (net.l1_weights.len != net.buckets * stride) return;
    const copy = allocator.alignedAlloc(i8, .@"64", net.l1_weights.len) catch return;
    const flat = allocator.alignedAlloc(i8, .@"64", net.l1_weights.len) catch {
        allocator.free(copy);
        return;
    };
    defer allocator.free(flat);
    const res = allocator.alignedAlloc(i16, .@"64", net.buckets * L1_RES_MAX * 2 * HOT_L2 * 2) catch {
        allocator.free(copy);
        return;
    };
    @memset(res, 0);
    @memset(copy, 0);
    var any = false;
    for (0..net.buckets) |bucket| {
        const w = flat[bucket * stride ..][0..stride];
        const src = net.l1_weights[bucket * stride ..][0..stride];
        var info: L1Residual = .{};
        // Row order of the fused copy: rows with a nonzero weight first, then the
        // all-zero rows (each part in ascending row order). With at most 12 such
        // rows the kernels skip the trailing all-zero rows (rows < 16).
        var order: [HOT_L2]usize = undefined;
        var live: usize = 0;
        for (0..HOT_L2) |r| {
            if (std.mem.allEqual(i8, src[r * h ..][0..h], 0)) continue;
            order[live] = r;
            live += 1;
        }
        info.rows = fusedRowCount(live);
        if (info.rows == HOT_L2) {
            for (&order, 0..) |*o, r| o.* = r;
        } else {
            var n = live;
            for (0..HOT_L2) |r| {
                if (!std.mem.allEqual(i8, src[r * h ..][0..h], 0)) continue;
                order[n] = r;
                n += 1;
            }
        }
        for (order, 0..) |r, slot| {
            @memcpy(w[slot * h ..][0..h], src[r * h ..][0..h]);
            info.slot[r] = @intCast(slot);
        }
        var ok = true;
        for (0..h / 64) |blk| {
            for (0..16) |lane| {
                const cols = fusedGroupColumns(blk, lane);
                var safe = true;
                for (0..HOT_L2) |r| {
                    var pos: i32 = 0;
                    var neg: i32 = 0;
                    for (cols) |c| {
                        const v: i32 = w[r * h + c];
                        pos += @max(v, 0);
                        neg += @min(v, 0);
                    }
                    // Same bound as pair_permutation.groupExcess == 0.
                    if (pos > 128 or neg < -128) safe = false;
                }
                if (safe) continue;
                if (info.count == L1_RES_MAX) {
                    ok = false;
                    break;
                }
                const k = info.count;
                // Stored activations use `act32Packed` (`vpackuswb` in-lane order),
                // which swaps 8-byte blocks 1 and 2 per 32-byte chunk while keeping
                // every even-aligned byte pair contiguous.
                info.off[k] = .{ @intCast(perm32Offset(cols[0])), @intCast(perm32Offset(cols[2])) };
                // Residual pairs: [pair (lo, hi)][row][2] i16 = the group's weights;
                // the kernel copy gets zeros (a zero group is always safe).
                const rw = res[(bucket * L1_RES_MAX + k) * 2 * HOT_L2 * 2 ..][0 .. 2 * HOT_L2 * 2];
                for (0..2) |pr| {
                    for (0..HOT_L2) |r| {
                        rw[(pr * HOT_L2 + r) * 2] = w[r * h + cols[2 * pr]];
                        rw[(pr * HOT_L2 + r) * 2 + 1] = w[r * h + cols[2 * pr + 1]];
                        w[r * h + cols[2 * pr]] = 0;
                        w[r * h + cols[2 * pr + 1]] = 0;
                    }
                }
                info.count += 1;
            }
            if (!ok) break;
        }
        info.ok = ok;
        net.l1_residual[bucket] = info;
        any = any or ok;
        // The kernels' row groups: rows 0-3 (rows == 4) or 0-7, then 8-11
        // (rows == 12) or 8-15 (rows == 16); later rows stay zero and unread.
        const dst = copy[bucket * stride ..][0..stride];
        const first: usize = if (info.rows == 4) 4 else 8;
        switch (first) {
            inline 4, 8 => |g| blockL1WeightsPerm32(g, dst[0 .. g * h], w[0 .. g * h], g, h),
            else => unreachable,
        }
        switch (info.rows - first) {
            0 => {},
            inline 4, 8 => |g| blockL1WeightsPerm32(g, dst[8 * h ..][0 .. g * h], w[8 * h ..][0 .. g * h], g, h),
            else => unreachable,
        }
    }
    if (!any) {
        allocator.free(copy);
        allocator.free(res);
        net.l1_residual = [_]L1Residual{.{}} ** MAX_BUCKETS;
        net.l1_dual_residual = [_]DualL1Residual{.{}} ** MAX_BUCKETS;
        net.l1_avxvnni = false;
        return;
    }
    net.l1_fused = copy;
    net.l1_res_w = res;
    net.l1_avxvnni = cpuHasAvxVnni();
}

/// Fused AVX2 weight copy + residual table for ZQBB/ZQBC (L1=8/16/32, L2=32 or L2=64 for L1=16).
/// Blocks each bucket's active rows into 8-row (and optional trailing 4-row for adaptive L1=16)
/// groups permuted in `vpackuswb` order (`blockL1WeightsPerm32`) so `act32Packed` avoids `vpermq`.
/// On AVX-VNNI CPUs with QB>64 (ZQBC v3), skips residual extraction completely because `vpdpbusd`
/// accumulates exact i32 without saturation; otherwise extracts any 4-byte lane group exceeding
/// [-128, 128] into exact i16 residual pairs (cap `DUAL_RES_MAX = 384`).
fn initL1FusedDual(comptime l1n: usize, net: *Net, allocator: std.mem.Allocator) void {
    initL1FusedDualWithVnni(l1n, net, allocator, cpuHasAvxVnni());
}

fn initL1FusedDualWithVnni(comptime l1n: usize, net: *Net, allocator: std.mem.Allocator, use_vnni: bool) void {
    if (comptime !L1_FUSED_AVX2) return;
    if (!net.full_threats or !net.dual_head or net.hidden % 128 != 0 or net.l2_size != l1n) return;
    if (net.l3_size != DUAL_L2 and !(l1n == DUAL16_L1 and net.l3_size == DUAL_L2_64)) return;
    const h = net.hidden;
    if (net.threat_hidden < h and (net.threat_hidden % 128 != 0 or (h - net.threat_hidden) % 128 != 0)) return;
    if ((net.rounded_pairwise or net.threat_hidden < h) and !(net.posskip_head and net.rounded_pairwise and l1n == DUAL16_L1 and net.l3_size == DUAL_L2)) return;
    const stride = l1n * h;
    if (net.l1_weights.len != net.buckets * stride) return;
    const copy = allocator.alignedAlloc(i8, .@"64", net.l1_weights.len) catch return;
    @memset(copy, 0);

    // AVX-VNNI (`vpdpbusd`) never saturates: for QB>64 nets (ZQBC v3, QB=128)
    // skip residual extraction and residual-table allocation completely (`count = 0`).
    const is_v3 = l1n == DUAL16_L1 and net.posskip_head and net.rounded_pairwise and net.l3_size == DUAL_L2;
    const skip_res = use_vnni and net.qb > 64;
    if (skip_res) {
        const scratch: ?[]align(64) i8 = if (l1n == DUAL16_L1)
            allocator.alignedAlloc(i8, .@"64", stride) catch {
                allocator.free(copy);
                return;
            }
        else
            null;
        defer if (scratch) |s| allocator.free(s);
        for (0..net.buckets) |bucket| {
            var info = net.l1_dual_residual[bucket];
            const rows: usize = if (l1n == DUAL16_L1) info.rows else l1n;
            info.ok = true;
            info.count = 0;
            info.n_both = 0;
            info.n_p0 = 0;
            info.n_p1 = 0;
            info.res_off = 0;
            info.rows = @intCast(rows);
            net.l1_dual_residual[bucket] = info;
            const dst = copy[bucket * stride ..][0..stride];
            if (l1n == DUAL16_L1) {
                const w = scratch.?;
                const bsrc = net.l1_weights[bucket * stride ..][0..stride];
                const live: usize = info.live;
                @memset(w[0 .. rows * h], 0);
                for (0..live) |s| {
                    const orig: usize = info.order[s];
                    @memcpy(w[s * h ..][0..h], bsrc[orig * h ..][0..h]);
                }
                blockL1WeightsPerm32(8, dst[0 .. 8 * h], w[0 .. 8 * h], 8, h);
                switch (rows - 8) {
                    0 => {},
                    inline 4, 6, 8 => |g| blockL1WeightsPerm32(g, dst[8 * h ..][0 .. g * h], w[8 * h ..][0 .. g * h], g, h),
                    else => unreachable,
                }
            } else {
                const w = net.l1_weights[bucket * stride ..][0..stride];
                blockL1WeightsPerm32(8, dst, w, l1n, h);
            }
            if (comptime l1n == DUAL16_L1) {
                if (is_v3) {
                    net.eval_v3_fn[bucket] = switch (rows) {
                        8 => &FusedAvxVnniDual16V3Entry(8).finish,
                        12 => &FusedAvxVnniDual16V3Entry(12).finish,
                        14 => &FusedAvxVnniDual16V3Entry(14).finish,
                        else => &FusedAvxVnniDual16V3Entry(DUAL16_L1).finish,
                    };
                }
            }
        }
        net.l1_fused = copy;
        net.l1_res_w = &.{};
        net.l1_avxvnni = true;
        return;
    }

    const flat = allocator.alignedAlloc(i8, .@"64", net.l1_weights.len) catch {
        allocator.free(copy);
        return;
    };
    defer allocator.free(flat);
    const res = allocator.alignedAlloc(i16, .@"64", net.buckets * DUAL_RES_MAX * 2 * l1n * 2) catch {
        allocator.free(copy);
        return;
    };
    @memset(res, 0);
    var res_used: usize = 0;
    var any = false;
    for (0..net.buckets) |bucket| {
        const w = flat[bucket * stride ..][0..stride];
        var info = net.l1_dual_residual[bucket];
        const rows: usize = if (l1n == DUAL16_L1) info.rows else l1n;
        const live: usize = if (l1n == DUAL16_L1) info.live else l1n;
        info.ok = false;
        info.count = 0;
        info.n_both = 0;
        info.n_p0 = 0;
        info.n_p1 = 0;
        info.res_off = 0;
        info.rows = @intCast(rows);
        if (l1n == DUAL16_L1) {
            const bsrc = net.l1_weights[bucket * stride ..][0..stride];
            @memset(w[0..stride], 0);
            for (0..live) |s| {
                const orig: usize = info.order[s];
                @memcpy(w[s * h ..][0..h], bsrc[orig * h ..][0..h]);
            }
        } else {
            @memcpy(w, net.l1_weights[bucket * stride ..][0..stride]);
        }
        var ok = true;
        if (comptime l1n == DUAL16_L1) {
            // Exact overflow-free bound for `vpmaddubsw` + `plo +% phi` in i16:
            // `max(x) * safe_lim <= 32767` (for qa=255, max(x)=254 -> safe_lim=129).
            const max_x: i32 = if (net.rounded_pairwise)
                (@as(i32, net.qa) * net.qa + 128) >> 8
            else
                (@as(i32, net.qa) * net.qa) >> 8;
            const safe_lim: i32 = if (max_x > 0) @min(@divTrunc(32767, max_x), 129) else 128;
            var both_c: [2 * DUAL_RES_MAX]u16 = undefined;
            var p0_c: [2 * DUAL_RES_MAX]u16 = undefined;
            var p1_c: [2 * DUAL_RES_MAX]u16 = undefined;
            var nb_cnt: usize = 0;
            var p0_cnt: usize = 0;
            var p1_cnt: usize = 0;
            for (0..h / 64) |blk| {
                for (0..16) |lane| {
                    const cols = fusedGroupColumns(blk, lane);
                    var need0 = [2]bool{ false, false };
                    var need1 = [2]bool{ false, false };
                    var either = [2]bool{ false, false };
                    for (0..live) |r| {
                        const w0: i32 = w[r * h + cols[0]];
                        const w1: i32 = w[r * h + cols[1]];
                        const w2: i32 = w[r * h + cols[2]];
                        const w3: i32 = w[r * h + cols[3]];
                        const pos0 = @max(w0, 0) + @max(w1, 0);
                        const neg0 = @min(w0, 0) + @min(w1, 0);
                        const pos1 = @max(w2, 0) + @max(w3, 0);
                        const neg1 = @min(w2, 0) + @min(w3, 0);
                        if (pos0 + pos1 > safe_lim or neg0 + neg1 < -safe_lim) {
                            const hi_half: usize = @intFromBool(r >= 8);
                            const bad0 = pos0 > safe_lim or neg0 < -safe_lim;
                            const bad1 = pos1 > safe_lim or neg1 < -safe_lim;
                            if (bad0) need0[hi_half] = true;
                            if (bad1) need1[hi_half] = true;
                            if (!bad0 and !bad1) either[hi_half] = true;
                        }
                    }
                    // Resolve free single-pair choices to share across halves when possible.
                    const pref1 = (need1[0] or need1[1]) or !(need0[0] or need0[1]);
                    inline for (0..2) |hi_half| {
                        if (either[hi_half] and !need0[hi_half] and !need1[hi_half]) {
                            if (pref1) need1[hi_half] = true else need0[hi_half] = true;
                        }
                    }
                    const pair_flags = [2][2]bool{ need0, need1 };
                    inline for (0..2) |pr| {
                        const use0 = pair_flags[pr][0];
                        const use1 = pair_flags[pr][1];
                        if (use0 or use1) {
                            if (nb_cnt + p0_cnt + p1_cnt == 2 * DUAL_RES_MAX) {
                                ok = false;
                                break;
                            }
                            const c0: u16 = @intCast(cols[2 * pr]);
                            if (use0 and use1) {
                                both_c[nb_cnt] = c0;
                                nb_cnt += 1;
                            } else if (use0) {
                                p0_c[p0_cnt] = c0;
                                p0_cnt += 1;
                            } else {
                                p1_c[p1_cnt] = c0;
                                p1_cnt += 1;
                            }
                        }
                    }
                    if (!ok) break;
                }
                if (!ok) break;
            }
            if (ok) {
                const start_off = res_used;
                var rw_cur = res[start_off..].ptr;
                var off_i: usize = 0;
                for (both_c[0..nb_cnt]) |c0| {
                    info.off[off_i] = @intCast(perm32Offset(c0));
                    off_i += 1;
                    for (0..DUAL16_L1) |r| {
                        rw_cur[r * 2] = w[r * h + c0];
                        rw_cur[r * 2 + 1] = w[r * h + c0 + 1];
                        w[r * h + c0] = 0;
                        w[r * h + c0 + 1] = 0;
                    }
                    rw_cur += DUAL16_L1 * 2;
                }
                for (p0_c[0..p0_cnt]) |c0| {
                    info.off[off_i] = @intCast(perm32Offset(c0));
                    off_i += 1;
                    for (0..8) |r| {
                        rw_cur[r * 2] = w[r * h + c0];
                        rw_cur[r * 2 + 1] = w[r * h + c0 + 1];
                        w[r * h + c0] = 0;
                        w[r * h + c0 + 1] = 0;
                    }
                    rw_cur += 16;
                }
                for (p1_c[0..p1_cnt]) |c0| {
                    info.off[off_i] = @intCast(perm32Offset(c0));
                    off_i += 1;
                    for (0..8) |r| {
                        const row_idx = 8 + r;
                        rw_cur[r * 2] = w[row_idx * h + c0];
                        rw_cur[r * 2 + 1] = w[row_idx * h + c0 + 1];
                        w[row_idx * h + c0] = 0;
                        w[row_idx * h + c0 + 1] = 0;
                    }
                    rw_cur += 16;
                }
                info.n_both = @intCast(nb_cnt);
                info.n_p0 = @intCast(p0_cnt);
                info.n_p1 = @intCast(p1_cnt);
                info.count = @intCast(off_i);
                info.res_off = @intCast(start_off);
                const elems = nb_cnt * 32 + (p0_cnt + p1_cnt) * 16;
                res_used = std.mem.alignForward(usize, start_off + elems, 32); // keep every bucket 64B-aligned
            }
        } else {
            for (0..h / 64) |blk| {
                for (0..16) |lane| {
                    const cols = fusedGroupColumns(blk, lane);
                    var safe = true;
                    for (0..live) |r| {
                        var pos: i32 = 0;
                        var neg: i32 = 0;
                        for (cols) |c| {
                            const v: i32 = w[r * h + c];
                            pos += @max(v, 0);
                            neg += @min(v, 0);
                        }
                        if (pos > 128 or neg < -128) safe = false;
                    }
                    if (safe) continue;
                    if (info.count == DUAL_RES_MAX) {
                        ok = false;
                        break;
                    }
                    const k: usize = info.count;
                    info.off[2 * k] = @intCast(perm32Offset(cols[0]));
                    info.off[2 * k + 1] = @intCast(perm32Offset(cols[2]));
                    const rw = res[(bucket * DUAL_RES_MAX + k) * 2 * l1n * 2 ..][0 .. 2 * l1n * 2];
                    for (0..2) |pr| {
                        for (0..rows) |r| {
                            rw[(pr * l1n + r) * 2] = w[r * h + cols[2 * pr]];
                            rw[(pr * l1n + r) * 2 + 1] = w[r * h + cols[2 * pr + 1]];
                            w[r * h + cols[2 * pr]] = 0;
                            w[r * h + cols[2 * pr + 1]] = 0;
                        }
                    }
                    info.count += 1;
                }
                if (!ok) break;
            }
        }
        info.ok = ok;
        net.l1_dual_residual[bucket] = info;
        any = any or ok;
        if (ok) {
            const dst = copy[bucket * stride ..][0..stride];
            if (l1n == DUAL16_L1) {
                blockL1WeightsPerm32(8, dst[0 .. 8 * h], w[0 .. 8 * h], 8, h);
                switch (rows - 8) {
                    0 => {},
                    inline 4, 6, 8 => |g| blockL1WeightsPerm32(g, dst[8 * h ..][0 .. g * h], w[8 * h ..][0 .. g * h], g, h),
                    else => unreachable,
                }
                if (is_v3) {
                    net.eval_v3_fn[bucket] = if (use_vnni)
                        switch (rows) {
                            8 => &FusedAvxVnniDual16V3Entry(8).finish,
                            12 => &FusedAvxVnniDual16V3Entry(12).finish,
                            14 => &FusedAvxVnniDual16V3Entry(14).finish,
                            else => &FusedAvxVnniDual16V3Entry(DUAL16_L1).finish,
                        }
                    else switch (rows) {
                        8 => if (info.count != 0) &FusedAvx2Dual16V3ResidualEntry().finish else &FusedAvx2Dual16V3Entry(8).finish,
                        12 => &FusedAvx2Dual16V3Entry(12).finish,
                        14 => &FusedAvx2Dual16V3Entry(14).finish,
                        else => &FusedAvx2Dual16V3Entry(DUAL16_L1).finish,
                    };
                }
            } else {
                blockL1WeightsPerm32(8, dst, w, l1n, h);
            }
        }
    }
    if (!any) {
        allocator.free(copy);
        allocator.free(res);
        for (0..net.buckets) |b| {
            net.l1_dual_residual[b].ok = false;
            net.l1_dual_residual[b].count = 0;
            net.eval_v3_fn[b] = null;
        }
        net.l1_avxvnni = false;
        return;
    }
    net.l1_fused = copy;
    if (comptime l1n == DUAL16_L1) {
        if (res_used == 0) {
            allocator.free(res);
            net.l1_res_w = &.{};
        } else if (allocator.alignedAlloc(i16, .@"64", res_used)) |tight| {
            @memcpy(tight, res[0..res_used]);
            allocator.free(res);
            net.l1_res_w = tight;
        } else |_| {
            net.l1_res_w = res;
        }
    } else {
        net.l1_res_w = res;
    }
    net.l1_avxvnni = use_vnni;
}

/// CPUID.(EAX=7,ECX=1):EAX[4]: AVX-VNNI (VEX-encoded vpdpbusd on xmm/ymm). It
/// uses the same YMM state as AVX2, which an x86-64-v3 build already requires.
fn cpuHasAvxVnni() bool {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.zig_backend != .stage2_llvm) return false;
    // PGO training hook: with ZQ_PGO_NO_VNNI set to any non-empty value the
    // net is prepared exactly as on a CPU without AVX-VNNI, so a profile run
    // on an AVX-VNNI host also covers the AVX2 L1 kernels that Zen 3 and
    // older CPUs execute (both paths give identical evals). Read only while a
    // net loads; unset, nothing changes.
    if (std.process.hasNonEmptyEnvVarConstant("ZQ_PGO_NO_VNNI")) return false;
    const max_leaf = cpuid(0, 0)[0];
    if (max_leaf < 7) return false;
    if (cpuid(7, 0)[0] < 1) return false;
    return (cpuid(7, 1)[0] >> 4) & 1 == 1;
}

fn cpuid(leaf: u32, sub: u32) [4]u32 {
    var a: u32 = undefined;
    var b: u32 = undefined;
    var c: u32 = undefined;
    var d: u32 = undefined;
    asm volatile ("cpuid"
        : [a] "={eax}" (a),
          [b] "={ebx}" (b),
          [c] "={ecx}" (c),
          [d] "={edx}" (d),
        : [leaf] "{eax}" (leaf),
          [sub] "{ecx}" (sub),
    );
    return .{ a, b, c, d };
}

/// Row-blocked layout: rows are taken `rows` at a time (row-major source,
/// `width` bytes per row); inside a group, each 64-byte column step stores the
/// group's `rows` matching chunks back to back (row r at byte r*64 of the
/// step). A group therefore starts at the same offset (first_row * width) as
/// in the source, and its kernel walks ONE pointer with compile-time
/// displacements. Pure byte relocation: every weight keeps its (row, column).
fn blockL1Weights(comptime rows: usize, dst: []i8, src: []const i8, total_rows: usize, width: usize) void {
    std.debug.assert(total_rows % rows == 0 and width % L1_BLOCK_SPAN == 0 and dst.len == src.len);
    var o: usize = 0;
    var g: usize = 0;
    while (g < total_rows) : (g += rows) {
        var s: usize = 0;
        while (s < width) : (s += L1_BLOCK_SPAN) {
            for (0..rows) |r| {
                @memcpy(dst[o..][0..L1_BLOCK_SPAN], src[(g + r) * width + s ..][0..L1_BLOCK_SPAN]);
                o += L1_BLOCK_SPAN;
            }
        }
    }
}

/// Same row-blocked layout as `blockL1Weights`, with each 32-byte half of every
/// `L1_BLOCK_SPAN` step permuted into AVX2 in-lane `vpackuswb` order
/// (`[0..7, 16..23, 8..15, 24..31]`), matching `act32Packed` without `vpermq`.
fn blockL1WeightsPerm32(comptime rows: usize, dst: []i8, src: []const i8, total_rows: usize, width: usize) void {
    std.debug.assert(total_rows % rows == 0 and width % L1_BLOCK_SPAN == 0 and dst.len == src.len);
    var o: usize = 0;
    var g: usize = 0;
    while (g < total_rows) : (g += rows) {
        var s: usize = 0;
        while (s < width) : (s += L1_BLOCK_SPAN) {
            for (0..rows) |r| {
                const sr = src[(g + r) * width + s ..][0..L1_BLOCK_SPAN];
                const dr = dst[o..][0..L1_BLOCK_SPAN];
                inline for (0..2) |half32| {
                    const base = half32 * 32;
                    @memcpy(dr[base..][0..8], sr[base..][0..8]);
                    @memcpy(dr[base + 8 ..][0..8], sr[base + 16 ..][0..8]);
                    @memcpy(dr[base + 16 ..][0..8], sr[base + 8 ..][0..8]);
                    @memcpy(dr[base + 24 ..][0..8], sr[base + 24 ..][0..8]);
                }
                o += L1_BLOCK_SPAN;
            }
        }
    }
}

/// Same row-blocked layout as `blockL1Weights`, with each 64-byte column step
/// permuted into AVX-512BW in-lane `vpackuswb` order: for each 128-bit lane
/// `q in 0..4`, `[8*q..+8, 32+8*q..+8]`, matching `vnniAct64Packed`.
fn blockL1WeightsPerm64(comptime rows: usize, dst: []i8, src: []const i8, total_rows: usize, width: usize) void {
    std.debug.assert(total_rows % rows == 0 and width % L1_BLOCK_SPAN == 0 and dst.len == src.len);
    var o: usize = 0;
    var g: usize = 0;
    while (g < total_rows) : (g += rows) {
        var s: usize = 0;
        while (s < width) : (s += L1_BLOCK_SPAN) {
            for (0..rows) |r| {
                const sr = src[(g + r) * width + s ..][0..L1_BLOCK_SPAN];
                const dr = dst[o..][0..L1_BLOCK_SPAN];
                inline for (0..4) |q| {
                    @memcpy(dr[16 * q ..][0..8], sr[8 * q ..][0..8]);
                    @memcpy(dr[16 * q + 8 ..][0..8], sr[32 + 8 * q ..][0..8]);
                }
                o += L1_BLOCK_SPAN;
            }
        }
    }
}

fn loadFromBytesV3(allocator: std.mem.Allocator, bytes: []const u8) !*Net {
    if (bytes.len < headerC_bytes) return error.TruncatedFile;
    var idx: usize = MAGIC_C.len;
    const version = readU32(bytes, &idx);
    const ft_a: usize = readU32(bytes, &idx);
    const ft_b: usize = readU32(bytes, &idx);
    const king_buckets: usize = readU32(bytes, &idx);
    const threat_inputs: usize = readU32(bytes, &idx);
    const pawn_inputs: usize = readU32(bytes, &idx);
    const buckets: usize = readU32(bytes, &idx);
    const l2_size: usize = readU32(bytes, &idx);
    const l3_size: usize = readU32(bytes, &idx);
    const pb: usize = readU32(bytes, &idx);
    const flags: u32 = readU32(bytes, &idx);
    const scale = readI32(bytes, &idx);
    const qa = readI32(bytes, &idx);
    const qb = readI32(bytes, &idx);
    const reserved = readI32(bytes, &idx);

    if (version != 1 or reserved != 0) return error.UnsupportedShape;
    if (ft_a == 0 or ft_a % 2 != 0 or ft_b % 2 != 0) return error.UnsupportedShape;
    const h = ft_a + ft_b;
    if (h == 0 or h > MAX_HIDDEN) return error.UnsupportedShape;
    if (king_buckets == 0 or king_buckets > MAX_KING_BUCKETS) return error.UnsupportedShape;
    if (threat_inputs != MAX_FULL_THREAT_INPUTS) return error.UnsupportedShape;
    if (pawn_inputs != MAX_PAWN_INPUTS) return error.UnsupportedShape;
    if (buckets != 8 or pb != 8) return error.UnsupportedShape;
    if (l2_size == 0 or l2_size > MAX_L2) return error.UnsupportedShape;
    if (l3_size == 0 or l3_size > MAX_L3) return error.UnsupportedShape;
    // ZQBC v1 flags: PosSkip (0x600) | HybridPSQT (0x100) | RoundedPairwise (0x800) | pb=8 (0x08).
    if (flags != 0x0F08) return error.UnsupportedShape;
    if (scale == 0 or qa <= 0 or qa > 255 or qb <= 0) return error.UnsupportedShape;

    var raw32: [32]u8 = undefined;
    @memcpy(&raw32, bytes[idx .. idx + 32]);
    idx += 32;
    std.debug.assert(idx == headerC_bytes);
    const table = expandMirrorTable(raw32);
    var mx: u8 = 0;
    for (table) |t| mx = @max(mx, t);
    if (@as(usize, mx) + 1 != king_buckets) return error.UnsupportedShape;

    const inputs = INPUTS * king_buckets;
    const l2_in: usize = 2 * l2_size;
    const l3_in: usize = l3_size + l2_size;
    const hp_rows = inputs + pawn_inputs;
    const total_body =
        (inputs * h + h) * @sizeOf(i16) +
        pawn_inputs * h +
        threat_inputs * ft_a +
        buckets * l2_size * h +
        buckets * (l2_size + l3_size * l2_in + l3_size + l3_in + 1) * @sizeOf(f32) +
        (hp_rows * pb + pb + threat_inputs) * @sizeOf(f32);
    if (bytes.len < headerC_bytes + total_body) return error.TruncatedFile;

    const net = try allocator.create(Net);
    errdefer allocator.destroy(net);
    net.feature_weights_i8 = &.{};
    net.halfka_row_stride = 0;
    net.halfka_out_packed = &.{};
    net.l1_byte_weights = &.{};
    net.l1_permutations = [_]pair_permutation.Permutation{.{}} ** MAX_BUCKETS;
    net.l1_blocked = &.{};
    net.l1_fused = &.{};
    net.l1_res_w = &.{};
    net.l2_weights_ord = &.{};
    net.l1_residual = [_]L1Residual{.{}} ** MAX_BUCKETS;
    net.l1_dual_residual = [_]DualL1Residual{.{}} ** MAX_BUCKETS;
    net.l1_avxvnni = false;
    net.eval_v3_fn = [_]?EvalV3Fn{null} ** MAX_BUCKETS;
    net.scale = scale;
    net.qa = qa;
    net.qb = qb;
    net.l1_dequant = computeL1Dequant(qa, qb);
    net.hidden = h;
    net.threat_hidden = ft_a;
    net.buckets = buckets;
    net.initBucketTable();
    net.king_buckets = king_buckets;
    net.mirror = true;
    net.table = table;
    net.multilayer = true;
    net.dual_head = true;
    net.bipolar_head = false;
    net.posskip_head = true;
    net.rounded_pairwise = true;
    net.tail_flushed = 0;
    net.l2_size = l2_size;
    net.l3_size = l3_size;
    net.threats = true;
    net.full_threats = true;
    net.threat_inputs = threat_inputs;
    net.psqtw = &.{};
    net.psqtw16 = &.{};
    net.psqtb = &.{};
    net.psqt_buckets = pb;
    net.psqt_q = PSQT_Q;
    net.threat_psqt_shared = true;
    net.pawn_psqt_bucketed = true;
    net.threat_w8 = &.{};
    net.pawn_inputs = pawn_inputs;
    net.pawn_w8 = &.{};
    net.l1_weights = &.{};
    net.l2_weights_t = &.{};
    net.l2_weights_ord = &.{};
    net.l1_bias = &.{};
    net.l2_weights = &.{};
    net.l2_bias = &.{};
    net.l3_weights = &.{};
    net.l3_bias = &.{};
    net.weight_methods = .{};
    net.shared_blob = null;

    net.feature_weights = try allocWeights(i16, allocator, inputs * h, &net.weight_methods.feature_weights);
    errdefer freeWeights(i16, allocator, net.feature_weights, net.weight_methods.feature_weights);
    net.feature_bias = try allocator.alloc(i16, h);
    errdefer allocator.free(net.feature_bias);
    net.output_weights = try allocWeights(i16, allocator, 0, &net.weight_methods.output_weights);
    errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
    net.output_biases = try allocator.alloc(i16, 0);
    errdefer allocator.free(net.output_biases);
    net.pawn_w8 = try allocWeights(i8, allocator, pawn_inputs * h, &net.weight_methods.pawn_w8);
    errdefer freeWeights(i8, allocator, net.pawn_w8, net.weight_methods.pawn_w8);
    net.threat_w8 = try allocWeights(i8, allocator, threat_inputs * ft_a, &net.weight_methods.threat_w8);
    errdefer freeWeights(i8, allocator, net.threat_w8, net.weight_methods.threat_w8);
    net.l1_weights = try allocWeights(i8, allocator, buckets * l2_size * h, &net.weight_methods.l1_weights);
    errdefer freeWeights(i8, allocator, net.l1_weights, net.weight_methods.l1_weights);
    net.l1_bias = try allocator.alloc(f32, buckets * l2_size);
    errdefer allocator.free(net.l1_bias);
    net.l2_weights = try allocator.alloc(f32, buckets * l3_size * l2_in);
    errdefer allocator.free(net.l2_weights);
    net.l2_bias = try allocator.alloc(f32, buckets * l3_size);
    errdefer allocator.free(net.l2_bias);
    net.l3_weights = try allocator.alloc(f32, buckets * l3_in);
    errdefer allocator.free(net.l3_weights);
    net.l3_bias = try allocator.alloc(f32, buckets);
    errdefer allocator.free(net.l3_bias);
    net.psqtb = try allocator.alloc(i64, pb);
    errdefer allocator.free(net.psqtb);
    errdefer allocator.free(net.psqtw);
    errdefer allocator.free(net.psqtw16);

    // Interleave Block A [0..ft_a) and Block B [ft_a..h) into row-major feature_weights / pawn_w8.
    for (0..inputs) |f| {
        for (net.feature_weights[f * h ..][0..ft_a]) |*w| w.* = readI16(bytes, &idx);
    }
    for (net.feature_bias[0..ft_a]) |*w| w.* = readI16(bytes, &idx);
    for (0..inputs) |f| {
        for (net.feature_weights[f * h + ft_a ..][0..ft_b]) |*w| w.* = readI16(bytes, &idx);
    }
    for (net.feature_bias[ft_a..h]) |*w| w.* = readI16(bytes, &idx);
    for (0..pawn_inputs) |p| {
        for (net.pawn_w8[p * h ..][0..ft_a]) |*w| w.* = readI8(bytes, &idx);
    }
    for (0..pawn_inputs) |p| {
        for (net.pawn_w8[p * h + ft_a ..][0..ft_b]) |*w| w.* = readI8(bytes, &idx);
    }
    for (net.threat_w8) |*w| w.* = readI8(bytes, &idx);

    for (net.l1_weights) |*w| w.* = readI8(bytes, &idx);
    for (net.l1_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
    for (net.l2_weights) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
    for (net.l2_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
    for (net.l3_weights) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
    for (net.l3_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);

    // Hybrid PSQT: (HalfKA + PP1) * 8 packed Q12..Q9 in psqtw16, bias[8] Q20 in psqtb, Threat[60144] Q20 in psqtw.
    const hp_count = hp_rows * pb;
    var scan_idx = idx;
    var max_abs: f32 = 0.0;
    for (0..hp_count) |_| {
        const v = try readFiniteF32(bytes, &scan_idx);
        max_abs = @max(max_abs, @abs(v));
    }
    const q16: u6 = if (max_abs <= 7.5)
        12
    else if (max_abs <= 15.5)
        11
    else if (max_abs <= 31.5)
        10
    else if (max_abs <= 63.5)
        9
    else
        return error.UnsupportedShape;
    net.psqt_q = q16;
    net.psqtw16 = try allocator.alignedAlloc(i16, .@"64", hp_count + MAX_BUCKETS);
    @memset(net.psqtw16[hp_count..], 0);
    for (net.psqtw16[0..hp_count]) |*w| w.* = quantPsqtI16(try readFiniteF32(bytes, &idx), q16);
    for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
    net.psqtw = try allocator.alloc(i32, threat_inputs + MAX_BUCKETS);
    @memset(net.psqtw[threat_inputs..], 0);
    for (net.psqtw[0..threat_inputs]) |*w| w.* = try readPsqtQ20(bytes, &idx);
    std.debug.assert(idx == headerC_bytes + total_body);

    if (!pawnDeadRowsZero(net)) return error.UnsupportedShape;
    if (!layerstackScoreFits(net) or !psqtScoreFitsActive(net, 0, 0)) return error.UnsupportedShape;

    net.l2_weights_t = try allocWeights(f32, allocator, buckets * l3_size * l2_in, &net.weight_methods.l2_weights_t);
    errdefer freeWeights(f32, allocator, net.l2_weights_t, net.weight_methods.l2_weights_t);
    for (0..buckets) |b| {
        const src = net.l2_weights[b * l3_size * l2_in ..];
        const dst = net.l2_weights_t[b * l3_size * l2_in ..];
        for (0..l2_in) |k| {
            for (0..l3_size) |k3| dst[k * l3_size + k3] = src[k3 * l2_in + k];
        }
    }
    initDual16RowCompaction(net, allocator);
    return net;
}

fn loadFromBytesInner(allocator: std.mem.Allocator, bytes: []const u8) !*Net {
    if (bytes.len < MAGIC.len) return error.TruncatedFile;
    if (!isBulletFile(bytes)) return error.InvalidMagic;
    if (std.mem.eql(u8, bytes[0..MAGIC_C.len], MAGIC_C)) return loadFromBytesV3(allocator, bytes);
    // ZQBB is ZQBA upgraded with bucketed PSQT + zero-death symmetric dual-act + skip head.
    // ZQBA is a complete ZQB9 plus the pawn-pair block: every ZQB9 rule applies.
    const is_vb = std.mem.eql(u8, bytes[0..MAGIC_B.len], MAGIC_B);
    const is_va = std.mem.eql(u8, bytes[0..MAGIC_A.len], MAGIC_A) or is_vb;
    const is_v9 = std.mem.eql(u8, bytes[0..MAGIC9.len], MAGIC9) or is_va;
    const is_v8 = std.mem.eql(u8, bytes[0..MAGIC8.len], MAGIC8);
    const is_v7 = std.mem.eql(u8, bytes[0..MAGIC7.len], MAGIC7);
    const is_v6 = std.mem.eql(u8, bytes[0..MAGIC6.len], MAGIC6);
    const is_v5 = std.mem.eql(u8, bytes[0..MAGIC5.len], MAGIC5);
    const is_v4 = std.mem.eql(u8, bytes[0..MAGIC4.len], MAGIC4);
    const is_v3 = std.mem.eql(u8, bytes[0..MAGIC3.len], MAGIC3);
    const is_v2 = std.mem.eql(u8, bytes[0..MAGIC2.len], MAGIC2);
    const kinged = is_v3 or is_v4 or is_v5 or is_v6 or is_v7 or is_v8 or is_v9; // king-bucketed HalfKA (king_buckets/mirror/table present)
    const header = if (is_vb) headerB_bytes else if (is_va) headerA_bytes else if (is_v9) header9_bytes else if (is_v8) header8_bytes else if (is_v7) header7_bytes else if (is_v6) header6_bytes else if (is_v5) header5_bytes else if (is_v4) header4_bytes else if (is_v3) header3_bytes else if (is_v2) header2_bytes else header1_bytes;
    if (bytes.len < header) return error.TruncatedFile;

    var idx: usize = MAGIC.len;
    const inputs = readU32(bytes, &idx);
    const hidden = readU32(bytes, &idx);
    const buckets: usize = if (is_v2 or is_v3 or is_v4 or is_v5 or is_v6 or is_v7 or is_v8 or is_v9) readU32(bytes, &idx) else 1;
    const king_buckets: usize = if (kinged) readU32(bytes, &idx) else 1;
    const mirror_u: u32 = if (kinged) readU32(bytes, &idx) else 0;
    const l2_size: usize = if (is_v4 or is_v8 or is_v9) readU32(bytes, &idx) else 0;
    const l3_size: usize = if (is_v4 or is_v8 or is_v9) readU32(bytes, &idx) else 0;
    const threat_inputs: usize = if (is_v5 or is_v6 or is_v7 or is_v8 or is_v9) readU32(bytes, &idx) else 0;
    if (king_buckets == 0 or king_buckets > MAX_KING_BUCKETS) return error.UnsupportedShape;
    if (inputs != INPUTS * king_buckets) return error.UnsupportedShape;
    if (hidden == 0 or hidden > MAX_HIDDEN) return error.UnsupportedShape;
    if (buckets == 0 or buckets > MAX_BUCKETS) return error.UnsupportedShape;
    if (mirror_u > 1) return error.UnsupportedShape;
    // ZQB5-8: the lean threat enumerator always emits the full 7,680-feature
    // space, king-file mirrored. A shorter block would be indexed past its
    // end, and an unmirrored net would see different frames on refresh and
    // on incremental update.
    if ((is_v5 or is_v6 or is_v7 or is_v8) and (threat_inputs != MAX_THREAT_INPUTS or mirror_u != 1)) return error.UnsupportedShape;
    // ZQB9: the threat block is the FROZEN 60,144-feature full space — nothing else loads.
    // Mirrored only, like ZQB5-8 and ZQBA: the full-threat frame is always the king-file
    // mirror, and no recipe writes an unmirrored ZQB9 (audit B, E-ZQB9-MIRROR).
    if (is_v9 and (threat_inputs != MAX_FULL_THREAT_INPUTS or mirror_u != 1)) return error.UnsupportedShape;
    // ZQBA/ZQBB: only the frozen PP1 block (1,488 rows, layout 2) loads, and its frame
    // is the king-file mirror, so the net must be mirrored.
    const pawn_inputs: usize = if (is_va) readU32(bytes, &idx) else 0;
    const pawn_layout: u32 = if (is_va) readU32(bytes, &idx) else 0;
    if (is_va and (pawn_inputs != MAX_PAWN_INPUTS or pawn_layout != pawnpairs_mod.LAYOUT_ID or mirror_u != 1)) return error.UnsupportedShape;
    const psqt_buckets_raw: usize = if (is_vb) readU32(bytes, &idx) else 1;
    const threat_psqt_shared = is_vb and (psqt_buckets_raw & 0x100) != 0;
    const screlu_head_vb = is_vb and (psqt_buckets_raw & 0x200) != 0;
    const bipolar_head_vb = is_vb and (psqt_buckets_raw & 0x400) != 0;
    const posskip_head_vb = screlu_head_vb and bipolar_head_vb;
    const is_dual = is_vb and (!screlu_head_vb or posskip_head_vb);
    const psqt_buckets_hdr: usize = if (is_vb) (psqt_buckets_raw & 0xFF) else 1;
    if (is_vb) {
        if ((psqt_buckets_raw & ~@as(usize, 0x7FF)) != 0) return error.UnsupportedShape;
        if (threat_psqt_shared) {
            if (psqt_buckets_hdr != 8 or buckets != 8) return error.UnsupportedShape;
        } else if (psqt_buckets_hdr != 1 and psqt_buckets_hdr != buckets) {
            return error.UnsupportedShape;
        }
    }
    if (is_v4 or is_v8 or is_v9) {
        if (l2_size == 0 or l2_size > MAX_L2) return error.UnsupportedShape;
        if (l3_size == 0 or l3_size > MAX_L3) return error.UnsupportedShape;
        if (hidden % 2 != 0) return error.UnsupportedShape; // pairwise_mul halves the accumulator
    }
    // ZQB8 allows buckets>=1: B material-bucketed layerstacks (bucket-major tensors).
    const h: usize = hidden;

    const scale = readI32(bytes, &idx);
    const qa = readI32(bytes, &idx);
    const qb = readI32(bytes, &idx);
    if (qa <= 0 or qb <= 0 or scale == 0) return error.UnsupportedShape;
    // Accumulators are i16 clamped to [0, qa]; the layerstack's byte pairwise
    // activation (fillPairwiseU8) additionally needs qa <= 255.
    if (qa > std.math.maxInt(i16)) return error.UnsupportedShape;
    if ((is_v4 or is_v8 or is_v9) and qa > 255) return error.UnsupportedShape;

    var table: [64]u8 = [_]u8{0} ** 64;
    if (kinged) {
        @memcpy(table[0..64], bytes[idx .. idx + 64]);
        idx += 64;
        // The expanded table must declare exactly `king_buckets` distinct buckets.
        var mx: u8 = 0;
        for (table) |t| mx = @max(mx, t);
        if (@as(usize, mx) + 1 != king_buckets) return error.UnsupportedShape;
    }

    const net = try allocator.create(Net);
    net.feature_weights_i8 = &.{};
    net.halfka_row_stride = 0;
    net.halfka_out_packed = &.{};
    net.l1_byte_weights = &.{};
    net.l1_permutations = [_]pair_permutation.Permutation{.{}} ** MAX_BUCKETS;
    net.l1_blocked = &.{};
    net.l1_fused = &.{};
    net.l1_res_w = &.{};
    net.l2_weights_ord = &.{};
    net.l1_residual = [_]L1Residual{.{}} ** MAX_BUCKETS;
    net.l1_dual_residual = [_]DualL1Residual{.{}} ** MAX_BUCKETS;
    net.l1_avxvnni = false;
    net.eval_v3_fn = [_]?EvalV3Fn{null} ** MAX_BUCKETS;
    errdefer allocator.destroy(net);
    net.scale = scale;
    net.qa = qa;
    net.qb = qb;
    net.l1_dequant = computeL1Dequant(qa, qb);
    net.hidden = h;
    net.threat_hidden = h;
    net.buckets = buckets;
    net.initBucketTable();
    net.king_buckets = king_buckets;
    net.mirror = mirror_u != 0;
    net.table = table;
    net.multilayer = is_v4 or is_v8 or is_v9;
    net.dual_head = is_dual;
    net.bipolar_head = bipolar_head_vb and !posskip_head_vb;
    net.posskip_head = posskip_head_vb;
    net.rounded_pairwise = false;
    net.tail_flushed = 0;
    net.l2_size = l2_size;
    net.l3_size = l3_size;
    net.threats = is_v5 or is_v6 or is_v7 or is_v8 or is_v9;
    net.full_threats = is_v9;
    net.threat_inputs = threat_inputs;
    net.psqtw = &.{};
    net.psqtw16 = &.{};
    net.psqtb = &.{};
    net.psqt_buckets = psqt_buckets_hdr;
    net.psqt_q = PSQT_Q;
    net.threat_psqt_shared = threat_psqt_shared;
    net.pawn_psqt_bucketed = false;
    net.threat_w8 = &.{};
    net.pawn_inputs = pawn_inputs;
    net.pawn_w8 = &.{};
    net.l1_weights = &.{};
    net.l2_weights_t = &.{};
    net.l2_weights_ord = &.{};
    net.l1_bias = &.{};
    net.l2_weights = &.{};
    net.l2_bias = &.{};
    net.l3_weights = &.{};
    net.l3_bias = &.{};
    net.weight_methods = .{};
    net.shared_blob = null;

    const feat_rows = inputs + threat_inputs; // == inputs for non-threat nets (threat_inputs = 0)
    // v6+ keeps threat rows in the separate i8 block, so feature_weights holds HalfKA only.
    const fw_rows = if (is_v6 or is_v7 or is_v8 or is_v9) inputs else feat_rows;
    net.feature_weights = try allocWeights(i16, allocator, fw_rows * h, &net.weight_methods.feature_weights);
    errdefer freeWeights(i16, allocator, net.feature_weights, net.weight_methods.feature_weights);
    net.feature_bias = try allocator.alloc(i16, h);
    errdefer allocator.free(net.feature_bias);

    if (is_v4) {
        // [l0w i16][l0b i16] then per-bucket: [l1w i8][l1b f32][l2w f32][l2b f32][l3w f32][l3b f32]
        const body = (inputs * h + h) * @sizeOf(i16) + (buckets * l2_size * h) * @sizeOf(i8) +
            (buckets * (l2_size + l3_size * l2_size + l3_size + l3_size + 1)) * @sizeOf(f32);
        if (bytes.len < header + body) return error.TruncatedFile;

        net.output_weights = try allocWeights(i16, allocator, 0, &net.weight_methods.output_weights);
        errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
        net.output_biases = try allocator.alloc(i16, 0);
        errdefer allocator.free(net.output_biases);

        for (net.feature_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.feature_bias) |*w| w.* = readI16(bytes, &idx);

        net.l1_weights = try allocWeights(i8, allocator, buckets * l2_size * h, &net.weight_methods.l1_weights);
        errdefer freeWeights(i8, allocator, net.l1_weights, net.weight_methods.l1_weights);
        net.l1_bias = try allocator.alloc(f32, buckets * l2_size);
        errdefer allocator.free(net.l1_bias);
        net.l2_weights = try allocator.alloc(f32, buckets * l3_size * l2_size);
        errdefer allocator.free(net.l2_weights);
        net.l2_bias = try allocator.alloc(f32, buckets * l3_size);
        errdefer allocator.free(net.l2_bias);
        net.l3_weights = try allocator.alloc(f32, buckets * l3_size);
        errdefer allocator.free(net.l3_weights);
        net.l3_bias = try allocator.alloc(f32, buckets);
        errdefer allocator.free(net.l3_bias);

        // bullet save order is bucket-major: each bucket's l1w,l1b,l2w,l2b,l3w,l3b
        // contiguous? NO -- bullet writes each weight tensor whole (all buckets), so
        // the blob is [l1w all][l1b all][l2w all][l2b all][l3w all][l3b all], each
        // tensor bucket-major internally. Read each tensor in full.
        for (net.l1_weights) |*w| w.* = readI8(bytes, &idx); // raw i8 (scale qb)
        for (net.l1_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l2_weights) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l2_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l3_weights) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l3_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        if (!layerstackScoreFits(net)) return error.UnsupportedShape;
        return net;
    }

    if (is_v8 or is_v9) {
        // ZQB8/ZQB9/ZQBA: [l0w][l0b][l1w][l1b][l2w][l2b][l3w][l3b][threat_w8][psqtw(hk+th)][psqtb(1)][pawn_w8][psqtw(pawn)]
        // ZQBB:           [l0w][l0b][l1w][l1b][l2w(l3 x 2*l2)][l2b][l3w(2*l3+l2)][l3b][threat_w8][pawn_w8][psqtw((hk+th+pawn)*pb)][psqtb(pb)]
        // ZQBB hybrid:    same header with hdr[11]=0x100|8 (or 0x308 for SCReLU head), tail is [psqt_hk(inputs*8)][psqt_tp(th+pawn)][psqtb(8)]
        const pb: usize = if (is_vb) psqt_buckets_hdr else 1;
        const l2_in: usize = if (is_dual) 2 * l2_size else l2_size;
        const l3_in: usize = if (posskip_head_vb) l3_size + l2_size else if (is_dual) 2 * l3_size + l2_size else l3_size;
        const i16_count = inputs * h + h;
        const layer_bytes = buckets * (l2_size * h) + buckets * (l2_size + l3_size * l2_in + l3_size + l3_in + 1) * @sizeOf(f32);
        const psqt_rows = feat_rows + pawn_inputs;
        const psqt_f32_count: usize = if (threat_psqt_shared)
            inputs * pb + (threat_inputs + pawn_inputs) + pb
        else
            psqt_rows * pb + pb;
        const total_body = i16_count * @sizeOf(i16) + layer_bytes + (threat_inputs + pawn_inputs) * h + psqt_f32_count * @sizeOf(f32);
        if (bytes.len < header + total_body) return error.TruncatedFile;
        net.output_weights = try allocWeights(i16, allocator, 0, &net.weight_methods.output_weights);
        errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
        net.output_biases = try allocator.alloc(i16, 0);
        errdefer allocator.free(net.output_biases);
        net.l1_weights = try allocWeights(i8, allocator, buckets * l2_size * h, &net.weight_methods.l1_weights);
        errdefer freeWeights(i8, allocator, net.l1_weights, net.weight_methods.l1_weights);
        net.l1_bias = try allocator.alloc(f32, buckets * l2_size);
        errdefer allocator.free(net.l1_bias);
        net.l2_weights = try allocator.alloc(f32, buckets * l3_size * l2_in);
        errdefer allocator.free(net.l2_weights);
        net.l2_bias = try allocator.alloc(f32, buckets * l3_size);
        errdefer allocator.free(net.l2_bias);
        net.l3_weights = try allocator.alloc(f32, buckets * l3_in);
        errdefer allocator.free(net.l3_weights);
        net.l3_bias = try allocator.alloc(f32, buckets);
        errdefer allocator.free(net.l3_bias);
        // Threat rows are plain hidden-byte rows; their PSQT weights stay in
        // psqtw (a 240 KB table the emission walk prefetches from, see
        // FullThreatState.RowSink.emit). A one-line header holding the weight in
        // front of every row cost 1/17 of the threat-row lines read per node.
        net.threat_w8 = try allocWeights(i8, allocator, threat_inputs * h, &net.weight_methods.threat_w8);
        errdefer freeWeights(i8, allocator, net.threat_w8, net.weight_methods.threat_w8);
        net.pawn_w8 = try allocWeights(i8, allocator, pawn_inputs * h, &net.weight_methods.pawn_w8);
        errdefer freeWeights(i8, allocator, net.pawn_w8, net.weight_methods.pawn_w8);
        net.psqtb = try allocator.alloc(i64, pb);
        errdefer allocator.free(net.psqtb);
        errdefer allocator.free(net.psqtw);
        errdefer allocator.free(net.psqtw16);
        for (net.feature_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.feature_bias) |*w| w.* = readI16(bytes, &idx);
        for (net.l1_weights) |*w| w.* = readI8(bytes, &idx);
        for (net.l1_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l2_weights) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l2_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l3_weights) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.l3_bias) |*w| w.* = try readTailF32(bytes, &idx, &net.tail_flushed);
        for (net.threat_w8) |*w| w.* = readI8(bytes, &idx);
        if (is_vb) {
            for (net.pawn_w8) |*w| w.* = readI8(bytes, &idx);
            if (threat_psqt_shared) {
                const hk_count = inputs * pb;
                const tp_count = threat_inputs + pawn_inputs;
                var scan_idx = idx;
                var max_abs: f32 = 0.0;
                for (0..hk_count) |_| {
                    const v = try readFiniteF32(bytes, &scan_idx);
                    max_abs = @max(max_abs, @abs(v));
                }
                const q16: u6 = if (max_abs <= 7.5) 12 else if (max_abs <= 15.5) 11 else return error.UnsupportedShape;
                net.psqt_q = q16;
                net.psqtw16 = try allocator.alignedAlloc(i16, .@"64", hk_count + MAX_BUCKETS);
                @memset(net.psqtw16[hk_count..], 0);
                for (net.psqtw16[0..hk_count]) |*w| w.* = quantPsqtI16(try readFiniteF32(bytes, &idx), q16);
                net.psqtw = try allocator.alloc(i32, tp_count + MAX_BUCKETS);
                @memset(net.psqtw[tp_count..], 0);
                for (net.psqtw[0..tp_count]) |*w| w.* = try readPsqtQ20(bytes, &idx);
                for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
            } else {
                var q16: u6 = 0;
                if (pb == 8) {
                    var scan_idx = idx;
                    var max_abs: f32 = 0.0;
                    for (0..psqt_rows * pb + pb) |_| {
                        const v = try readFiniteF32(bytes, &scan_idx);
                        max_abs = @max(max_abs, @abs(v));
                    }
                    if (max_abs <= 7.5) {
                        q16 = 12;
                    } else if (max_abs <= 15.5) {
                        q16 = 11;
                    }
                }
                if (q16 != 0) {
                    net.psqt_q = q16;
                    net.psqtw16 = try allocator.alignedAlloc(i16, .@"64", psqt_rows * pb + MAX_BUCKETS);
                    @memset(net.psqtw16[psqt_rows * pb ..], 0);
                    for (net.psqtw16[0 .. psqt_rows * pb]) |*w| w.* = quantPsqtI16(try readFiniteF32(bytes, &idx), q16);
                    for (net.psqtb) |*b| b.* = quantPsqtI64(try readFiniteF32(bytes, &idx), q16);
                } else {
                    net.psqtw = try allocator.alloc(i32, psqt_rows * pb + MAX_BUCKETS);
                    @memset(net.psqtw[psqt_rows * pb ..], 0); // fixed-width vector-load pad
                    for (net.psqtw[0 .. psqt_rows * pb]) |*w| w.* = try readPsqtQ20(bytes, &idx);
                    for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
                }
            }
        } else {
            net.psqtw = try allocator.alloc(i32, psqt_rows * pb + MAX_BUCKETS);
            @memset(net.psqtw[psqt_rows * pb ..], 0); // fixed-width vector-load pad
            for (net.psqtw[0..feat_rows]) |*w| w.* = try readPsqtQ20(bytes, &idx);
            for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
            for (net.pawn_w8) |*w| w.* = readI8(bytes, &idx);
            for (net.psqtw[feat_rows..psqt_rows]) |*w| w.* = try readPsqtQ20(bytes, &idx);
        }
        if (!pawnDeadRowsZero(net)) return error.UnsupportedShape;
        const active_rows = MAX_ACTIVE_PSQT_ROWS + @as(f64, @floatFromInt(if (pawn_inputs != 0) pawnpairs_mod.MAX_ACTIVE else 0));
        if (!layerstackScoreFits(net) or !psqtScoreFitsActive(net, psqt_rows * pb, active_rows)) return error.UnsupportedShape;
        // Transposed l2 per bucket: l2_weights_t[b][k*l3n + k3] = l2_weights[b][k3*l2_in + k].
        net.l2_weights_t = try allocWeights(f32, allocator, buckets * l3_size * l2_in, &net.weight_methods.l2_weights_t);
        errdefer freeWeights(f32, allocator, net.l2_weights_t, net.weight_methods.l2_weights_t);
        for (0..buckets) |b| {
            const src = net.l2_weights[b * l3_size * l2_in ..];
            const dst = net.l2_weights_t[b * l3_size * l2_in ..];
            for (0..l2_in) |k| {
                for (0..l3_size) |k3| dst[k * l3_size + k3] = src[k3 * l2_in + k];
            }
        }
        if (is_dual) initDual16RowCompaction(net, allocator);
        return net;
    }

    if (is_v7) {
        // [l0w inputs*h i16][l0b h i16][l1w B*2h i16][l1b B i16][threat_w8 threat_inputs*h i8]
        // [psqtw feat_rows*B f32, feature-major (feat*B + b)][psqtb B f32] — ZQB6 with the
        // PSQT head bucketed alongside the readout (per-bucket seeded anchor).
        net.psqt_buckets = buckets;
        const pb = buckets;
        const i16_count = inputs * h + h + buckets * 2 * h + buckets;
        const f32_count = feat_rows * pb + pb;
        if (bytes.len < header + i16_count * @sizeOf(i16) + threat_inputs * h + f32_count * @sizeOf(f32)) return error.TruncatedFile;
        net.output_weights = try allocWeights(i16, allocator, buckets * 2 * h, &net.weight_methods.output_weights);
        errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
        net.output_biases = try allocator.alloc(i16, buckets);
        errdefer allocator.free(net.output_biases);
        net.threat_w8 = try allocWeights(i8, allocator, threat_inputs * h, &net.weight_methods.threat_w8);
        errdefer freeWeights(i8, allocator, net.threat_w8, net.weight_methods.threat_w8);
        net.psqtw = try allocator.alloc(i32, feat_rows * pb + MAX_BUCKETS);
        errdefer allocator.free(net.psqtw);
        @memset(net.psqtw[feat_rows * pb ..], 0); // fixed-width vector-load pad
        net.psqtb = try allocator.alloc(i64, pb);
        errdefer allocator.free(net.psqtb);
        for (net.feature_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.feature_bias) |*w| w.* = readI16(bytes, &idx);
        for (net.output_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.output_biases) |*w| w.* = readI16(bytes, &idx);
        for (net.threat_w8) |*w| w.* = readI8(bytes, &idx);
        for (net.psqtw[0 .. feat_rows * pb]) |*w| w.* = try readPsqtQ20(bytes, &idx);
        for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
        if (!evalI32Safe(h, qa, net.output_weights) or !readoutScoreFits(net) or !psqtScoreFits(net, feat_rows * pb)) return error.UnsupportedShape;
        return net;
    }

    if (is_v6) {
        // [l0w inputs*h i16][l0b h i16][l1w 2h i16][l1b 1 i16][threat_w8 threat_inputs*h i8]
        // [psqtw feat_rows f32][psqtb 1 f32] — ZQB5 with the threat rows split out as i8.
        const i16_count = inputs * h + h + buckets * 2 * h + buckets;
        const f32_count = feat_rows + 1;
        if (bytes.len < header + i16_count * @sizeOf(i16) + threat_inputs * h + f32_count * @sizeOf(f32)) return error.TruncatedFile;
        net.output_weights = try allocWeights(i16, allocator, buckets * 2 * h, &net.weight_methods.output_weights);
        errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
        net.output_biases = try allocator.alloc(i16, buckets);
        errdefer allocator.free(net.output_biases);
        net.threat_w8 = try allocWeights(i8, allocator, threat_inputs * h, &net.weight_methods.threat_w8);
        errdefer freeWeights(i8, allocator, net.threat_w8, net.weight_methods.threat_w8);
        net.psqtw = try allocator.alloc(i32, feat_rows * net.psqt_buckets + MAX_BUCKETS);
        errdefer allocator.free(net.psqtw);
        @memset(net.psqtw[feat_rows * net.psqt_buckets ..], 0); // fixed-width vector-load pad
        net.psqtb = try allocator.alloc(i64, net.psqt_buckets);
        errdefer allocator.free(net.psqtb);
        for (net.feature_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.feature_bias) |*w| w.* = readI16(bytes, &idx);
        for (net.output_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.output_biases) |*w| w.* = readI16(bytes, &idx);
        for (net.threat_w8) |*w| w.* = readI8(bytes, &idx);
        for (net.psqtw[0 .. feat_rows * net.psqt_buckets]) |*w| w.* = try readPsqtQ20(bytes, &idx);
        for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
        if (!evalI32Safe(h, qa, net.output_weights) or !readoutScoreFits(net) or !psqtScoreFits(net, feat_rows * net.psqt_buckets)) return error.UnsupportedShape;
        return net;
    }

    if (is_v5) {
        // [l0w feat_rows*h i16][l0b h i16][l1w 2h i16][l1b 1 i16][psqtw feat_rows f32][psqtb 1 f32]
        const i16_count = feat_rows * h + h + buckets * 2 * h + buckets;
        const f32_count = feat_rows + 1; // psqtw[feat_rows] + psqtb
        if (bytes.len < header + i16_count * @sizeOf(i16) + f32_count * @sizeOf(f32)) return error.TruncatedFile;
        net.output_weights = try allocWeights(i16, allocator, buckets * 2 * h, &net.weight_methods.output_weights);
        errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
        net.output_biases = try allocator.alloc(i16, buckets);
        errdefer allocator.free(net.output_biases);
        net.psqtw = try allocator.alloc(i32, feat_rows * net.psqt_buckets + MAX_BUCKETS);
        errdefer allocator.free(net.psqtw);
        @memset(net.psqtw[feat_rows * net.psqt_buckets ..], 0); // fixed-width vector-load pad
        net.psqtb = try allocator.alloc(i64, net.psqt_buckets);
        errdefer allocator.free(net.psqtb);
        for (net.feature_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.feature_bias) |*w| w.* = readI16(bytes, &idx);
        for (net.output_weights) |*w| w.* = readI16(bytes, &idx);
        for (net.output_biases) |*w| w.* = readI16(bytes, &idx);
        for (net.psqtw[0 .. feat_rows * net.psqt_buckets]) |*w| w.* = try readPsqtQ20(bytes, &idx);
        for (net.psqtb) |*b| b.* = try readPsqtQ20(bytes, &idx);
        if (!evalI32Safe(h, qa, net.output_weights) or !readoutScoreFits(net) or !psqtScoreFits(net, feat_rows * net.psqt_buckets)) return error.UnsupportedShape;
        return net;
    }

    const weights_i16 = inputs * h + h + buckets * 2 * h + buckets;
    if (bytes.len < header + weights_i16 * @sizeOf(i16)) return error.TruncatedFile;
    net.output_weights = try allocWeights(i16, allocator, buckets * 2 * h, &net.weight_methods.output_weights);
    errdefer freeWeights(i16, allocator, net.output_weights, net.weight_methods.output_weights);
    net.output_biases = try allocator.alloc(i16, buckets);
    errdefer allocator.free(net.output_biases);

    for (net.feature_weights) |*w| w.* = readI16(bytes, &idx);
    for (net.feature_bias) |*w| w.* = readI16(bytes, &idx);
    for (net.output_weights) |*w| w.* = readI16(bytes, &idx);
    for (net.output_biases) |*w| w.* = readI16(bytes, &idx);
    // `screluDotPair` accumulates per-lane products in i32; reject any net whose output
    // weights are large enough that the sum could overflow (would need |ow| > ~258).
    if (!evalI32Safe(h, qa, net.output_weights) or !readoutScoreFits(net)) return error.UnsupportedShape;
    return net;
}

/// The engine's default net, embedded so the binary works out-of-the-box with no
/// external EvalFile (bullet-trained pure NNUE on Stockfish T80 self-play data).
pub const default_net_bytes = @embedFile("default_net.zqb");

pub fn loadDefault(allocator: std.mem.Allocator) !*Net {
    return loadFromBytes(allocator, default_net_bytes);
}

inline fn screlu(x: i32, qa: i32) i64 {
    const y: i64 = std.math.clamp(x, 0, qa);
    return y * y;
}

/// Per-perspective king bucket + horizontal-mirror flip, derived from that
/// perspective's own king square. Kept compact (`u8` + `u6` = 2 bytes) so it
/// passes and compares in scalar registers instead of spilling to 16-byte XMM
/// stack slots with failed store-to-load forwarding in `advanceMoveImpl`.
const PerspCtx = struct { bucket: u8, flip: u6 };

/// Add/remove one piece's feature row in a raw i16 accumulator for `persp`'s
/// bucket/flip. The shared core of `editP` (per-ply acc) and `finnyRefresh` (cache
/// acc). i16 SIMD via VEC16; bit-exact integer math.
/// HalfKA feature index in `persp`'s bucket/flip frame: the shared index core of
/// editAcc / featureRow AND the PSQT lookup. INPUTS*bucket + (own?0:384) + 64*pt + (relsq^flip).
inline fn halfkaIndex(comptime persp: types.Color, ctx: PerspCtx, color: types.Color, pt: piece.PieceType, sidx: u6) usize {
    const ptn: usize = @intFromEnum(pt);
    const base: usize = if (color == persp) 0 else 384;
    const relsq: u6 = if (persp == .white) sidx else sidx ^ 56;
    return INPUTS * @as(usize, ctx.bucket) + base + 64 * ptn + @as(usize, relsq ^ ctx.flip);
}

noinline fn applyHalfkaOutliersOverflowCold(
    dst: [*]i16,
    ovf_base: [*]const u32,
    ovf_desc: u32,
    comptime add: bool,
) void {
    @branchHint(.cold);
    const clean: u32 = ovf_desc & ~HALFKA_HI_FLAG;
    const start: usize = clean >> 10;
    const len: usize = clean & 0x3FF;
    for (0..len) |i| {
        const p = ovf_base[start + i];
        const col: usize = p & 0xFFFF;
        const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
        if (add) dst[col] +%= rem else dst[col] -%= rem;
    }
}

/// Cold continuation for rows with >7 HalfKA outliers (`tail[15] != 0`):
/// applies inline slots `7..14` plus any `ovf_base` overflow entries.
noinline fn applyHalfkaOutliersHiAndOvfCold(
    dst: [*]i16,
    tail: [*]const u32,
    desc: u32,
    ovf_base: [*]const u32,
    comptime add: bool,
) void {
    @branchHint(.cold);
    inline for (HALFKA_FAST_SLOTS..HALFKA_INLINE_OUTLIERS) |s| {
        const p = tail[s];
        const col: usize = p & 0xFFFF;
        const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
        if (add) dst[col] +%= rem else dst[col] -%= rem;
    }
    const ovf: u32 = desc & ~HALFKA_HI_FLAG;
    if (ovf != 0) {
        const start: usize = ovf >> 10;
        const len: usize = ovf & 0x3FF;
        for (0..len) |i| {
            const p = ovf_base[start + i];
            const col: usize = p & 0xFFFF;
            const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
            if (add) dst[col] +%= rem else dst[col] -%= rem;
        }
    }
}

/// 2-tier HalfKA outlier epilogue for non-pawn rows (90.6%+ have <=7 outliers):
/// 7 straight-line branchless RMWs + one `tail[15] != 0` guard to the cold
/// slots `7..14` + overflow helper. 100% bit-exact with i16 `feature_weights`.
inline fn applyHalfkaOutliersFast7(
    dst: [*]i16,
    row: [*]const i8,
    h: usize,
    ovf_base: [*]const u32,
    comptime add: bool,
) void {
    const tail: [*]const u32 = @ptrCast(@alignCast(row + h));
    inline for (0..HALFKA_FAST_SLOTS) |s| {
        const p = tail[s];
        const col: usize = p & 0xFFFF;
        const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
        if (add) dst[col] +%= rem else dst[col] -%= rem;
    }
    const desc = tail[HALFKA_INLINE_OUTLIERS];
    if (desc != 0) {
        @branchHint(.cold);
        applyHalfkaOutliersHiAndOvfCold(dst, tail, desc, ovf_base, add);
    }
}

/// Unconditional 15-slot HalfKA outlier epilogue for pawn rows (high outlier
/// density, zero branch mispredicts on 8..15) + masked overflow check.
inline fn applyHalfkaOutliersAll15(
    dst: [*]i16,
    row: [*]const i8,
    h: usize,
    ovf_base: [*]const u32,
    comptime add: bool,
) void {
    const tail: [*]const u32 = @ptrCast(@alignCast(row + h));
    inline for (0..HALFKA_INLINE_OUTLIERS) |s| {
        const p = tail[s];
        const col: usize = p & 0xFFFF;
        const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
        if (add) dst[col] +%= rem else dst[col] -%= rem;
    }
    const ovf = tail[HALFKA_INLINE_OUTLIERS] & ~HALFKA_HI_FLAG;
    if (ovf != 0) {
        @branchHint(.cold);
        applyHalfkaOutliersOverflowCold(dst, ovf_base, ovf, add);
    }
}

/// Out-of-line HalfKA outlier tail helper for `editAcc` and non-split paths.
inline fn applyHalfkaOutliersTail(
    dst: [*]i16,
    row: [*]const i8,
    h: usize,
    ovf_base: [*]const u32,
    comptime add: bool,
) void {
    const Impl = struct {
        noinline fn run(d: [*]i16, r: [*]const i8, hh: usize, ovf: [*]const u32) align(64) callconv(kernel_cc) void {
            applyHalfkaOutliersFast7(d, r, hh, ovf, add);
        }
    };
    Impl.run(dst, row, h, ovf_base);
}

noinline fn applyHalfkaOutliersPairHiAndOvfCold(
    a: [*]i16,
    comptime add_a: bool,
    b: [*]i16,
    comptime add_b: bool,
    tail: [*]const u32,
    desc: u32,
    ovf_base: [*]const u32,
) void {
    @branchHint(.cold);
    inline for (HALFKA_FAST_SLOTS..HALFKA_INLINE_OUTLIERS) |s| {
        const p = tail[s];
        const col: usize = p & 0xFFFF;
        const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
        if (add_a) a[col] +%= rem else a[col] -%= rem;
        if (add_b) b[col] +%= rem else b[col] -%= rem;
    }
    const ovf: u32 = desc & ~HALFKA_HI_FLAG;
    if (ovf != 0) {
        const start: usize = ovf >> 10;
        const len: usize = ovf & 0x3FF;
        for (0..len) |i| {
            const p = ovf_base[start + i];
            const col: usize = p & 0xFFFF;
            const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
            if (add_a) a[col] +%= rem else a[col] -%= rem;
            if (add_b) b[col] +%= rem else b[col] -%= rem;
        }
    }
}

/// Apply inline HalfKA outlier remainders simultaneously to two accumulators
/// (finny cache entry + child half in crossFlush / tflip). Uses the 2-tier
/// bit-31 `tail[15]` fast path (14 RMWs instead of 30 on ~88% of diff rows).
inline fn applyHalfkaOutliersPairTail(
    a: [*]i16,
    comptime add_a: bool,
    b: [*]i16,
    comptime add_b: bool,
    row: [*]const i8,
    h: usize,
    ovf_base: [*]const u32,
) void {
    const Impl = struct {
        noinline fn run(aa: [*]i16, bb: [*]i16, r: [*]const i8, hh: usize, ovf: [*]const u32) callconv(kernel_cc) void {
            const tail: [*]const u32 = @ptrCast(@alignCast(r + hh));
            inline for (0..HALFKA_FAST_SLOTS) |s| {
                const p = tail[s];
                const col: usize = p & 0xFFFF;
                const rem: i16 = @bitCast(@as(u16, @truncate(p >> 16)));
                if (add_a) aa[col] +%= rem else aa[col] -%= rem;
                if (add_b) bb[col] +%= rem else bb[col] -%= rem;
            }
            const desc = tail[HALFKA_INLINE_OUTLIERS];
            if (desc != 0) {
                @branchHint(.cold);
                applyHalfkaOutliersPairHiAndOvfCold(aa, add_a, bb, add_b, tail, desc, ovf);
            }
        }
    };
    Impl.run(a, b, row, h, ovf_base);
}

inline fn editAcc(acc: *[MAX_HIDDEN]i16, net: *const Net, comptime persp: types.Color, ctx: PerspCtx, color: types.Color, pt: piece.PieceType, sidx: u6, comptime add: bool) void {
    const h = net.hidden;
    const feat = halfkaIndex(persp, ctx, color, pt, sidx);
    if (net.feature_weights_i8.len != 0) {
        const row = net.feature_weights_i8.ptr + feat * net.halfka_row_stride;
        const w8 = row[0..h];
        var i: usize = 0;
        while (i + VEC16 <= h) : (i += VEC16) {
            const wv: @Vector(VEC16, i16) = @as(@Vector(VEC16, i8), w8[i..][0..VEC16].*);
            var av: @Vector(VEC16, i16) = acc[i..][0..VEC16].*;
            av = if (add) av + wv else av - wv;
            acc[i..][0..VEC16].* = av;
        }
        while (i < h) : (i += 1) {
            if (add) acc[i] += @as(i16, w8[i]) else acc[i] -= @as(i16, w8[i]);
        }
        applyHalfkaOutliersTail(acc, row, h, net.halfka_out_packed.ptr, add);
        return;
    }
    const w = net.feature_weights[feat * h ..][0..h];
    var i: usize = 0;
    while (i + VEC16 <= h) : (i += VEC16) {
        const wv: @Vector(VEC16, i16) = w[i..][0..VEC16].*;
        var av: @Vector(VEC16, i16) = acc[i..][0..VEC16].*;
        // Deliberately NON-wrapping (vs the fused kernels' +%/-%): this is the
        // canonical-order reference path, so a Debug-build overflow trap here means
        // the NET violates the i16-safe assumption — a signal, not a bug. The fused
        // kernels reorder partial sums and must wrap to avoid spurious traps.
        av = if (add) av + wv else av - wv;
        acc[i..][0..VEC16].* = av;
    }
    while (i < h) : (i += 1) {
        if (add) acc[i] += w[i] else acc[i] -= w[i];
    }
}

/// Weight row for one feature in `persp`'s bucket/flip frame — the index core of
/// `editAcc`, factored out so the fused per-move update can gather row pointers up
/// front and apply every delta in a single accumulator pass.
inline fn featureRow(net: *const Net, comptime persp: types.Color, ctx: PerspCtx, color: types.Color, pt: piece.PieceType, sidx: u6) []const i16 {
    const h = net.hidden;
    const feat = halfkaIndex(persp, ctx, color, pt, sidx);
    return net.feature_weights[feat * h ..][0..h];
}

/// One piece feature change for a move. The SAME (color,pt,sq,add) list drives both
/// perspectives; each maps it to its own weight row via `featureRow`.
pub const Change = struct { color: types.Color, pt: piece.PieceType, sq: u6, add: bool };

/// Most piece feature changes one move can produce (castle: 2 king + 2 rook).
pub const MAX_MOVE_CHANGES: usize = 4;

/// Decode a move's piece feature changes ONCE from the move flag + make/unmake
/// state — the single source of truth for "which squares/pieces changed" shared
/// by the HalfKA per-ply update (applyMoveColor) and the v6 full-threat delta
/// (FullThreatState.advanceMove, via squareChangesFrom). Up to 4 (castle).
///
/// perf-r5: writes the list THROUGH `out` and returns the count, instead of
/// returning a by-value `{[4]Change, n}` struct. The old shape forced the
/// caller to copy the array out of the returned aggregate (`const changes =
/// g.changes`), and that 16-byte copy read back the four 4-byte element stores
/// the decode had just issued — a store-to-load-forwarding stall on every
/// materialized move, in BOTH consumers. Writing in place leaves only
/// element-width stores feeding element-width loads, which forward cleanly.
inline fn gatherChangesInto(comptime mc: types.Color, mv: move_mod.Move, state: *const make_unmake.StateInfo, out: *[MAX_MOVE_CHANGES]Change) usize {
    const mpt = state.moved_piece.pieceType();
    const from = @intFromEnum(mv.from);
    const to = @intFromEnum(mv.to);
    var g = struct { changes: *[MAX_MOVE_CHANGES]Change, n: usize }{ .changes = out, .n = 0 };
    switch (mv.flag) {
        .quiet, .double_push => {
            g.changes[0] = .{ .color = mc, .pt = mpt, .sq = from, .add = false };
            g.changes[1] = .{ .color = mc, .pt = mpt, .sq = to, .add = true };
            g.n = 2;
        },
        .capture => {
            const cap = state.captured_piece;
            g.changes[0] = .{ .color = cap.color().?, .pt = cap.pieceType(), .sq = to, .add = false };
            g.changes[1] = .{ .color = mc, .pt = mpt, .sq = from, .add = false };
            g.changes[2] = .{ .color = mc, .pt = mpt, .sq = to, .add = true };
            g.n = 3;
        },
        .en_passant => {
            const cap = state.captured_piece;
            const cap_sq = @intFromEnum(enPassantCapturedSquare(mc, mv.to));
            g.changes[0] = .{ .color = cap.color().?, .pt = cap.pieceType(), .sq = cap_sq, .add = false };
            g.changes[1] = .{ .color = mc, .pt = mpt, .sq = from, .add = false };
            g.changes[2] = .{ .color = mc, .pt = mpt, .sq = to, .add = true };
            g.n = 3;
        },
        .castle => {
            const rook = castleRookSquares(mc, mv.to);
            g.changes[0] = .{ .color = mc, .pt = .king, .sq = from, .add = false };
            g.changes[1] = .{ .color = mc, .pt = .king, .sq = to, .add = true };
            g.changes[2] = .{ .color = mc, .pt = .rook, .sq = rook.from, .add = false };
            g.changes[3] = .{ .color = mc, .pt = .rook, .sq = rook.to, .add = true };
            g.n = 4;
        },
        .promo_knight, .promo_bishop, .promo_rook, .promo_queen => {
            g.changes[0] = .{ .color = mc, .pt = .pawn, .sq = from, .add = false };
            g.changes[1] = .{ .color = mc, .pt = mv.promotionPieceType().?, .sq = to, .add = true };
            g.n = 2;
        },
        .promo_knight_capture, .promo_bishop_capture, .promo_rook_capture, .promo_queen_capture => {
            const cap = state.captured_piece;
            g.changes[0] = .{ .color = cap.color().?, .pt = cap.pieceType(), .sq = to, .add = false };
            g.changes[1] = .{ .color = mc, .pt = .pawn, .sq = from, .add = false };
            g.changes[2] = .{ .color = mc, .pt = mv.promotionPieceType().?, .sq = to, .add = true };
            g.n = 3;
        },
    }
    return g.n;
}

/// Runtime-mover-colour wrapper over the comptime-specialised decode: the single
/// decode a materialization performs, whose result feeds BOTH the HalfKA
/// accumulator update and the v6 full-threat delta (they used to decode the same
/// move twice, once each).
pub inline fn decodeMoveChanges(mv: move_mod.Move, state: *const make_unmake.StateInfo, out: *[MAX_MOVE_CHANGES]Change) usize {
    // Quiet moves, double pushes and plain captures (nearly every materialized
    // move) skip the colour dispatch and the flag jump table, which together
    // mispredicted at 25-50% (IBS, Zen 3): the list is written with one
    // capture-dependent index instead. The entries and their order are those of
    // gatherChangesInto: [captured on `to`,] mover off `from`, mover onto `to`.
    const flag = @intFromEnum(mv.flag);
    comptime std.debug.assert(@intFromEnum(move_mod.MoveFlag.quiet) == 0 and
        @intFromEnum(move_mod.MoveFlag.capture) == 1 and @intFromEnum(move_mod.MoveFlag.double_push) == 2);
    if (flag <= @intFromEnum(move_mod.MoveFlag.double_push)) {
        const moved = state.moved_piece;
        const mc: types.Color = @enumFromInt(@intFromBool(@intFromEnum(moved) >= 6));
        const mpt = moved.pieceType();
        const captured = state.captured_piece;
        const is_capture: usize = @intFromBool(flag == @intFromEnum(move_mod.MoveFlag.capture));
        // Written for every flag; a quiet move overwrites it with the next entry.
        out[0] = .{ .color = @enumFromInt(@intFromBool(@intFromEnum(captured) >= 6)), .pt = captured.pieceType(), .sq = @intFromEnum(mv.to), .add = false };
        out[is_capture] = .{ .color = mc, .pt = mpt, .sq = @intFromEnum(mv.from), .add = false };
        out[is_capture + 1] = .{ .color = mc, .pt = mpt, .sq = @intFromEnum(mv.to), .add = true };
        return 2 + is_capture;
    }
    return switch (state.moved_piece.color().?) {
        .white => gatherChangesInto(.white, mv, state, out),
        .black => gatherChangesInto(.black, mv, state, out),
    };
}

/// Merge a move's (color,pt,sq,add) feature-change list into per-square
/// old/new occupant records — the input fullthreats.emitMoveDelta wants.
/// Same decode as the HalfKA path (gatherChanges), never a mailbox re-diff.
fn squareChangesFrom(changes: []const Change, out: *[4]fullthreats_mod.SquareChange) usize {
    var n: usize = 0;
    for (changes) |c| {
        const p = piece.Piece.make(c.color, c.pt);
        var slot: usize = n;
        for (0..n) |i| {
            if (out[i].sq == c.sq) slot = i;
        }
        if (slot == n) {
            out[n] = .{ .sq = c.sq, .old = .none, .new = .none };
            n += 1;
        }
        if (c.add) out[slot].new = p else out[slot].old = p;
    }
    return n;
}

/// COMPTIME-unrolled fused accumulator update: child = par + Σ add_rows[0..na] −
/// Σ sub_rows[0..ns] in ONE pass. na/ns are comptime so the inner delta loops fully
/// unroll (no per-chunk branch overhead — the whole point vs a runtime-bounded loop).
/// Wrapping i16 ops; the final accumulator is i16-safe so this equals the checked
/// sequential sum, bit-for-bit.
inline fn fusedRows(child: *[MAX_HIDDEN]i16, par: *const [MAX_HIDDEN]i16, h: usize, comptime na: usize, add_rows: [4][]const i16, comptime ns: usize, sub_rows: [4][]const i16) void {
    var i: usize = 0;
    // Super-chunks of FUSED_U vectors (as fusedRowsDual): one loop-overhead set per
    // FUSED_U*VEC16 lanes and FUSED_U independent add chains. Same per-lane add
    // order, wrapping ops -> bit-exact with the per-vector loop below.
    while (i + FUSED_U * VEC16 <= h) : (i += FUSED_U * VEC16) {
        var av: [FUSED_U]@Vector(VEC16, i16) = undefined;
        inline for (0..FUSED_U) |u| av[u] = par[i + u * VEC16 ..][0..VEC16].*;
        inline for (0..na) |k| {
            inline for (0..FUSED_U) |u| av[u] +%= @as(@Vector(VEC16, i16), add_rows[k][i + u * VEC16 ..][0..VEC16].*);
        }
        inline for (0..ns) |k| {
            inline for (0..FUSED_U) |u| av[u] -%= @as(@Vector(VEC16, i16), sub_rows[k][i + u * VEC16 ..][0..VEC16].*);
        }
        inline for (0..FUSED_U) |u| child[i + u * VEC16 ..][0..VEC16].* = av[u];
    }
    while (i + VEC16 <= h) : (i += VEC16) {
        var av: @Vector(VEC16, i16) = par[i..][0..VEC16].*;
        inline for (0..na) |k| {
            const wv: @Vector(VEC16, i16) = add_rows[k][i..][0..VEC16].*;
            av = av +% wv;
        }
        inline for (0..ns) |k| {
            const wv: @Vector(VEC16, i16) = sub_rows[k][i..][0..VEC16].*;
            av = av -% wv;
        }
        child[i..][0..VEC16].* = av;
    }
    while (i < h) : (i += 1) {
        var v: i16 = par[i];
        inline for (0..na) |k| v +%= add_rows[k][i];
        inline for (0..ns) |k| v -%= sub_rows[k][i];
        child[i] = v;
    }
}

/// Super-chunk width for the fused updates (fusedRows and fusedRowsDual): how
/// many VEC16 accumulator vectors stay live across the row loop. At
/// h=1024/VEC16=32 an 8-wide chunk is exactly 4 super-chunks per half. Two halves x U vectors must fit the register
/// file (2*4 = 8 zmm of 32 on AVX-512, leaving room for the row operands).
const FUSED_U: usize = 8;

/// BOTH perspectives' fused updates in ONE loop: white and black are entirely
/// independent accumulator chains over the same index range, so interleaving them
/// pays the loop overhead once instead of twice and gives the scheduler 2*FUSED_U
/// independent dependency chains (the single-perspective loop ran one add chain
/// per 32-lane chunk and was overhead/latency-bound, not bandwidth-bound). Same
/// per-perspective add order, same wrapping integer ops -> bit-exact with two
/// back-to-back `fusedRows` calls.
inline fn fusedRowsDual(
    wchild: *[MAX_HIDDEN]i16,
    wpar: *const [MAX_HIDDEN]i16,
    bchild: *[MAX_HIDDEN]i16,
    bpar: *const [MAX_HIDDEN]i16,
    h: usize,
    comptime na: usize,
    w_add: [4][]const i16,
    b_add: [4][]const i16,
    comptime ns: usize,
    w_sub: [4][]const i16,
    b_sub: [4][]const i16,
) void {
    const U = FUSED_U;
    var i: usize = 0;
    while (i + U * VEC16 <= h) : (i += U * VEC16) {
        var wv: [U]@Vector(VEC16, i16) = undefined;
        var bv: [U]@Vector(VEC16, i16) = undefined;
        inline for (0..U) |u| {
            wv[u] = wpar[i + u * VEC16 ..][0..VEC16].*;
            bv[u] = bpar[i + u * VEC16 ..][0..VEC16].*;
        }
        inline for (0..na) |k| {
            inline for (0..U) |u| {
                wv[u] +%= @as(@Vector(VEC16, i16), w_add[k][i + u * VEC16 ..][0..VEC16].*);
                bv[u] +%= @as(@Vector(VEC16, i16), b_add[k][i + u * VEC16 ..][0..VEC16].*);
            }
        }
        inline for (0..ns) |k| {
            inline for (0..U) |u| {
                wv[u] -%= @as(@Vector(VEC16, i16), w_sub[k][i + u * VEC16 ..][0..VEC16].*);
                bv[u] -%= @as(@Vector(VEC16, i16), b_sub[k][i + u * VEC16 ..][0..VEC16].*);
            }
        }
        inline for (0..U) |u| {
            wchild[i + u * VEC16 ..][0..VEC16].* = wv[u];
            bchild[i + u * VEC16 ..][0..VEC16].* = bv[u];
        }
    }
    // Tails (h not a whole number of super-chunks): plain per-chunk then scalar.
    while (i + VEC16 <= h) : (i += VEC16) {
        var a: @Vector(VEC16, i16) = wpar[i..][0..VEC16].*;
        var b: @Vector(VEC16, i16) = bpar[i..][0..VEC16].*;
        inline for (0..na) |k| {
            a +%= @as(@Vector(VEC16, i16), w_add[k][i..][0..VEC16].*);
            b +%= @as(@Vector(VEC16, i16), b_add[k][i..][0..VEC16].*);
        }
        inline for (0..ns) |k| {
            a -%= @as(@Vector(VEC16, i16), w_sub[k][i..][0..VEC16].*);
            b -%= @as(@Vector(VEC16, i16), b_sub[k][i..][0..VEC16].*);
        }
        wchild[i..][0..VEC16].* = a;
        bchild[i..][0..VEC16].* = b;
    }
    while (i < h) : (i += 1) {
        var a: i16 = wpar[i];
        var b: i16 = bpar[i];
        inline for (0..na) |k| {
            a +%= w_add[k][i];
            b +%= b_add[k][i];
        }
        inline for (0..ns) |k| {
            a -%= w_sub[k][i];
            b -%= b_sub[k][i];
        }
        wchild[i] = a;
        bchild[i] = b;
    }
}

/// Finny (accumulator-refresh) table: a cached accumulator + the board snapshot that
/// produced it, per (perspective, king-bucket slot). On a king move that changes the
/// bucket/flip, `finnyRefresh` rebuilds the mover perspective by applying only the
/// piece DIFF vs the snapshot -- far cheaper than a from-scratch refresh when the same
/// bucket recurs in the search. Always exact (cached = bias + snapshot pieces; diff to
/// current -> bias + current pieces = full refresh). One per thread (engine is 1-thread).
const FINNY_SLOTS = MAX_KING_BUCKETS * 2; // bucket*2 + (flip != 0)

/// Legacy ZQB5-8 per-ply active lean-threat bitsets, evicted from `Accumulator`
/// so ZQB9+/ZQBC accumulators stay compact (6,912 B).
pub const LeanAccBits = struct {
    tw: threats_mod.PerspBits = [_]u64{0} ** threats_mod.WORDS,
    tb: threats_mod.PerspBits = [_]u64{0} ** threats_mod.WORDS,
};

/// Legacy ZQB5-8 per-finny-slot lean-threat cache, evicted from `FinnyEntry`
/// so `FinnyTable` stays inside Zen 3's 512 KB per-core L2 cache.
pub const LeanFinnyEntry = struct {
    tbits: threats_mod.PerspBits = [_]u64{0} ** threats_mod.WORDS,
    psqt_t: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS,
};

/// Lazily allocated sidecar for legacy ZQB5-8 lean-threat networks. Allocated
/// once at engine init / net load ONLY when a ZQB5-8 net is active (`null` for
/// ZQB1-4 and ZQB9-ZQBC). Never allocated during search.
pub const LeanThreatAux = struct {
    accs: [FT_MAX_PLY]LeanAccBits = [_]LeanAccBits{.{}} ** FT_MAX_PLY,
    finny: [2][FINNY_SLOTS]LeanFinnyEntry = .{[_]LeanFinnyEntry{.{}} ** FINNY_SLOTS} ** 2,
};

const FinnyEntry = struct {
    acc: [MAX_HIDDEN]i16 align(64) = undefined,
    // HalfKA-PSQT sum over the SNAPSHOT pieces in this (bucket, flip) frame,
    // maintained by the same piece diff that rebuilds `acc`. A bucket/flip cross
    // used to re-derive the mover perspective's HalfKA PSQT with sumHalfkaPsqt —
    // a full 32-piece scan of random psqtw lookups — even though the diff loop
    // right above already knew exactly which pieces changed.
    psqt_h: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS,
    // Board snapshot as a mailbox (used by both finnySync and finnyRefresh):
    // one 64-byte compare and one loop over the changed squares.
    mail: [64]piece.Piece = [_]piece.Piece{.none} ** 64,
    valid: bool = false,
};

pub const FinnyTable = struct {
    sides: [2][FINNY_SLOTS]FinnyEntry = .{[_]FinnyEntry{.{}} ** FINNY_SLOTS} ** 2,
    /// Non-owning pointer to lazily allocated legacy ZQB5-8 lean-threat aux
    /// state (`null` for ZQB1-4 and ZQB9-ZQBC). Owned by `Engine` / caller.
    lean_aux: ?*LeanThreatAux = null,

    /// Invalidate all slots (call at search start / on net change). Cheap: only
    /// flips the `valid` flags; entries re-seed (bias + empty board) on first use.
    pub fn reset(self: *FinnyTable) void {
        for (&self.sides) |*side| {
            for (side) |*e| e.valid = false;
        }
    }
};

/// White- and black-perspective hidden accumulators, maintained incrementally
/// across make/unmake so eval only runs the output layer. One per search ply.
/// Stored as i16 (the standard NNUE accumulator width): bullet quantises the net
/// for an i16 accumulator (QA=255), so the maintained sums fit (~+/-3000 in
/// practice, vs the i16 +/-32767 range). i16 halves the per-node copy/edit memory
/// bandwidth and doubles SIMD lanes vs the old i32. Debug builds panic on overflow,
/// so the TreeVerifier + bullet-reference tests catch any net that violates the
/// i16-safe assumption.
pub const Accumulator = struct {
    // align(64): the halves are swept with 64-byte vector ops every applyMove/eval;
    // without an explicit alignment the containing StackEntry only guarantees
    // natural (8-byte) alignment, so every zmm load/store could straddle two
    // cache lines. Alignment is semantics-free -> bit-exact.
    white: [MAX_HIDDEN]i16 align(64) = undefined,
    // Place the 512 B PSQT scalars between `white` (3,200 B) and `black` so
    // `black` starts at offset +3,712 (+58 cache lines, avoiding 4 KB aliasing
    // and L1D set conflict with `white` during paired stm/ntm eval & flush reads).
    // Per-colour threat-PSQT material sums (Σ psqtw over active threat features), maintained
    // alongside the threat state so eval needn't re-sum them.
    psqt_tw: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS,
    psqt_tb: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS,
    // Per-colour HalfKA-PSQT material sums (Σ psqtw over active HalfKA features), maintained
    // via the move change-list so eval needn't iterate the pieces.
    psqt_hw: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS,
    psqt_hb: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS,
    black: [MAX_HIDDEN]i16 align(64) = undefined,
    // ZQB9 full threats (docs/V6_INCREMENTAL_DESIGN.md): white/black hold the
    // COMBINED half — HalfKA rows + bias + the active full-threat (and ZQBA
    // pawn-pair) rows — so a move reads and writes one half per perspective
    // (FullThreatState.advanceMove) and eval reads it directly. The per-colour
    // threat-PSQT scalars are psqt_tw/psqt_tb above. Legacy ZQB5-8 lean threat
    // bitsets live out-of-line in `LeanThreatAux` (allocated lazily on demand).

    /// King bucket + mirror flip for `persp`, keyed on that side's king square in
    /// the perspective's OWN frame (own king at the bottom): white as-is, black
    /// rank-flipped (`^56`). bullet's loader reorients the board to be stm-relative
    /// (swap_bytes + color swap when black is to move), so `our_ksq/opp_ksq` index
    /// the bucket table by the side-relative king square; the black perspective's
    /// piece squares are likewise `^56`, so the king must be too (frame-consistent).
    /// Reads `pos.kingSquare(persp)` (the post-move square in applyMove). `^56`
    /// preserves the file, so the mirror flip is identical either way.
    /// Bucket+flip for `persp` given that side's RAW king square (own-frame: white
    /// as-is, black `^56`). Used to detect whether a king move actually changes the
    /// mover perspective's indexing (and thus needs a full refresh).
    inline fn kingCtx(net: *const Net, comptime persp: types.Color, kabs: u6) PerspCtx {
        const ksq: u6 = if (persp == .white) kabs else kabs ^ 56;
        return .{
            .bucket = net.table[ksq],
            .flip = if (net.mirror and (ksq & 7) > 3) 7 else 0,
        };
    }

    fn perspCtx(net: *const Net, comptime persp: types.Color, pos: *const position.Position) PerspCtx {
        return kingCtx(net, persp, @intFromEnum(pos.kingSquare(persp).?));
    }

    /// Add/remove ONE piece's feature row for a SINGLE perspective, applying that
    /// perspective's king-bucket offset + mirror flip. Bit-exact HalfKA index;
    /// reduces to plain Chess768 when `ctx = {bucket:0, flip:0}`.
    inline fn editP(
        self: *Accumulator,
        net: *const Net,
        comptime persp: types.Color,
        ctx: PerspCtx,
        color: types.Color,
        pt: piece.PieceType,
        sidx: u6,
        comptime add: bool,
    ) void {
        editAcc(if (persp == .white) &self.white else &self.black, net, persp, ctx, color, pt, sidx, add);
    }

    /// Fused per-ply update for ONE incremental perspective: child = parent + Σadds −
    /// Σsubs in a SINGLE accumulator pass (read parent, apply every delta in-register,
    /// store child once). Replaces copyFrom + one full `editAcc` pass per delta — the
    /// identical integer adds/subs, in the same per-perspective order, so bit-exact —
    /// but ~2-3x less accumulator store traffic at 2048 width (the width-tax hot path).
    /// Wrapping ops (+%/-%): the final accumulator is i16-safe so this equals the
    /// checked sequential result, and reordered partial sums never spuriously trap.
    inline fn applyPersp(self: *Accumulator, net: *const Net, comptime persp: types.Color, ctx: PerspCtx, parent: *const Accumulator, changes: []const Change) void {
        const h = net.hidden;
        const child = if (persp == .white) &self.white else &self.black;
        const par = if (persp == .white) &parent.white else &parent.black;
        var add_rows: [4][]const i16 = undefined;
        var sub_rows: [4][]const i16 = undefined;
        var na: usize = 0;
        var ns: usize = 0;
        for (changes) |c| {
            const w = featureRow(net, persp, ctx, c.color, c.pt, c.sq);
            if (c.add) {
                add_rows[na] = w;
                na += 1;
            } else {
                sub_rows[ns] = w;
                ns += 1;
            }
        }
        // Dispatch the small (#add,#sub) combo ONCE to a comptime-unrolled fused loop
        // (combos: (1,1) quiet/promo, (1,2) capture/ep/promo-capture, (2,2) castle).
        switch (na) {
            inline 1, 2 => |cna| switch (ns) {
                inline 1, 2 => |cns| fusedRows(child, par, h, cna, add_rows, cns, sub_rows),
                else => unreachable,
            },
            else => unreachable,
        }
    }

    /// The COMMON per-ply update (no king bucket/flip cross): both perspectives'
    /// fused passes in one interleaved loop. Gathers each change's white AND black
    /// weight rows in a single index pass — the old shape computed every row index
    /// three times (once for the prefetch loop, once per applyPersp) — prefetches
    /// them, then runs `fusedRowsDual`. Bit-exact with the two sequential
    /// `applyPersp` calls it replaces.
    inline fn applyPerspDual(self: *Accumulator, net: *const Net, wctx: PerspCtx, bctx: PerspCtx, parent: *const Accumulator, changes: []const Change) void {
        const h = net.hidden;
        var w_add: [4][]const i16 = undefined;
        var w_sub: [4][]const i16 = undefined;
        var b_add: [4][]const i16 = undefined;
        var b_sub: [4][]const i16 = undefined;
        var na: usize = 0;
        var ns: usize = 0;
        for (changes) |c| {
            const wr = featureRow(net, .white, wctx, c.color, c.pt, c.sq);
            const br = featureRow(net, .black, bctx, c.color, c.pt, c.sq);
            // Each row is a random multi-KB read into the 50MB net: issue both
            // prefetches during the gather so the misses overlap each other and the
            // loop prologue. (Hint only: exact-output.)
            @prefetch(wr.ptr, .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(br.ptr, .{ .rw = .read, .locality = 3, .cache = .data });
            if (c.add) {
                w_add[na] = wr;
                b_add[na] = br;
                na += 1;
            } else {
                w_sub[ns] = wr;
                b_sub[ns] = br;
                ns += 1;
            }
        }
        switch (na) {
            inline 1, 2 => |cna| switch (ns) {
                inline 1, 2 => |cns| fusedRowsDual(&self.white, &parent.white, &self.black, &parent.black, h, cna, w_add, b_add, cns, w_sub, b_sub),
                else => unreachable,
            },
            else => unreachable,
        }
    }

    /// Full recompute of ONE perspective from the board.
    fn refreshPersp(self: *Accumulator, net: *const Net, pos: *const position.Position, comptime persp: types.Color) void {
        const h = net.hidden;
        const acc = if (persp == .white) &self.white else &self.black;
        for (0..h) |i| acc[i] = net.feature_bias[i];
        const ctx = perspCtx(net, persp, pos);
        var occ = pos.occupancy();
        while (occ != 0) {
            const sq = bitboard.popLsbUnchecked(&occ);
            const p = pos.pieceAt(sq);
            const color = p.color() orelse continue;
            self.editP(net, persp, ctx, color, p.pieceType(), @intFromEnum(sq), true);
        }
    }

    /// Rebuild ONE perspective via the finny cache: apply only the piece diff vs the
    /// cached snapshot for this (persp, bucket, flip) slot, then copy into `self`.
    /// Bit-exact-equal to `refreshPersp`; used on king moves that change bucket/flip.
    fn finnyRefresh(self: *Accumulator, net: *const Net, pos: *const position.Position, comptime persp: types.Color, ctx: PerspCtx, finny: *FinnyTable, lean_bits: ?*const LeanAccBits) void {
        const h = net.hidden;
        const slot = @as(usize, ctx.bucket) * 2 + @as(usize, @intFromBool(ctx.flip != 0));
        const entry = &finny.sides[@intFromEnum(persp)][slot];
        if (!entry.valid) {
            for (0..h) |i| entry.acc[i] = net.feature_bias[i];
            entry.mail = [_]piece.Piece{.none} ** 64;
            entry.psqt_h = [_]i64{0} ** MAX_BUCKETS;
            if (net.threats and !net.full_threats) {
                const lean_entry = &finny.lean_aux.?.finny[@intFromEnum(persp)][slot];
                lean_entry.tbits = [_]u64{0} ** threats_mod.WORDS;
                lean_entry.psqt_t = [_]i64{0} ** MAX_BUCKETS;
            }
            entry.valid = true;
        }
        // Collect the piece-diff rows into a pending batch instead of one full
        // editAcc RMW sweep of entry.acc PER row (each read+wrote the whole 2h-byte
        // half): the final dual flush below applies them all in ONE pass that also
        // writes the child half — replacing k sweeps + copyHalf with a single
        // sweep + row loads. Adds/subs commute (wrapping) and the final sum is
        // i16-safe, so this is bit-exact vs the sequential edits (same argument
        // as flushInto; refreshPersp keeps the canonical-order editAcc path).
        // Bounds: adds <= 32 and subs <= 32 (piece counts) == pending MAX; a
        // (cold, never-expected) overflow flush stays in place on entry.acc.
        var pending: PendingThreatRowsT(i16) = undefined;
        pending.initEmpty();
        for (0..64) |sq_idx| {
            const old_p = entry.mail[sq_idx];
            const cur_p = pos.mailbox[sq_idx];
            if (old_p == cur_p) continue;
            const sq: u6 = @intCast(sq_idx);
            if (old_p.color()) |oc| {
                const opt = old_p.pieceType();
                pending.pushSub(&entry.acc, h, featureRow(net, persp, ctx, oc, opt, sq));
                // Only threats nets (ZQB5+) carry a PSQT head at all — older
                // formats have an EMPTY psqtw, so the lookup must not run.
                if (net.threats) addPsqtVecRaw(&entry.psqt_h, net, halfkaIndex(persp, ctx, oc, opt, sq), false);
            }
            if (cur_p.color()) |cc| {
                const cpt = cur_p.pieceType();
                pending.pushAdd(&entry.acc, h, featureRow(net, persp, ctx, cc, cpt, sq));
                if (net.threats) addPsqtVecRaw(&entry.psqt_h, net, halfkaIndex(persp, ctx, cc, cpt, sq), true);
            }
            entry.mail[sq_idx] = cur_p;
        }
        // LEAN threats: diff the cached threat rows against this perspective's CURRENT bitset
        // (the caller enumerates into lean_bits before finnyRefresh) — same idea as the
        // piece diff above. Runs BEFORE the pending piece rows flush; both are commuting
        // adds into entry.acc, so the reordering vs the old edit-then-delta sequence is
        // value-identical. ZQB9 full-threat nets never come here: their accumulator is
        // maintained by FullThreatState.advanceMove, their finny entries stay HalfKA-only
        // (finnySync), and lean_aux is null.
        if (net.threats and !net.full_threats) {
            const lean_entry = &finny.lean_aux.?.finny[@intFromEnum(persp)][slot];
            const lb = lean_bits.?;
            const cur_bits = if (persp == .white) &lb.tw else &lb.tb;
            if (net.threat_w8.len != 0)
                applyThreatBitsetDelta(i8, &entry.acc, net, &lean_entry.tbits, cur_bits, &lean_entry.psqt_t)
            else
                applyThreatBitsetDelta(i16, &entry.acc, net, &lean_entry.tbits, cur_bits, &lean_entry.psqt_t);
            copyPerspBits(&lean_entry.tbits, cur_bits);
        }
        // One fused pass: entry.acc += pending rows, child half = the same result.
        const dst = if (persp == .white) &self.white else &self.black;
        pending.flushIntoDual(&entry.acc, dst, &entry.acc, h);
    }

    /// Full recompute of both perspectives from the board (used at the root and
    /// as the correctness reference).
    pub fn refresh(self: *Accumulator, net: *const Net, pos: *const position.Position) void {
        self.refreshWithLean(net, pos, null);
    }

    /// Full recompute of both perspectives, storing ZQB5-8 lean threat bitsets
    /// into `lean_bits` when provided (used by `prepareRoot` for incremental play).
    pub fn refreshWithLean(self: *Accumulator, net: *const Net, pos: *const position.Position, lean_bits: ?*LeanAccBits) void {
        self.refreshPersp(net, pos, .white);
        self.refreshPersp(net, pos, .black);
        if (net.full_threats) {
            self.refreshFullThreats(net, pos);
        } else if (net.threats) {
            self.refreshThreats(net, pos, lean_bits);
        }
    }

    /// ZQB9: add the full-threat rows into the HalfKA-refreshed halves
    /// (white/black, refreshPersp) — the combined halves — and recompute both
    /// PSQT scalar families from the board.
    fn refreshFullThreats(self: *Accumulator, net: *const Net, pos: *const position.Position) void {
        var wbits: fullthreats_mod.PerspBits = undefined;
        var bbits: fullthreats_mod.PerspBits = undefined;
        fullthreats_mod.enumerateColors(pos, &wbits, &bbits);
        self.psqt_tw = [_]i64{0} ** MAX_BUCKETS;
        self.psqt_tb = [_]i64{0} ** MAX_BUCKETS;
        addThreatBitsetRows(i8, &self.white, net, &wbits, &self.psqt_tw);
        addThreatBitsetRows(i8, &self.black, net, &bbits, &self.psqt_tb);
        // ZQBA: pawn-pair rows join the same combined halves (and the threat
        // PSQT scalars).
        if (net.pawn_inputs != 0) {
            const sets = pawnpairs_mod.pawnSets(pos);
            const flips = fullthreats_mod.kingFlips(pos);
            addPawnPairRows(.white, &self.white, net, sets, flips.w, &self.psqt_tw);
            addPawnPairRows(.black, &self.black, net, sets, flips.b, &self.psqt_tb);
        }
        sumHalfkaPsqt(net, .white, pos, &self.psqt_hw);
        sumHalfkaPsqt(net, .black, pos, &self.psqt_hb);
    }

    /// Full threat-feature recompute: enumerate per colour, add every threat row into the
    /// (HalfKA-filled) accumulators, and store the active-feature bitsets. ZQB5-8 only.
    fn refreshThreats(self: *Accumulator, net: *const Net, pos: *const position.Position, lean_bits: ?*LeanAccBits) void {
        var tmp: LeanAccBits = undefined;
        const bits = lean_bits orelse &tmp;
        threats_mod.enumerateColors(pos, &bits.tw, &bits.tb);
        self.psqt_tw = [_]i64{0} ** MAX_BUCKETS;
        self.psqt_tb = [_]i64{0} ** MAX_BUCKETS;
        if (net.threat_w8.len != 0) {
            addThreatBitsetRows(i8, &self.white, net, &bits.tw, &self.psqt_tw);
            addThreatBitsetRows(i8, &self.black, net, &bits.tb, &self.psqt_tb);
        } else {
            addThreatBitsetRows(i16, &self.white, net, &bits.tw, &self.psqt_tw);
            addThreatBitsetRows(i16, &self.black, net, &bits.tb, &self.psqt_tb);
        }
        sumHalfkaPsqt(net, .white, pos, &self.psqt_hw);
        sumHalfkaPsqt(net, .black, pos, &self.psqt_hb);
    }

    /// Aligned accumulator-half copy: explicit VEC16-wide vector moves instead of a
    /// runtime-length @memcpy, which lowers to an out-of-line compiler_rt memcpy call
    /// (unaligned-store block loop + length dispatch — the 1.2-1.5% memcpy line in the
    /// opening/middle profiles, all attributable to finnyRefresh's entry->child copy).
    /// Both halves are align(64) and h is a multiple large enough that the scalar tail
    /// rarely runs; a pure copy either way, so bit-exact.
    inline fn copyHalf(dst: *[MAX_HIDDEN]i16, src: *const [MAX_HIDDEN]i16, h: usize) void {
        var i: usize = 0;
        while (i + VEC16 <= h) : (i += VEC16) {
            dst[i..][0..VEC16].* = @as(@Vector(VEC16, i16), src[i..][0..VEC16].*);
        }
        while (i < h) : (i += 1) dst[i] = src[i];
    }

    /// Fixed-size threat-bitset copy (WORDS u64 = 960B), fully unrolled into
    /// inline vector moves. The plain array assignment `dst.* = src.*` is large
    /// enough that LLVM lowers it to an out-of-line memcpy CALL — and the
    /// tw/tb parent->child carry runs on EVERY applyMove (the common
    /// incremental path), making it the top memcpy caller in the opening/middle
    /// profiles (1.5-1.8%). Pure copy — bit-exact.
    inline fn copyPerspBits(dst: *threats_mod.PerspBits, src: *const threats_mod.PerspBits) void {
        const VW = comptime (std.simd.suggestVectorLength(u64) orelse 4);
        comptime var i: usize = 0;
        inline while (i + VW <= threats_mod.WORDS) : (i += VW) {
            dst[i..][0..VW].* = @as(@Vector(VW, u64), src[i..][0..VW].*);
        }
        inline while (i < threats_mod.WORDS) : (i += 1) dst[i] = src[i];
    }

    /// Copy only the LIVE per-bucket psqt scalars (psqt_buckets of MAX_BUCKETS) —
    /// whole-array struct copies cost 4x128B per make at psqt_buckets == 1.
    inline fn copyPsqtVecs(self: *Accumulator, parent: *const Accumulator, pb: usize) void {
        @memcpy(self.psqt_tw[0..pb], parent.psqt_tw[0..pb]);
        @memcpy(self.psqt_tb[0..pb], parent.psqt_tb[0..pb]);
        @memcpy(self.psqt_hw[0..pb], parent.psqt_hw[0..pb]);
        @memcpy(self.psqt_hb[0..pb], parent.psqt_hb[0..pb]);
    }

    pub fn copyFrom(self: *Accumulator, parent: *const Accumulator, net: *const Net) void {
        std.debug.assert(!(net.threats and !net.full_threats));
        const hidden = net.hidden;
        copyHalf(&self.white, &parent.white, hidden);
        copyHalf(&self.black, &parent.black, hidden);
        self.psqt_tw = parent.psqt_tw;
        self.psqt_tb = parent.psqt_tb;
        self.psqt_hw = parent.psqt_hw;
        self.psqt_hb = parent.psqt_hb;
    }

    /// child = parent then apply the feature changes of `mv` (decoded from the
    /// move flag + make/unmake `state`). Must reproduce `refresh(pos_after)`.
    /// `pos` is the POST-move board (king squares already updated): when the mover's
    /// king moves, HalfKA re-indexes every feature for that perspective (bucket/flip
    /// change), so that perspective is fully refreshed from `pos`.
    /// `changes` is the move's already-decoded piece feature list (decodeMoveChanges):
    /// the materialization walk decodes it ONCE and hands the same buffer to this and
    /// to FullThreatState.advanceMove, which used to decode the identical list again.
    pub inline fn applyMove(self: *Accumulator, parent: *const Accumulator, net: *const Net, mv: move_mod.Move, state: *const make_unmake.StateInfo, pos: *const position.Position, finny: *FinnyTable, changes: []const Change) void {
        applyMoveImpl(self, parent, net, mv, state, pos, finny, null, null, changes.ptr, changes.len);
    }

    /// Legacy ZQB5-8 variant passing the per-ply lean-threat bitset slots from
    /// `LeanThreatAux` (allocated lazily only when a ZQB5-8 net is loaded).
    pub inline fn applyMoveWithLean(self: *Accumulator, parent: *const Accumulator, net: *const Net, mv: move_mod.Move, state: *const make_unmake.StateInfo, pos: *const position.Position, finny: *FinnyTable, dst_bits: *LeanAccBits, src_bits: *const LeanAccBits, changes: []const Change) void {
        applyMoveImpl(self, parent, net, mv, state, pos, finny, dst_bits, src_bits, changes.ptr, changes.len);
    }

    /// applyMove's body behind a kernel_cc entry (the slice as pointer + length,
    /// so every parameter is a C-ABI type).
    fn applyMoveImpl(self: *Accumulator, parent: *const Accumulator, net: *const Net, mv: move_mod.Move, state: *const make_unmake.StateInfo, pos: *const position.Position, finny: *FinnyTable, dst_bits: ?*LeanAccBits, src_bits: ?*const LeanAccBits, changes_ptr: [*]const Change, changes_len: usize) align(64) callconv(kernel_cc) void { // align(64): pins hot entry placement (layout stability, not call speed)
        const changes = changes_ptr[0..changes_len];
        const wctx = perspCtx(net, .white, pos);
        const bctx = perspCtx(net, .black, pos);
        // The mover colour matters only for a king move (the mover-perspective
        // refresh test and refresh); for any other piece applyMoveColor never
        // reads `mc` and both perspectives update incrementally. So every
        // non-king move takes the white specialisation: the colour branch, which
        // alternated unpredictably (31% mispredicted, IBS on Zen 3), becomes a
        // well-predicted king test, and the black copy is only run by black king
        // moves.
        if (state.moved_piece == .black_king) {
            self.applyMoveColor(.black, net, mv, state, pos, wctx, bctx, parent, finny, dst_bits, src_bits, changes);
        } else {
            self.applyMoveColor(.white, net, mv, state, pos, wctx, bctx, parent, finny, dst_bits, src_bits, changes);
        }
    }

    /// `applyMove` specialised on the mover color so the opponent perspective is
    /// comptime-known. Gathers the move's piece feature changes once, then applies
    /// them per perspective: a king move that changes the mover's bucket/flip fully
    /// refreshes the mover perspective (never also edited); every other perspective
    /// updates incrementally via the fused `applyPersp` (parent + Σdeltas, one pass).
    inline fn applyMoveColor(
        self: *Accumulator,
        comptime mc: types.Color,
        net: *const Net,
        mv: move_mod.Move,
        state: *const make_unmake.StateInfo,
        pos: *const position.Position,
        wctx: PerspCtx,
        bctx: PerspCtx,
        parent: *const Accumulator,
        finny: *FinnyTable,
        dst_bits: ?*LeanAccBits,
        src_bits: ?*const LeanAccBits,
        changes: []const Change,
    ) void {
        const mctx = if (mc == .white) wctx else bctx; // mover's POST-move ctx
        const mpt = state.moved_piece.pieceType();
        const from = @intFromEnum(mv.from);
        // A king move only needs a full mover-perspective refresh if it crosses a
        // bucket or mirror-half boundary; otherwise it is a cheap 2-edit like any
        // piece (bucket/flip unchanged -> the incremental edits reproduce the
        // refresh exactly). Most mid-board king moves stay within a (coarse) bucket.
        const pre_kctx = if (mpt == .king) kingCtx(net, mc, from) else mctx;
        const mover_refresh = (mpt == .king) and (pre_kctx.bucket != mctx.bucket or pre_kctx.flip != mctx.flip);
        // Threat features are indexed under the perspective's MIRROR FLIP, so the parent
        // bitset is only reusable when the mover's flip is unchanged (bucket-only cross).
        const mover_flip_changed = (mpt == .king) and (pre_kctx.flip != mctx.flip);
        // The move's piece feature changes (identical for both perspectives; same
        // order as the old per-edit sequence), decoded once by the caller.
        const n = changes.len;
        if (mover_refresh) {
            // Opponent half FIRST (applyPersp overwrites it from the parent), so the
            // threat delta below can add the opponent's changed threat rows in place.
            const op = comptime mc.other();
            const octx = if (op == .white) wctx else bctx;
            self.applyPersp(net, op, octx, parent, changes[0..n]);
            if (net.threats and !net.full_threats) {
                const db = dst_bits.?;
                const sb = src_bits.?;
                const pb0 = net.psqt_buckets;
                if (pb0 == 1) {
                    self.psqt_tw[0] = parent.psqt_tw[0];
                    self.psqt_tb[0] = parent.psqt_tb[0];
                } else {
                    self.psqt_tw = parent.psqt_tw;
                    self.psqt_tb = parent.psqt_tb;
                }
                if (!mover_flip_changed) {
                    // BUCKET-ONLY cross (the common majority): threat indexing is
                    // flip-invariant here, so the child bitsets derive INCREMENTALLY —
                    // seed from the parent and run the same directThreatDelta as the
                    // common path. Replaces the full enumerateColors AND the opponent
                    // applyThreatBitsetDelta scan; the mover-half row pushes + psqt
                    // commit are superseded by finnyRefresh / the finny psqt_t below
                    // (wasted-but-correct). Bit-exact: same changed features, int adds.
                    copyPerspBits(&db.tw, &sb.tw);
                    copyPerspBits(&db.tb, &sb.tb);
                    if (net.threat_w8.len != 0)
                        directThreatDelta(i8, self, db, net, pos, changes[0..n], wctx.flip, bctx.flip)
                    else
                        directThreatDelta(i16, self, db, net, pos, changes[0..n], wctx.flip, bctx.flip);
                } else {
                    // FLIP changed: the mover's parent bitset lives in the OLD mirror
                    // index space — a full re-enumeration is required (both colours;
                    // the opponent's diff below is still parent-based and flip-valid).
                    threats_mod.enumerateColors(pos, &db.tw, &db.tb);
                    const opp_half = if (op == .white) &self.white else &self.black;
                    const opp_old = if (op == .white) &sb.tw else &sb.tb;
                    const opp_new = if (op == .white) &db.tw else &db.tb;
                    const opp_psqt = if (op == .white) &self.psqt_tw else &self.psqt_tb;
                    if (net.threat_w8.len != 0) {
                        applyThreatBitsetDelta(i8, opp_half, net, opp_old, opp_new, opp_psqt);
                    } else {
                        applyThreatBitsetDelta(i16, opp_half, net, opp_old, opp_new, opp_psqt);
                    }
                }
            }
            self.finnyRefresh(net, pos, mc, mctx, finny, dst_bits);
        } else {
            self.applyPerspDual(net, wctx, bctx, parent, changes[0..n]);
        }

        // ZQB5-8 LEAN threat delta (after HalfKA). ZQB9 full-threat nets never come
        // here: the search backend's materialization walk maintains their combined
        // halves with FullThreatState.advanceMove instead of applyMove.
        //  - mover perspective, if HalfKA was finny-REBUILT (threats lost): add the FULL threats;
        //  - otherwise (HalfKA was applyPersp'd, so parent threats are still present): apply only
        //    the parent->child bitset delta (add newly-set rows, sub newly-cleared rows).
        // The opponent perspective is always incremental (its HalfKA was applyPersp'd).
        if (net.threats and !net.full_threats) {
            const pb = net.psqt_buckets;
            if (mover_refresh) {
                // Threat rows + bitsets + opponent psqt were fully handled BEFORE
                // finnyRefresh (see above). Only the mover's threat-PSQT remains: take
                // the finny entry's cached sum (the dTD commit for the mover side was
                // parent-based and is superseded by the re-indexed entry).
                const slot = @as(usize, mctx.bucket) * 2 + @as(usize, @intFromBool(mctx.flip != 0));
                const mover_psqt = if (mc == .white) &self.psqt_tw else &self.psqt_tb;
                mover_psqt.* = finny.lean_aux.?.finny[@intFromEnum(mc)][slot].psqt_t; // fixed-size, inlined
            } else {
                const db = dst_bits.?;
                const sb = src_bits.?;
                // COMMON: direct delta from the parent bitsets (no re-enumeration).
                // pb==1: two scalar moves. pb>1: FIXED-size whole-array copies (inline
                // vector moves) — runtime-length @memcpy of [0..pb] compiles to a library
                // call per array (+0.9pp memcpy in the pb=4 profile).
                if (pb == 1) {
                    self.psqt_tw[0] = parent.psqt_tw[0]; // delta perspectives carry the parent's threat-PSQT
                    self.psqt_tb[0] = parent.psqt_tb[0];
                } else {
                    self.psqt_tw = parent.psqt_tw;
                    self.psqt_tb = parent.psqt_tb;
                }
                copyPerspBits(&db.tw, &sb.tw);
                copyPerspBits(&db.tb, &sb.tb);
                if (net.threat_w8.len != 0)
                    directThreatDelta(i8, self, db, net, pos, changes[0..n], wctx.flip, bctx.flip)
                else
                    directThreatDelta(i16, self, db, net, pos, changes[0..n], wctx.flip, bctx.flip);
            }
        }

        // PSQT material head over the HalfKA features — maintained for BOTH threat
        // families (lean ZQB5-8 and full ZQB9; the threat-side PSQT is handled above
        // for lean nets and by FullThreatState for ZQB9).
        if (net.threats) {
            const pb = net.psqt_buckets;
            // HalfKA-PSQT delta from the move's piece change-list; the finny-rebuilt mover
            // perspective re-indexed every feature, so recompute it from the pieces instead.
            if (pb == 1) {
                self.psqt_hw[0] = parent.psqt_hw[0];
                self.psqt_hb[0] = parent.psqt_hb[0];
            } else {
                self.psqt_hw = parent.psqt_hw;
                self.psqt_hb = parent.psqt_hb;
            }
            // pb-aware zeroing: pb==1 nets (all shipped) only ever touch [0] via the
            // addPsqtVecRaw fast path -- zeroing all MAX_BUCKETS lanes was ~256B of
            // dead stores per make (memset showed in the profile).
            var hw_delta: [MAX_BUCKETS]i64 = undefined;
            var hb_delta: [MAX_BUCKETS]i64 = undefined;
            if (pb == 1) {
                hw_delta[0] = 0;
                hb_delta[0] = 0;
            } else {
                @memset(&hw_delta, 0);
                @memset(&hb_delta, 0);
            }
            for (changes[0..n]) |c| {
                const wi = halfkaIndex(.white, wctx, c.color, c.pt, c.sq);
                const bi = halfkaIndex(.black, bctx, c.color, c.pt, c.sq);
                if (c.add) {
                    addPsqtVecRaw(&hw_delta, net, wi, true);
                    addPsqtVecRaw(&hb_delta, net, bi, true);
                } else {
                    addPsqtVecRaw(&hw_delta, net, wi, false);
                    addPsqtVecRaw(&hb_delta, net, bi, false);
                }
            }
            for (0..net.psqt_buckets) |b| {
                self.psqt_hw[b] += hw_delta[b];
                self.psqt_hb[b] += hb_delta[b];
            }
            if (mover_refresh) {
                // The finny entry's HalfKA-PSQT sum is over exactly this frame's
                // current pieces (diff-maintained alongside `acc`), so it equals
                // what sumHalfkaPsqt would recompute — same weights, i64 adds in a
                // different order, hence bit-identical — without the 32-piece scan.
                // Supersedes the parent-based delta committed just above (the mover
                // perspective re-indexed every feature).
                const mslot = @as(usize, mctx.bucket) * 2 + @as(usize, @intFromBool(mctx.flip != 0));
                const mover_h = if (mc == .white) &self.psqt_hw else &self.psqt_hb;
                mover_h.* = finny.sides[@intFromEnum(mc)][mslot].psqt_h;
            }
        }
    }
};

fn enPassantCapturedSquare(side: types.Color, destination: square.Square) square.Square {
    return switch (side) {
        .white => square.Square.fromCoords(destination.file(), @intCast(@as(u8, destination.rank()) - 1)),
        .black => square.Square.fromCoords(destination.file(), @intCast(@as(u8, destination.rank()) + 1)),
    };
}

fn castleRookSquares(side: types.Color, king_destination: square.Square) struct { from: u6, to: u6 } {
    return switch (side) {
        .white => switch (king_destination) {
            .g1 => .{ .from = @intFromEnum(square.Square.h1), .to = @intFromEnum(square.Square.f1) },
            .c1 => .{ .from = @intFromEnum(square.Square.a1), .to = @intFromEnum(square.Square.d1) },
            else => unreachable,
        },
        .black => switch (king_destination) {
            .g8 => .{ .from = @intFromEnum(square.Square.h8), .to = @intFromEnum(square.Square.f8) },
            .c8 => .{ .from = @intFromEnum(square.Square.a8), .to = @intFromEnum(square.Square.d8) },
            else => unreachable,
        },
    };
}

/// Vectorized `sum_i screlu(xs[i]) * ws[i]` (one accumulator half). Bit-exact with
/// the scalar `screlu(x)*ow`: clamp[0,qa] then square fits i32 (qa<=255 -> <=65025),
/// and screlu^2 * |ow| stays within i32 for trained nets (ow ~ qb-scaled); products
/// widen to i64 before the reduction, so the integer sum is order-independent/exact.
/// `sum_i screlu(us[i])*ow[i] + sum_i screlu(them[i])*ow[h+i]` over both accumulator
/// halves in ONE fused pass (interleaved for ILP via two independent accumulators).
/// Per-lane sums accumulate in i32 and widen to i64 ONCE at the end: the loader
/// guarantees (h/VEC)*qa^2*max|ow| < 2^31 (see `evalI32Safe`), so no i32 overflow ->
/// bit-exact with per-product i64 accumulation, but without the per-chunk i64 widen+add.
inline fn screluDotPair(us: []const i16, them: []const i16, ow: []const i16, qa: i32) i64 {
    const V = VEC;
    const h = us.len;
    const qa_v: @Vector(V, i32) = @splat(qa);
    const zero_v: @Vector(V, i32) = @splat(@as(i32, 0));
    var au0: @Vector(V, i32) = @splat(@as(i32, 0));
    var au1: @Vector(V, i32) = @splat(@as(i32, 0));
    var at0: @Vector(V, i32) = @splat(@as(i32, 0));
    var at1: @Vector(V, i32) = @splat(@as(i32, 0));
    var i: usize = 0;
    // 2x-unrolled: 4 independent accumulator chains hide the vpmulld (square/multiply)
    // latency (the eval bottleneck). au0/au1 sum disjoint chunk sets; au0+au1 == the
    // single-accumulator sum (integer add associative) and stays < 2^31 (evalI32Safe),
    // so still bit-exact with the original.
    while (i + 2 * V <= h) : (i += 2 * V) {
        const uc0 = @min(@max(@as(@Vector(V, i32), @as(@Vector(V, i16), us[i..][0..V].*)), zero_v), qa_v);
        au0 += (uc0 * uc0) * @as(@Vector(V, i32), @as(@Vector(V, i16), ow[i..][0..V].*));
        const uc1 = @min(@max(@as(@Vector(V, i32), @as(@Vector(V, i16), us[i + V ..][0..V].*)), zero_v), qa_v);
        au1 += (uc1 * uc1) * @as(@Vector(V, i32), @as(@Vector(V, i16), ow[i + V ..][0..V].*));
        const tc0 = @min(@max(@as(@Vector(V, i32), @as(@Vector(V, i16), them[i..][0..V].*)), zero_v), qa_v);
        at0 += (tc0 * tc0) * @as(@Vector(V, i32), @as(@Vector(V, i16), ow[h + i ..][0..V].*));
        const tc1 = @min(@max(@as(@Vector(V, i32), @as(@Vector(V, i16), them[i + V ..][0..V].*)), zero_v), qa_v);
        at1 += (tc1 * tc1) * @as(@Vector(V, i32), @as(@Vector(V, i16), ow[h + i + V ..][0..V].*));
    }
    while (i + V <= h) : (i += V) {
        const ucl = @min(@max(@as(@Vector(V, i32), @as(@Vector(V, i16), us[i..][0..V].*)), zero_v), qa_v);
        au0 += (ucl * ucl) * @as(@Vector(V, i32), @as(@Vector(V, i16), ow[i..][0..V].*));
        const tcl = @min(@max(@as(@Vector(V, i32), @as(@Vector(V, i16), them[i..][0..V].*)), zero_v), qa_v);
        at0 += (tcl * tcl) * @as(@Vector(V, i32), @as(@Vector(V, i16), ow[h + i ..][0..V].*));
    }
    var total: i64 = @reduce(.Add, @as(@Vector(V, i64), au0 + au1)) + @reduce(.Add, @as(@Vector(V, i64), at0 + at1));
    while (i < h) : (i += 1) {
        const u: i64 = std.math.clamp(@as(i32, us[i]), 0, qa);
        total += u * u * @as(i64, ow[i]);
        const t: i64 = std.math.clamp(@as(i32, them[i]), 0, qa);
        total += t * t * @as(i64, ow[h + i]);
    }
    return total;
}

/// True if i32 per-lane accumulation in `screluDotPair` cannot overflow for this net:
/// each of the (h/VEC) chunks adds one product <= qa^2*max|ow| per lane. The loader
/// rejects nets that fail this (would need |ow| > ~258 at h=2048 — untrainable at qb).
fn evalI32Safe(hidden: usize, qa: i32, output_weights: []const i16) bool {
    var max_ow: i64 = 0;
    for (output_weights) |w| max_ow = @max(max_ow, @as(i64, @intCast(@abs(@as(i32, w)))));
    const chunks: i64 = @intCast(hidden / VEC);
    return chunks * @as(i64, qa) * @as(i64, qa) * max_ow < (1 << 31);
}

/// Output layer only, from a maintained accumulator (the hot search path).
/// `piece_count` (total occupancy popcount) selects the output bucket.
pub fn evaluateAcc(net: *const Net, acc: *const Accumulator, stm: types.Color, piece_count: usize, scale_percent: u16) i32 {
    if (net.multilayer) return evaluateAccMulti(net, acc, stm, piece_count, scale_percent);
    const h = net.hidden;
    const bucket = net.bucketIndex(piece_count);
    const ow = net.output_weights[bucket * 2 * h ..][0 .. 2 * h];
    const us = if (stm == .white) &acc.white else &acc.black;
    const them = if (stm == .white) &acc.black else &acc.white;
    var out: i64 = screluDotPair(us[0..h], them[0..h], ow, net.qa);
    out = @divTrunc(out, net.qa);
    out += net.output_biases[bucket];
    out *= net.scale;
    out = @divTrunc(out, @as(i64, net.qa) * @as(i64, net.qb));
    if (scale_percent != 100) out = @divTrunc(out * @as(i64, scale_percent), 100);
    return @intCast(out);
}

/// Full-refresh evaluate (refresh + output). The reference for tests and the
/// root; the search uses incremental accumulators via `evaluateAcc`.
pub fn evaluate(net: *const Net, pos: *const position.Position, scale_percent: u16) i32 {
    if (net.full_threats) return evaluateFull9(net, pos, scale_percent);
    if (net.threats) return evaluateThreats(net, pos, scale_percent);
    var acc: Accumulator = undefined;
    acc.refresh(net, pos);
    return evaluateAcc(net, &acc, pos.side_to_move, @popCount(pos.occupancy()), scale_percent);
}

/// Add the threat feature rows of ONE perspective's active-feature bitset into that
/// perspective's accumulator half, and (for the stm half) sum the PSQT material
/// weights of those threat features. Threat feature `idx` lives at feature row
/// `halfka_inputs + idx` (threats share the HalfKA accumulator). `bits` is a
/// word-slice so the same code serves the lean set (threats_mod.PerspBits, ZQB5-8)
/// and the full set (fullthreats_mod.PerspBits, ZQB9).
fn addThreatRows(comptime T: type, half: *[MAX_HIDDEN]i16, net: *const Net, bits: []const u64, psqt: *[MAX_BUCKETS]i64, comptime collect_psqt: bool) void {
    const h = if (T == i8) net.threat_hidden else net.hidden;
    const base = net.king_buckets * INPUTS; // HalfKA feature count == where the threat block starts
    for (bits, 0..) |word0, w| {
        var word = word0;
        while (word != 0) {
            const bit: usize = @ctz(word);
            word &= word - 1;
            const tidx = w * 64 + bit;
            const row = threatRowT(T, net, tidx);
            var i: usize = 0;
            while (i + VEC16 <= h) : (i += VEC16) {
                const rv: @Vector(VEC16, T) = row[i..][0..VEC16].*;
                const wv: @Vector(VEC16, i16) = if (T == i16) rv else @as(@Vector(VEC16, i16), rv);
                var av: @Vector(VEC16, i16) = half[i..][0..VEC16].*;
                // Deliberately NON-wrapping (canonical-order reference path): a Debug
                // overflow trap means the net is not i16-safe — see editAcc.
                av = av + wv;
                half[i..][0..VEC16].* = av;
            }
            while (i < h) : (i += 1) half[i] += @as(i16, row[i]);
            if (collect_psqt) addPsqtVecRaw(psqt, net, base + tidx, true);
        }
    }
}

/// Full-refresh evaluate for a ZQB5 (HalfKA + lean threats + PSQT) net — the M1
/// non-incremental reference. Rebuilds both accumulators from scratch (HalfKA rows +
/// deduped threat rows), sums the linear PSQT material head over the stm features, and
/// adds it to the readout: eval = readout + round(psqt * scale), all before scale_percent.
fn evaluateThreats(net: *const Net, pos: *const position.Position, scale_percent: u16) i32 {
    const h = net.hidden;
    const stm = pos.side_to_move;
    var acc: Accumulator = undefined;
    var psqt_vec: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
    // HalfKA rows (both perspectives) + stm PSQT over HalfKA features.
    inline for (.{ types.Color.white, types.Color.black }) |persp| {
        const a = if (persp == .white) &acc.white else &acc.black;
        for (0..h) |i| a[i] = net.feature_bias[i];
        const ctx = Accumulator.perspCtx(net, persp, pos);
        var occ = pos.occupancy();
        while (occ != 0) {
            const sq = bitboard.popLsbUnchecked(&occ);
            const p = pos.pieceAt(sq);
            const color = p.color() orelse continue;
            const sidx = @intFromEnum(sq);
            editAcc(a, net, persp, ctx, color, p.pieceType(), sidx, true);
            if (persp == stm) addPsqtVecRaw(&psqt_vec, net, halfkaIndex(persp, ctx, color, p.pieceType(), sidx), true);
        }
    }
    // Threat rows (both perspectives) + stm PSQT over threat features.
    var tf: threats_mod.ThreatFeatures = .{};
    threats_mod.enumerate(pos, &tf);
    const stm_half = if (stm == .white) &acc.white else &acc.black;
    const ntm_half = if (stm == .white) &acc.black else &acc.white;
    var unused: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
    if (net.threat_w8.len != 0) {
        addThreatRows(i8, stm_half, net, &tf.stm, &psqt_vec, true);
        addThreatRows(i8, ntm_half, net, &tf.ntm, &unused, false);
    } else {
        addThreatRows(i16, stm_half, net, &tf.stm, &psqt_vec, true);
        addThreatRows(i16, ntm_half, net, &tf.ntm, &unused, false);
    }
    const pc: usize = @popCount(pos.occupancy());
    const pbkt = if (net.psqt_buckets > 1) net.bucketOf(pc) else 0;
    const psqt = net.psqtb[pbkt] + psqt_vec[pbkt];
    // ZQB8 dispatches to the layerstack finisher (same maintained inputs, deeper readout).
    if (net.multilayer) return finishThreatsEvalMulti(net, &acc, stm, pc, psqt, scale_percent);
    return finishThreatsEval(net, &acc, stm, pc, psqt, scale_percent);
}

/// Full-refresh evaluate for a ZQB9 (HalfKA + FULL threats + PSQT + SFNNv5 layerstack)
/// net — the v6 non-incremental reference, mirroring `evaluateThreats`. Rebuilds both
/// perspective accumulators from scratch: HalfKA rows (the refreshPersp math, no
/// lean-threat rows) plus one i8 row (widened to i16) per active full-threat feature
/// from `fullthreats.enumerateColors`, and the Q20 PSQT head summed over the stm
/// perspective's HalfKA + threat features (threat PSQT indices offset by the HalfKA
/// input count, same convention as the lean path). Readout = the shared layerstack
/// finisher. The search-side incremental path is Block B (docs/V6_INCREMENTAL_DESIGN.md);
/// until it lands, ZQB9 nets evaluate through this full refresh only.
fn evaluateFull9(net: *const Net, pos: *const position.Position, scale_percent: u16) i32 {
    if (net.pawn_inputs == 0) return evaluateFull9WithPawnRows(net, pos, scale_percent, &.{}, &.{});
    const sets = pawnpairs_mod.pawnSets(pos);
    const flips = fullthreats_mod.kingFlips(pos);
    var wrows: [pawnpairs_mod.MAX_PAIRS]u16 = undefined;
    var brows: [pawnpairs_mod.MAX_PAIRS]u16 = undefined;
    const nw = pawnpairs_mod.enumerate(.white, sets[0], sets[1], flips.w, &wrows);
    const nb = pawnpairs_mod.enumerate(.black, sets[0], sets[1], flips.b, &brows);
    return evaluateFull9WithPawnRows(net, pos, scale_percent, wrows[0..nw], brows[0..nb]);
}

/// The ZQB9/ZQBA refresh reference with the pawn-pair rows supplied by the
/// caller (white- and black-perspective PP1 indices; ignored without a pawn
/// block). `evaluateFull9` passes the position's own pairs. Research tooling
/// (the B3 pilot's held-out scorer) passes the scrambled control's pairs, so
/// every arm is scored by the engine's own forward.
pub fn evaluateFull9WithPawnRows(net: *const Net, pos: *const position.Position, scale_percent: u16, wrows: []const u16, brows: []const u16) i32 {
    const h = net.hidden;
    const stm = pos.side_to_move;
    var acc: Accumulator = undefined;
    var psqt_h_vec: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
    var psqt_t_vec: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
    // HalfKA rows (both perspectives) + stm PSQT over HalfKA features.
    inline for (.{ types.Color.white, types.Color.black }) |persp| {
        const a = if (persp == .white) &acc.white else &acc.black;
        for (0..h) |i| a[i] = net.feature_bias[i];
        const ctx = Accumulator.perspCtx(net, persp, pos);
        var occ = pos.occupancy();
        while (occ != 0) {
            const sq = bitboard.popLsbUnchecked(&occ);
            const p = pos.pieceAt(sq);
            const color = p.color() orelse continue;
            const sidx = @intFromEnum(sq);
            editAcc(a, net, persp, ctx, color, p.pieceType(), sidx, true);
            if (persp == stm) addPsqtVecRaw(&psqt_h_vec, net, halfkaIndex(persp, ctx, color, p.pieceType(), sidx), true);
        }
    }
    // Full-threat rows (both COLOUR perspectives — the accumulator halves are
    // colour-anchored) + stm PSQT over the stm perspective's threat features.
    var wbits: fullthreats_mod.PerspBits = undefined;
    var bbits: fullthreats_mod.PerspBits = undefined;
    fullthreats_mod.enumerateColors(pos, &wbits, &bbits);
    var unused: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
    if (stm == .white) {
        addThreatRows(i8, &acc.white, net, &wbits, &psqt_t_vec, true);
        addThreatRows(i8, &acc.black, net, &bbits, &unused, false);
    } else {
        addThreatRows(i8, &acc.black, net, &bbits, &psqt_t_vec, true);
        addThreatRows(i8, &acc.white, net, &wbits, &unused, false);
    }
    // ZQBA: pawn-pair rows (both perspectives) + stm PSQT over the stm pairs.
    if (net.pawn_inputs != 0) {
        addPawnRowList(false, &acc.white, net, wrows, if (stm == .white) &psqt_t_vec else null);
        addPawnRowList(false, &acc.black, net, brows, if (stm == .black) &psqt_t_vec else null);
    }
    const pc: usize = @popCount(pos.occupancy());
    const pbkt = if (net.psqt_buckets > 1) net.bucketOf(pc) else 0;
    const psqt: i64 = if (net.pawn_psqt_bucketed)
        net.psqtb[pbkt] + ((psqt_h_vec[pbkt] + psqt_t_vec[pbkt]) << (PSQT_Q - net.psqt_q)) + psqt_t_vec[8]
    else if (net.threat_psqt_shared)
        net.psqtb[pbkt] + (psqt_h_vec[pbkt] << (PSQT_Q - net.psqt_q)) + psqt_t_vec[0]
    else
        net.psqtb[pbkt] + psqt_h_vec[pbkt] + psqt_t_vec[pbkt];
    // ZQB9 is always a layerstack net (same body as ZQB8).
    return finishThreatsEvalMulti(net, &acc, stm, pc, psqt, scale_percent);
}

/// ZQBA: one pawn-pair row (i8, widened at apply).
inline fn pawnRow(net: *const Net, idx: usize) []const i8 {
    const h = net.hidden;
    return net.pawn_w8[idx * h ..][0..h];
}

/// ZQBA: PSQT feature index of pawn-pair row `idx` (after HalfKA and threat rows).
inline fn pawnPsqtFeature(net: *const Net, idx: usize) usize {
    return net.king_buckets * INPUTS + net.threat_inputs + idx;
}

/// Add every active pawn-pair row of perspective `persp` into `half` in the
/// canonical enumeration order, with the same deliberately NON-wrapping adds as
/// addThreatRows (a Debug overflow trap means the net is not i16-safe), and, if
/// `psqt` is given, their PSQT weights. The refresh reference and the root
/// refresh of the flip-only halves.
/// Test support: the SPLIT accumulator layout the incremental path kept before
/// the combined halves, built from scratch — per perspective a HalfKA half
/// (bias + piece rows, the refresh's canonical adds) and a threat half (zero +
/// full-threat rows + ZQBA pawn-pair rows). The combined half must equal
/// hk[p] +% th[p] lane for lane (backend FuzzWalker checks it after random moves).
pub fn splitReferenceHalves(net: *const Net, pos: *const position.Position, hk: *[2][MAX_HIDDEN]i16, th: *[2][MAX_HIDDEN]i16) void {
    std.debug.assert(net.full_threats);
    const h = net.hidden;
    var wbits: fullthreats_mod.PerspBits = undefined;
    var bbits: fullthreats_mod.PerspBits = undefined;
    fullthreats_mod.enumerateColors(pos, &wbits, &bbits);
    const sets = pawnpairs_mod.pawnSets(pos);
    const flips = fullthreats_mod.kingFlips(pos);
    inline for (.{ types.Color.white, types.Color.black }, 0..) |persp, pi| {
        for (0..h) |i| hk[pi][i] = net.feature_bias[i];
        const ctx = Accumulator.perspCtx(net, persp, pos);
        var occ = pos.occupancy();
        while (bitboard.popLsb(&occ)) |sq| {
            const p = pos.pieceAt(sq);
            const color = p.color() orelse continue;
            editAcc(&hk[pi], net, persp, ctx, color, p.pieceType(), sq.index(), true);
        }
        @memset(th[pi][0..h], 0);
        var unused: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
        addThreatBitsetRows(i8, &th[pi], net, if (pi == 0) &wbits else &bbits, &unused);
        if (net.pawn_inputs != 0) addPawnPairRows(persp, &th[pi], net, sets, if (pi == 0) flips.w else flips.b, null);
    }
}

/// The incremental side's refresh (Accumulator.refresh): wrapping adds, like every
/// other add into a ZQB9/ZQBA combined half.
fn addPawnPairRows(comptime persp: types.Color, half: *[MAX_HIDDEN]i16, net: *const Net, sets: [2]u64, flip: u6, psqt: ?*[MAX_BUCKETS]i64) void {
    var list: [pawnpairs_mod.MAX_PAIRS]u16 = undefined;
    const n = pawnpairs_mod.enumerate(persp, sets[0], sets[1], flip, &list);
    addPawnRowList(true, half, net, list[0..n], psqt);
}

/// addPawnPairRows over an explicit row list (each index < pawn_inputs).
/// `wrap` = false is the canonical-order reference (evaluateFull9WithPawnRows):
/// a Debug overflow trap there means the net is not i16-safe — see editAcc.
fn addPawnRowList(comptime wrap: bool, half: *[MAX_HIDDEN]i16, net: *const Net, rows: []const u16, psqt: ?*[MAX_BUCKETS]i64) void {
    const h = net.hidden;
    for (rows) |p| {
        const row = pawnRow(net, p);
        var i: usize = 0;
        while (i + VEC16 <= h) : (i += VEC16) {
            const wv: @Vector(VEC16, i16) = @as(@Vector(VEC16, i8), row[i..][0..VEC16].*);
            var av: @Vector(VEC16, i16) = half[i..][0..VEC16].*;
            av = if (wrap) av +% wv else av + wv;
            half[i..][0..VEC16].* = av;
        }
        while (i < h) : (i += 1) {
            if (wrap) half[i] +%= @as(i16, row[i]) else half[i] += @as(i16, row[i]);
        }
        if (psqt) |ps| addPsqtVecRaw(ps, net, pawnPsqtFeature(net, p), true);
    }
}

/// Shared output tail: readout (integer path, identical to evaluateAcc) + the PSQT
/// material head (round(psqt*scale)), then scale_percent. Used by both threats paths.
fn finishThreatsEval(net: *const Net, acc: *const Accumulator, stm: types.Color, piece_count: usize, psqt: i64, scale_percent: u16) i32 {
    const h = net.hidden;
    const bucket = net.bucketIndex(piece_count);
    const ow = net.output_weights[bucket * 2 * h ..][0 .. 2 * h];
    const us = if (stm == .white) &acc.white else &acc.black;
    const them = if (stm == .white) &acc.black else &acc.white;
    var out: i64 = screluDotPair(us[0..h], them[0..h], ow, net.qa);
    out = @divTrunc(out, net.qa);
    out += net.output_biases[bucket];
    out *= net.scale;
    out = @divTrunc(out, @as(i64, net.qa) * @as(i64, net.qb));
    // round(psqt * scale / 2^Q), half away from zero — the Q(psqt_q) integer image of
    // @round(psqt * scale).
    const q = net.psqt_q;
    const num: i64 = psqt * net.scale;
    const half_q: i64 = @as(i64, 1) << (q - 1);
    out += if (num >= 0) (num + half_q) >> q else -((-num + half_q) >> q);
    if (scale_percent != 100) out = @divTrunc(out * @as(i64, scale_percent), 100);
    return @intCast(out);
}

/// Add (sign=+1) or subtract one feature's per-bucket PSQT weights into the maintained
/// per-bucket scalars. The weights for a feature are CONTIGUOUS (layout [feat*pb + b]).
inline fn addPsqtVecRaw(dst: *[MAX_BUCKETS]i64, net: *const Net, feat: usize, comptime add: bool) void {
    const pb = net.psqt_buckets;
    if (pb == 1) {
        // Fast path for single-head nets (ZQB5/6/8/9/A): the old scalar add, one branch.
        const w: i64 = net.psqtw[feat];
        if (add) dst[0] += w else dst[0] -= w;
        return;
    }
    if (net.threat_psqt_shared) {
        const hk_n = net.king_buckets * INPUTS;
        if (feat >= hk_n) {
            if (net.pawn_psqt_bucketed) {
                const th_n = net.threat_inputs;
                if (feat < hk_n + th_n) {
                    const w: i64 = net.psqtw[feat - hk_n];
                    if (add) dst[8] += w else dst[8] -= w;
                } else {
                    const p = feat - (hk_n + th_n);
                    const wv: @Vector(8, i16) = net.psqtw16[(hk_n + p) * 8 ..][0..8].*;
                    const wide: @Vector(8, i64) = wv;
                    var acc_v: @Vector(8, i64) = dst[0..8].*;
                    acc_v = if (add) acc_v + wide else acc_v - wide;
                    dst[0..8].* = acc_v;
                }
                return;
            }
            const w: i64 = net.psqtw[feat - hk_n];
            if (add) dst[0] += w else dst[0] -= w;
            return;
        }
    }
    if (net.psqtw16.len != 0) {
        // Fast 16-byte packed 8-bucket path (ZQBB): single aligned 16-byte load + widen.
        const wv: @Vector(8, i16) = net.psqtw16[feat * 8 ..][0..8].*;
        const wide: @Vector(8, i64) = wv;
        var acc: @Vector(8, i64) = dst[0..8].*;
        acc = if (add) acc + wide else acc - wide;
        dst[0..8].* = acc;
        return;
    }
    if (pb == 8) {
        // Fallback 32-byte 8-bucket path (ZQBB with |w| > 15.5): single 32-byte load.
        const wv: @Vector(8, i32) = net.psqtw[feat * 8 ..][0..8].*;
        const wide: @Vector(8, i64) = wv;
        var acc: @Vector(8, i64) = dst[0..8].*;
        acc = if (add) acc + wide else acc - wide;
        dst[0..8].* = acc;
        return;
    }
    // General bucketed path (pb != 1, 8): ONE MAX_BUCKETS-wide load + widen + add.
    const wv: @Vector(MAX_BUCKETS, i32) = net.psqtw[feat * pb ..][0..MAX_BUCKETS].*;
    const wide: @Vector(MAX_BUCKETS, i64) = wv;
    var acc: @Vector(MAX_BUCKETS, i64) = dst.*;
    acc = if (add) acc + wide else acc - wide;
    dst.* = acc;
}

/// A threat feature's PSQT weight(s) into `dst`.
inline fn addThreatPsqt(dst: *[MAX_BUCKETS]i64, net: *const Net, base: usize, feat: usize, comptime add: bool) void {
    addPsqtVecRaw(dst, net, base + feat, add);
}

/// Sum the PSQT material weights over `persp`'s active HalfKA features (scalar lookups,
/// no accumulator row-adds) — the HalfKA part of the PSQT head (threats add their own).
fn sumHalfkaPsqt(net: *const Net, comptime persp: types.Color, pos: *const position.Position, out: *[MAX_BUCKETS]i64) void {
    out.* = [_]i64{0} ** MAX_BUCKETS;
    const ctx = Accumulator.perspCtx(net, persp, pos);
    var occ = pos.occupancy();
    while (occ != 0) {
        const sq = bitboard.popLsbUnchecked(&occ);
        const p = pos.pieceAt(sq);
        const color = p.color() orelse continue;
        addPsqtVecRaw(out, net, halfkaIndex(persp, ctx, color, p.pieceType(), @intFromEnum(sq)), true);
    }
}

// ---- ZQB5 incremental threat maintenance (the search/deploy path) ----

/// One threat feature row, typed by the net's threat weight storage: i16 rows live in
/// `feature_weights` after the HalfKA block (ZQB5); i8 rows in the separate `threat_w8`
/// (ZQB6 — half the row bytes, widened to i16 at apply). `feat` is the THREAT-relative
/// index (leanIndex). The PSQT weight for it is `psqtw[king_buckets*INPUTS + feat]` —
/// psqtw spans HalfKA+threat features in both formats.
inline fn threatRowT(comptime T: type, net: *const Net, feat: usize) []const T {
    if (T == i8) {
        const th = net.threat_hidden;
        return net.threat_w8[feat * th ..][0..th];
    }
    const h = net.hidden;
    return net.feature_weights[(net.king_buckets * INPUTS + feat) * h ..][0..h];
}

/// Deferred threat row-adds for ONE perspective half: toggles collect row slices here
/// and `flush` applies them all in a single fused accumulator pass (1 read + 1 write of
/// the half instead of one RMW per row — the row-add bucket is memory-traffic-bound).
/// Wrapping ops: integer add/sub commute mod 2^16 and the final accumulator is i16-safe,
/// so the fused result is bit-exact with the sequential per-row applies it replaces.
/// Generic over the row weight type (i16 for ZQB5, i8 for ZQB6 — widened per chunk).
fn PendingThreatRowsT(comptime T: type) type {
    return struct {
        const Self = @This();
        // i8 batches hold up to 48 rows per direction so 2-square moves
        // (`emitMoveDeltaRay2Ordered`, bounded at <= 30 adds / <= 46 subs < 48)
        // never overflow and need no mid-walk `flushInto` calls (which would
        // clobber caller-saved YMM registers and spill ClassBoard/RayFocus).
        // i16 finny batches never exceed 32 (at most 32 pieces on a board).
        const MAX = if (T == i8) 48 else 32;
        // Every logged row has the same `h`, carried once by the flush call.
        // Keep only its address: push order and every indexed row value are
        // unchanged, so wrapping add/sub order and the resulting i16 lanes are
        // bit-identical while the hot logs use an 8-byte rather than 16-byte stride.
        // One slot past MAX for i16: finnySync appends branch-free (store, then a
        // conditional count increment) and may store once past the last row.
        const CAP = if (T == i16) MAX + 1 else MAX;
        adds: [CAP][*]const T = undefined,
        subs: [CAP][*]const T = undefined,
        na: usize = 0,
        ns: usize = 0,

        /// Empty-init WITHOUT `.{}`: only the counts are meaningful state (the
        /// adds/subs slice arrays are always written before read), but a `.{}`
        /// init zero-fills the whole 1040-byte struct — measured as two memset
        /// calls (~2KB of dead stack stores) per applyDirect, i.e. per
        /// materialized move. Callers declare the struct `undefined` and call
        /// this instead.
        inline fn initEmpty(self: *Self) void {
            self.na = 0;
            self.ns = 0;
        }

        inline fn widen(v: @Vector(VEC16, T)) @Vector(VEC16, i16) {
            return if (T == i16) v else @as(@Vector(VEC16, i16), v);
        }

        /// i8 rows (threat and pawn-pair rows, streamed from multi-MB tables):
        /// while the fused pass works on the U*VEC16-byte chunk at `i`, prefetch
        /// the chunk fullthreats.ROW_PREFETCH_BYTES further on. The row heads
        /// were prefetched when the threat toggle was logged (toggleLogged).
        /// Performance only: past the row end it touches the next row or the
        /// allocation's tail, which a prefetch may do without faulting.
        inline fn prefetchRowAheadU(comptime U: usize, row: [*]const T, i: usize) void {
            inline for (0..(U * VEC16) / 64) |l|
                @prefetch(row + i + fullthreats_mod.ROW_PREFETCH_BYTES + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
        }

        inline fn prefetchRowAhead(row: [*]const T, i: usize) void {
            prefetchRowAheadU(8, row, i);
        }

        inline fn pushAdd(self: *Self, half: *[MAX_HIDDEN]i16, h: usize, row: []const T) void {
            // Overflow flush is COLD (32 pending rows mid-delta): keep it an out-of-line
            // call so the big fused-pass body never inlines into the push sites.
            if (self.na == MAX) {
                @branchHint(.cold);
                @call(.never_inline, flush, .{ self, half, h });
            }
            self.adds[self.na] = row.ptr;
            self.na += 1;
        }

        inline fn pushSub(self: *Self, half: *[MAX_HIDDEN]i16, h: usize, row: []const T) void {
            if (self.ns == MAX) {
                @branchHint(.cold);
                @call(.never_inline, flush, .{ self, half, h });
            }
            self.subs[self.ns] = row.ptr;
            self.ns += 1;
        }

        fn flush(self: *Self, half: *[MAX_HIDDEN]i16, h: usize) void {
            if (self.na == 0 and self.ns == 0) return;
            self.flushInto(half, half, h);
        }

        inline fn flushTile(self: *Self, comptime do_prefetch: bool, dst: [*]i16, src: [*]const i16, i: usize) void {
            const U = 8;
            // Tile-relative pointers: per-vector offsets as displacements.
            const sp: [*]const i16 = src + i;
            const dp: [*]i16 = dst + i;
            var acc: [U]@Vector(VEC16, i16) = undefined;
            inline for (0..U) |u| acc[u] = sp[u * VEC16 ..][0..VEC16].*;
            for (self.adds[0..self.na]) |row| {
                if (comptime do_prefetch) prefetchRowAhead(row, i);
                const r = row + i;
                inline for (0..U) |u| acc[u] +%= widen(r[u * VEC16 ..][0..VEC16].*);
            }
            for (self.subs[0..self.ns]) |row| {
                if (comptime do_prefetch) prefetchRowAhead(row, i);
                const r = row + i;
                inline for (0..U) |u| acc[u] -%= widen(r[u * VEC16 ..][0..VEC16].*);
            }
            inline for (0..U) |u| dp[u * VEC16 ..][0..VEC16].* = acc[u];
        }

        /// dst = src + pending adds - pending subs in ONE fused pass (dst may alias
        /// src — that is exactly `flush`). With dst != src this fuses a parent->child
        /// half COPY into the flush: read src + row adds + write dst, replacing the
        /// copyHalf-then-flush 2-pass scheme (which read+wrote dst twice). The loads
        /// read the same values the copy would have staged and the add order is
        /// unchanged -> bit-exact. Unlike flush, no early return: with zero pending
        /// rows this must still perform the copy. Resets the pending counts.
        fn flushInto(self: *Self, dst: [*]i16, src: [*]const i16, h: usize) align(64) callconv(kernel_cc) void { // align(64): pins hot entry placement (layout stability, not call speed)
            var i: usize = 0;
            // 8-wide chunk unroll: 8 accumulator vectors stay live across the row loop,
            // so each row iteration does 8 loads+adds per loop-overhead set (vs 1 in the
            // naive nesting — the overhead tripled the op count) and the row pointer is
            // loaded once per row per super-chunk. h=768 at VEC16=32 -> 3 super-chunks.
            // Stop prefetching once `i + U*VEC16 + ROW_PREFETCH_BYTES > h` so the tail
            // tiles do not prefetch past the end of each i8 row into unrelated rows.
            const U = 8;
            if (comptime T == i8) {
                while (i + U * VEC16 + fullthreats_mod.ROW_PREFETCH_BYTES <= h) : (i += U * VEC16) {
                    self.flushTile(true, dst, src, i);
                }
            }
            while (i + U * VEC16 <= h) : (i += U * VEC16) {
                self.flushTile(false, dst, src, i);
            }
            while (i + VEC16 <= h) : (i += VEC16) {
                var av: @Vector(VEC16, i16) = (src + i)[0..VEC16].*;
                for (self.adds[0..self.na]) |row| av +%= widen((row + i)[0..VEC16].*);
                for (self.subs[0..self.ns]) |row| av -%= widen((row + i)[0..VEC16].*);
                (dst + i)[0..VEC16].* = av;
            }
            while (i < h) : (i += 1) {
                var v = src[i];
                for (self.adds[0..self.na]) |row| v +%= @as(i16, row[i]);
                for (self.subs[0..self.ns]) |row| v -%= @as(i16, row[i]);
                dst[i] = v;
            }
            self.na = 0;
            self.ns = 0;
        }

        /// Push variants for the copy-fused pattern (FullThreatState.applyDirect): rows collect
        /// against a SOURCE half (`src.*`, initially the parent) that differs from
        /// `dst` (the child) until the first flush. The overflow flush is COLD (>MAX
        /// pending one direction mid-delta; never observed — mean churn ~14): it
        /// materializes dst = src + pending early and redirects src to dst, after
        /// which further flushes are dst-in-place exactly like flush. On Windows the
        /// cold flush goes through a default-convention trampoline: the Win64
        /// functions that inline the push helpers (emitMoveDelta) would otherwise
        /// save xmm6-15 on every call for this rare kernel_cc call.
        const overflow_flush = if (kernel_sysv) flushIntoCold else flushInto;
        fn flushIntoCold(self: *Self, dst: [*]i16, src: [*]const i16, h: usize) void {
            @branchHint(.cold);
            self.flushInto(dst, src, h);
        }

        inline fn pushAddFrom(self: *Self, dst: *[MAX_HIDDEN]i16, src: **const [MAX_HIDDEN]i16, h: usize, row: []const T) void {
            if (self.na == MAX) {
                @branchHint(.cold);
                @call(.never_inline, overflow_flush, .{ self, dst, src.*, h });
                src.* = dst;
            }
            self.adds[self.na] = row.ptr;
            self.na += 1;
        }

        inline fn pushSubFrom(self: *Self, dst: *[MAX_HIDDEN]i16, src: **const [MAX_HIDDEN]i16, h: usize, row: []const T) void {
            if (self.ns == MAX) {
                @branchHint(.cold);
                @call(.never_inline, overflow_flush, .{ self, dst, src.*, h });
                src.* = dst;
            }
            self.subs[self.ns] = row.ptr;
            self.ns += 1;
        }

        inline fn pushAddFromPtr(self: *Self, dst: [*]i16, src: *[*]const i16, h: usize, row: [*]const T) void {
            if (self.na == MAX) {
                @branchHint(.cold);
                @call(.never_inline, overflow_flush, .{ self, dst, src.*, h });
                src.* = dst;
            }
            self.adds[self.na] = row;
            self.na += 1;
        }

        inline fn pushSubFromPtr(self: *Self, dst: [*]i16, src: *[*]const i16, h: usize, row: [*]const T) void {
            if (self.ns == MAX) {
                @branchHint(.cold);
                @call(.never_inline, overflow_flush, .{ self, dst, src.*, h });
                src.* = dst;
            }
            self.subs[self.ns] = row;
            self.ns += 1;
        }

        /// Unchecked append for callers whose total per-direction count is
        /// mathematically bounded strictly below `MAX` (e.g. 2-square moves in
        /// `emitMoveDeltaRay2Ordered`, <= 30 adds / <= 46 subs < 48). Emits zero
        /// branches and zero function calls so YMM registers stay live across the walk.
        inline fn pushAddUnchecked(self: *Self, row: [*]const T) void {
            std.debug.assert(self.na < MAX);
            self.adds[self.na] = row;
            self.na += 1;
        }

        inline fn pushSubUnchecked(self: *Self, row: [*]const T) void {
            std.debug.assert(self.ns < MAX);
            self.subs[self.ns] = row;
            self.ns += 1;
        }

        /// flushInto with TWO destinations: dst_a and dst_b both receive
        /// src + adds - subs from the same single fused pass (dst_a may alias
        /// src — chunks are read before either store). Fuses a cache-entry
        /// update (dst_a, in place) with the entry->consumer copy (dst_b),
        /// replacing flush-then-copyHalf's extra full read+write of the half.
        /// Same adds, dst_b = a copy of the final dst_a values -> bit-exact.
        /// No early return (the copy must always run). Resets pending counts.
        fn flushIntoDual(self: *Self, dst_a: *[MAX_HIDDEN]i16, dst_b: *[MAX_HIDDEN]i16, src: *const [MAX_HIDDEN]i16, h: usize) callconv(kernel_cc) void {
            var i: usize = 0;
            const U = 8;
            while (i + U * VEC16 <= h) : (i += U * VEC16) {
                var acc: [U]@Vector(VEC16, i16) = undefined;
                inline for (0..U) |u| acc[u] = src[i + u * VEC16 ..][0..VEC16].*;
                for (self.adds[0..self.na]) |row| {
                    inline for (0..U) |u| acc[u] +%= widen(row[i + u * VEC16 ..][0..VEC16].*);
                }
                for (self.subs[0..self.ns]) |row| {
                    inline for (0..U) |u| acc[u] -%= widen(row[i + u * VEC16 ..][0..VEC16].*);
                }
                inline for (0..U) |u| dst_a[i + u * VEC16 ..][0..VEC16].* = acc[u];
                inline for (0..U) |u| dst_b[i + u * VEC16 ..][0..VEC16].* = acc[u];
            }
            while (i + VEC16 <= h) : (i += VEC16) {
                var av: @Vector(VEC16, i16) = src[i..][0..VEC16].*;
                for (self.adds[0..self.na]) |row| av +%= widen(row[i..][0..VEC16].*);
                for (self.subs[0..self.ns]) |row| av -%= widen(row[i..][0..VEC16].*);
                dst_a[i..][0..VEC16].* = av;
                dst_b[i..][0..VEC16].* = av;
            }
            while (i < h) : (i += 1) {
                var v = src[i];
                for (self.adds[0..self.na]) |row| v +%= @as(i16, row[i]);
                for (self.subs[0..self.ns]) |row| v -%= @as(i16, row[i]);
                dst_a[i] = v;
                dst_b[i] = v;
            }
            self.na = 0;
            self.ns = 0;
        }
    };
}

/// ZQB9/ZQBA combined accumulator (one half per perspective holds HalfKA + threat
/// + pawn-pair rows): `dst = src + Σ hadd[0..na] - Σ hsub[0..ns] + pend's i8 rows`
/// in ONE pass (read src, add every row, write dst once) — the move's HalfKA rows
/// (i16, comptime counts) and its threat/pawn-pair rows (i8, widened per chunk),
/// where separate HalfKA and threat halves each took their own read+write pass.
/// dst may alias src. Wrapping ops and an i16-safe final value: bit-exact with any
/// order of the same adds. Resets pend's counts.
/// Cold remainder tail for `CombinedFlush` when `h` is not a multiple of
/// `8 * VEC16` (never executes for ZQBC v3 `th = 1024`, `len_b = 512`).
/// Kept out-of-line so LLVM does not emit ~1.7 KB of auto-vectorized scalar
/// tail inside every `(na, ns)` specialization or split Loop 1 from Loop 2.
inline fn widenHalfka(comptime HK: type, vec: @Vector(VEC16, HK)) @Vector(VEC16, i16) {
    return if (HK == i8) PendingThreatRowsT(i8).widen(vec) else vec;
}

/// Finny-sync HalfKA rows (the piece diff between a king-bucket finny entry's
/// snapshot and the board) are the coldest loads of a king move: a bucket the
/// king just entered has its 1.2 MB row block out of cache. They used to be
/// streamed with no software prefetch, and on a 30-position fixed-node profile
/// crossFlushRange took ~30% of the engine's demand DRAM fills, ~58% of them on
/// the new bucket's rows alone. Prefetch-only; no value changes.
/// Head: the first two 128-byte chunks of every pending row, before the column
/// walk starts; Ahead: the chunk two steps ahead, as `prefetchRowAhead` does for
/// the threat rows. i16 (legacy) rows keep the old behaviour.
inline fn prefetchFinnyRowsHead(comptime HK: type, q: *const PendingThreatRowsT(HK)) void {
    if (comptime HK != i8) return;
    for (q.adds[0..q.na]) |row| {
        inline for (0..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l| @prefetch(row + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
    }
    for (q.subs[0..q.ns]) |row| {
        inline for (0..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l| @prefetch(row + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
    }
}

inline fn prefetchFinnyRowAhead(comptime HK: type, row: [*]const HK, i: usize) void {
    if (comptime HK != i8) return;
    PendingThreatRowsT(i8).prefetchRowAhead(row, i);
}

noinline fn combinedFlushTailT(
    comptime HK: type,
    pend: *PendingThreatRowsT(i8),
    dst: [*]i16,
    src: [*]const i16,
    start_i: usize,
    h: usize,
    a0: [*]const HK,
    a1: [*]const HK,
    na: usize,
    s0: [*]const HK,
    s1: [*]const HK,
    ns: usize,
) void {
    @branchHint(.cold);
    const P = PendingThreatRowsT(i8);
    const hadd = [2][*]const HK{ a0, a1 };
    const hsub = [2][*]const HK{ s0, s1 };
    var i = start_i;
    while (i + VEC16 <= h) : (i += VEC16) {
        var av: @Vector(VEC16, i16) = (src + i)[0..VEC16].*;
        for (0..na) |k| av +%= widenHalfka(HK, (hadd[k] + i)[0..VEC16].*);
        for (0..ns) |k| av -%= widenHalfka(HK, (hsub[k] + i)[0..VEC16].*);
        for (pend.adds[0..pend.na]) |row| av +%= P.widen((row + i)[0..VEC16].*);
        for (pend.subs[0..pend.ns]) |row| av -%= P.widen((row + i)[0..VEC16].*);
        (dst + i)[0..VEC16].* = av;
    }
    while (i < h) : (i += 1) {
        var v = src[i];
        for (0..na) |k| v +%= @as(i16, hadd[k][i]);
        for (0..ns) |k| v -%= @as(i16, hsub[k][i]);
        for (pend.adds[0..pend.na]) |row| v +%= @as(i16, row[i]);
        for (pend.subs[0..pend.ns]) |row| v -%= @as(i16, row[i]);
        dst[i] = v;
    }
}

fn CombinedFlushT(comptime HK: type, comptime na: usize, comptime ns: usize) type {
    return struct {
        inline fn flushTile(comptime U: usize, comptime do_prefetch: bool, pend: *PendingThreatRowsT(i8), dst: [*]i16, src: [*]const i16, i: usize, hadd: *const [2][*]const HK, hsub: *const [2][*]const HK) void {
            const P = PendingThreatRowsT(i8);
            const sp: [*]const i16 = src + i;
            const dp: [*]i16 = dst + i;
            var acc: [U]@Vector(VEC16, i16) = undefined;
            inline for (0..U) |u| acc[u] = sp[u * VEC16 ..][0..VEC16].*;
            inline for (0..na) |k| {
                const r = hadd[k] + i;
                inline for (0..U) |u| acc[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
            }
            inline for (0..ns) |k| {
                const r = hsub[k] + i;
                inline for (0..U) |u| acc[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
            }
            // Prefetch HalfKA rows two tiles ahead (all 64B cache lines of the
            // tile) for i8 nets: under multi-worker DRAM load the L2 adjacent-line
            // prefetcher does not cover odd +64B lines, and tiles `th-256`/`th-128`
            // directly warm Block B `[th..th+256)` for `FlushHalfkaOnlyT` right
            // after. Legacy i16 keeps the 1-tile-ahead stride-pair prefetch.
            if (comptime HK == i8) {
                inline for (0..na) |k| P.prefetchRowAheadU(U, hadd[k], i);
                inline for (0..ns) |k| P.prefetchRowAheadU(U, hsub[k], i);
            } else if (comptime do_prefetch) {
                const next_i = i + U * VEC16;
                const hk_pairs = (U * VEC16 * @sizeOf(HK)) / 128;
                const hk_step = 128 / @sizeOf(HK);
                inline for (0..na) |k| {
                    inline for (0..hk_pairs) |l| @prefetch(hadd[k] + next_i + hk_step * l, .{ .rw = .read, .locality = 3, .cache = .data });
                }
                inline for (0..ns) |k| {
                    inline for (0..hk_pairs) |l| @prefetch(hsub[k] + next_i + hk_step * l, .{ .rw = .read, .locality = 3, .cache = .data });
                }
            }
            for (pend.adds[0..pend.na]) |row| {
                if (comptime do_prefetch) P.prefetchRowAheadU(U, row, i);
                const r = row + i;
                inline for (0..U) |u| acc[u] +%= P.widen(r[u * VEC16 ..][0..VEC16].*);
            }
            for (pend.subs[0..pend.ns]) |row| {
                if (comptime do_prefetch) P.prefetchRowAheadU(U, row, i);
                const r = row + i;
                inline for (0..U) |u| acc[u] -%= P.widen(r[u * VEC16 ..][0..VEC16].*);
            }
            inline for (0..U) |u| dp[u * VEC16 ..][0..VEC16].* = acc[u];
        }

        fn run(pend: *PendingThreatRowsT(i8), dst: [*]i16, src: [*]const i16, h: usize, hadd: *const [2][*]const HK, hsub: *const [2][*]const HK) align(64) callconv(kernel_cc) void {
            const U = 8;
            // Warm the remaining lines of the first two i8 HalfKA tiles
            // (`+64, +128, +192`; `+0` was already prefetched at move setup).
            if (comptime HK == i8) {
                inline for (0..na) |k| {
                    inline for (1..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l| {
                        @prefetch(hadd[k] + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
                    }
                }
                inline for (0..ns) |k| {
                    inline for (1..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l| {
                        @prefetch(hsub[k] + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
                    }
                }
            }
            var i: usize = 0;
            while (i + U * VEC16 + fullthreats_mod.ROW_PREFETCH_BYTES <= h) : (i += U * VEC16) {
                flushTile(U, true, pend, dst, src, i, hadd, hsub);
            }
            while (i + U * VEC16 <= h) : (i += U * VEC16) {
                flushTile(U, false, pend, dst, src, i, hadd, hsub);
            }
            if (i < h) {
                @branchHint(.cold);
                combinedFlushTailT(
                    HK,
                    pend,
                    dst,
                    src,
                    i,
                    h,
                    hadd[0],
                    if (na > 1) hadd[1] else undefined,
                    na,
                    hsub[0],
                    if (ns > 1) hsub[1] else undefined,
                    ns,
                );
            }
            pend.na = 0;
            pend.ns = 0;
        }
    };
}

fn CombinedFlush(comptime na: usize, comptime ns: usize) type {
    return CombinedFlushT(i16, na, ns);
}

noinline fn flushHalfkaOnlyTailT(
    comptime HK: type,
    dst: [*]i16,
    src: [*]const i16,
    start_i: usize,
    len: usize,
    a0: [*]const HK,
    a1: [*]const HK,
    na: usize,
    s0: [*]const HK,
    s1: [*]const HK,
    ns: usize,
) void {
    @branchHint(.cold);
    const V = @Vector(VEC16, i16);
    const add_b = [2][*]const HK{ a0, a1 };
    const sub_b = [2][*]const HK{ s0, s1 };
    var i = start_i;
    const U8 = 8;
    while (i + U8 * VEC16 <= len) : (i += U8 * VEC16) {
        const sp: [*]const i16 = src + i;
        const dp: [*]i16 = dst + i;
        var acc: [U8]V = undefined;
        inline for (0..U8) |u| acc[u] = sp[u * VEC16 ..][0..VEC16].*;
        for (0..na) |k| {
            const r = add_b[k] + i;
            inline for (0..U8) |u| acc[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
        }
        for (0..ns) |k| {
            const r = sub_b[k] + i;
            inline for (0..U8) |u| acc[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
        }
        inline for (0..U8) |u| dp[u * VEC16 ..][0..VEC16].* = acc[u];
    }
    while (i + VEC16 <= len) : (i += VEC16) {
        var av: V = (src + i)[0..VEC16].*;
        for (0..na) |k| av +%= widenHalfka(HK, (add_b[k] + i)[0..VEC16].*);
        for (0..ns) |k| av -%= widenHalfka(HK, (sub_b[k] + i)[0..VEC16].*);
        (dst + i)[0..VEC16].* = av;
    }
    while (i < len) : (i += 1) {
        var v = src[i];
        for (0..na) |k| v +%= @as(i16, add_b[k][i]);
        for (0..ns) |k| v -%= @as(i16, sub_b[k][i]);
        dst[i] = v;
    }
}

fn FlushHalfkaOnlyT(comptime HK: type, comptime na: usize, comptime ns: usize) type {
    return struct {
        noinline fn run(
            half: [*]i16,
            parent_half: [*]const i16,
            th: usize,
            h: usize,
            hadd: *const [2][*]const HK,
            hsub: *const [2][*]const HK,
            ovf: if (HK == i8) [*]const u32 else usize,
        ) align(64) callconv(kernel_cc) void {
            const dst: [*]i16 = half + th;
            const src: [*]const i16 = parent_half + th;
            const len: usize = h - th;
            const V = @Vector(VEC16, i16);
            var add_b: [na][*]const HK = undefined;
            var sub_b: [ns][*]const HK = undefined;
            const pf_lines: usize = 4;
            const pf_step: usize = if (HK == i8) 64 else 128 / @sizeOf(HK);
            inline for (0..na) |k| {
                add_b[k] = hadd[k] + th;
                if (len >= 512) {
                    inline for (0..pf_lines) |l| @prefetch(add_b[k] + 256 + pf_step * l, .{ .rw = .read, .locality = 3, .cache = .data });
                }
                if (comptime HK == i8) @prefetch(hadd[k] + h, .{ .rw = .read, .locality = 3, .cache = .data });
            }
            inline for (0..ns) |k| {
                sub_b[k] = hsub[k] + th;
                if (len >= 512) {
                    inline for (0..pf_lines) |l| @prefetch(sub_b[k] + 256 + pf_step * l, .{ .rw = .read, .locality = 3, .cache = .data });
                }
                if (comptime HK == i8) @prefetch(hsub[k] + h, .{ .rw = .read, .locality = 3, .cache = .data });
            }
            var i: usize = 0;
            const U: usize = if (HK == i8) 8 else 16;
            while (i + U * VEC16 <= len) : (i += U * VEC16) {
                const sp: [*]const i16 = src + i;
                const dp: [*]i16 = dst + i;
                var acc: [U]V = undefined;
                inline for (0..U) |u| acc[u] = sp[u * VEC16 ..][0..VEC16].*;
                inline for (0..na) |k| {
                    const r = add_b[k] + i;
                    inline for (0..U) |u| acc[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                }
                inline for (0..ns) |k| {
                    const r = sub_b[k] + i;
                    inline for (0..U) |u| acc[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                }
                inline for (0..U) |u| dp[u * VEC16 ..][0..VEC16].* = acc[u];
            }
            if (i < len) {
                @branchHint(.cold);
                flushHalfkaOnlyTailT(
                    HK,
                    dst,
                    src,
                    i,
                    len,
                    add_b[0],
                    if (na > 1) add_b[1] else undefined,
                    na,
                    sub_b[0],
                    if (ns > 1) sub_b[1] else undefined,
                    ns,
                );
            }
            if (comptime HK == i8) {
                inline for (0..na) |k| applyHalfkaOutliersFast7(half, hadd[k], h, ovf, true);
                inline for (0..ns) |k| applyHalfkaOutliersFast7(half, hsub[k], h, ovf, false);
            }
        }
    };
}

fn FlushHalfkaOnly(comptime na: usize, comptime ns: usize) type {
    return FlushHalfkaOnlyT(i16, na, ns);
}

/// The king-bucket-crossing twin of CombinedFlush for the mover perspective
/// (threat mirror unchanged): `fa`/`fb` are the finny entries of the OLD and NEW
/// bucket, brought to the parent's and the child's pieces by their pending rows
/// `qa`/`qb` (stored back, as finnyRefresh does), and
///   dst = src - fa' + fb' + pend's i8 rows.
/// src = HalfKA(old bucket, parent pieces) + the parent's threat part (mod 2^16)
/// and fa' is exactly that HalfKA term, so dst = the new bucket's HalfKA half +
/// the child's threat part: wrapping ops, i16-safe final value -> bit-exact.
/// dst may alias src. Resets all three pending counts.
inline fn crossFlushT(comptime HK: type, pend: *PendingThreatRowsT(i8), dst: [*]i16, src: [*]const i16, h: usize, fa: [*]i16, qa: *PendingThreatRowsT(HK), fb: [*]i16, qb: *PendingThreatRowsT(HK)) void {
    crossFlushRangeT(HK, pend, dst, src, h, fa, qa, fb, qb, true);
}

fn crossFlush(pend: *PendingThreatRowsT(i8), dst: [*]i16, src: [*]const i16, h: usize, fa: [*]i16, qa: *PendingThreatRowsT(i16), fb: [*]i16, qb: *PendingThreatRowsT(i16)) callconv(kernel_cc) void {
    crossFlushRangeT(i16, pend, dst, src, h, fa, qa, fb, qb, true);
}

noinline fn crossFlushRangeTailT(
    comptime HK: type,
    pend: *PendingThreatRowsT(i8),
    dst: [*]i16,
    src: [*]const i16,
    start_i: usize,
    limit: usize,
    fa: [*]i16,
    qa: *PendingThreatRowsT(HK),
    fb: [*]i16,
    qb: *PendingThreatRowsT(HK),
) void {
    @branchHint(.cold);
    const P = PendingThreatRowsT(i8);
    const V = @Vector(VEC16, i16);
    const U = 8;
    var i = start_i;
    while (i + U * VEC16 <= limit) : (i += U * VEC16) {
        inline for (.{ .{ fa, qa }, .{ fb, qb } }) |fq| {
            if (fq[1].na != 0 or fq[1].ns != 0) {
                const e: [*]i16 = fq[0] + i;
                var t: [U]V = undefined;
                inline for (0..U) |u| t[u] = e[u * VEC16 ..][0..VEC16].*;
                for (fq[1].adds[0..fq[1].na]) |row| {
                    const r = row + i;
                    inline for (0..U) |u| t[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                }
                for (fq[1].subs[0..fq[1].ns]) |row| {
                    const r = row + i;
                    inline for (0..U) |u| t[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                }
                inline for (0..U) |u| e[u * VEC16 ..][0..VEC16].* = t[u];
            }
        }
        const sp: [*]const i16 = src + i;
        const ap: [*]const i16 = fa + i;
        const bp: [*]const i16 = fb + i;
        const dp: [*]i16 = dst + i;
        var acc: [U]V = undefined;
        inline for (0..U) |u| {
            const o = u * VEC16;
            acc[u] = @as(V, sp[o..][0..VEC16].*) -% @as(V, ap[o..][0..VEC16].*) +% @as(V, bp[o..][0..VEC16].*);
        }
        for (pend.adds[0..pend.na]) |row| {
            const r = row + i;
            inline for (0..U) |u| acc[u] +%= P.widen(r[u * VEC16 ..][0..VEC16].*);
        }
        for (pend.subs[0..pend.ns]) |row| {
            const r = row + i;
            inline for (0..U) |u| acc[u] -%= P.widen(r[u * VEC16 ..][0..VEC16].*);
        }
        inline for (0..U) |u| dp[u * VEC16 ..][0..VEC16].* = acc[u];
    }
    while (i + VEC16 <= limit) : (i += VEC16) {
        var a: V = (fa + i)[0..VEC16].*;
        for (qa.adds[0..qa.na]) |row| a +%= widenHalfka(HK, (row + i)[0..VEC16].*);
        for (qa.subs[0..qa.ns]) |row| a -%= widenHalfka(HK, (row + i)[0..VEC16].*);
        (fa + i)[0..VEC16].* = a;
        var b: V = (fb + i)[0..VEC16].*;
        for (qb.adds[0..qb.na]) |row| b +%= widenHalfka(HK, (row + i)[0..VEC16].*);
        for (qb.subs[0..qb.ns]) |row| b -%= widenHalfka(HK, (row + i)[0..VEC16].*);
        (fb + i)[0..VEC16].* = b;
        var av: V = @as(V, (src + i)[0..VEC16].*) -% a +% b;
        for (pend.adds[0..pend.na]) |row| av +%= P.widen((row + i)[0..VEC16].*);
        for (pend.subs[0..pend.ns]) |row| av -%= P.widen((row + i)[0..VEC16].*);
        (dst + i)[0..VEC16].* = av;
    }
    while (i < limit) : (i += 1) {
        var a = fa[i];
        for (qa.adds[0..qa.na]) |row| a +%= @as(i16, row[i]);
        for (qa.subs[0..qa.ns]) |row| a -%= @as(i16, row[i]);
        fa[i] = a;
        var b = fb[i];
        for (qb.adds[0..qb.na]) |row| b +%= @as(i16, row[i]);
        for (qb.subs[0..qb.ns]) |row| b -%= @as(i16, row[i]);
        fb[i] = b;
        var v = src[i] -% a +% b;
        for (pend.adds[0..pend.na]) |row| v +%= @as(i16, row[i]);
        for (pend.subs[0..pend.ns]) |row| v -%= @as(i16, row[i]);
        dst[i] = v;
    }
}

inline fn crossFlushRangeT(
    comptime HK: type,
    pend: *PendingThreatRowsT(i8),
    dst: [*]i16,
    src: [*]const i16,
    limit: usize,
    fa: [*]i16,
    qa: *PendingThreatRowsT(HK),
    fb: [*]i16,
    qb: *PendingThreatRowsT(HK),
    reset_q: bool,
) void {
    const Impl = struct {
        fn run(
            p: *PendingThreatRowsT(i8),
            d: [*]i16,
            s: [*]const i16,
            lim: usize,
            faa: [*]i16,
            qaa: *PendingThreatRowsT(HK),
            fbb: [*]i16,
            qbb: *PendingThreatRowsT(HK),
            rq: bool,
        ) align(64) callconv(kernel_cc) void {
            const P = PendingThreatRowsT(i8);
            const V = @Vector(VEC16, i16);
            const U = 8;
            const UF = if (HK == i8) U else 2 * U;
            prefetchFinnyRowsHead(HK, qaa);
            prefetchFinnyRowsHead(HK, qbb);
            var i: usize = 0;
            while (i + UF * VEC16 <= lim) : (i += UF * VEC16) {
                inline for (.{ .{ faa, qaa }, .{ fbb, qbb } }) |fq| {
                    if (fq[1].na != 0 or fq[1].ns != 0) {
                        const e: [*]i16 = fq[0] + i;
                        var t: [UF]V = undefined;
                        inline for (0..UF) |u| t[u] = e[u * VEC16 ..][0..VEC16].*;
                        for (fq[1].adds[0..fq[1].na]) |row| {
                            prefetchFinnyRowAhead(HK, row, i);
                            const r = row + i;
                            inline for (0..UF) |u| t[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                        }
                        for (fq[1].subs[0..fq[1].ns]) |row| {
                            prefetchFinnyRowAhead(HK, row, i);
                            const r = row + i;
                            inline for (0..UF) |u| t[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                        }
                        inline for (0..UF) |u| e[u * VEC16 ..][0..VEC16].* = t[u];
                    }
                }
                inline for (0..UF / U) |sub| {
                    const j = i + sub * U * VEC16;
                    const sp: [*]const i16 = s + j;
                    const ap: [*]const i16 = faa + j;
                    const bp: [*]const i16 = fbb + j;
                    const dp: [*]i16 = d + j;
                    var acc: [U]V = undefined;
                    inline for (0..U) |u| {
                        const o = u * VEC16;
                        acc[u] = @as(V, sp[o..][0..VEC16].*) -% @as(V, ap[o..][0..VEC16].*) +% @as(V, bp[o..][0..VEC16].*);
                    }
                    if (j + U * VEC16 + fullthreats_mod.ROW_PREFETCH_BYTES <= lim) {
                        for (p.adds[0..p.na]) |row| {
                            P.prefetchRowAhead(row, j);
                            const r = row + j;
                            inline for (0..U) |u| acc[u] +%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                        }
                        for (p.subs[0..p.ns]) |row| {
                            P.prefetchRowAhead(row, j);
                            const r = row + j;
                            inline for (0..U) |u| acc[u] -%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                        }
                    } else {
                        for (p.adds[0..p.na]) |row| {
                            const r = row + j;
                            inline for (0..U) |u| acc[u] +%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                        }
                        for (p.subs[0..p.ns]) |row| {
                            const r = row + j;
                            inline for (0..U) |u| acc[u] -%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                        }
                    }
                    inline for (0..U) |u| dp[u * VEC16 ..][0..VEC16].* = acc[u];
                }
            }
            if (i < lim) {
                @branchHint(.cold);
                crossFlushRangeTailT(HK, p, d, s, i, lim, faa, qaa, fbb, qbb);
            }
            p.na = 0;
            p.ns = 0;
            if (rq) {
                qaa.na = 0;
                qaa.ns = 0;
                qbb.na = 0;
                qbb.ns = 0;
            }
        }
    };
    Impl.run(pend, dst, src, limit, fa, qa, fb, qb, reset_q);
}

fn crossFlushRange(pend: *PendingThreatRowsT(i8), dst: [*]i16, src: [*]const i16, limit: usize, fa: [*]i16, qa: *PendingThreatRowsT(i16), fb: [*]i16, qb: *PendingThreatRowsT(i16), reset_q: bool) callconv(kernel_cc) void {
    crossFlushRangeT(i16, pend, dst, src, limit, fa, qa, fb, qb, reset_q);
}

noinline fn crossFlushBlockBOnlyTailT(
    comptime HK: type,
    dst: [*]i16,
    src_parent: [*]const i16,
    start_ib: usize,
    h: usize,
    fa: [*]i16,
    qa: *PendingThreatRowsT(HK),
    fb: [*]i16,
    qb: *PendingThreatRowsT(HK),
) void {
    @branchHint(.cold);
    const V = @Vector(VEC16, i16);
    const U = 8;
    var ib = start_ib;
    while (ib + U * VEC16 <= h) : (ib += U * VEC16) {
        inline for (.{ .{ fa, qa }, .{ fb, qb } }) |fq| {
            if (fq[1].na != 0 or fq[1].ns != 0) {
                const e: [*]i16 = fq[0] + ib;
                var t: [U]V = undefined;
                inline for (0..U) |u| t[u] = e[u * VEC16 ..][0..VEC16].*;
                for (fq[1].adds[0..fq[1].na]) |row| {
                    const r = row + ib;
                    inline for (0..U) |u| t[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                }
                for (fq[1].subs[0..fq[1].ns]) |row| {
                    const r = row + ib;
                    inline for (0..U) |u| t[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                }
                inline for (0..U) |u| e[u * VEC16 ..][0..VEC16].* = t[u];
            }
        }
        const sp: [*]const i16 = src_parent + ib;
        const ap: [*]const i16 = fa + ib;
        const bp: [*]const i16 = fb + ib;
        const dp: [*]i16 = dst + ib;
        inline for (0..U) |u| {
            const o = u * VEC16;
            dp[o..][0..VEC16].* = @as(V, sp[o..][0..VEC16].*) -% @as(V, ap[o..][0..VEC16].*) +% @as(V, bp[o..][0..VEC16].*);
        }
    }
    while (ib + VEC16 <= h) : (ib += VEC16) {
        var a: V = (fa + ib)[0..VEC16].*;
        for (qa.adds[0..qa.na]) |row| a +%= widenHalfka(HK, (row + ib)[0..VEC16].*);
        for (qa.subs[0..qa.ns]) |row| a -%= widenHalfka(HK, (row + ib)[0..VEC16].*);
        (fa + ib)[0..VEC16].* = a;
        var b: V = (fb + ib)[0..VEC16].*;
        for (qb.adds[0..qb.na]) |row| b +%= widenHalfka(HK, (row + ib)[0..VEC16].*);
        for (qb.subs[0..qb.ns]) |row| b -%= widenHalfka(HK, (row + ib)[0..VEC16].*);
        (fb + ib)[0..VEC16].* = b;
        (dst + ib)[0..VEC16].* = @as(V, (src_parent + ib)[0..VEC16].*) -% a +% b;
    }
    while (ib < h) : (ib += 1) {
        var a = fa[ib];
        for (qa.adds[0..qa.na]) |row| a +%= @as(i16, row[ib]);
        for (qa.subs[0..qa.ns]) |row| a -%= @as(i16, row[ib]);
        fa[ib] = a;
        var b = fb[ib];
        for (qb.adds[0..qb.na]) |row| b +%= @as(i16, row[ib]);
        for (qb.subs[0..qb.ns]) |row| b -%= @as(i16, row[ib]);
        fb[ib] = b;
        dst[ib] = src_parent[ib] -% a +% b;
    }
}

inline fn crossFlushBlockBOnlyT(
    comptime HK: type,
    dst: [*]i16,
    src_parent: [*]const i16,
    th: usize,
    h: usize,
    fa: [*]i16,
    qa: *PendingThreatRowsT(HK),
    fb: [*]i16,
    qb: *PendingThreatRowsT(HK),
) void {
    const Impl = struct {
        fn run(
            d: [*]i16,
            sp_in: [*]const i16,
            th_in: usize,
            h_in: usize,
            faa: [*]i16,
            qaa: *PendingThreatRowsT(HK),
            fbb: [*]i16,
            qbb: *PendingThreatRowsT(HK),
        ) align(64) callconv(kernel_cc) void {
            const V = @Vector(VEC16, i16);
            const UF = if (HK == i8) 8 else 16;
            var ib: usize = th_in;
            while (ib + UF * VEC16 <= h_in) : (ib += UF * VEC16) {
                inline for (.{ .{ faa, qaa }, .{ fbb, qbb } }) |fq| {
                    if (fq[1].na != 0 or fq[1].ns != 0) {
                        const e: [*]i16 = fq[0] + ib;
                        var t: [UF]V = undefined;
                        inline for (0..UF) |u| t[u] = e[u * VEC16 ..][0..VEC16].*;
                        for (fq[1].adds[0..fq[1].na]) |row| {
                            prefetchFinnyRowAhead(HK, row, ib);
                            const r = row + ib;
                            inline for (0..UF) |u| t[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                        }
                        for (fq[1].subs[0..fq[1].ns]) |row| {
                            prefetchFinnyRowAhead(HK, row, ib);
                            const r = row + ib;
                            inline for (0..UF) |u| t[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                        }
                        inline for (0..UF) |u| e[u * VEC16 ..][0..VEC16].* = t[u];
                    }
                }
                const sp: [*]const i16 = sp_in + ib;
                const ap: [*]const i16 = faa + ib;
                const bp: [*]const i16 = fbb + ib;
                const dp: [*]i16 = d + ib;
                inline for (0..UF) |u| {
                    const o = u * VEC16;
                    dp[o..][0..VEC16].* = @as(V, sp[o..][0..VEC16].*) -% @as(V, ap[o..][0..VEC16].*) +% @as(V, bp[o..][0..VEC16].*);
                }
            }
            if (ib < h_in) {
                @branchHint(.cold);
                crossFlushBlockBOnlyTailT(HK, d, sp_in, ib, h_in, faa, qaa, fbb, qbb);
            }
            qaa.na = 0;
            qaa.ns = 0;
            qbb.na = 0;
            qbb.ns = 0;
        }
    };
    Impl.run(dst, src_parent, th, h, fa, qa, fb, qb);
}

fn crossFlushBlockBOnly(dst: [*]i16, src_parent: [*]const i16, th: usize, h: usize, fa: [*]i16, qa: *PendingThreatRowsT(i16), fb: [*]i16, qb: *PendingThreatRowsT(i16)) callconv(kernel_cc) void {
    crossFlushBlockBOnlyT(i16, dst, src_parent, th, h, fa, qa, fb, qb);
}

inline fn tflipFlushT(comptime HK: type, pend: *PendingThreatRowsT(i8), slot_acc: [*]i16, hk: [*]i16, pq: *PendingThreatRowsT(HK), dst: [*]i16, h: usize) void {
    const Impl = struct {
        fn run(p: *PendingThreatRowsT(i8), sa: [*]i16, hkp: [*]i16, pqp: *PendingThreatRowsT(HK), d: [*]i16, hh: usize) callconv(kernel_cc) void {
            const P = PendingThreatRowsT(i8);
            const V = @Vector(VEC16, i16);
            const U = 8;
            const hk_dirty = pqp.na != 0 or pqp.ns != 0;
            const th_dirty = p.na != 0 or p.ns != 0;
            var i: usize = 0;
            const uf_list = if (HK == i8) .{U} else .{ 2 * U, U };
            if (hk_dirty) prefetchFinnyRowsHead(HK, pqp);
            inline for (uf_list) |UF| {
                while (i + UF * VEC16 <= hh) : (i += UF * VEC16) {
                    if (hk_dirty) {
                        const e: [*]i16 = hkp + i;
                        var t: [UF]V = undefined;
                        inline for (0..UF) |u| t[u] = e[u * VEC16 ..][0..VEC16].*;
                        for (pqp.adds[0..pqp.na]) |row| {
                            prefetchFinnyRowAhead(HK, row, i);
                            const r = row + i;
                            inline for (0..UF) |u| t[u] +%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                        }
                        for (pqp.subs[0..pqp.ns]) |row| {
                            prefetchFinnyRowAhead(HK, row, i);
                            const r = row + i;
                            inline for (0..UF) |u| t[u] -%= widenHalfka(HK, r[u * VEC16 ..][0..VEC16].*);
                        }
                        inline for (0..UF) |u| e[u * VEC16 ..][0..VEC16].* = t[u];
                    }
                    inline for (0..UF / U) |sub| {
                        const j = i + sub * U * VEC16;
                        const sp: [*]i16 = sa + j;
                        const hp: [*]const i16 = hkp + j;
                        const dp: [*]i16 = d + j;
                        var acc: [U]V = undefined;
                        inline for (0..U) |u| acc[u] = sp[u * VEC16 ..][0..VEC16].*;
                        if (th_dirty) {
                            if (j + U * VEC16 + fullthreats_mod.ROW_PREFETCH_BYTES <= hh) {
                                for (p.adds[0..p.na]) |row| {
                                    P.prefetchRowAhead(row, j);
                                    const r = row + j;
                                    inline for (0..U) |u| acc[u] +%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                                }
                                for (p.subs[0..p.ns]) |row| {
                                    P.prefetchRowAhead(row, j);
                                    const r = row + j;
                                    inline for (0..U) |u| acc[u] -%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                                }
                            } else {
                                for (p.adds[0..p.na]) |row| {
                                    const r = row + j;
                                    inline for (0..U) |u| acc[u] +%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                                }
                                for (p.subs[0..p.ns]) |row| {
                                    const r = row + j;
                                    inline for (0..U) |u| acc[u] -%= P.widen(r[u * VEC16 ..][0..VEC16].*);
                                }
                            }
                            inline for (0..U) |u| sp[u * VEC16 ..][0..VEC16].* = acc[u];
                        }
                        inline for (0..U) |u| {
                            const o = u * VEC16;
                            dp[o..][0..VEC16].* = acc[u] +% @as(V, hp[o..][0..VEC16].*);
                        }
                    }
                }
            }
            while (i + VEC16 <= hh) : (i += VEC16) {
                var hv: V = (hkp + i)[0..VEC16].*;
                if (hk_dirty) {
                    for (pqp.adds[0..pqp.na]) |row| hv +%= widenHalfka(HK, (row + i)[0..VEC16].*);
                    for (pqp.subs[0..pqp.ns]) |row| hv -%= widenHalfka(HK, (row + i)[0..VEC16].*);
                    (hkp + i)[0..VEC16].* = hv;
                }
                var tv: V = (sa + i)[0..VEC16].*;
                if (th_dirty) {
                    for (p.adds[0..p.na]) |row| tv +%= P.widen((row + i)[0..VEC16].*);
                    for (p.subs[0..p.ns]) |row| tv -%= P.widen((row + i)[0..VEC16].*);
                    (sa + i)[0..VEC16].* = tv;
                }
                (d + i)[0..VEC16].* = hv +% tv;
            }
            while (i < hh) : (i += 1) {
                var hv = hkp[i];
                if (hk_dirty) {
                    for (pqp.adds[0..pqp.na]) |row| hv +%= @as(i16, row[i]);
                    for (pqp.subs[0..pqp.ns]) |row| hv -%= @as(i16, row[i]);
                    hkp[i] = hv;
                }
                var tv = sa[i];
                if (th_dirty) {
                    for (p.adds[0..p.na]) |row| tv +%= @as(i16, row[i]);
                    for (p.subs[0..p.ns]) |row| tv -%= @as(i16, row[i]);
                    sa[i] = tv;
                }
                d[i] = hv +% tv;
            }
            pqp.na = 0;
            pqp.ns = 0;
            p.na = 0;
            p.ns = 0;
        }
    };
    Impl.run(pend, slot_acc, hk, pq, dst, h);
}

fn tflipFlush(pend: *PendingThreatRowsT(i8), slot_acc: [*]i16, hk: [*]i16, pq: *PendingThreatRowsT(i16), dst: [*]i16, h: usize) callconv(kernel_cc) void {
    tflipFlushT(i16, pend, slot_acc, hk, pq, dst, h);
}

/// Each piece code's HalfKA plane seen from `persp` (own pieces 0..5, the
/// opponent's 6..11), so feature = INPUTS*bucket + 64*plane + oriented square.
/// `.none` maps to plane 0: a valid row that finnySync counts zero times.
fn halfkaPlanes(comptime persp: types.Color) [13]u8 {
    var t: [13]u8 = undefined;
    for (0..12) |p| t[p] = @intCast(if (persp == .white) p else (p + 6) % 12);
    t[12] = 0;
    return t;
}

/// dst += s * the PSQT weights of feature `feat`, s in {-1, 0, 1}: the
/// branch-free twin of addPsqtVecRaw (the same i64 sums).
inline fn addPsqtVecSigned(dst: *[MAX_BUCKETS]i64, net: *const Net, feat: usize, s: i64) void {
    const pb = net.psqt_buckets;
    if (pb == 1) {
        dst[0] += s * @as(i64, net.psqtw[feat]);
        return;
    }
    if (net.psqtw16.len != 0) {
        const wv: @Vector(8, i16) = net.psqtw16[feat * 8 ..][0..8].*;
        const wide: @Vector(8, i64) = wv;
        dst[0..8].* = @as(@Vector(8, i64), dst[0..8].*) + wide * @as(@Vector(8, i64), @splat(s));
        return;
    }
    const wv: @Vector(MAX_BUCKETS, i32) = net.psqtw[feat * pb ..][0..MAX_BUCKETS].*;
    const wide: @Vector(MAX_BUCKETS, i64) = wv;
    dst.* = @as(@Vector(MAX_BUCKETS, i64), dst.*) + wide * @as(@Vector(MAX_BUCKETS, i64), @splat(s));
}

/// Bring the finny entry of (`persp`, `ctx`) to the position `mail` (a
/// mailbox) WITHOUT applying the rows: the changed pieces' HalfKA rows are
/// pushed into `pending` for the caller's fused pass (which stores the entry
/// back), and the entry's HalfKA-PSQT sum and snapshot are updated here.
/// The changed squares come from one 64-byte compare of the two mailboxes and
/// one loop over them (an old piece there is a removal, a new one an add),
/// appended branch-free: the same rows as diffing the twelve piece sets, in
/// square order (wrapping i16 adds and i64 PSQT sums commute). Seeded with
/// bias + empty board on first use; at most 32 adds and 32 subs, so the
/// pending lists never overflow.
noinline fn initFinnyEntry(entry: *FinnyEntry, net: *const Net) callconv(kernel_cc) void {
    @branchHint(.cold);
    const h = net.hidden;
    @memcpy(entry.acc[0..h], net.feature_bias[0..h]);
    entry.mail = [_]piece.Piece{.none} ** 64;
    entry.psqt_h = [_]i64{0} ** MAX_BUCKETS;
    entry.valid = true;
}

fn finnySyncI8(
    finny: *FinnyTable,
    net: *const Net,
    comptime persp: types.Color,
    ctx: PerspCtx,
    mail: *const [64]piece.Piece,
    pending: *PendingThreatRowsT(i8),
) *FinnyEntry {
    const stride = net.halfka_row_stride;
    const slot = @as(usize, ctx.bucket) * 2 + @as(usize, @intFromBool(ctx.flip != 0));
    const entry = &finny.sides[@intFromEnum(persp)][slot];
    if (!entry.valid) {
        @branchHint(.cold);
        initFinnyEntry(entry, net);
    }
    const planes = comptime halfkaPlanes(persp);
    const old: @Vector(64, u8) = @bitCast(entry.mail);
    const cur: @Vector(64, u8) = @bitCast(mail.*);
    var changed: u64 = @bitCast(old != cur);
    const base = INPUTS * @as(usize, ctx.bucket);
    const orient: u6 = (if (persp == .white) @as(u6, 0) else 56) ^ ctx.flip;
    const rows = net.feature_weights_i8.ptr;
    if (net.psqt_buckets == 8 and net.psqtw16.len != 0) {
        const p16 = net.psqtw16.ptr;
        var dw32: @Vector(8, i32) = @splat(0);
        while (changed != 0) {
            const sq: u6 = @intCast(@ctz(changed));
            changed &= changed - 1;
            const o = entry.mail[sq];
            const n = mail[sq];
            const fo = base + 64 * @as(usize, planes[@intFromEnum(o)]) + (sq ^ orient);
            const fnew = base + 64 * @as(usize, planes[@intFromEnum(n)]) + (sq ^ orient);
            const has_o = o != .none;
            const has_n = n != .none;
            pending.subs[pending.ns] = rows + fo * stride;
            pending.ns += @intFromBool(has_o);
            pending.adds[pending.na] = rows + fnew * stride;
            pending.na += @intFromBool(has_n);
            const vn: @Vector(8, i32) = @as(@Vector(8, i16), (p16 + fnew * 8)[0..8].*);
            const vo: @Vector(8, i32) = @as(@Vector(8, i16), (p16 + fo * 8)[0..8].*);
            const mn: @Vector(8, i32) = @splat(-@as(i32, @intFromBool(has_n)));
            const mo: @Vector(8, i32) = @splat(-@as(i32, @intFromBool(has_o)));
            dw32 += (vn & mn) - (vo & mo);
        }
        entry.psqt_h[0..8].* = @as(@Vector(8, i64), entry.psqt_h[0..8].*) + @as(@Vector(8, i64), dw32);
    } else {
        @branchHint(.cold);
        while (changed != 0) {
            const sq: u6 = @intCast(@ctz(changed));
            changed &= changed - 1;
            const o = entry.mail[sq];
            const n = mail[sq];
            const fo = base + 64 * @as(usize, planes[@intFromEnum(o)]) + (sq ^ orient);
            const fnew = base + 64 * @as(usize, planes[@intFromEnum(n)]) + (sq ^ orient);
            const has_o = o != .none;
            const has_n = n != .none;
            pending.subs[pending.ns] = rows + fo * stride;
            pending.ns += @intFromBool(has_o);
            pending.adds[pending.na] = rows + fnew * stride;
            pending.na += @intFromBool(has_n);
            addPsqtVecSigned(&entry.psqt_h, net, fnew, @intFromBool(has_n));
            addPsqtVecSigned(&entry.psqt_h, net, fo, -@as(i64, @intFromBool(has_o)));
        }
    }
    entry.mail = mail.*;
    return entry;
}

fn finnySync(finny: *FinnyTable, net: *const Net, comptime persp: types.Color, ctx: PerspCtx, mail: *const [64]piece.Piece, pending: *PendingThreatRowsT(i16)) *FinnyEntry {
    const h = net.hidden;
    const slot = @as(usize, ctx.bucket) * 2 + @as(usize, @intFromBool(ctx.flip != 0));
    const entry = &finny.sides[@intFromEnum(persp)][slot];
    if (!entry.valid) {
        @branchHint(.cold);
        initFinnyEntry(entry, net);
    }
    const planes = comptime halfkaPlanes(persp);
    const old: @Vector(64, u8) = @bitCast(entry.mail);
    const cur: @Vector(64, u8) = @bitCast(mail.*);
    var changed: u64 = @bitCast(old != cur);
    const base = INPUTS * @as(usize, ctx.bucket);
    const orient: u6 = (if (persp == .white) @as(u6, 0) else 56) ^ ctx.flip;
    const rows = net.feature_weights.ptr;
    while (changed != 0) {
        const sq: u6 = @intCast(@ctz(changed));
        changed &= changed - 1;
        const o = entry.mail[sq];
        const n = mail[sq];
        const fo = base + 64 * @as(usize, planes[@intFromEnum(o)]) + (sq ^ orient);
        const fnew = base + 64 * @as(usize, planes[@intFromEnum(n)]) + (sq ^ orient);
        const has_o = o != .none;
        const has_n = n != .none;
        pending.subs[pending.ns] = rows + fo * h;
        pending.ns += @intFromBool(has_o);
        pending.adds[pending.na] = rows + fnew * h;
        pending.na += @intFromBool(has_n);
        addPsqtVecSigned(&entry.psqt_h, net, fnew, @intFromBool(has_n));
        addPsqtVecSigned(&entry.psqt_h, net, fo, -@as(i64, @intFromBool(has_o)));
    }
    entry.mail = mail.*;
    return entry;
}

/// Add every set threat feature's row into `half` (full threats — refresh / finny rebuild),
/// accumulating the threat-PSQT material into `psqt`. Rows are applied in fused batches.
/// `bits` is a word slice so the same code serves the lean bitsets (ZQB5-8) and the
/// full-threat bitsets (ZQB9) — the feature index is the bit position either way.
fn addThreatBitsetRows(comptime T: type, half: *[MAX_HIDDEN]i16, net: *const Net, bits: []const u64, psqt: *[MAX_BUCKETS]i64) void {
    const h = if (T == i8) net.threat_hidden else net.hidden;
    const base = net.king_buckets * INPUTS; // threat block starts at the HalfKA feature count
    var pending: PendingThreatRowsT(T) = undefined;
    pending.initEmpty();
    for (bits, 0..) |word0, w| {
        var word = word0;
        while (word != 0) {
            const bit: usize = @ctz(word);
            word &= word - 1;
            const tidx = w * 64 + bit;
            pending.pushAdd(half, h, threatRowT(T, net, tidx));
            addPsqtVecRaw(psqt, net, base + tidx, true);
        }
    }
    pending.flush(half, h);
}

/// Apply the parent->child threat bitset delta to `half` (add newly-set rows, sub newly-cleared
/// rows) and the matching threat-PSQT delta to `psqt`. XOR finds the changed features; rows
/// are applied in one fused batch. `old_bits`/`new_bits` are word slices (same length) so the
/// same code serves the lean bitsets (ZQB5-8 finny) and the full-threat bitsets (ZQB9 barrier
/// rebuilds + the flip cache).
fn applyThreatBitsetDelta(comptime T: type, half: *[MAX_HIDDEN]i16, net: *const Net, old_bits: []const u64, new_bits: []const u64, psqt: *[MAX_BUCKETS]i64) void {
    applyThreatBitsetDeltaInto(T, half, half, null, net, old_bits, new_bits, psqt, .{});
}

/// ZQBA: push pawn-pair rows (add or remove) into a copy-fused i8 row batch
/// Append the move's pawn-pair rows for one perspective into `pending`.
inline fn pushPawnRows(
    net: *const Net,
    pending: *PendingThreatRowsT(i8),
    dst: *[MAX_HIDDEN]i16,
    src: **const [MAX_HIDDEN]i16,
    h: usize,
    rows: PawnRows,
) void {
    for (rows.idx, rows.add) |p, add| {
        const row = pawnRow(net, p);
        if (add) {
            pending.pushAddFrom(dst, src, h, row);
        } else {
            pending.pushSubFrom(dst, src, h, row);
        }
    }
}

/// ZQBC split-FT twin of `pushPawnRows`: pushes `[off .. off + len)` of each
/// active pawn-pair row into `pending`.
inline fn pushPawnRowsSlice(
    net: *const Net,
    pending: *PendingThreatRowsT(i8),
    dst: [*]i16,
    src: *[*]const i16,
    len: usize,
    off: usize,
    rows: PawnRows,
) void {
    for (rows.idx, rows.add) |p, add| {
        const row_ptr = pawnRow(net, p).ptr + off;
        if (add) {
            pending.pushAddFromPtr(dst, src, len, row_ptr);
        } else {
            pending.pushSubFromPtr(dst, src, len, row_ptr);
        }
    }
}

/// Legacy (non-hybrid-psqtw16) pawn-pair PSQT update fallback; out-of-line so
/// `advanceMoveImpl` stays compact on ZQBC v3.
noinline fn addPawnPsqtLegacy(psqt: *[MAX_BUCKETS]i64, net: *const Net, rows: PawnRows) void {
    @branchHint(.cold);
    for (rows.idx, rows.add) |p, add| {
        if (add) {
            addPsqtVecRaw(psqt, net, pawnPsqtFeature(net, p), true);
        } else {
            addPsqtVecRaw(psqt, net, pawnPsqtFeature(net, p), false);
        }
    }
}

/// applyThreatBitsetDelta with the surrounding half COPIES fused into its single
/// row pass (perf-r4, the barrier-path twin of applyDirect's flushInto):
///   - `src` != `dst`: the caller's `copyHalf(dst, src)` + in-place diff becomes
///     one read-src / add-rows / write-dst pass (rebuildPersp's flip-unchanged
///     perspective, which copied the parent half and then re-read+rewrote it).
///   - `also` != null: a SECOND destination receives the same final values from
///     the same pass (rebuildPersp's flip cache: the slot is updated in place and
///     copied to the child half — flushIntoDual replaces that extra read+write).
/// Row order and the integer add order are unchanged, so every result is
/// bit-identical to the copy-then-diff form it replaces.
/// ZQBA: `pawn` rows (i8 only; always empty for the lean i16 callers) join the
/// same batch after the threat rows.
fn applyThreatBitsetDeltaInto(
    comptime T: type,
    dst: *[MAX_HIDDEN]i16,
    src0: *const [MAX_HIDDEN]i16,
    also: ?*[MAX_HIDDEN]i16,
    net: *const Net,
    old_bits: []const u64,
    new_bits: []const u64,
    psqt: *[MAX_BUCKETS]i64,
    pawn: PawnRows,
) void {
    const h = net.hidden;
    const base = net.king_buckets * INPUTS;
    const half = dst;
    var src: *const [MAX_HIDDEN]i16 = src0;
    const in_place = @intFromPtr(src0) == @intFromPtr(dst);
    var pending: PendingThreatRowsT(T) = undefined;
    pending.initEmpty();
    // accumulate the PSQT delta locally; commit once (same rationale as directThreatDelta)
    var psqt_local: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
    // The XOR scan is SKIP-SCANNED in SIMD chunks (perf-r4). The full-threat
    // bitsets are 940 words but only a handful of them ever differ (a plain
    // move's pre/post diff is ~14 bits; even a flip-cache diff touches well
    // under a tenth of the words), so the scalar word-at-a-time loop spent
    // ~55% of this function's time on `o ^ nw == 0` words. A chunk whose XOR
    // is entirely zero is skipped with one vector compare. Word order, bit
    // order and therefore the pending row ORDER are unchanged -> bit-exact
    // (not merely order-insensitive).
    const VW = VEC64;
    var w: usize = 0;
    while (w < old_bits.len) {
        // Skip whole all-equal chunks with one vector compare each.
        while (w + VW <= old_bits.len) {
            const ov: @Vector(VW, u64) = old_bits[w..][0..VW].*;
            const nv: @Vector(VW, u64) = new_bits[w..][0..VW].*;
            if (@reduce(.Or, ov ^ nv) != 0) break;
            w += VW;
        }
        if (w >= old_bits.len) break;
        // One chunk (or the sub-chunk tail) word by word — the only copy of the body.
        const end = @min(w + VW, old_bits.len);
        while (w < end) : (w += 1) {
            const o = old_bits[w];
            const nw = new_bits[w];
            const changed = o ^ nw;
            if (changed == 0) continue;
            var added = changed & nw;
            while (added != 0) {
                const bit: usize = @ctz(added);
                added &= added - 1;
                const tidx = w * 64 + bit;
                pending.pushAddFrom(half, &src, h, threatRowT(T, net, tidx));
                addPsqtVecRaw(&psqt_local, net, base + tidx, true);
            }
            var removed = changed & o;
            while (removed != 0) {
                const bit: usize = @ctz(removed);
                removed &= removed - 1;
                const tidx = w * 64 + bit;
                pending.pushSubFrom(half, &src, h, threatRowT(T, net, tidx));
                addPsqtVecRaw(&psqt_local, net, base + tidx, false);
            }
        }
    }
    if (comptime T == i8) {
        if (pawn.idx.len != 0) {
            pushPawnRows(net, &pending, half, &src, h, pawn);
            addPawnPsqtLegacy(&psqt_local, net, pawn);
        }
    } else std.debug.assert(pawn.idx.len == 0);
    if (also) |dst_b| {
        // Both destinations must always be written (dst_b is a copy target).
        pending.flushIntoDual(half, dst_b, src, h);
    } else if (in_place and pending.na == 0 and pending.ns == 0) {
        // Pure in-place with nothing pending: the old `flush` early-out — no copy owed.
    } else {
        pending.flushInto(half, src, h);
    }
    for (0..net.psqt_buckets) |b| psqt[b] += psqt_local[b];
}

// ---- Direct threat delta (no per-move re-enumeration) ----

/// Forward attack bitboard of a threat-source piece type (king is not a source).
fn threatAttackBB(pt: piece.PieceType, color: types.Color, sq: square.Square, occ: bitboard.Bitboard) bitboard.Bitboard {
    return switch (pt) {
        .pawn => attacks.pawnAttacksFrom(color, sq),
        .knight => attacks.knightAttacksFrom(sq),
        .bishop => attacks.bishopAttacksDirect(sq, occ),
        .rook => attacks.rookAttacksDirect(sq, occ),
        .queen => attacks.queenAttacksDirect(sq, occ),
        else => 0,
    };
}

/// leanIndex(ak, t, r) = ak*AK_STRIDE + (t*NUM_ATTACKED_REL + r): a (target, rel) GROUP's
/// 10 features (one per attacker key) share ONE in-word bit position and sit at word
/// stride AK_WORDS in the perspective bitset — the group is register-maskable.
const AK_STRIDE: usize = 64 * threats_mod.NUM_ATTACKED_REL; // 768
const AK_WORDS: usize = AK_STRIDE / 64; // 12
comptime {
    std.debug.assert(threats_mod.leanIndex(1, 0, 0) == AK_STRIDE);
    std.debug.assert(threats_mod.NUM_ATTACKER_KEYS * AK_WORDS <= threats_mod.WORDS);
}

/// Gather one (target, rel) group's stored bits — features ak*AK_STRIDE + fbase for
/// ak in [0, 10) — into a 10-bit register mask (bit ak). The 10 loads are independent
/// (same shift count, fixed word stride): pure ILP, zero branches.
inline fn gatherThreatGroup(bits: *const threats_mod.PerspBits, fbase: usize) u32 {
    const w = fbase >> 6;
    const b: u6 = @intCast(fbase & 63);
    var m: u32 = 0;
    inline for (0..threats_mod.NUM_ATTACKER_KEYS) |ak| {
        var bit: u64 = (bits[ak * AK_WORDS + w] >> b) & 1;
        // Zero-cost SLP barrier: without it LLVM fuses the 10 extracts into a
        // vpgatherqq zmm + ~20 uops of vector address setup — slower than 10
        // independent scalar L1 loads whose word offsets fold into displacements.
        asm volatile (""
            : [bit] "+r" (bit),
        );
        m |= @as(u32, @intCast(bit)) << ak;
    }
    return m;
}

/// Toggle one threat feature KNOWN to change (bit `ak` of the group at `fbase`): flip the
/// bitset bit, queue the row add/sub, update the PSQT sum. The did-it-change test already
/// happened in register mask space — no per-feature memory probe or branch here.
inline fn toggleThreatFeature(comptime T: type, comptime add: bool, bits: *threats_mod.PerspBits, half: *[MAX_HIDDEN]i16, psqt: *[MAX_BUCKETS]i64, pending: *PendingThreatRowsT(T), net: *const Net, ak: usize, fbase: usize) void {
    const feat = ak * AK_STRIDE + fbase;
    const word = ak * AK_WORDS + (fbase >> 6);
    const mask = @as(u64, 1) << @as(u6, @intCast(fbase & 63));
    const h = net.hidden;
    if (add) {
        bits[word] |= mask;
        pending.pushAdd(half, h, threatRowT(T, net, feat));
    } else {
        bits[word] &= ~mask;
        pending.pushSub(half, h, threatRowT(T, net, feat));
    }
    addPsqtVecRaw(psqt, net, net.king_buckets * INPUTS + feat, add);
}

/// Recompute every threat feature targeting square `t` (both perspectives) and toggle vs the
/// parent-initialised child bitsets. Handles the target's rel change (occupant changed).
/// Attacker presence at `t` comes from the per-(colour,pt) UNION attack boards computed once
/// per MOVE by directThreatDelta, extracted here as per-colour 5-bit masks. Each (target,
/// rel) group is diffed WHOLE: gather the 10 stored bits into a register mask, XOR against
/// the wanted mask, and toggle only the set bits of the difference (@ctz loops) — replaces
/// the 20-per-perspective branchy per-feature bitset probes of the pre-restructure form.
/// Bit-exact: the same feature set toggles in the same directions; row adds/subs are
/// wrapping i16 (commute) and the PSQT sums are i64 adds (commute).
fn updateThreatTarget(comptime T: type, self: *Accumulator, lean_bits: *LeanAccBits, net: *const Net, pos: *const position.Position, t: u6, cu: *const [2][5]bitboard.Bitboard, changes: []const Change, wflip: u6, bflip: u6, wpend: *PendingThreatRowsT(T), bpend: *PendingThreatRowsT(T), wpsqt: *[MAX_BUCKETS]i64, bpsqt: *[MAX_BUCKETS]i64) void {
    const child_piece = pos.mailbox[t];
    var parent_piece = child_piece;
    for (changes) |c| {
        if (!c.add and c.sq == t) parent_piece = piece.Piece.make(c.color, c.pt);
    }
    // Per-colour 5-bit attacker-presence masks at t (bit pi = "any (colour,pt) attacks t"),
    // extracted branchlessly from the union boards.
    var amask: [2]u32 = .{ 0, 0 };
    inline for (0..2) |ci| {
        inline for (0..5) |pi| {
            amask[ci] |= @as(u32, @intCast((cu[ci][pi] >> t) & 1)) << pi;
        }
    }
    inline for ([_]types.Color{ .white, .black }) |persp| {
        const flip = if (persp == .white) wflip else bflip;
        const oriented_t: u6 = (if (persp == .white) t else t ^ 56) ^ flip;
        const bits = if (persp == .white) &lean_bits.tw else &lean_bits.tb;
        const half = if (persp == .white) &self.white else &self.black;
        const psqt = if (persp == .white) wpsqt else bpsqt;
        const pending = if (persp == .white) wpend else bpend;
        const crel: ?usize = if (child_piece.color()) |cc|
            ((if (cc == persp) @as(usize, 0) else @as(usize, 6)) + @intFromEnum(child_piece.pieceType()))
        else
            null;
        const prel: ?usize = if (parent_piece.color()) |pc|
            ((if (pc == persp) @as(usize, 0) else @as(usize, 6)) + @intFromEnum(parent_piece.pieceType()))
        else
            null;
        const gbase = @as(usize, oriented_t) * threats_mod.NUM_ATTACKED_REL;
        // occupant's rel changed -> the old-rel group goes fully inactive: every stored
        // bit IS a change; clear them all.
        if (prel) |pr| {
            if (crel == null or pr != crel.?) {
                const fbase = gbase + pr;
                var stored = gatherThreatGroup(bits, fbase);
                while (stored != 0) {
                    const ak: usize = @ctz(stored);
                    stored &= stored - 1;
                    toggleThreatFeature(T, false, bits, half, psqt, pending, net, ak, fbase);
                }
            }
        }
        // child-rel group -> board truth. akey = (attacker colour == persp ? 0 : 5) + pt,
        // so the wanted mask is the own-colour amask in bits 0-4, the other in bits 5-9.
        // One XOR decides both loops; the common all-unchanged case falls straight through.
        if (crel) |cr| {
            const wanted: u32 = if (persp == .white) amask[0] | (amask[1] << 5) else amask[1] | (amask[0] << 5);
            const fbase = gbase + cr;
            const stored = gatherThreatGroup(bits, fbase);
            const changed = stored ^ wanted;
            var adds = changed & wanted;
            while (adds != 0) {
                const ak: usize = @ctz(adds);
                adds &= adds - 1;
                toggleThreatFeature(T, true, bits, half, psqt, pending, net, ak, fbase);
            }
            var subs = changed & stored;
            while (subs != 0) {
                const ak: usize = @ctz(subs);
                subs &= subs - 1;
                toggleThreatFeature(T, false, bits, half, psqt, pending, net, ak, fbase);
            }
        }
    }
}

/// Incremental threat update without re-enumerating the board: collect the squares whose threat
/// features a move can change — the moved/captured pieces' squares + attack sets, plus every
/// slider's attack symmetric-difference (discovered/blocked rays) — then recompute each. The
/// bitsets start as a copy of the parent's; this toggles only the deltas (+rows +PSQT).
fn directThreatDelta(comptime T: type, self: *Accumulator, lean_bits: *LeanAccBits, net: *const Net, pos: *const position.Position, changes: []const Change, wflip: u6, bflip: u6) void {
    const child_occ = pos.occupancy();
    var flip_bb: bitboard.Bitboard = 0;
    for (changes) |c| flip_bb ^= (@as(bitboard.Bitboard, 1) << c.sq);
    const parent_occ = child_occ ^ flip_bb;
    var affected: bitboard.Bitboard = 0;
    for (changes) |c| {
        affected |= (@as(bitboard.Bitboard, 1) << c.sq);
        const occ = if (c.add) child_occ else parent_occ;
        affected |= threatAttackBB(c.pt, c.color, square.Square.fromIndex(c.sq), occ);
    }
    // Per-(colour,pt) UNION attack boards under the child board: bit t == "any such
    // piece attacks t" — replaces all of updateThreatTarget's per-target magic/table
    // attacker queries with one bit-extract each. Pawns are two shift ops; the slider
    // pass doubles as the attack-XOR scan (discovered/blocked rays into `affected`),
    // where the empty-board ray pre-filter still gates the parent-occupancy lookup.
    var cu: [2][5]bitboard.Bitboard = .{ .{0} ** 5, .{0} ** 5 };
    inline for ([_]types.Color{ .white, .black }) |col| {
        const ci = @intFromEnum(col);
        cu[ci][0] = attacks.pawnAttacksDirect(col, pos.pieceBitboard(col, .pawn));
        var kn = pos.pieceBitboard(col, .knight);
        while (kn != 0) {
            const s = bitboard.popLsbUnchecked(&kn);
            cu[ci][1] |= attacks.knightAttacksDirect(s);
        }
    }
    inline for ([_]piece.PieceType{ .bishop, .rook, .queen }) |pt| {
        inline for ([_]types.Color{ .white, .black }) |col| {
            const ci = @intFromEnum(col);
            const pi = @intFromEnum(pt);
            var sb = pos.pieceBitboard(col, pt);
            while (sb != 0) {
                const s = bitboard.popLsbUnchecked(&sb);
                const a_child = threatAttackBB(pt, col, s, child_occ);
                cu[ci][pi] |= a_child;
                const rays = switch (pt) {
                    .bishop => attacks.BISHOP_RAYS[@intFromEnum(s)],
                    .rook => attacks.ROOK_RAYS[@intFromEnum(s)],
                    .queen => attacks.BISHOP_RAYS[@intFromEnum(s)] | attacks.ROOK_RAYS[@intFromEnum(s)],
                    else => unreachable,
                };
                if ((rays & flip_bb) == 0) continue;
                affected |= a_child ^ threatAttackBB(pt, col, s, parent_occ);
            }
        }
    }
    affected &= (parent_occ | child_occ); // only occupied squares can be targets
    var wpend: PendingThreatRowsT(T) = undefined;
    var bpend: PendingThreatRowsT(T) = undefined;
    wpend.initEmpty();
    bpend.initEmpty();
    // PSQT deltas accumulate in stack locals across the whole delta (register-resident
    // after SROA) and commit ONCE per perspective — per-toggle RMW of the accumulator
    // arrays was the dominant pb>1 cost.
    // pb-aware zeroing (see applyMoveColor): only lane 0 lives for pb==1 nets.
    var wpsqt: [MAX_BUCKETS]i64 = undefined;
    var bpsqt: [MAX_BUCKETS]i64 = undefined;
    if (net.psqt_buckets == 1) {
        wpsqt[0] = 0;
        bpsqt[0] = 0;
    } else {
        @memset(&wpsqt, 0);
        @memset(&bpsqt, 0);
    }
    while (affected != 0) {
        const t = bitboard.popLsbUnchecked(&affected);
        updateThreatTarget(T, self, lean_bits, net, pos, @intFromEnum(t), &cu, changes, wflip, bflip, &wpend, &bpend, &wpsqt, &bpsqt);
    }
    wpend.flush(&self.white, net.hidden);
    bpend.flush(&self.black, net.hidden);
    const pb = net.psqt_buckets;
    for (0..pb) |b| {
        self.psqt_tw[b] += wpsqt[b];
        self.psqt_tb[b] += bpsqt[b];
    }
}

/// Threats eval from the search's incrementally-maintained accumulator (`acc` already holds
/// HalfKA + threats + the per-colour threat-PSQT). Just the readout + the PSQT head (HalfKA
/// part summed from the pieces, threat part read from the maintained scalar) — no per-node
/// copy or row-adds. The search/deploy path.
pub fn evaluateThreatsIncremental(net: *const Net, acc: *const Accumulator, pos: *const position.Position, scale_percent: u16) i32 {
    const stm = pos.side_to_move;
    // All PSQT bucket scalars are maintained incrementally (HalfKA via the change-list,
    // threats via the bitset delta) — eval picks the position's bucket: two array reads.
    const pc: usize = if (net.buckets > 1 or net.psqt_buckets > 1) @popCount(pos.occupancy()) else 0;
    const pbkt = if (net.psqt_buckets > 1) net.bucketOf(pc) else 0;
    var psqt: i64 = net.psqtb[pbkt];
    psqt += if (stm == .white) acc.psqt_hw[pbkt] else acc.psqt_hb[pbkt];
    psqt += if (stm == .white) acc.psqt_tw[pbkt] else acc.psqt_tb[pbkt];
    // ZQB8: same maintained accumulator + PSQT, layerstack readout instead of the dot.
    if (net.multilayer) return finishThreatsEvalMulti(net, acc, stm, pc, psqt, scale_percent);
    return finishThreatsEval(net, acc, stm, pc, psqt, scale_percent);
}

/// ZQB9 full-threats eval from the search's incrementally-maintained accumulator:
/// the combined halves (white/black: HalfKA + threat rows) feed the activation
/// pass, then the shared layerstack readout; the PSQT head is read from the
/// maintained per-colour scalars (HalfKA psqt_hw/hb + threat psqt_tw/tb)
/// exactly like evaluateThreatsIncremental. Must equal `evaluateFull9` (the
/// refresh reference) bit-for-bit — the Debug cross-check in backend.evaluate
/// and the ZQB9 tree tests assert it (the wrapping combined half is the refresh
/// path's sequential row adds' exact value: it is i16-safe for any legal net).
pub fn evaluateFull9Incremental(net: *const Net, acc: *const Accumulator, pos: *const position.Position, scale_percent: u16) i32 {
    const stm = pos.side_to_move;
    const pc: usize = @popCount(pos.occupancy());
    const pbkt = if (net.psqt_buckets > 1) net.bucketOf(pc) else 0;
    const h_sum = if (stm == .white) acc.psqt_hw[pbkt] else acc.psqt_hb[pbkt];
    const t_vec = if (stm == .white) &acc.psqt_tw else &acc.psqt_tb;
    const psqt: i64 = if (net.pawn_psqt_bucketed)
        net.psqtb[pbkt] + ((h_sum + t_vec[pbkt]) << (PSQT_Q - net.psqt_q)) + t_vec[8]
    else if (net.threat_psqt_shared)
        net.psqtb[pbkt] + (h_sum << (PSQT_Q - net.psqt_q)) + t_vec[0]
    else
        net.psqtb[pbkt] + h_sum + t_vec[pbkt];
    // Select perspective halves once via branchless cmov rather than
    // duplicating the entire fused-kernel dispatch tree across `stm == .white`
    // (halves `EngineState.evaluate` in L1I and removes a 50/50 branch on stm).
    const us: *const [MAX_HIDDEN]i16 = if (stm == .white) &acc.white else &acc.black;
    const them: *const [MAX_HIDDEN]i16 = if (stm == .white) &acc.black else &acc.white;
    if (comptime L1_FUSED_AVX2) {
        const bucket = net.bucketOf(pc);
        if (net.eval_v3_fn[bucket]) |f| {
            return f(net, bucket, us, them, psqt, scale_percent);
        } else {
            @branchHint(.cold);
            return evaluateFull9FallbackCold(net, acc, stm, us, them, pc, psqt, scale_percent);
        }
    }
    if (evalFusedVnni(net, us, them, pc, psqt, scale_percent)) |v| return v;
    return evaluateFull9Unfused(net, acc, stm, pc, psqt, scale_percent);
}

noinline fn evaluateFull9FallbackCold(
    net: *const Net,
    acc: *const Accumulator,
    stm: types.Color,
    us: *const [MAX_HIDDEN]i16,
    them: *const [MAX_HIDDEN]i16,
    pc: usize,
    psqt: i64,
    scale_percent: u16,
) i32 {
    @branchHint(.cold);
    if (evalFusedAvx2(net, us, them, pc, psqt, scale_percent)) |v| return v;
    return evaluateFull9Unfused(net, acc, stm, pc, psqt, scale_percent);
}

/// The unfused ZQB9/ZQBA/ZQBB/ZQBC readout (no fused kernel for this net/ISA): kept out of
/// line so its 2 KB aligned activation buffer is not part of the frame of every
/// caller that inlines evaluateFull9Incremental (EngineState.evaluate).
noinline fn evaluateFull9Unfused(net: *const Net, acc: *const Accumulator, stm: types.Color, pc: usize, psqt: i64, scale_percent: u16) i32 {
    const h = net.hidden;
    const half = h / 2;
    var p_u8: [MAX_HIDDEN]u8 align(64) = undefined;
    if (stm == .white) {
        fillPairwiseNet(net, p_u8[0..half], acc.white[0..h]);
        fillPairwiseNet(net, p_u8[half..h], acc.black[0..h]);
    } else {
        fillPairwiseNet(net, p_u8[0..half], acc.black[0..h]);
        fillPairwiseNet(net, p_u8[half..h], acc.white[0..h]);
    }
    // ZQB9 is always a layerstack net (same body as ZQB8).
    return finishMultiActivated(net, &p_u8, pc, psqt, scale_percent);
}

// ---------------------------------------------------------------------------
// v6 FULL-THREATS incremental state (docs/V6_INCREMENTAL_DESIGN.md, Block B;
// direct delta: artifacts/research/perf-lane2-20261007/SPEC-direct-threat-delta.md).
//
// The per-ply Accumulator carries the threat VALUES (threat rows inside the
// combined white/black halves + psqt_tw/tb scalars), written child-from-parent
// at materialization time together with the HalfKA rows. The
// move's feature changes are generated DIRECTLY from the post-move board and
// the decoded change list (fullthreats.emitMoveDelta), each with its
// direction, so the search path keeps no 60,144-bit feature sets, no undo
// records and nothing to unwind: ensureMaterialized's unwind/reset calls are
// bookkeeping only (depth), and any walk start `top` is valid.
//
// A perspective's threat part rebuilds across a flip crossing (~1.4-4% of
// moves) via a 2-slot flip cache per perspective (slot = mirror flip on/off):
// each slot holds a threat half + the bitset it sums + its PSQT scalars,
// diff-applied against a fresh enumeration of the board exactly like
// finnyRefresh — the flip-space analog of the finny table (full-threat state
// depends on the FLIP only, never on king buckets).
// ---------------------------------------------------------------------------

/// Path depth bound; must cover the search stack's MAX_PLY (asserted at
/// comptime in eval/backend.zig — the two constants cannot import each other).
pub const FT_MAX_PLY: usize = 128;

/// One flip-cache slot: `acc` = Σ threat rows over `feats`, `psqt` their PSQT sums.
/// ZQBA: `acc`/`psqt` also hold the pawn-pair rows of the raw pawn sets `pawns`
/// (white, black) under the slot's flip.
const FtFlipSlot = struct {
    acc: [MAX_HIDDEN]i16 align(64),
    /// The active threat features, as a list: about a dozen in searched
    /// positions (at most MAX_ACTIVE), where a 940-word set cost a 15 KB clear,
    /// a 2 x 7.5 KB diff scan and a 7.5 KB copy per rebuild.
    feats: [fullthreats_mod.MAX_ACTIVE]u16,
    nfeats: usize,
    psqt: [MAX_BUCKETS]i64,
    pawns: [2]u64,
};

/// ZQBA: the pawn-pair rows one move adds (`add`) or removes, per perspective
/// ([0] white, [1] black), as PP1 indices. Built once per materialized move from
/// the decoded change list; empty for moves that change no pawn.
/// ZQBA: the pawn-pair rows one move adds or removes, per perspective ([0] white,
/// [1] black), as PP1 indices (pawnpairs.RowDelta). Built once per materialized move
/// from the decoded change list; empty for moves that change no pawn.
const PawnRowDelta = struct {
    rows: pawnpairs_mod.RowDelta,

    inline fn slice(self: *const PawnRowDelta, pi: usize) PawnRows {
        const n = self.rows.n[pi];
        return .{ .idx = self.rows.idx[pi][0..n], .add = self.rows.add[pi][0..n] };
    }

    inline fn empty(self: *const PawnRowDelta) bool {
        return self.rows.n[0] == 0 and self.rows.n[1] == 0;
    }
};

/// Pawn-pair rows to fold into a threat-row batch (index, add/remove).
const PawnRows = struct {
    idx: []const u16 = &.{},
    add: []const bool = &.{},
};

/// Out-of-line pawn-pair delta computation and prefetching (~15% of moves touch
/// a pawn). Kept `noinline` + cold so the ~85% non-pawn moves do not skip over
/// ~2.9 KB of inlined `pawnpairs.rowDelta` + prefetch code inside `advanceMoveImpl`.
noinline fn pawnRowDeltaCompute(
    net: *const Net,
    board: *const position.Position,
    removed: []const pawnpairs_mod.PawnChange,
    added: []const pawnpairs_mod.PawnChange,
    wflip: u6,
    bflip: u6,
    out: *PawnRowDelta,
) void {
    @branchHint(.cold);
    pawnpairs_mod.rowDelta(board.pieceBitboard(.white, .pawn), board.pieceBitboard(.black, .pawn), removed, added, wflip, bflip, &out.rows);
    const h = net.hidden;
    const p16: ?[*]const i16 = if (net.pawn_psqt_bucketed and net.psqtw16.len != 0)
        net.psqtw16.ptr + net.king_buckets * INPUTS * 8
    else
        null;
    inline for (0..2) |pi| {
        for (out.rows.idx[pi][0..out.rows.n[pi]]) |i| {
            @prefetch(net.pawn_w8.ptr + @as(usize, i) * h, .{ .rw = .read, .locality = 3, .cache = .data });
            if (p16) |ptr| @prefetch(ptr + @as(usize, i) * 8, .{ .rw = .read, .locality = 3, .cache = .data });
        }
    }
}

/// Fill `out` with the pawn-pair rows the move whose piece changes are `changes`
/// adds and removes; `board` is the POST-move position and `wflip`/`bflip` the
/// post-move flips (only used for perspectives whose flip did not change). The
/// rows are prefetched here: they are applied after the threat delta, which gives
/// the loads time to land.
fn pawnRowDelta(net: *const Net, changes: []const Change, board: *const position.Position, wflip: u6, bflip: u6, out: *PawnRowDelta) void {
    out.rows.n = .{ 0, 0 };
    var removed: [MAX_MOVE_CHANGES]pawnpairs_mod.PawnChange = undefined;
    var added: [MAX_MOVE_CHANGES]pawnpairs_mod.PawnChange = undefined;
    var nr: usize = 0;
    var na: usize = 0;
    for (changes) |c| {
        if (c.pt != .pawn) continue;
        const pc = pawnpairs_mod.PawnChange{ .sq = c.sq, .black = c.color == .black };
        if (c.add) {
            added[na] = pc;
            na += 1;
        } else {
            removed[nr] = pc;
            nr += 1;
        }
    }
    if (nr == 0 and na == 0) return;
    pawnRowDeltaCompute(net, board, removed[0..nr], added[0..na], wflip, bflip, out);
}

pub const FullThreatState = struct {
    /// Membership scratch of the flip-cache rebuild: all zero between uses
    /// (rebuildFromSlot sets and clears only the words of its two lists).
    /// Since the direct delta (lane 2 #4) the search path keeps NO feature
    /// bitsets: each materialized move's toggles come from (post-move board,
    /// change list) alone.
    mark: fullthreats_mod.PerspBits = [_]u64{0} ** fullthreats_mod.WORDS,
    /// Ply of the materialized path the threat state was last advanced to
    /// (bookkeeping for ensureMaterialized's unwind contract only).
    depth: usize = 0,
    /// 2-slot flip cache per perspective: [persp][flip != 0].
    cache: [2][2]FtFlipSlot = undefined,
    cache_valid: [2][2]bool = .{ .{ false, false }, .{ false, false } },

    /// Root reset (prepareRoot): empty path, cold flip cache. The root
    /// Accumulator refresh is separate (refresh()).
    pub fn prepare(self: *FullThreatState, pos: *const position.Position) void {
        _ = pos;
        self.depth = 0;
        self.cache_valid = .{ .{ false, false }, .{ false, false } };
        @memset(&self.mark, 0);
    }

    /// Re-anchor at path depth `target` (ensureMaterialized's walk start):
    /// nothing board-derived is stored on the path, so this is bookkeeping.
    pub fn unwindTo(self: *FullThreatState, target: usize) void {
        if (self.depth > target) self.depth = target;
    }

    /// A null move changes no pieces; the child's threat halves/scalars are
    /// carried by Accumulator.copyFrom.
    pub fn advanceNull(self: *FullThreatState) void {
        std.debug.assert(self.depth + 1 < FT_MAX_PLY);
        self.depth += 1;
    }

    /// Write the child's accumulator halves and PSQT scalars from the parent's
    /// across one materialized move (board = POST-move position, `changes` =
    /// the move's decoded piece feature list). ZQB9/ZQBA keep ONE accumulator
    /// half per perspective holding HalfKA + threat (+ pawn-pair) rows, so a
    /// move writes each child half in ONE fused pass: parent half + the move's
    /// HalfKA rows + its directly generated threat rows
    /// (fullthreats.emitMoveDelta). A king move that changes the mover's frame
    /// takes one of two rebuilds:
    ///  - king bucket changed, threat mirror unchanged: the threat part rides
    ///    along as parent half - old-bucket HalfKA (finny entry brought to the
    ///    parent's pieces), onto the new bucket's finny entry (crossFlush);
    ///  - threat mirror changed (a king crossing the d/e boundary): new-frame
    ///    finny entry + the threat flip-cache slot, both rebuilt from the board.
    pub inline fn advanceMove(
        self: *FullThreatState,
        net: *const Net,
        child: *Accumulator,
        parent: *const Accumulator,
        changes: []const Change,
        board: *const position.Position,
        finny: *FinnyTable,
    ) void {
        advanceMoveImpl(self, net, child, parent, changes.ptr, changes.len, board, finny);
    }

    /// advanceMove's body behind a kernel_cc entry. `noinline` keeps its 3 KB
    /// RowSink frame and hot threat-walk out of `ensureMaterialized`.
    noinline fn advanceMoveImpl(self: *FullThreatState, net: *const Net, child: *Accumulator, parent: *const Accumulator, chg_ptr: [*]const Change, chg_len: usize, board: *const position.Position, finny: *FinnyTable) align(64) callconv(kernel_cc) void { // align(64): pins hot entry placement (layout stability, not call speed)
        std.debug.assert(self.depth + 1 < FT_MAX_PLY);
        const changes = chg_ptr[0..chg_len];
        const h = net.hidden;
        const pb = net.psqt_buckets;
        const ctx = [2]PerspCtx{ Accumulator.perspCtx(net, .white, board), Accumulator.perspCtx(net, .black, board) };
        const new_flips = fullthreats_mod.kingFlips(board);
        // Only the mover's king can change a frame; read it off the change list
        // (old king square = the king's removal). tflip: threat mirror changed;
        // cross: HalfKA bucket/flip changed with the threat mirror unchanged.
        var tflip = [2]bool{ false, false };
        var cross = [2]bool{ false, false };
        var pre_ctx: PerspCtx = undefined;
        for (changes) |c| {
            if (c.pt == .king and !c.add) {
                const pi = @intFromEnum(c.color);
                const old_flip: u6 = if ((c.sq & 7) > 3) 7 else 0;
                tflip[pi] = old_flip != (if (c.color == .white) new_flips.w else new_flips.b);
                pre_ctx = if (c.color == .white) Accumulator.kingCtx(net, .white, c.sq) else Accumulator.kingCtx(net, .black, c.sq);
                cross[pi] = !tflip[pi] and (pre_ctx.bucket != ctx[pi].bucket or pre_ctx.flip != ctx[pi].flip);
            }
        }
        // The move's HalfKA rows per perspective (same counts for both), gathered
        // and prefetched before the threat walk so the loads overlap it.
        const th = net.threat_hidden;
        const hk_i8 = net.feature_weights_i8.len != 0;
        const split_ft = th < h;
        var hadd8: [2][2][*]const i8 = undefined;
        var hsub8: [2][2][*]const i8 = undefined;
        var hwi: [4]usize = undefined;
        var hbi: [4]usize = undefined;
        var na: usize = 0;
        var ns: usize = 0;
        std.debug.assert(changes.len <= 4);
        if (hk_i8) {
            const rows8 = net.feature_weights_i8.ptr;
            const stride8 = net.halfka_row_stride;
            for (changes, 0..) |c, ci| {
                const wi = halfkaIndex(.white, ctx[0], c.color, c.pt, c.sq);
                const bi = halfkaIndex(.black, ctx[1], c.color, c.pt, c.sq);
                hwi[ci] = wi;
                hbi[ci] = bi;
                const wr = rows8 + wi * stride8;
                const br = rows8 + bi * stride8;
                if (c.add) {
                    hadd8[0][na] = wr;
                    hadd8[1][na] = br;
                    na += 1;
                } else {
                    hsub8[0][ns] = wr;
                    hsub8[1][ns] = br;
                    ns += 1;
                }
            }
        } else {
            @branchHint(.cold);
            gatherHalfkaI16Cold(ctx, changes, &hwi, &hbi, &na, &ns);
        }
        // Prefetch HalfKA Tile-0 heads outside `for (changes)` so LLVM does not
        // unswitch `for (changes)` across `tflip`/`cross`/`th < h` (saves ~3.5 KB
        // of duplicated `halfkaIndex`+prefetch code). `na` and `ns` are always 1 or 2.
        std.debug.assert(na >= 1 and ns >= 1);
        if (hk_i8 and split_ft) {
            inline for (0..2) |pi| {
                if (!tflip[pi] and !cross[pi]) {
                    prefetchHalfkaSplitHeadI8(hadd8[pi][0], th);
                    prefetchHalfkaSplitHeadI8(hsub8[pi][0], th);
                    if (na > 1) prefetchHalfkaSplitHeadI8(hadd8[pi][1], th);
                    if (ns > 1) prefetchHalfkaSplitHeadI8(hsub8[pi][1], th);
                }
            }
        } else {
            @branchHint(.cold);
            prefetchHalfkaLegacyCold(net, hk_i8, split_ft, th, h, tflip, cross, changes, &hwi, &hbi, &hadd8, &hsub8, na, ns);
        }
        // Prefetch packed HalfKA PSQT rows (random 16B lookups into 300KB table)
        // outside the feature loop so LLVM doesn't unswitch/duplicate halfkaIndex.
        if (net.psqtw16.len != 0) {
            const p16 = net.psqtw16.ptr;
            for (0..changes.len) |ci| {
                @prefetch(p16 + hwi[ci] * 8, .{ .rw = .read, .locality = 3, .cache = .data });
                @prefetch(p16 + hbi[ci] * 8, .{ .rw = .read, .locality = 3, .cache = .data });
            }
        }
        var sqbuf: [4]fullthreats_mod.SquareChange = undefined;
        const nsq = squareChangesFrom(changes, &sqbuf);
        // ZQBA: the move's pawn-pair row delta (empty unless a pawn changed),
        // under the post-move flips; a flip-changed perspective ignores it.
        var pd: PawnRowDelta = undefined;
        pd.rows.n = .{ 0, 0 };
        if (net.pawn_inputs != 0) pawnRowDelta(net, changes, board, new_flips.w, new_flips.b, &pd);

        var sink: RowSink = undefined;
        sink.rows = net.threat_w8.ptr;
        sink.h = th;
        if (net.threat_psqt_shared) {
            sink.psqt_bytes = @ptrCast(net.psqtw.ptr);
            sink.psqt_stride = @sizeOf(i32);
        } else if (net.psqtw16.len != 0) {
            sink.psqt_bytes = @ptrCast(net.psqtw16.ptr + net.king_buckets * INPUTS * 8);
            sink.psqt_stride = 8 * @sizeOf(i16);
        } else {
            sink.psqt_bytes = @ptrCast(net.psqtw.ptr + net.king_buckets * INPUTS * pb);
            sink.psqt_stride = pb * @sizeOf(i32);
        }
        sink.wdst = &child.white;
        sink.bdst = &child.black;
        sink.wpend.initEmpty();
        sink.bpend.initEmpty();
        // Flush sources: the PARENT halves until a (cold) overflow flush
        // materializes a child half early — see pushAddFrom/pushSubFrom.
        sink.wsrc = &parent.white;
        sink.bsrc = &parent.black;
        // Two changed squares (all but en passant and castling): specialized
        // ordered slot-space walk with unchecked sink appends (<= 46 < 48),
        // eliminating all mid-walk flushInto calls and ClassBoard/RayFocus YMM spills.
        if (comptime fullthreats_mod.has_avx2) {
            if (nsq == 2 and ((sqbuf[0].new == .none and sqbuf[1].new != .none) or (sqbuf[1].new == .none and sqbuf[0].new != .none))) {
                const from_i: usize = @intFromBool(sqbuf[0].new != .none);
                const ray2_sink = Ray2Sink{ .inner = &sink };
                fullthreats_mod.emitMoveDeltaRay2Ordered(board, sqbuf[from_i], sqbuf[1 - from_i], ray2_sink);
                sink.nqa = sink.wpend.na;
                sink.nqs = sink.wpend.ns;
            } else {
                sink.nqa = 0;
                sink.nqs = 0;
                emitMoveDeltaCold(board, &sqbuf, nsq, &sink);
            }
        } else {
            sink.nqa = 0;
            sink.nqs = 0;
            fullthreats_mod.emitMoveDelta(board, sqbuf[0..nsq], &sink);
        }
        var wpsqt: [MAX_BUCKETS]i64 = undefined;
        var bpsqt: [MAX_BUCKETS]i64 = undefined;
        sink.sumPsqt(net, &wpsqt, &bpsqt);

        // Consume prefetched HalfKA `psqtw16` and ZQBC pawn-pair `psqtw16` rows
        // right after the threat walk — while still L1D-hot and BEFORE
        // `CombinedFlush` streams ~45 KB of threat rows through L1D.
        // Rebuilt perspectives (`cross` / `tflip`) overwrite their outputs below.
        if (pb == 8 and net.psqtw16.len != 0) {
            var dw32: @Vector(8, i32) = @splat(0);
            var db32: @Vector(8, i32) = @splat(0);
            const p16 = net.psqtw16.ptr;
            for (changes, 0..) |c, ci| {
                const dw: @Vector(8, i32) = @as(@Vector(8, i16), (p16 + hwi[ci] * 8)[0..8].*);
                const db: @Vector(8, i32) = @as(@Vector(8, i16), (p16 + hbi[ci] * 8)[0..8].*);
                if (c.add) {
                    dw32 += dw;
                    db32 += db;
                } else {
                    dw32 -= dw;
                    db32 -= db;
                }
            }
            child.psqt_hw[0..8].* = @as(@Vector(8, i64), parent.psqt_hw[0..8].*) + @as(@Vector(8, i64), dw32);
            child.psqt_hb[0..8].* = @as(@Vector(8, i64), parent.psqt_hb[0..8].*) + @as(@Vector(8, i64), db32);
        } else {
            @branchHint(.cold);
            updateHalfkaPsqtCold(net, child, parent, changes, &hwi, &hbi);
        }

        const hybrid_pp_p16 = net.pawn_psqt_bucketed and net.psqtw16.len != 0;
        if (hybrid_pp_p16) {
            const pp16 = net.psqtw16.ptr + net.king_buckets * INPUTS * 8;
            inline for (0..2) |pi| {
                const tpsqt = if (pi == 0) &child.psqt_tw else &child.psqt_tb;
                const ppsqt = if (pi == 0) &parent.psqt_tw else &parent.psqt_tb;
                const spsqt = if (pi == 0) &wpsqt else &bpsqt;
                tpsqt[8] = ppsqt[8] + spsqt[8];
                if (pd.rows.n[pi] == 0) {
                    tpsqt[0..8].* = ppsqt[0..8].*;
                } else {
                    var d32: @Vector(8, i32) = @splat(0);
                    const rows = pd.slice(pi);
                    for (rows.idx, rows.add) |p, add| {
                        const neg: @Vector(8, i32) = @splat(@as(i32, @intFromBool(add)) - 1);
                        const v: @Vector(8, i32) = @as(@Vector(8, i16), (pp16 + @as(usize, p) * 8)[0..8].*);
                        d32 += (v ^ neg) - neg;
                    }
                    tpsqt[0..8].* = @as(@Vector(8, i64), ppsqt[0..8].*) + @as(@Vector(8, i64), d32);
                }
            }
        }

        var mover_h: ?*const [MAX_BUCKETS]i64 = null;
        inline for (0..2) |pi| {
            const persp: types.Color = @enumFromInt(pi);
            const half = if (pi == 0) &child.white else &child.black;
            const parent_half = if (pi == 0) &parent.white else &parent.black;
            const pend = if (pi == 0) &sink.wpend else &sink.bpend;
            const src = if (pi == 0) &sink.wsrc else &sink.bsrc;
            const tpsqt = if (pi == 0) &child.psqt_tw else &child.psqt_tb;
            const ppsqt = if (pi == 0) &parent.psqt_tw else &parent.psqt_tb;
            const spsqt = if (pi == 0) &wpsqt else &bpsqt;
            if (tflip[pi]) {
                @branchHint(.cold);
                mover_h = self.advanceTflip(net, persp, child, ctx[pi], if (pi == 0) new_flips.w else new_flips.b, board, finny);
            } else {
                if (!hybrid_pp_p16) {
                    @branchHint(.cold);
                    updateThreatPsqtLegacyCold(net, tpsqt, ppsqt, spsqt, pd.slice(pi));
                }
                if (split_ft and hk_i8) {
                    // ZQBC split-width FT + i8 HalfKA: Block A [0..th) gets
                    // HalfKA + Threats + Pawn_A; Block B [th..h) gets HalfKA +
                    // Pawn_B ONLY (zero threat loads or adds).
                    var src_a: [*]const i16 = src.*;
                    if (pd.rows.n[pi] != 0) pushPawnRowsSlice(net, pend, half, &src_a, th, 0, pd.slice(pi));
                    if (cross[pi]) {
                        @branchHint(.cold);
                        mover_h = advanceCrossSplit(net, persp, pend, half, src_a, parent_half, th, h, changes, pd.slice(pi), pre_ctx, ctx[pi], board, finny);
                    } else {
                        const ovf = net.halfka_out_packed.ptr;
                        switch (na) {
                            inline 1, 2 => |cna| switch (ns) {
                                inline 1, 2 => |cns| {
                                    CombinedFlushT(i8, cna, cns).run(pend, half, src_a, th, &hadd8[pi], &hsub8[pi]);
                                    if (pd.rows.n[pi] == 0) {
                                        FlushHalfkaOnlyT(i8, cna, cns).run(half, parent_half, th, h, &hadd8[pi], &hsub8[pi], ovf);
                                    } else {
                                        flushBlockBPawnT(i8, cna, cns, net, half, parent_half, th, h, &hadd8[pi], &hsub8[pi], pd.slice(pi));
                                    }
                                },
                                else => unreachable,
                            },
                            else => unreachable,
                        }
                    }
                } else {
                    @branchHint(.cold);
                    if (flushPerspLegacyCold(
                        net,
                        persp,
                        hk_i8,
                        th,
                        h,
                        cross[pi],
                        pend,
                        half,
                        src,
                        parent_half,
                        changes,
                        pd.slice(pi),
                        pre_ctx,
                        ctx[pi],
                        board,
                        finny,
                        if (pi == 0) &hwi else &hbi,
                        &hadd8[pi],
                        &hsub8[pi],
                        na,
                        ns,
                    )) |mh| {
                        mover_h = mh;
                    }
                }
            }
        }

        if (mover_h) |mh| {
            if (tflip[0] or cross[0]) child.psqt_hw = mh.* else child.psqt_hb = mh.*;
        }
        self.depth += 1;
    }

    inline fn prefetchHalfkaHeadI8(row: [*]const i8) void {
        const hk_t0_pairs = (8 * VEC16) / 128;
        inline for (0..hk_t0_pairs) |l| @prefetch(row + 128 * l, .{ .rw = .read, .locality = 3, .cache = .data });
    }

    inline fn prefetchHalfkaSplitHeadI8(row: [*]const i8, th: usize) void {
        prefetchHalfkaHeadI8(row);
        @prefetch(row + th, .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(row + th + 128, .{ .rw = .read, .locality = 3, .cache = .data });
    }

    /// Prefetch Tile 0 of one HalfKA row: 2x 128B pairs (256B) on AVX2, 4x 128B
    /// pairs (512B) on AVX-512, matching `CombinedFlush`'s `U = 8` Tile 0 width.
    inline fn prefetchHalfkaHead(row: [*]const i16) void {
        const hk_t0_pairs = (8 * VEC16) / 64;
        inline for (0..hk_t0_pairs) |l| @prefetch(row + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
    }

    inline fn prefetchHalfkaSplitHead(row: [*]const i16, th: usize) void {
        prefetchHalfkaHead(row);
        @prefetch(row + th, .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(row + th + 64, .{ .rw = .read, .locality = 3, .cache = .data });
    }

    /// Cold threat+pawn PSQT fallback for legacy nets without `hybrid_pp_p16`
    /// (`pawn_psqt_bucketed and psqtw16.len != 0`). Out-of-line so `advanceMoveImpl`
    /// does not inline two copies (white/black) of the legacy 4-way `tpb` dispatch.
    noinline fn updateThreatPsqtLegacyCold(
        net: *const Net,
        tpsqt: *[MAX_BUCKETS]i64,
        ppsqt: *const [MAX_BUCKETS]i64,
        spsqt: *[MAX_BUCKETS]i64,
        pawn: PawnRows,
    ) void {
        @branchHint(.cold);
        const pb = net.psqt_buckets;
        const tpb: usize = if (net.pawn_psqt_bucketed) 9 else if (net.threat_psqt_shared) 1 else pb;
        if (tpb == 1) {
            tpsqt[0] = ppsqt[0];
        } else if (tpb == 8) {
            tpsqt[0..8].* = ppsqt[0..8].*;
        } else if (tpb == 9) {
            tpsqt[0..8].* = ppsqt[0..8].*;
            tpsqt[8] = ppsqt[8] + spsqt[8];
        } else {
            tpsqt.* = ppsqt.*;
        }
        if (pawn.idx.len != 0) addPawnPsqtLegacy(if (tpb == 9) tpsqt else spsqt, net, pawn);
        if (tpb == 1) {
            tpsqt[0] += spsqt[0];
        } else if (tpb == 8) {
            tpsqt[0..8].* = @as(@Vector(8, i64), tpsqt[0..8].*) + @as(@Vector(8, i64), spsqt[0..8].*);
        } else if (tpb != 9) {
            for (0..tpb) |b| tpsqt[b] += spsqt[b];
        }
    }

    /// Cold HalfKA gather for legacy i16 HalfKA nets (`!hk_i8`). Kept out-of-line
    /// so `advanceMoveImpl` stays compact on ZQBC v3 i8-HalfKA nets.
    noinline fn gatherHalfkaI16Cold(
        ctx: [2]PerspCtx,
        changes: []const Change,
        hwi: *[4]usize,
        hbi: *[4]usize,
        na: *usize,
        ns: *usize,
    ) void {
        @branchHint(.cold);
        for (changes, 0..) |c, ci| {
            hwi[ci] = halfkaIndex(.white, ctx[0], c.color, c.pt, c.sq);
            hbi[ci] = halfkaIndex(.black, ctx[1], c.color, c.pt, c.sq);
            if (c.add) {
                na.* += 1;
            } else {
                ns.* += 1;
            }
        }
    }

    /// Cold HalfKA prefetch fallback for legacy non-split (`th == h`) or i16
    /// (`!hk_i8`) nets. Preserves exact prefetch patterns out-of-line.
    noinline fn prefetchHalfkaLegacyCold(
        net: *const Net,
        hk_i8: bool,
        split_ft: bool,
        th: usize,
        h: usize,
        tflip: [2]bool,
        cross: [2]bool,
        changes: []const Change,
        hwi: *const [4]usize,
        hbi: *const [4]usize,
        hadd8: *const [2][2][*]const i8,
        hsub8: *const [2][2][*]const i8,
        na: usize,
        ns: usize,
    ) void {
        @branchHint(.cold);
        if (hk_i8) {
            inline for (0..2) |pi| {
                if (!tflip[pi] and !cross[pi]) {
                    prefetchHalfkaHeadI8(hadd8[pi][0]);
                    prefetchHalfkaHeadI8(hsub8[pi][0]);
                    if (na > 1) prefetchHalfkaHeadI8(hadd8[pi][1]);
                    if (ns > 1) prefetchHalfkaHeadI8(hsub8[pi][1]);
                }
            }
            return;
        }
        var hadd: [2][2][*]const i16 = undefined;
        var hsub: [2][2][*]const i16 = undefined;
        var a: usize = 0;
        var s: usize = 0;
        for (changes, 0..) |c, ci| {
            const wr = net.feature_weights.ptr + hwi[ci] * h;
            const br = net.feature_weights.ptr + hbi[ci] * h;
            if (c.add) {
                hadd[0][a] = wr;
                hadd[1][a] = br;
                a += 1;
            } else {
                hsub[0][s] = wr;
                hsub[1][s] = br;
                s += 1;
            }
        }
        inline for (0..2) |pi| {
            if (!tflip[pi] and !cross[pi]) {
                if (split_ft) {
                    prefetchHalfkaSplitHead(hadd[pi][0], th);
                    prefetchHalfkaSplitHead(hsub[pi][0], th);
                    if (na > 1) prefetchHalfkaSplitHead(hadd[pi][1], th);
                    if (ns > 1) prefetchHalfkaSplitHead(hsub[pi][1], th);
                } else {
                    prefetchHalfkaHead(hadd[pi][0]);
                    prefetchHalfkaHead(hsub[pi][0]);
                    if (na > 1) prefetchHalfkaHead(hadd[pi][1]);
                    if (ns > 1) prefetchHalfkaHead(hsub[pi][1]);
                }
            }
        }
    }

    /// Cold perspective flush for legacy non-split (`th == h`) or i16-HalfKA
    /// (`!hk_i8`) nets. Out-of-line so `advanceMoveImpl` does not inline two copies
    /// of ZQBA/ZQBB and i16 HalfKA flushes alongside the hot ZQBC v3 i8 split path.
    noinline fn flushPerspLegacyCold(
        net: *const Net,
        persp: types.Color,
        hk_i8: bool,
        th: usize,
        h: usize,
        is_cross: bool,
        pend: *PendingThreatRowsT(i8),
        half: *[MAX_HIDDEN]i16,
        src: **const [MAX_HIDDEN]i16,
        parent_half: *const [MAX_HIDDEN]i16,
        changes: []const Change,
        pawn: PawnRows,
        pre_ctx: PerspCtx,
        cur_ctx: PerspCtx,
        board: *const position.Position,
        finny: *FinnyTable,
        hi: *const [4]usize,
        hadd8_p: *const [2][*]const i8,
        hsub8_p: *const [2][*]const i8,
        na: usize,
        ns: usize,
    ) ?*const [MAX_BUCKETS]i64 {
        @branchHint(.cold);
        var hadd_p: [2][*]const i16 = undefined;
        var hsub_p: [2][*]const i16 = undefined;
        if (!hk_i8) {
            var a: usize = 0;
            var s: usize = 0;
            for (changes, 0..) |c, ci| {
                const r = net.feature_weights.ptr + hi[ci] * h;
                if (c.add) {
                    hadd_p[a] = r;
                    a += 1;
                } else {
                    hsub_p[s] = r;
                    s += 1;
                }
            }
        }
        if (th == h) {
            // ZQBA/ZQBB: the move's pawn-pair rows join the same batch.
            if (pawn.idx.len != 0) pushPawnRows(net, pend, half, src, h, pawn);
            if (is_cross) {
                return if (persp == .white)
                    advanceCross(net, .white, pend, half, src.*, h, changes, pre_ctx, cur_ctx, board, finny)
                else
                    advanceCross(net, .black, pend, half, src.*, h, changes, pre_ctx, cur_ctx, board, finny);
            } else if (hk_i8) {
                const ovf = net.halfka_out_packed.ptr;
                switch (na) {
                    inline 1, 2 => |cna| switch (ns) {
                        inline 1, 2 => |cns| {
                            CombinedFlushT(i8, cna, cns).run(pend, half, src.*, h, hadd8_p, hsub8_p);
                            inline for (0..cna) |k| applyHalfkaOutliersTail(half, hadd8_p[k], h, ovf, true);
                            inline for (0..cns) |k| applyHalfkaOutliersTail(half, hsub8_p[k], h, ovf, false);
                        },
                        else => unreachable,
                    },
                    else => unreachable,
                }
            } else {
                switch (na) {
                    inline 1, 2 => |cna| switch (ns) {
                        inline 1, 2 => |cns| CombinedFlush(cna, cns).run(pend, half, src.*, h, &hadd_p, &hsub_p),
                        else => unreachable,
                    },
                    else => unreachable,
                }
            }
        } else {
            // ZQBC split-width FT with legacy i16 HalfKA (`!hk_i8`).
            var src_a: [*]const i16 = src.*;
            if (pawn.idx.len != 0) pushPawnRowsSlice(net, pend, half, &src_a, th, 0, pawn);
            if (is_cross) {
                return if (persp == .white)
                    advanceCrossSplit(net, .white, pend, half, src_a, parent_half, th, h, changes, pawn, pre_ctx, cur_ctx, board, finny)
                else
                    advanceCrossSplit(net, .black, pend, half, src_a, parent_half, th, h, changes, pawn, pre_ctx, cur_ctx, board, finny);
            } else {
                switch (na) {
                    inline 1, 2 => |cna| switch (ns) {
                        inline 1, 2 => |cns| {
                            CombinedFlush(cna, cns).run(pend, half, src_a, th, &hadd_p, &hsub_p);
                            if (pawn.idx.len == 0) {
                                FlushHalfkaOnly(cna, cns).run(half, parent_half, th, h, &hadd_p, &hsub_p, 0);
                            } else {
                                flushBlockBPawnT(i16, cna, cns, net, half, parent_half, th, h, &hadd_p, &hsub_p, pawn);
                            }
                        },
                        else => unreachable,
                    },
                    else => unreachable,
                }
            }
        }
        return null;
    }

    /// Cold HalfKA PSQT fallback for nets other than packed `pb == 8` (`psqtw16`),
    /// including `pb == 1`. Out-of-line to keep `advanceMoveImpl` compact.
    noinline fn updateHalfkaPsqtCold(
        net: *const Net,
        child: *Accumulator,
        parent: *const Accumulator,
        changes: []const Change,
        hwi: *const [4]usize,
        hbi: *const [4]usize,
    ) void {
        @branchHint(.cold);
        const pb = net.psqt_buckets;
        if (pb == 1) {
            var sw = parent.psqt_hw[0];
            var sb = parent.psqt_hb[0];
            for (changes, 0..) |c, ci| {
                const wv: i64 = net.psqtw[hwi[ci]];
                const bv: i64 = net.psqtw[hbi[ci]];
                if (c.add) {
                    sw += wv;
                    sb += bv;
                } else {
                    sw -= wv;
                    sb -= bv;
                }
            }
            child.psqt_hw[0] = sw;
            child.psqt_hb[0] = sb;
            return;
        }
        if (pb == 8) {
            child.psqt_hw[0..8].* = parent.psqt_hw[0..8].*;
            child.psqt_hb[0..8].* = parent.psqt_hb[0..8].*;
        } else {
            child.psqt_hw = parent.psqt_hw;
            child.psqt_hb = parent.psqt_hb;
        }
        var hw_delta: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
        var hb_delta: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
        for (changes, 0..) |c, ci| {
            if (c.add) {
                addPsqtVecRaw(&hw_delta, net, hwi[ci], true);
                addPsqtVecRaw(&hb_delta, net, hbi[ci], true);
            } else {
                addPsqtVecRaw(&hw_delta, net, hwi[ci], false);
                addPsqtVecRaw(&hb_delta, net, hbi[ci], false);
            }
        }
        if (pb == 8) {
            child.psqt_hw[0..8].* = @as(@Vector(8, i64), child.psqt_hw[0..8].*) + @as(@Vector(8, i64), hw_delta[0..8].*);
            child.psqt_hb[0..8].* = @as(@Vector(8, i64), child.psqt_hb[0..8].*) + @as(@Vector(8, i64), hb_delta[0..8].*);
        } else {
            for (0..pb) |b| {
                child.psqt_hw[b] += hw_delta[b];
                child.psqt_hb[b] += hb_delta[b];
            }
        }
    }

    /// Cold direct-delta walk for moves touching != 2 squares (castling, en passant).
    /// Kept out-of-line so `advanceMoveImpl` does not pay the scalar walk's I-cache
    /// footprint on the >99% 2-square moves.
    noinline fn emitMoveDeltaCold(board: *const position.Position, sqbuf: *const [4]fullthreats_mod.SquareChange, nsq: usize, sink: *RowSink) void {
        @branchHint(.cold);
        fullthreats_mod.emitMoveDelta(board, sqbuf[0..nsq], sink);
    }

    noinline fn advanceTflip(
        self: *FullThreatState,
        net: *const Net,
        comptime persp: types.Color,
        child: *Accumulator,
        ctx_p: PerspCtx,
        flip: u6,
        board: *const position.Position,
        finny: *FinnyTable,
    ) *const [MAX_BUCKETS]i64 {
        @branchHint(.cold);
        if (net.feature_weights_i8.len != 0) {
            var pq8: PendingThreatRowsT(i8) = undefined;
            pq8.initEmpty();
            const entry = finnySyncI8(finny, net, persp, ctx_p, &board.mailbox, &pq8);
            const pq_na = pq8.na;
            const pq_ns = pq8.ns;
            self.rebuildFromSlotT(i8, net, persp, child, flip, board, &entry.acc, &pq8);
            const child_half: [*]i16 = if (persp == .white) &child.white else &child.black;
            const ovf = net.halfka_out_packed.ptr;
            const h = net.hidden;
            for (pq8.adds[0..pq_na]) |row| applyHalfkaOutliersPairTail(&entry.acc, true, child_half, true, row, h, ovf);
            for (pq8.subs[0..pq_ns]) |row| applyHalfkaOutliersPairTail(&entry.acc, false, child_half, false, row, h, ovf);
            return &entry.psqt_h;
        }
        var pq: PendingThreatRowsT(i16) = undefined;
        pq.initEmpty();
        const entry = finnySync(finny, net, persp, ctx_p, &board.mailbox, &pq);
        self.rebuildFromSlotT(i16, net, persp, child, flip, board, &entry.acc, &pq);
        return &entry.psqt_h;
    }

    noinline fn advanceCross(
        net: *const Net,
        comptime persp: types.Color,
        pend: *PendingThreatRowsT(i8),
        half: *[MAX_HIDDEN]i16,
        src: *const [MAX_HIDDEN]i16,
        h: usize,
        changes: []const Change,
        pre_ctx: PerspCtx,
        ctx_p: PerspCtx,
        board: *const position.Position,
        finny: *FinnyTable,
    ) *const [MAX_BUCKETS]i64 {
        var mail_parent = board.mailbox;
        for (changes) |c| {
            if (c.add) mail_parent[c.sq] = .none;
        }
        for (changes) |c| {
            if (!c.add) mail_parent[c.sq] = piece.Piece.make(c.color, c.pt);
        }
        if (net.feature_weights_i8.len != 0) {
            var qa8: PendingThreatRowsT(i8) = undefined;
            var qb8: PendingThreatRowsT(i8) = undefined;
            qa8.initEmpty();
            qb8.initEmpty();
            const fa = finnySyncI8(finny, net, persp, pre_ctx, &mail_parent, &qa8);
            const fb = finnySyncI8(finny, net, persp, ctx_p, &board.mailbox, &qb8);
            const qa_na = qa8.na;
            const qa_ns = qa8.ns;
            const qb_na = qb8.na;
            const qb_ns = qb8.ns;
            crossFlushT(i8, pend, half, src, h, &fa.acc, &qa8, &fb.acc, &qb8);
            const ovf = net.halfka_out_packed.ptr;
            for (qa8.adds[0..qa_na]) |row| applyHalfkaOutliersPairTail(&fa.acc, true, half, false, row, h, ovf);
            for (qa8.subs[0..qa_ns]) |row| applyHalfkaOutliersPairTail(&fa.acc, false, half, true, row, h, ovf);
            for (qb8.adds[0..qb_na]) |row| applyHalfkaOutliersPairTail(&fb.acc, true, half, true, row, h, ovf);
            for (qb8.subs[0..qb_ns]) |row| applyHalfkaOutliersPairTail(&fb.acc, false, half, false, row, h, ovf);
            return &fb.psqt_h;
        }
        var qa: PendingThreatRowsT(i16) = undefined;
        var qb: PendingThreatRowsT(i16) = undefined;
        qa.initEmpty();
        qb.initEmpty();
        const fa = finnySync(finny, net, persp, pre_ctx, &mail_parent, &qa);
        const fb = finnySync(finny, net, persp, ctx_p, &board.mailbox, &qb);
        crossFlush(pend, half, src, h, &fa.acc, &qa, &fb.acc, &qb);
        return &fb.psqt_h;
    }

    noinline fn flushBlockBPawnT(
        comptime HK: type,
        comptime na: usize,
        comptime ns: usize,
        net: *const Net,
        half: *[MAX_HIDDEN]i16,
        parent_half: *const [MAX_HIDDEN]i16,
        th: usize,
        h: usize,
        hadd_a: *const [2][*]const HK,
        hsub_a: *const [2][*]const HK,
        pawn: PawnRows,
    ) void {
        @branchHint(.cold);
        const dst_b: [*]i16 = @as([*]i16, half) + th;
        var src_b: [*]const i16 = @as([*]const i16, parent_half) + th;
        const len_b = h - th;
        var hadd_b: [2][*]const HK = undefined;
        var hsub_b: [2][*]const HK = undefined;
        inline for (0..na) |k| {
            hadd_b[k] = hadd_a[k] + th;
            if (comptime HK == i8) @prefetch(hadd_a[k] + h, .{ .rw = .read, .locality = 3, .cache = .data });
        }
        inline for (0..ns) |k| {
            hsub_b[k] = hsub_a[k] + th;
            if (comptime HK == i8) @prefetch(hsub_a[k] + h, .{ .rw = .read, .locality = 3, .cache = .data });
        }
        var ppend: PendingThreatRowsT(i8) = undefined;
        ppend.initEmpty();
        pushPawnRowsSlice(net, &ppend, dst_b, &src_b, len_b, th, pawn);
        CombinedFlushT(HK, na, ns).run(&ppend, dst_b, src_b, len_b, &hadd_b, &hsub_b);
        if (comptime HK == i8) {
            const ovf = net.halfka_out_packed.ptr;
            inline for (0..na) |k| applyHalfkaOutliersAll15(half, hadd_a[k], h, ovf, true);
            inline for (0..ns) |k| applyHalfkaOutliersAll15(half, hsub_a[k], h, ovf, false);
        }
    }

    noinline fn advanceCrossSplit(
        net: *const Net,
        comptime persp: types.Color,
        pend: *PendingThreatRowsT(i8),
        half: *[MAX_HIDDEN]i16,
        src_a: [*]const i16,
        parent_half: *const [MAX_HIDDEN]i16,
        th: usize,
        h: usize,
        changes: []const Change,
        pawn: PawnRows,
        pre_ctx: PerspCtx,
        ctx_p: PerspCtx,
        board: *const position.Position,
        finny: *FinnyTable,
    ) *const [MAX_BUCKETS]i64 {
        @branchHint(.cold);
        var mail_parent = board.mailbox;
        for (changes) |c| {
            if (c.add) mail_parent[c.sq] = .none;
        }
        for (changes) |c| {
            if (!c.add) mail_parent[c.sq] = piece.Piece.make(c.color, c.pt);
        }
        if (net.feature_weights_i8.len != 0) {
            var qa8: PendingThreatRowsT(i8) = undefined;
            var qb8: PendingThreatRowsT(i8) = undefined;
            qa8.initEmpty();
            qb8.initEmpty();
            const fa = finnySyncI8(finny, net, persp, pre_ctx, &mail_parent, &qa8);
            const fb = finnySyncI8(finny, net, persp, ctx_p, &board.mailbox, &qb8);
            const qa_na = qa8.na;
            const qa_ns = qa8.ns;
            const qb_na = qb8.na;
            const qb_ns = qb8.ns;
            if (pawn.idx.len == 0) {
                crossFlushRangeT(i8, pend, half, src_a, th, &fa.acc, &qa8, &fb.acc, &qb8, false);
                crossFlushBlockBOnlyT(i8, half, parent_half, th, h, &fa.acc, &qa8, &fb.acc, &qb8);
            } else {
                var qa_b: PendingThreatRowsT(i8) = undefined;
                var qb_b: PendingThreatRowsT(i8) = undefined;
                qa_b.na = qa8.na;
                qa_b.ns = qa8.ns;
                qb_b.na = qb8.na;
                qb_b.ns = qb8.ns;
                for (0..qa8.na) |k| qa_b.adds[k] = qa8.adds[k] + th;
                for (0..qa8.ns) |k| qa_b.subs[k] = qa8.subs[k] + th;
                for (0..qb8.na) |k| qb_b.adds[k] = qb8.adds[k] + th;
                for (0..qb8.ns) |k| qb_b.subs[k] = qb8.subs[k] + th;
                crossFlushRangeT(i8, pend, half, src_a, th, &fa.acc, &qa8, &fb.acc, &qb8, true);
                const dst_b: [*]i16 = @as([*]i16, half) + th;
                var src_b: [*]const i16 = @as([*]const i16, parent_half) + th;
                const len_b = h - th;
                var ppend: PendingThreatRowsT(i8) = undefined;
                ppend.initEmpty();
                pushPawnRowsSlice(net, &ppend, dst_b, &src_b, len_b, th, pawn);
                crossFlushT(i8, &ppend, dst_b, src_b, len_b, @as([*]i16, &fa.acc) + th, &qa_b, @as([*]i16, &fb.acc) + th, &qb_b);
            }
            const ovf = net.halfka_out_packed.ptr;
            for (qa8.adds[0..qa_na]) |row| applyHalfkaOutliersPairTail(&fa.acc, true, half, false, row, h, ovf);
            for (qa8.subs[0..qa_ns]) |row| applyHalfkaOutliersPairTail(&fa.acc, false, half, true, row, h, ovf);
            for (qb8.adds[0..qb_na]) |row| applyHalfkaOutliersPairTail(&fb.acc, true, half, true, row, h, ovf);
            for (qb8.subs[0..qb_ns]) |row| applyHalfkaOutliersPairTail(&fb.acc, false, half, false, row, h, ovf);
            return &fb.psqt_h;
        }
        var qa: PendingThreatRowsT(i16) = undefined;
        var qb: PendingThreatRowsT(i16) = undefined;
        qa.initEmpty();
        qb.initEmpty();
        const fa = finnySync(finny, net, persp, pre_ctx, &mail_parent, &qa);
        const fb = finnySync(finny, net, persp, ctx_p, &board.mailbox, &qb);
        if (pawn.idx.len == 0) {
            crossFlushRange(pend, half, src_a, th, &fa.acc, &qa, &fb.acc, &qb, false);
            crossFlushBlockBOnly(half, parent_half, th, h, &fa.acc, &qa, &fb.acc, &qb);
        } else {
            var qa_b: PendingThreatRowsT(i16) = undefined;
            var qb_b: PendingThreatRowsT(i16) = undefined;
            qa_b.na = qa.na;
            qa_b.ns = qa.ns;
            qb_b.na = qb.na;
            qb_b.ns = qb.ns;
            for (0..qa.na) |k| qa_b.adds[k] = qa.adds[k] + th;
            for (0..qa.ns) |k| qa_b.subs[k] = qa.subs[k] + th;
            for (0..qb.na) |k| qb_b.adds[k] = qb.adds[k] + th;
            for (0..qb.ns) |k| qb_b.subs[k] = qb.subs[k] + th;
            crossFlushRange(pend, half, src_a, th, &fa.acc, &qa, &fb.acc, &qb, true);
            const dst_b: [*]i16 = @as([*]i16, half) + th;
            var src_b: [*]const i16 = @as([*]const i16, parent_half) + th;
            const len_b = h - th;
            var ppend: PendingThreatRowsT(i8) = undefined;
            ppend.initEmpty();
            pushPawnRowsSlice(net, &ppend, dst_b, &src_b, len_b, th, pawn);
            crossFlush(&ppend, dst_b, src_b, len_b, @as([*]i16, &fa.acc) + th, &qa_b, @as([*]i16, &fb.acc) + th, &qb_b);
        }
        return &fb.psqt_h;
    }

    /// Direct-delta sink: each changed feature pushes its two threat rows into
    /// the perspectives' fused batches (copy-fused against the parent halves),
    /// prefetches their heads and PSQT lines, and logs packed `u32` PSQT pairs
    /// (`iw | (ib << 16)`) split by direction (`q_add`, `q_sub`), summed after
    /// the walk when the lines have landed. Splitting by direction saves 1 KB of
    /// stack vs `[2*MAX]u64`, lets `emitPairUnchecked` index directly via
    /// `wpend.na`/`ns` (zero separate `nq` counter or shift-by-32), and eliminates
    /// branchless sign-flipping and STLF stalls in `sumPsqt`.
    const RowSink = struct {
        rows: [*]const i8,
        h: usize,
        psqt_bytes: [*]const u8,
        psqt_stride: usize,
        wdst: *[MAX_HIDDEN]i16,
        bdst: *[MAX_HIDDEN]i16,
        wpend: PendingThreatRowsT(i8),
        bpend: PendingThreatRowsT(i8),
        wsrc: *const [MAX_HIDDEN]i16,
        bsrc: *const [MAX_HIDDEN]i16,
        nqa: usize,
        nqs: usize,
        q_add: [fullthreats_mod.MAX_MOVE_FEATURES]u32,
        q_sub: [fullthreats_mod.MAX_MOVE_FEATURES]u32,

        comptime {
            std.debug.assert(fullthreats_mod.NUM_FULLTHREAT_FEATURES <= 1 << 16);
        }

        pub inline fn emitPair(self: *RowSink, comptime add: bool, iw: usize, ib: usize) void {
            // All threat-row addressing goes through threatRowT's layout (row
            // `idx` at idx * h); PSQT weights at psqtw/psqtw16[(king_buckets * INPUTS + idx) * pb].
            const rw = self.rows + iw * self.h;
            const rb = self.rows + ib * self.h;
            @prefetch(self.psqt_bytes + iw * self.psqt_stride, .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(self.psqt_bytes + ib * self.psqt_stride, .{ .rw = .read, .locality = 3, .cache = .data });
            inline for (0..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l| {
                @prefetch(rw + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
                @prefetch(rb + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
            }
            const packed_pair: u32 = @intCast(iw | (ib << 16));
            if (add) {
                self.wpend.pushAddFrom(self.wdst, &self.wsrc, self.h, rw[0..self.h]);
                self.bpend.pushAddFrom(self.bdst, &self.bsrc, self.h, rb[0..self.h]);
                if (std.debug.runtime_safety) std.debug.assert(self.nqa < fullthreats_mod.MAX_MOVE_FEATURES);
                self.q_add[self.nqa] = packed_pair;
                self.nqa += 1;
            } else {
                self.wpend.pushSubFrom(self.wdst, &self.wsrc, self.h, rw[0..self.h]);
                self.bpend.pushSubFrom(self.bdst, &self.bsrc, self.h, rb[0..self.h]);
                if (std.debug.runtime_safety) std.debug.assert(self.nqs < fullthreats_mod.MAX_MOVE_FEATURES);
                self.q_sub[self.nqs] = packed_pair;
                self.nqs += 1;
            }
        }

        /// Unchecked twin of `emitPair` for `emitMoveDeltaRay2Ordered` (where
        /// each direction is bounded at <= 30 adds / <= 46 subs < MAX=48):
        /// zero overflow branches, zero function calls, and indexes `q_add`/`q_sub`
        /// directly from `wpend.na`/`ns` (synced to `nqa`/`nqs` once after the walk).
        pub inline fn emitPairUnchecked(self: *RowSink, comptime add: bool, iw: usize, ib: usize) void {
            const rw = self.rows + iw * self.h;
            const rb = self.rows + ib * self.h;
            @prefetch(self.psqt_bytes + iw * self.psqt_stride, .{ .rw = .read, .locality = 3, .cache = .data });
            @prefetch(self.psqt_bytes + ib * self.psqt_stride, .{ .rw = .read, .locality = 3, .cache = .data });
            inline for (0..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l| {
                @prefetch(rw + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
                @prefetch(rb + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
            }
            const packed_pair: u32 = @intCast(iw | (ib << 16));
            if (add) {
                const idx = self.wpend.na;
                self.wpend.pushAddUnchecked(rw);
                self.bpend.pushAddUnchecked(rb);
                self.q_add[idx] = packed_pair;
            } else {
                const idx = self.wpend.ns;
                self.wpend.pushSubUnchecked(rw);
                self.bpend.pushSubUnchecked(rb);
                self.q_sub[idx] = packed_pair;
            }
        }

        /// Cold multi-bucket threat-PSQT summation (non-shared `pb > 1` nets).
        /// Out-of-line so `advanceMoveImpl` stays compact on ZQBC v3 (`threat_psqt_shared`).
        noinline fn sumPsqtMultiCold(self: *const RowSink, net: *const Net, w: *[MAX_BUCKETS]i64, b: *[MAX_BUCKETS]i64) void {
            @branchHint(.cold);
            const base = net.king_buckets * INPUTS;
            if (net.psqtw16.len != 0) {
                // Packed 16-byte/feature 8-bucket PSQT sum (2 YMM i32 accumulators):
                // single aligned 16B vpmovsxwd per perspective; max |sum| <= 256*32768 << i32 max.
                var w0: @Vector(8, i32) = @splat(0);
                var b0: @Vector(8, i32) = @splat(0);
                const p16 = net.psqtw16.ptr + base * 8;
                for (self.q_add[0..self.nqa]) |e| {
                    const iw: usize = e & 0xFFFF;
                    const ib: usize = e >> 16;
                    w0 += @as(@Vector(8, i16), (p16 + iw * 8)[0..8].*);
                    b0 += @as(@Vector(8, i16), (p16 + ib * 8)[0..8].*);
                }
                for (self.q_sub[0..self.nqs]) |e| {
                    const iw: usize = e & 0xFFFF;
                    const ib: usize = e >> 16;
                    w0 -= @as(@Vector(8, i16), (p16 + iw * 8)[0..8].*);
                    b0 -= @as(@Vector(8, i16), (p16 + ib * 8)[0..8].*);
                }
                w[0..8].* = @as(@Vector(8, i64), w0);
                b[0..8].* = @as(@Vector(8, i64), b0);
            } else if (net.psqt_buckets == 8) {
                var w0: @Vector(4, i64) = @splat(0);
                var w1: @Vector(4, i64) = @splat(0);
                var b0: @Vector(4, i64) = @splat(0);
                var b1: @Vector(4, i64) = @splat(0);
                const psqtw = net.psqtw.ptr + base * 8;
                for (self.q_add[0..self.nqa]) |e| {
                    const pw = psqtw + @as(usize, e & 0xFFFF) * 8;
                    const pb_ptr = psqtw + @as(usize, e >> 16) * 8;
                    w0 += @as(@Vector(4, i32), pw[0..4].*);
                    w1 += @as(@Vector(4, i32), pw[4..8].*);
                    b0 += @as(@Vector(4, i32), pb_ptr[0..4].*);
                    b1 += @as(@Vector(4, i32), pb_ptr[4..8].*);
                }
                for (self.q_sub[0..self.nqs]) |e| {
                    const pw = psqtw + @as(usize, e & 0xFFFF) * 8;
                    const pb_ptr = psqtw + @as(usize, e >> 16) * 8;
                    w0 -= @as(@Vector(4, i32), pw[0..4].*);
                    w1 -= @as(@Vector(4, i32), pw[4..8].*);
                    b0 -= @as(@Vector(4, i32), pb_ptr[0..4].*);
                    b1 -= @as(@Vector(4, i32), pb_ptr[4..8].*);
                }
                w[0..4].* = w0;
                w[4..8].* = w1;
                b[0..4].* = b0;
                b[4..8].* = b1;
            } else {
                @memset(w, 0);
                @memset(b, 0);
                for (self.q_add[0..self.nqa]) |e| {
                    addThreatPsqt(w, net, base, e & 0xFFFF, true);
                    addThreatPsqt(b, net, base, e >> 16, true);
                }
                for (self.q_sub[0..self.nqs]) |e| {
                    addThreatPsqt(w, net, base, e & 0xFFFF, false);
                    addThreatPsqt(b, net, base, e >> 16, false);
                }
            }
        }

        /// The logged features' PSQT sums per perspective (sets `w`, `b`).
        inline fn sumPsqt(self: *const RowSink, net: *const Net, w: *[MAX_BUCKETS]i64, b: *[MAX_BUCKETS]i64) void {
            const base = net.king_buckets * INPUTS;
            if (net.psqt_buckets == 1 or net.threat_psqt_shared) {
                const tp_ptr: [*]const i32 = if (net.threat_psqt_shared) net.psqtw.ptr else net.psqtw.ptr + base;
                var sw: i64 = 0;
                var sb: i64 = 0;
                // Keep scalar GP loads matching `emitPairUnchecked`'s 4B stores
                // (prevents LLVM auto-vectorization into 32B reloads + vpinsrd
                // that triggered STLF stalls and 8x unroll bloat).
                for (self.q_add[0..self.nqa]) |e| {
                    sw += @as(i64, tp_ptr[e & 0xFFFF]);
                    sb += @as(i64, tp_ptr[e >> 16]);
                    asm volatile (""
                        : [sw] "+r" (sw),
                          [sb] "+r" (sb),
                    );
                }
                for (self.q_sub[0..self.nqs]) |e| {
                    sw -= @as(i64, tp_ptr[e & 0xFFFF]);
                    sb -= @as(i64, tp_ptr[e >> 16]);
                    asm volatile (""
                        : [sw] "+r" (sw),
                          [sb] "+r" (sb),
                    );
                }
                if (net.pawn_psqt_bucketed) {
                    w[8] = sw;
                    b[8] = sb;
                } else {
                    w[0] = sw;
                    b[0] = sb;
                }
            } else {
                @branchHint(.cold);
                self.sumPsqtMultiCold(net, w, b);
            }
        }
    };

    const Ray2Sink = struct {
        inner: *RowSink,

        pub inline fn emitPair(self: Ray2Sink, comptime add: bool, iw: usize, ib: usize) void {
            self.inner.emitPairUnchecked(add, iw, ib);
        }
    };

    /// Diff `cur` against `slot.feats` using a 2-pass `mark` walk (half the
    /// random `mark` touches of the 4-pass form, leaving `mark` all-zero),
    /// prefetching each changed threat row's head and fusing the HalfKA finny
    /// flush (`pq` -> `hk`), the threat flip-slot flush (`pending` -> `slot.acc`),
    /// and `child_half = hk +% slot.acc` into one L1-resident pass (`tflipFlush`).
    fn applyFeatureListDeltaFusedT(
        self: *FullThreatState,
        comptime HK: type,
        net: *const Net,
        slot: *FtFlipSlot,
        cur: []const u16,
        pawn: PawnRows,
        hk: *[MAX_HIDDEN]i16,
        pq: *PendingThreatRowsT(HK),
        child_half: *[MAX_HIDDEN]i16,
    ) void {
        const h = net.hidden;
        const th = net.threat_hidden;
        const base = net.king_buckets * INPUTS;
        const old = slot.feats[0..slot.nfeats];
        const mark = &self.mark;
        var pending: PendingThreatRowsT(i8) = undefined;
        pending.initEmpty();
        var src: *const [MAX_HIDDEN]i16 = &slot.acc;
        var psqt_local: [MAX_BUCKETS]i64 = [_]i64{0} ** MAX_BUCKETS;
        for (old) |f| mark[f >> 6] |= @as(u64, 1) << @as(u6, @intCast(f & 63));
        for (cur) |f| {
            const w = f >> 6;
            const m = @as(u64, 1) << @as(u6, @intCast(f & 63));
            if (mark[w] & m != 0) {
                mark[w] &= ~m;
            } else {
                const row = threatRowT(i8, net, f);
                inline for (0..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l|
                    @prefetch(row.ptr + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
                pending.pushAddFrom(&slot.acc, &src, th, row);
                addPsqtVecRaw(&psqt_local, net, base + f, true);
            }
        }
        for (old) |f| {
            const w = f >> 6;
            const m = @as(u64, 1) << @as(u6, @intCast(f & 63));
            if (mark[w] & m != 0) {
                mark[w] &= ~m;
                const row = threatRowT(i8, net, f);
                inline for (0..fullthreats_mod.ROW_PREFETCH_BYTES / 64) |l|
                    @prefetch(row.ptr + 64 * l, .{ .rw = .read, .locality = 3, .cache = .data });
                pending.pushSubFrom(&slot.acc, &src, th, row);
                addPsqtVecRaw(&psqt_local, net, base + f, false);
            }
        }
        if (th == h) {
            if (pawn.idx.len != 0) {
                pushPawnRows(net, &pending, &slot.acc, &src, h, pawn);
                addPawnPsqtLegacy(&psqt_local, net, pawn);
            }
            tflipFlushT(HK, &pending, &slot.acc, hk, pq, child_half, h);
        } else {
            var src_a: [*]const i16 = src;
            if (pawn.idx.len != 0) {
                pushPawnRowsSlice(net, &pending, &slot.acc, &src_a, th, 0, pawn);
                addPawnPsqtLegacy(&psqt_local, net, pawn);
            }
            var pq_b: PendingThreatRowsT(HK) = undefined;
            pq_b.na = pq.na;
            pq_b.ns = pq.ns;
            for (0..pq.na) |k| pq_b.adds[k] = pq.adds[k] + th;
            for (0..pq.ns) |k| pq_b.subs[k] = pq.subs[k] + th;
            tflipFlushT(HK, &pending, &slot.acc, hk, pq, child_half, th);
            const slot_b: [*]i16 = @as([*]i16, &slot.acc) + th;
            var src_b: [*]const i16 = slot_b;
            const len_b = h - th;
            var ppend: PendingThreatRowsT(i8) = undefined;
            ppend.initEmpty();
            if (pawn.idx.len != 0) pushPawnRowsSlice(net, &ppend, slot_b, &src_b, len_b, th, pawn);
            tflipFlushT(HK, &ppend, slot_b, @as([*]i16, hk) + th, &pq_b, @as([*]i16, child_half) + th, len_b);
        }
        const tpb: usize = if (net.pawn_psqt_bucketed) 9 else if (net.threat_psqt_shared) 1 else net.psqt_buckets;
        for (0..tpb) |b| slot.psqt[b] += psqt_local[b];
    }

    noinline fn rebuildFromSlotT(
        self: *FullThreatState,
        comptime HK: type,
        net: *const Net,
        comptime persp: types.Color,
        child: *Accumulator,
        flip: u6,
        board: *const position.Position,
        hk: *[MAX_HIDDEN]i16,
        pq: *PendingThreatRowsT(HK),
    ) void {
        const h = net.hidden;
        const child_half = if (persp == .white) &child.white else &child.black;
        const child_psqt = if (persp == .white) &child.psqt_tw else &child.psqt_tb;
        const pi = @intFromEnum(persp);
        const si = @as(usize, @intFromBool(flip != 0));
        const slot = &self.cache[pi][si];
        if (!self.cache_valid[pi][si]) {
            @memset(slot.acc[0..h], 0);
            slot.nfeats = 0;
            slot.psqt = [_]i64{0} ** MAX_BUCKETS;
            slot.pawns = .{ 0, 0 };
            self.cache_valid[pi][si] = true;
        }
        var pawn_idx: [2 * pawnpairs_mod.MAX_PAIRS]u16 = undefined;
        var pawn_add: [2 * pawnpairs_mod.MAX_PAIRS]bool = undefined;
        var pawn_rows: PawnRows = .{};
        if (net.pawn_inputs != 0) {
            const sets = pawnpairs_mod.pawnSets(board);
            if (sets[0] != slot.pawns[0] or sets[1] != slot.pawns[1]) {
                var old_pairs: pawnpairs_mod.PairBits = undefined;
                var new_pairs: pawnpairs_mod.PairBits = undefined;
                pawnpairs_mod.enumerateBits(persp, slot.pawns[0], slot.pawns[1], flip, &old_pairs);
                pawnpairs_mod.enumerateBits(persp, sets[0], sets[1], flip, &new_pairs);
                var n: usize = 0;
                for (0..pawnpairs_mod.WORDS) |w| {
                    var changed = old_pairs[w] ^ new_pairs[w];
                    while (changed != 0) {
                        const b: u6 = @intCast(@ctz(changed));
                        changed &= changed - 1;
                        pawn_idx[n] = @intCast(w * 64 + b);
                        pawn_add[n] = (new_pairs[w] >> b) & 1 == 1;
                        n += 1;
                    }
                }
                pawn_rows = .{ .idx = pawn_idx[0..n], .add = pawn_add[0..n] };
                slot.pawns = sets;
            }
        }
        var cur: [fullthreats_mod.MAX_ACTIVE]u16 = undefined;
        const ncur = fullthreats_mod.enumeratePerspList(board, persp, &cur);
        self.applyFeatureListDeltaFusedT(HK, net, slot, cur[0..ncur], pawn_rows, hk, pq, child_half);
        @memcpy(slot.feats[0..ncur], cur[0..ncur]);
        slot.nfeats = ncur;
        child_psqt.* = slot.psqt;
    }
};

/// ZQB8 finisher: crelu+pairwise activation over the maintained threats accumulator,
/// then the f32 layerstack forward (the ZQB4-validated l1/l2/l3 algebra — see
/// evaluateAccMulti) plus the Q20 PSQT head combined exactly like finishThreatsEval.
/// Only the readout differs from ZQB6; all incremental maintenance is shared.
fn finishThreatsEvalMulti(net: *const Net, acc: *const Accumulator, stm: types.Color, piece_count: usize, psqt: i64, scale_percent: u16) i32 {
    const us = if (stm == .white) &acc.white else &acc.black;
    const them = if (stm == .white) &acc.black else &acc.white;
    return finishMultiHalves(net, us, them, piece_count, psqt, scale_percent);
}

/// The layerstack readout body over EXPLICIT stm/ntm accumulator halves — factored
/// out of finishThreatsEvalMulti so the ZQB9 incremental path (which sums its
/// separate HalfKA + threat halves into temporaries first) shares it bit-for-bit.
fn finishMultiHalves(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) i32 {
    const h = net.hidden;
    const half = h / 2;
    // crelu + pairwise_mul -> u8 products; concat(stm half, ntm half) = h wide.
    var p_u8: [MAX_HIDDEN]u8 align(64) = undefined;
    fillPairwiseNet(net, p_u8[0..half], us[0..h]);
    fillPairwiseNet(net, p_u8[half..h], them[0..h]);
    return finishMultiActivated(net, &p_u8, piece_count, psqt, scale_percent);
}

/// The layerstack forward from the ACTIVATED u8 products (l1 -> screlu -> l2 ->
/// screlu -> l3, plus the PSQT combine) — factored out of finishMultiHalves so
/// the ZQB9 incremental path shares the body bit-for-bit.
fn finishMultiActivated(net: *const Net, p_u8: *[MAX_HIDDEN]u8, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 { // align(64): pins hot entry placement (layout stability, not call speed)
    // Material-bucketed stacks (bucket 0 for single-stack nets): bucket-major slices.
    const bucket = net.bucketOf(piece_count);
    const z3 = if (net.dual_head)
        finishDualHeadZ3(net, bucket, p_u8)
    else
        finishHotBucket(net, bucket, p_u8) orelse finishGeneralZ3(net, bucket, p_u8);
    return combineOutput(net, z3, psqt, scale_percent);
}

inline fn computeL1Dequant(qa: i32, qb: i32) f32 {
    const qaf: f32 = @floatFromInt(qa);
    return 256.0 / (@as(f32, @floatFromInt(qb)) * qaf * qaf);
}

/// ZQBB zero-death symmetric dual-activation + skip head:
///   z1 = l1_dots * l1_dequant + l1b
///   t  = clamp(z1, -1, 1), a1 = [t, t^2]          (2*l2_size)
///   z2 = l2w * a1 + l2b                            (l3_size)
///   u  = clamp(z2, -1, 1), a2 = [u, u^2, t]        (2*l3_size + l2_size)
///   z3 = l3w . a2 + l3b
/// Reuses the exact blocked AVX-512 VNNI (16-row) and AVX2 grouped (8-row) L1
/// kernels, register-resident L2 accumulation, and fixed 16-lane `dotF` for
/// cross-ISA bit-exactness.
inline fn finishDualHeadZ3(net: *const Net, bucket: usize, p_u8: *[MAX_HIDDEN]u8) f32 {
    @setEvalBranchQuota(100_000);
    const h = net.hidden;
    const l2n = net.l2_size;
    const l3n = net.l3_size;
    const l2_in = 2 * l2n;
    const l3_in = if (net.posskip_head) l3n + l2n else 2 * l3n + l2n;
    const l1w = net.l1_weights[bucket * l2n * h ..];
    const l1b = net.l1_bias[bucket * l2n ..];
    const l2wt = net.l2_weights_t[bucket * l3n * l2_in ..];
    const l2b = net.l2_bias[bucket * l3n ..];
    const l3w = net.l3_weights[bucket * l3_in ..][0..l3_in];
    const l3b = net.l3_bias[bucket];

    const l1_dequant = l1Dequant(net);
    const blocked = net.l1_blocked.len != 0;
    var z1: [MAX_L2]f32 align(64) = undefined;
    if (comptime L1_BLOCK_ROWS == 16) {
        const perm64 = l2n == DUAL16_L1 and (l3n == DUAL_L2 or l3n == DUAL_L2_64);
        const use_blocked = blocked and !perm64 and !(l2n == DUAL16_L1 and (net.l1_dual_residual[bucket].compacted or net.l1_dual_residual[bucket].rows != DUAL16_L1));
        if (use_blocked)
            l1RawBlocked(.vnni16, net.l1_blocked[bucket * l2n * h ..], l1b, p_u8[0..h], z1[0..l2n], l1_dequant)
        else
            l1RawPairs(.generic, l1w, l1b, p_u8[0..h], z1[0..l2n], l1_dequant);
    } else if (comptime has_avx2 and !has_avx512vnni and builtin.zig_backend == .stage2_llvm) {
        const permutation = &net.l1_permutations[bucket];
        if (permutation.ready) {
            permutation.apply(p_u8[0..h]);
            const paired = net.l1_byte_weights[bucket * l2n * h ..];
            if (permutation.grouped and blocked)
                l1RawBlocked(.group8, net.l1_blocked[bucket * l2n * h ..], l1b, p_u8[0..h], z1[0..l2n], l1_dequant)
            else if (permutation.grouped)
                l1RawPairs(.grouped, paired, l1b, p_u8[0..h], z1[0..l2n], l1_dequant)
            else
                l1RawPairs(.pairs, paired, l1b, p_u8[0..h], z1[0..l2n], l1_dequant);
        } else {
            l1RawPairs(.generic, l1w, l1b, p_u8[0..h], z1[0..l2n], l1_dequant);
        }
    } else {
        l1RawPairs(.generic, l1w, l1b, p_u8[0..h], z1[0..l2n], l1_dequant);
    }

    if (l2n == DUAL_L1 and l3n == DUAL_L2 and !net.bipolar_head and !net.posskip_head) {
        return dualTailZ3(z1[0..DUAL_L1], l2wt[0 .. 2 * DUAL_L1 * DUAL_L2], l2b[0..DUAL_L2], l3w[0 .. 2 * DUAL_L2 + DUAL_L1], l3b);
    }
    if (l2n == DUAL16_L1 and l3n == DUAL_L2) {
        const raw_rows = if (net.l1_dual_residual[bucket].compacted) DUAL16_L1 else net.l1_dual_residual[bucket].rows;
        if (net.posskip_head) {
            return switch (raw_rows) {
                inline 8, 12, 14 => |r| dualTail16Z3(DUAL_L2, r, .posskip, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2], null, l2b[0..DUAL_L2], l3w[0 .. DUAL_L2 + DUAL16_L1], l3b, null),
                else => dualTail16Z3(DUAL_L2, DUAL16_L1, .posskip, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2], null, l2b[0..DUAL_L2], l3w[0 .. DUAL_L2 + DUAL16_L1], l3b, null),
            };
        }
        if (net.bipolar_head) {
            return switch (raw_rows) {
                inline 8, 12, 14 => |r| dualTail16Z3(DUAL_L2, r, .bipolar, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2], null, l2b[0..DUAL_L2], l3w[0 .. 2 * DUAL_L2 + DUAL16_L1], l3b, null),
                else => dualTail16Z3(DUAL_L2, DUAL16_L1, .bipolar, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2], null, l2b[0..DUAL_L2], l3w[0 .. 2 * DUAL_L2 + DUAL16_L1], l3b, null),
            };
        }
        return switch (raw_rows) {
            inline 8, 12, 14 => |r| dualTail16Z3(DUAL_L2, r, .sym, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2], null, l2b[0..DUAL_L2], l3w[0 .. 2 * DUAL_L2 + DUAL16_L1], l3b, null),
            else => dualTail16Z3(DUAL_L2, DUAL16_L1, .sym, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2], null, l2b[0..DUAL_L2], l3w[0 .. 2 * DUAL_L2 + DUAL16_L1], l3b, null),
        };
    }
    if (l2n == DUAL16_L1 and l3n == DUAL_L2_64) {
        const raw_rows = if (net.l1_dual_residual[bucket].compacted) DUAL16_L1 else net.l1_dual_residual[bucket].rows;
        if (net.posskip_head) {
            return switch (raw_rows) {
                inline 8, 12, 14 => |r| dualTail16Z3(DUAL_L2_64, r, .posskip, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2_64], null, l2b[0..DUAL_L2_64], l3w[0 .. DUAL_L2_64 + DUAL16_L1], l3b, null),
                else => dualTail16Z3(DUAL_L2_64, DUAL16_L1, .posskip, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2_64], null, l2b[0..DUAL_L2_64], l3w[0 .. DUAL_L2_64 + DUAL16_L1], l3b, null),
            };
        }
        if (net.bipolar_head) {
            return switch (raw_rows) {
                inline 8, 12, 14 => |r| dualTail16Z3(DUAL_L2_64, r, .bipolar, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2_64], null, l2b[0..DUAL_L2_64], l3w[0 .. 2 * DUAL_L2_64 + DUAL16_L1], l3b, null),
                else => dualTail16Z3(DUAL_L2_64, DUAL16_L1, .bipolar, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2_64], null, l2b[0..DUAL_L2_64], l3w[0 .. 2 * DUAL_L2_64 + DUAL16_L1], l3b, null),
            };
        }
        return switch (raw_rows) {
            inline 8, 12, 14 => |r| dualTail16Z3(DUAL_L2_64, r, .sym, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2_64], null, l2b[0..DUAL_L2_64], l3w[0 .. 2 * DUAL_L2_64 + DUAL16_L1], l3b, null),
            else => dualTail16Z3(DUAL_L2_64, DUAL16_L1, .sym, z1[0..DUAL16_L1], l2wt[0 .. 2 * DUAL16_L1 * DUAL_L2_64], null, l2b[0..DUAL_L2_64], l3w[0 .. 2 * DUAL_L2_64 + DUAL16_L1], l3b, null),
        };
    }
    if (l2n == DUAL8_L1 and l3n == DUAL_L2 and !net.bipolar_head and !net.posskip_head) {
        return dualTail8Z3(z1[0..DUAL8_L1], l2wt[0 .. 2 * DUAL8_L1 * DUAL_L2], l2b[0..DUAL_L2], l3w[0 .. 2 * DUAL_L2 + DUAL8_L1], l3b);
    }

    // Dual activation 1: [c1, c1^2] (posskip), [p^2, n^2] (bipolar), or [t, t^2] (sym).
    var t_skip: [MAX_L2]f32 align(64) = undefined;
    var a1: [2 * MAX_L2]f32 align(64) = undefined;
    {
        for (0..l2n) |j| {
            if (net.posskip_head) {
                const c = std.math.clamp(z1[j], 0.0, 1.0);
                t_skip[j] = c;
                a1[j] = c;
                a1[l2n + j] = c * c;
            } else {
                const t = std.math.clamp(z1[j], -1.0, 1.0);
                t_skip[j] = t;
                if (net.bipolar_head) {
                    const p = @max(t, 0.0);
                    const n = @min(t, 0.0);
                    a1[j] = p * p;
                    a1[l2n + j] = n * n;
                } else {
                    a1[j] = t;
                    a1[l2n + j] = t * t;
                }
            }
        }
    }

    // L2: acc3 = l2b + a1 * l2wT (register-blocked over l3n outputs).
    var acc3: [MAX_L3]f32 align(64) = undefined;
    @memcpy(acc3[0..l3n], l2b[0..l3n]);
    if (l3n % VECF_L2 == 0 and l3n <= 4 * VECF_L2) {
        switch (l3n / VECF_L2) {
            inline 1, 2, 3, 4 => |nb| l2ForwardBlocked(VECF_L2, nb, acc3[0..l3n], a1[0..l2_in], l2wt, l3n),
            else => unreachable,
        }
    } else if (VECF_L2 != VECF and l3n % VECF == 0 and l3n <= 4 * VECF) {
        switch (l3n / VECF) {
            inline 1, 2, 3, 4 => |nb| l2ForwardBlocked(VECF, nb, acc3[0..l3n], a1[0..l2_in], l2wt, l3n),
            else => unreachable,
        }
    } else {
        for (0..l2_in) |kk| {
            const hk: @Vector(VECF, f32) = @splat(a1[kk]);
            var j: usize = 0;
            while (j + VECF <= l3n) : (j += VECF) {
                const wv: @Vector(VECF, f32) = l2wt[kk * l3n + j ..][0..VECF].*;
                const av: @Vector(VECF, f32) = acc3[j..][0..VECF].*;
                acc3[j..][0..VECF].* = av + hk * wv;
            }
            while (j < l3n) : (j += 1) acc3[j] += a1[kk] * l2wt[kk * l3n + j];
        }
    }

    // Dual activation 2 + L1->L3 skip connection.
    var a2: [2 * MAX_L3 + MAX_L2]f32 align(64) = undefined;
    if (net.posskip_head) {
        for (0..l3n) |j| {
            const u = std.math.clamp(acc3[j], 0.0, 1.0);
            a2[j] = u * u;
        }
        @memcpy(a2[l3n..][0..l2n], t_skip[0..l2n]);
    } else {
        for (0..l3n) |j| {
            const u = std.math.clamp(acc3[j], -1.0, 1.0);
            if (net.bipolar_head) {
                const p = @max(u, 0.0);
                const n = @min(u, 0.0);
                a2[j] = p * p;
                a2[l3n + j] = n * n;
            } else {
                a2[j] = u;
                a2[l3n + j] = u * u;
            }
        }
        @memcpy(a2[2 * l3n ..][0..l2n], t_skip[0..l2n]);
    }
    return l3b + dotF(l3w, a2[0..l3_in]);
}

inline fn l1RawPairs(comptime kernel: L1Kernel, l1w: []const i8, l1b: []const f32, p_u8: []const u8, z1: []f32, l1_dequant: f32) void {
    const h = p_u8.len;
    const l2n = z1.len;
    const dot4 = switch (kernel) {
        .generic => dotI8U8x4,
        .pairs => dotI8U8x4ByteSafe,
        .grouped => dotI8U8x4GroupSafe,
    };
    var k: usize = 0;
    while (k + 4 <= l2n) : (k += 4) {
        var dots: [4]i32 = undefined;
        dot4(l1w[k * h ..][0..h], l1w[(k + 1) * h ..][0..h], l1w[(k + 2) * h ..][0..h], l1w[(k + 3) * h ..][0..h], p_u8[0..h], &dots);
        inline for (0..4) |j| {
            z1[k + j] = @as(f32, @floatFromInt(dots[j])) * l1_dequant + l1b[k + j];
        }
    }
    while (k < l2n) : (k += 1) {
        const dot = dotI8U8(l1w[k * h ..][0..h], p_u8[0..h]);
        z1[k] = @as(f32, @floatFromInt(dot)) * l1_dequant + l1b[k];
    }
}

inline fn l1RawBlocked(comptime kind: L1BlockKind, wb: []const i8, l1b: []const f32, x: []const u8, z1: []f32, l1_dequant: f32) void {
    const R = switch (kind) {
        .vnni16 => 16,
        .group8 => 8,
    };
    const h = x.len;
    const deq: @Vector(R, f32) = @splat(l1_dequant);
    var k: usize = 0;
    while (k < z1.len) : (k += R) {
        const dots = switch (kind) {
            .vnni16 => l1DotsVnni16(wb[k * h ..].ptr, x),
            .group8 => l1DotsGroup8(wb[k * h ..].ptr, x),
        };
        const bias: @Vector(R, f32) = l1b[k..][0..R].*;
        z1[k..][0..R].* = @as(@Vector(R, f32), @floatFromInt(dots)) * deq + bias;
    }
}

/// l1 dequant: 256 / (qb * qa^2) (the 256 folds the pairwise >>8).
inline fn l1Dequant(net: *const Net) f32 {
    return net.l1_dequant;
}

/// z3 through finishHotZ3 when `bucket` qualifies: the HOT_L2 x HOT_L3 shape on a
/// blocked l1 kernel (on AVX2 only buckets with the grouped proof, whose
/// activation permutation it then applies to `p_u8`). Null otherwise, with
/// `p_u8` untouched.
inline fn finishHotBucket(net: *const Net, bucket: usize, p_u8: *[MAX_HIDDEN]u8) ?f32 {
    if (comptime L1_BLOCK_ROWS == 0) return null;
    const h = net.hidden;
    if (net.l1_blocked.len == 0 or net.l2_size != HOT_L2 or net.l3_size != HOT_L3) return null;
    const wb = net.l1_blocked[bucket * HOT_L2 * h ..].ptr;
    const l1b = net.l1_bias[bucket * HOT_L2 ..][0..HOT_L2];
    const l2wt = net.l2_weights_t[bucket * HOT_L3 * HOT_L2 ..][0 .. HOT_L2 * HOT_L3];
    const l2b = net.l2_bias[bucket * HOT_L3 ..][0..HOT_L3];
    const l3w = net.l3_weights[bucket * HOT_L3 ..][0..HOT_L3];
    const l3b = net.l3_bias[bucket];
    if (comptime L1_BLOCK_ROWS == 16)
        return finishHotZ3(.vnni16, wb, h, l1b, p_u8[0..h], l1Dequant(net), l2wt, l2b, l3w, l3b);
    const permutation = &net.l1_permutations[bucket];
    if (!(permutation.ready and permutation.grouped)) return null;
    permutation.apply(p_u8[0..h]);
    return finishHotZ3(.group8, wb, h, l1b, p_u8[0..h], l1Dequant(net), l2wt, l2b, l3w, l3b);
}

/// The general layerstack forward (any shape and kernel) from the activated u8
/// products to z3; may permute `p_u8` (AVX2 pair layouts).
inline fn finishGeneralZ3(net: *const Net, bucket: usize, p_u8: *[MAX_HIDDEN]u8) f32 {
    const h = net.hidden;
    const l2n = net.l2_size;
    const l3n = net.l3_size;
    const l1w = net.l1_weights[bucket * l2n * h ..];
    const l1b = net.l1_bias[bucket * l2n ..];
    const l2wt = net.l2_weights_t[bucket * l3n * l2n ..];
    const l2b = net.l2_bias[bucket * l3n ..];
    const l3w = net.l3_weights[bucket * l3n ..][0..l3n];
    const l3b = net.l3_bias[bucket];

    // l1 (i8 x u8 dot; dequant folds the pairwise >>8) -> screlu -> l2 -> screlu -> l3.
    // Rows consumed in groups (16/8 blocked, else 4) so each activation load
    // feeds several accumulator chains.
    const l1_dequant = l1Dequant(net);
    // Row-blocked kernels (nnue-exact-20260924) whenever initL1Blocked built the
    // blocked copy; it exists only for shapes the kernels cover exactly.
    const blocked = net.l1_blocked.len != 0;
    var hl2: [MAX_L2]f32 align(64) = undefined;
    if (comptime L1_BLOCK_ROWS == 16) {
        if (blocked)
            l1ForwardBlocked(.vnni16, net.l1_blocked[bucket * l2n * h ..], l1b, p_u8[0..h], hl2[0..l2n], l1_dequant)
        else
            l1ForwardPairs(.generic, l1w, l1b, p_u8[0..h], hl2[0..l2n], l1_dequant);
    } else if (comptime has_avx2 and !has_avx512vnni and builtin.zig_backend == .stage2_llvm) {
        const permutation = &net.l1_permutations[bucket];
        if (permutation.ready) {
            permutation.apply(p_u8[0..h]);
            const paired = net.l1_byte_weights[bucket * l2n * h ..];
            if (permutation.grouped and blocked)
                l1ForwardBlocked(.group8, net.l1_blocked[bucket * l2n * h ..], l1b, p_u8[0..h], hl2[0..l2n], l1_dequant)
            else if (permutation.grouped)
                l1ForwardPairs(.grouped, paired, l1b, p_u8[0..h], hl2[0..l2n], l1_dequant)
            else
                l1ForwardPairs(.pairs, paired, l1b, p_u8[0..h], hl2[0..l2n], l1_dequant);
        } else {
            l1ForwardPairs(.generic, l1w, l1b, p_u8[0..h], hl2[0..l2n], l1_dequant);
        }
    } else {
        l1ForwardPairs(.generic, l1w, l1b, p_u8[0..h], hl2[0..l2n], l1_dequant);
    }
    // l2 vectorized over OUTPUTS: acc[k3] = l2b[k3] + sum_k hl2[k]*l2wT[k][k3]
    // (broadcast-FMA per k; no horizontal reduces), then one vectorized screlu.
    var acc3: [MAX_L3]f32 align(64) = undefined;
    @memcpy(acc3[0..l3n], l2b[0..l3n]);
    // Register-blocked when l3n fits in <=4 vectors (l3n=32 at VECF=16 -> 2 zmm):
    // the per-kk acc3 load/store round-trip through the stack put ~13% of the whole
    // finisher on ONE store instruction (store->load-forward chain: each kk reloads
    // what the previous kk just stored). Holding acc3 in registers across the kk
    // loop removes the round-trip. Per-element op order is IDENTICAL (kk-ascending
    // mul then add, no FMA contraction in either form) -> bit-exact.
    if (l3n % VECF_L2 == 0 and l3n <= 4 * VECF_L2) {
        switch (l3n / VECF_L2) {
            inline 1, 2, 3, 4 => |nb| l2ForwardBlocked(VECF_L2, nb, acc3[0..l3n], hl2[0..l2n], l2wt, l3n),
            else => unreachable,
        }
    } else if (VECF_L2 != VECF and l3n % VECF == 0 and l3n <= 4 * VECF) {
        switch (l3n / VECF) {
            inline 1, 2, 3, 4 => |nb| l2ForwardBlocked(VECF, nb, acc3[0..l3n], hl2[0..l2n], l2wt, l3n),
            else => unreachable,
        }
    } else {
        for (0..l2n) |kk| {
            const hk: @Vector(VECF, f32) = @splat(hl2[kk]);
            var j: usize = 0;
            while (j + VECF <= l3n) : (j += VECF) {
                const wv: @Vector(VECF, f32) = l2wt[kk * l3n + j ..][0..VECF].*;
                const av: @Vector(VECF, f32) = acc3[j..][0..VECF].*;
                acc3[j..][0..VECF].* = av + hk * wv;
            }
            while (j < l3n) : (j += 1) acc3[j] += hl2[kk] * l2wt[kk * l3n + j];
        }
    }
    var hl3: [MAX_L3]f32 align(64) = undefined;
    {
        // Elementwise, so the (VECF_L2) width is bit-exact-neutral.
        const zero: @Vector(VECF_L2, f32) = @splat(0.0);
        const one: @Vector(VECF_L2, f32) = @splat(1.0);
        var j: usize = 0;
        while (j + VECF_L2 <= l3n) : (j += VECF_L2) {
            const av: @Vector(VECF_L2, f32) = acc3[j..][0..VECF_L2].*;
            const c = @min(@max(av, zero), one);
            hl3[j..][0..VECF_L2].* = c * c;
        }
        // review fix: finish at the base VECF width so exactly the base's elements
        // take the vector form (whose NaN handling differs from screluF's clamp).
        while (j + VECF <= l3n) : (j += VECF) {
            const av: @Vector(VECF, f32) = acc3[j..][0..VECF].*;
            const c = @min(@max(av, @as(@Vector(VECF, f32), @splat(0.0))), @as(@Vector(VECF, f32), @splat(1.0)));
            hl3[j..][0..VECF].* = c * c;
        }
        while (j < l3n) : (j += 1) hl3[j] = screluF(acc3[j]);
    }
    return l3b + dotF(l3w, hl3[0..l3n]);
}

/// The layerstack shape finishHotZ3 serves (l2_size x l3_size of the shipped nets).
const HOT_L2: usize = 16;
const HOT_L3: usize = 32;

/// l1 -> screlu -> l2 -> screlu -> l3 for the HOT_L2 x HOT_L3 shape on a blocked l1
/// kernel, every intermediate held in registers. Per element it performs exactly
/// the general path's operations in the same order: l1ForwardBlocked's dequant,
/// bias add, clamp and square per lane (the AVX2 build's two 8-row groups are
/// joined lane-for-lane); l2ForwardBlocked's 16-input unrolled kk-ascending
/// mul-then-add from the bias at VECF_L2 lanes; the VECF_L2 vector screlu (l3n is
/// a multiple of VECF_L2, so no element takes the scalar form); dotF's fixed
/// 16-lane accumulation from zero and its @reduce. Only the stack stores and
/// reloads between the layers are gone, so z3 is bit-identical.
inline fn finishHotZ3(comptime kind: L1BlockKind, wb: [*]const i8, h: usize, l1b: *const [HOT_L2]f32, x: []const u8, l1_dequant: f32, l2wt: *const [HOT_L2 * HOT_L3]f32, l2b: *const [HOT_L3]f32, l3w: *const [HOT_L3]f32, l3b: f32) f32 {
    const hv: @Vector(HOT_L2, f32) = switch (kind) {
        .vnni16 => screluRows(16, l1DotsVnni16(wb, x), l1b[0..16].*, l1_dequant),
        .group8 => blk: {
            const lo = screluRows(8, l1DotsGroup8(wb, x), l1b[0..8].*, l1_dequant);
            const hi = screluRows(8, l1DotsGroup8(wb + 8 * h, x), l1b[8..16].*, l1_dequant);
            break :blk @shuffle(f32, lo, hi, laneMask(16, struct {
                fn f(j: usize) i32 {
                    return if (j < 8) @intCast(j) else ~@as(i32, @intCast(j - 8));
                }
            }.f));
        },
    };
    return hotTailZ3(hv, l2wt, l2b, l3w, l3b);
}

/// finishHotZ3 from the l1 activations `hv` on: l2 -> screlu -> l3 (see there).
inline fn hotTailZ3(hv: @Vector(HOT_L2, f32), l2wt: *const [HOT_L2 * HOT_L3]f32, l2b: *const [HOT_L3]f32, l3w: *const [HOT_L3]f32, l3b: f32) f32 {
    const V = VECF_L2;
    const NB = HOT_L3 / V;
    comptime std.debug.assert(HOT_L3 % V == 0 and NB <= 8 and HOT_L3 % 16 == 0);
    var av: [NB]@Vector(V, f32) = undefined;
    inline for (0..NB) |b| av[b] = l2b[b * V ..][0..V].*;
    inline for (0..HOT_L2) |kk| {
        const hk: @Vector(V, f32) = @splat(hv[kk]);
        inline for (0..NB) |b| {
            const wv: @Vector(V, f32) = l2wt[kk * HOT_L3 + b * V ..][0..V].*;
            av[b] = av[b] + hk * wv;
        }
    }
    var hl3: [HOT_L3]f32 = undefined;
    const zero: @Vector(V, f32) = @splat(0.0);
    const one: @Vector(V, f32) = @splat(1.0);
    inline for (0..NB) |b| {
        const c = @min(@max(av[b], zero), one);
        hl3[b * V ..][0..V].* = c * c;
    }
    var acc: @Vector(16, f32) = @splat(0.0);
    inline for (0..HOT_L3 / 16) |q| {
        const wv: @Vector(16, f32) = l3w[q * 16 ..][0..16].*;
        const xv: @Vector(16, f32) = hl3[q * 16 ..][0..16].*;
        acc += wv * xv;
    }
    const s: f32 = @reduce(.Add, acc);
    return l3b + s;
}

/// l1ForwardBlocked's per-lane tail for one row group: int->f32, *dequant, +bias,
/// clamp to [0,1], square.
inline fn screluRows(comptime R: usize, dots: @Vector(R, i32), bias: @Vector(R, f32), l1_dequant: f32) @Vector(R, f32) {
    const deq: @Vector(R, f32) = @splat(l1_dequant);
    const zero: @Vector(R, f32) = @splat(0.0);
    const one: @Vector(R, f32) = @splat(1.0);
    const z = @as(@Vector(R, f32), @floatFromInt(dots)) * deq + bias;
    const c = std.math.clamp(z, zero, one);
    return c * c;
}

/// Integer combine mirroring finishThreatsEval: round(z3*scale) + round(psqt*scale/2^Q),
/// then scale_percent.
inline fn combineOutput(net: *const Net, z3: f32, psqt: i64, scale_percent: u16) i32 {
    var out: i64 = @intFromFloat(@round(z3 * @as(f32, @floatFromInt(net.scale))));
    const q = if (net.threat_psqt_shared) PSQT_Q else net.psqt_q;
    const num: i64 = psqt * net.scale;
    const half_q: i64 = @as(i64, 1) << (q - 1);
    out += if (num >= 0) (num + half_q) >> q else -((-num + half_q) >> q);
    if (scale_percent != 100) out = @divTrunc(out * @as(i64, scale_percent), 100);
    return @intCast(out);
}

/// Which l1 dot kernel the (bucket's) weight layout has been proven safe for.
const L1Kernel = enum { generic, pairs, grouped };

inline fn l1ForwardPairs(comptime kernel: L1Kernel, l1w: []const i8, l1b: []const f32, p_u8: []const u8, hl2: []f32, l1_dequant: f32) void {
    const h = p_u8.len;
    const l2n = hl2.len;
    const dot4 = switch (kernel) {
        .generic => dotI8U8x4,
        .pairs => dotI8U8x4ByteSafe,
        .grouped => dotI8U8x4GroupSafe,
    };
    var k: usize = 0;
    while (k + 4 <= l2n) : (k += 4) {
        var dots: [4]i32 = undefined;
        dot4(l1w[k * h ..][0..h], l1w[(k + 1) * h ..][0..h], l1w[(k + 2) * h ..][0..h], l1w[(k + 3) * h ..][0..h], p_u8[0..h], &dots);
        inline for (0..4) |j| {
            hl2[k + j] = screluF(@as(f32, @floatFromInt(dots[j])) * l1_dequant + l1b[k + j]);
        }
    }
    while (k < l2n) : (k += 1) {
        const dot = dotI8U8(l1w[k * h ..][0..h], p_u8[0..h]);
        hl2[k] = screluF(@as(f32, @floatFromInt(dot)) * l1_dequant + l1b[k]);
    }
}

/// SIMD width for the f32 layerstack matmuls.
const VECF: usize = std.simd.suggestVectorLength(f32) orelse 8;
/// The finisher's l2/hl3 width: 16 lanes (zmm) on the AVX-512 VNNI build, whose
/// x86-64-v4 tuning (prefer-256-bit) makes VECF 8; VECF elsewhere. These are
/// elementwise mul/add/clamp ops, so the lane width never changes a value.
const VECF_L2: usize = if (builtin.zig_backend == .stage2_llvm and has_avx512vnni) 16 else VECF;

/// l2 forward (acc3[j] += hl2[kk] * l2wT[kk][j]) with acc3 held in NB register
/// vectors of V lanes across the whole kk loop. Same kk-major traversal and the
/// same separate mul/add per element as the memory-round-trip version ->
/// bit-exact; only the redundant per-kk stack stores/reloads are gone. The
/// common 16-input shape is unrolled at compile time (same kk order).
inline fn l2ForwardBlocked(comptime V: usize, comptime NB: usize, acc3: []f32, hl2: []const f32, l2wt: []const f32, l3n: usize) void {
    var av: [NB]@Vector(V, f32) = undefined;
    inline for (0..NB) |b| av[b] = acc3[b * V ..][0..V].*;
    if (hl2.len == 16) {
        inline for (0..16) |kk| {
            const hk: @Vector(V, f32) = @splat(hl2[kk]);
            const wrow = l2wt[kk * l3n ..];
            inline for (0..NB) |b| {
                const wv: @Vector(V, f32) = wrow[b * V ..][0..V].*;
                av[b] = av[b] + hk * wv;
            }
        }
        inline for (0..NB) |b| acc3[b * V ..][0..V].* = av[b];
        return;
    }
    for (hl2, 0..) |hkv, kk| {
        const hk: @Vector(V, f32) = @splat(hkv);
        const wrow = l2wt[kk * l3n ..];
        inline for (0..NB) |b| {
            const wv: @Vector(V, f32) = wrow[b * V ..][0..V].*;
            av[b] = av[b] + hk * wv;
        }
    }
    inline for (0..NB) |b| acc3[b * V ..][0..V].* = av[b];
}

inline fn screluF(x: f32) f32 {
    const c = std.math.clamp(x, 0.0, 1.0);
    return c * c;
}

/// Vectorised f32 dot product (the layerstack matmul kernel).
/// FIXED 16-lane accumulation, deliberately NOT the target-derived VECF: f32
/// addition is not associative, so a width-derived lane count makes the sum
/// GROUPING (and thus rounding) an ISA property — the x86-64-v3 build's evals
/// diverged from native by an occasional ulp, breaking cross-build node
/// identity at depth (kiwipete d22: 7193085 vs 7193101 nodes, avx2-perf-r1;
/// every other kernel in this file is integer/elementwise and width-neutral).
/// 16 lanes == the native AVX-512 build's historical grouping, so native
/// signatures are unchanged and AVX2/NEON builds converge to them (a 16-wide
/// f32 vector lowers to 2 ymm / 4 NEON regs — same op count, fixed grouping).
inline fn dotF(w: []const f32, x: []const f32) f32 {
    const V = 16;
    const n = w.len;
    var acc: @Vector(V, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + V <= n) : (i += V) {
        const wv: @Vector(V, f32) = w[i..][0..V].*;
        const xv: @Vector(V, f32) = x[i..][0..V].*;
        acc += wv * xv;
    }
    var s: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) s += w[i] * x[i];
    return s;
}

/// Products per activation-pass iteration (nnue-exact-20260924): at least 32, so
/// the AVX2 build narrows 32 u16 products (each <= 254, as a*b <= 255*255 and
/// >> 8) to bytes with one vpackuswb plus one lane fix-up instead of an extract
/// and a pack per 16; AVX-512BW builds already run 32 (VEC16) and are unchanged.
/// The kernels are elementwise with exact scalar tails, so the width changes no
/// byte.
const ACT_LANES: usize = if (builtin.zig_backend == .stage2_llvm and has_avx2) @max(VEC16, 32) else VEC16;

/// crelu+pairwise_mul of one perspective's accumulator into u8 [0,255]:
/// out[i] = (clamp(acc[i],0,qa) * clamp(acc[i+half],0,qa)) >> 8, i in 0..half.
/// (bullet `pairwise_mul`: first half * second half of the crelu'd accumulator.)
/// The >>8 (=/256, vs the exact /qa^2 normalisation) is a uniform ~0.4% scale folded
/// into the l1 dequant constant; it keeps the activation in u8 so the l1 matmul is a
/// `vpdpbusd` (i8*u8->i32) dot — the whole point of bullet quantising l1 to i8.
inline fn fillPairwiseU8(out: []u8, acc: []const i16, qa: i32) void {
    fillPairwiseU8Impl(false, out, acc, qa);
}

inline fn fillPairwiseU8Impl(comptime rounded: bool, out: []u8, acc: []const i16, qa: i32) void {
    // i16 lanes -> size by the i16 SIMD width (VEC16 = 32 on AVX-512), not VECF:
    // VECF (=16 f32 lanes) only filled a ymm here, running the clamp/mul at 256-bit.
    // Elementwise ops only, so the width is bit-exact-neutral.
    const V = ACT_LANES;
    const half = out.len;
    const qa16: @Vector(V, i16) = @splat(@intCast(qa));
    const zero16: @Vector(V, i16) = @splat(0);
    var i: usize = 0;
    while (i + V <= half) : (i += V) {
        const lo: @Vector(V, i16) = acc[i..][0..V].*;
        const hi: @Vector(V, i16) = acc[i + half ..][0..V].*;
        const a = @min(@max(lo, zero16), qa16);
        const b = @min(@max(hi, zero16), qa16);
        // u16 low-multiply is EXACT here (a,b <= qa=255 -> a*b <= 65025, a*b+128 <= 65153 < 2^16),
        // so both truncating and rounded forms match their i32 formulas bit-for-bit.
        const au: @Vector(V, u16) = @bitCast(a);
        const bu: @Vector(V, u16) = @bitCast(b);
        const pu: @Vector(V, u16) = if (comptime rounded)
            ((au *% bu) +% @as(@Vector(V, u16), @splat(128))) >> @splat(8)
        else
            (au *% bu) >> @splat(8);
        const ov: @Vector(V, u8) = @intCast(pu);
        out[i..][0..V].* = ov;
    }
    while (i < half) : (i += 1) {
        const a: i32 = std.math.clamp(@as(i32, acc[i]), 0, qa);
        const b: i32 = std.math.clamp(@as(i32, acc[i + half]), 0, qa);
        out[i] = @intCast(if (comptime rounded) (a * b + 128) >> 8 else (a * b) >> 8);
    }
}

/// Net-aware pairwise activation: dispatches split-width (Block A `[0..ft_a)` then
/// Block B `[ft_a..h)`) and/or rounded pairwise `(a*b + 128) >> 8` for ZQBC v3.
inline fn fillPairwiseNet(net: *const Net, out: []u8, acc: []const i16) void {
    const h = net.hidden;
    const ft_a = net.threat_hidden;
    if (ft_a < h) {
        const ha = ft_a / 2;
        const hb = (h - ft_a) / 2;
        if (net.rounded_pairwise) {
            fillPairwiseU8Impl(true, out[0..ha], acc[0..ft_a], net.qa);
            fillPairwiseU8Impl(true, out[ha .. ha + hb], acc[ft_a..h], net.qa);
        } else {
            fillPairwiseU8Impl(false, out[0..ha], acc[0..ft_a], net.qa);
            fillPairwiseU8Impl(false, out[ha .. ha + hb], acc[ft_a..h], net.qa);
        }
    } else if (net.rounded_pairwise) {
        fillPairwiseU8Impl(true, out, acc, net.qa);
    } else {
        fillPairwiseU8Impl(false, out, acc, net.qa);
    }
}

/// True at comptime when the build target has AVX-512 VNNI (this native Zen5 build
/// does; falls back to the scalar path elsewhere, keeping the engine portable).
const has_avx512vnni = blk: {
    if (builtin.cpu.arch != .x86_64) break :blk false;
    break :blk std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vnni);
};

/// True at comptime when the target has AVX-512BW with 512-bit registers
/// (x86-64-v4 and the native Zen build; not x86-64-v3). Sizes VEC16/VEC64.
const has_avx512bw_512 = blk: {
    if (builtin.cpu.arch != .x86_64) break :blk false;
    break :blk std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bw) and
        std.Target.x86.featureSetHas(builtin.cpu.features, .evex512);
};

/// True at comptime when the build target has AVX2 (x86-64-v3 — the public
/// release/CCRL "avx2" artifact baseline). Selects the exact ymm vpmaddwd l1
/// kernel below when VNNI is absent.
const has_avx2 = blk: {
    if (builtin.cpu.arch != .x86_64) break :blk false;
    break :blk std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);
};

/// One exact AVX2 madd step for the l1 dot: multiply 16 widened-i16 (x,w) lane
/// pairs and horizontally add adjacent pairs into 8 i32 lanes (`vpmaddwd`).
/// Every product fits i16*i16 -> i32 exactly (x in [0,255], w in [-128,127]:
/// pair sum <= 2*255*127 = 64770), so the result is the exact integer pair sum.
/// Forced via inline asm: from portable code LLVM widens to i32 LANES instead
/// (vpmovsxbd + vpmaddwd on widened lanes = 8 effective MACs/instr and twice
/// the widening loads — measured ~2x slower on the v3 build, avx2-perf-r1).
inline fn madd16(w: @Vector(16, i16), x: @Vector(16, i16)) @Vector(8, i32) {
    return asm ("vpmaddwd %[w], %[x], %[p]"
        : [p] "=v" (-> @Vector(8, i32)),
        : [w] "v" (w),
          [x] "v" (x),
    );
}

inline fn madd16Mem(w: [*]const i16, comptime byte_disp: usize, x: @Vector(16, i16)) @Vector(8, i32) {
    return asm (std.fmt.comptimePrint("vpmaddwd {d}(%[w]), %[x], %[p]", .{byte_disp})
        : [p] "=v" (-> @Vector(8, i32)),
        : [w] "r" (w),
          [x] "v" (x),
    );
}

/// i8 (weights) * u8 (activations) -> i32 dot — the l1 matmul kernel. On VNNI it
/// issues `vpdpbusd` (64 MACs/instr) over 64-wide chunks; the i8 weights (16KB for
/// 16x1024) stay L1-resident. LLVM will not auto-emit vpdpbusd from the scalar
/// idiom, so it is forced via inline asm. Scalar fallback handles the tail + non-VNNI.
/// 4-row variant of dotI8U8: one activation load feeds four vpdpbusd chains
/// (the finisher re-loads x per row otherwise; l1 rows are consumed in groups
/// of 4). Each row's accumulation chain is IDENTICAL to dotI8U8's -> bit-exact.
// Load-time permutation proves every byte pair safe for all u8 activations.
// No saturation repair is needed in the hot path; i32 summation is exact.
inline fn dotI8U8x4ByteSafe(w0: []const i8, w1: []const i8, w2: []const i8, w3: []const i8, x: []const u8, out: *[4]i32) void {
    const rows = .{ w0, w1, w2, w3 };
    var accum: [4]@Vector(8, i32) = @splat(@splat(0));
    const ones: @Vector(16, i16) = @splat(1);
    var i: usize = 0;
    while (i + 32 <= x.len) : (i += 32) {
        const xv: @Vector(32, u8) = x[i..][0..32].*;
        inline for (rows, 0..) |row, j| {
            const wv: @Vector(32, i8) = row[i..][0..32].*;
            const pairs = asm ("vpmaddubsw %[w], %[x], %[pairs]"
                : [pairs] "=v" (-> @Vector(16, i16)),
                : [w] "v" (wv),
                  [x] "v" (xv),
            );
            accum[j] += madd16(pairs, ones);
        }
    }
    inline for (0..4) |j| out[j] = @reduce(.Add, accum[j]);
    while (i < x.len) : (i += 1) {
        inline for (rows, 0..) |row, j| out[j] += @as(i32, row[i]) * x[i];
    }
}

/// Grouped twin of dotI8U8x4ByteSafe (hotspot-profile-20260924): per 64-byte
/// step the two 32-byte vpmaddubsw results are added lane-wise in i16 BEFORE a
/// single vpmaddwd widening, so each row pays 3 multiply uops per 64 bytes
/// instead of 4. Exact: `pair_permutation.repairGrouped` proved, at load time
/// and for every row, that each lane's four byte products sum inside
/// [-32640,32640] for ALL u8 activations — so neither the saturating pair step
/// nor the wrapping i16 add changes any value, and every i32 lane is the same
/// exact integer sum as the pair kernel's. The i32 dot (and thus hl2) is
/// bit-identical; only the widening count changes.
inline fn dotI8U8x4GroupSafe(w0: []const i8, w1: []const i8, w2: []const i8, w3: []const i8, x: []const u8, out: *[4]i32) void {
    const rows = .{ w0, w1, w2, w3 };
    var accum: [4]@Vector(8, i32) = @splat(@splat(0));
    const ones: @Vector(16, i16) = @splat(1);
    var i: usize = 0;
    while (i + pair_permutation.GROUP_SPAN <= x.len) : (i += pair_permutation.GROUP_SPAN) {
        const xlo: @Vector(32, u8) = x[i..][0..32].*;
        const xhi: @Vector(32, u8) = x[i + 32 ..][0..32].*;
        inline for (rows, 0..) |row, j| {
            const wlo: @Vector(32, i8) = row[i..][0..32].*;
            const whi: @Vector(32, i8) = row[i + 32 ..][0..32].*;
            const plo = asm ("vpmaddubsw %[w], %[x], %[pairs]"
                : [pairs] "=v" (-> @Vector(16, i16)),
                : [w] "v" (wlo),
                  [x] "v" (xlo),
            );
            const phi = asm ("vpmaddubsw %[w], %[x], %[pairs]"
                : [pairs] "=v" (-> @Vector(16, i16)),
                : [w] "v" (whi),
                  [x] "v" (xhi),
            );
            accum[j] += madd16(plo +% phi, ones);
        }
    }
    inline for (0..4) |j| out[j] = @reduce(.Add, accum[j]);
    // repairGrouped only accepts widths that are a multiple of GROUP_SPAN, so
    // this scalar tail never runs for a grouped bucket; kept for totality.
    while (i < x.len) : (i += 1) {
        inline for (rows, 0..) |row, j| out[j] += @as(i32, row[i]) * x[i];
    }
}

// ---- Row-blocked l1 kernels (nnue-exact-20260924) ----
//
// Both walk ONE group of the blockL1Weights layout: per 64-byte activation step
// the group's rows' weight chunks are contiguous (row r at byte r*64), so every
// multiply takes its weights straight from memory at a compile-time
// displacement off a single pointer, and one activation load feeds all the
// group's accumulator chains. Each row's chain performs exactly the multiply-
// adds of the row-major kernel it replaces, in the same column order; only the
// final horizontal sums are regrouped (reduceRows16 / reduceRows8), and i32
// addition of these bounded values (|dot| <= 2048*255*128 < 2^31) is exact and
// associative — every returned lane is the row's exact integer dot.
// `x.len` is a multiple of L1_BLOCK_SPAN (initL1Blocked checks the width).

/// AVX-512 VNNI: 16 rows, `vpdpbusd` (u8 activations x i8 weights, exact i32
/// accumulation, no saturation) with a memory weight operand.
inline fn l1DotsVnni16(wb: [*]const i8, x: []const u8) @Vector(16, i32) {
    var acc: [16]@Vector(16, i32) = @splat(@splat(0));
    var p = wb;
    var i: usize = 0;
    while (i < x.len) : (i += L1_BLOCK_SPAN) {
        const xv: @Vector(64, u8) = x[i..][0..64].*;
        inline for (0..16) |r| {
            // AT&T: `vpdpbusd m512(i8), zmm(u8), acc`; acc += u8·i8 per 4-byte lane.
            acc[r] = asm (std.fmt.comptimePrint("vpdpbusd {d}(%[p]), %[x], %[acc]", .{r * L1_BLOCK_SPAN})
                : [acc] "=v" (-> @Vector(16, i32)),
                : [p] "r" (p),
                  [x] "v" (xv),
                  [accin] "0" (acc[r]),
            );
        }
        p += 16 * L1_BLOCK_SPAN;
    }
    return reduceRows16(acc);
}

/// AVX-512 VNNI, the activation pass fused into the 16-row l1: for each 64-byte
/// chunk of the l1 input (the stm half's products, then the ntm half's), the
/// pairwise products are formed with fillPairwiseU8's lane-wise ops at 64
/// lanes (clamp to [0, qa], exact u16 product >> 8, narrow;
/// elementwise, so any width gives the same bytes) and feed the chunk's 16
/// `vpdpbusd` straight from the register, in
/// l1DotsVnni16's chunk and row order. No activation buffer is stored or
/// reloaded, and each chunk's weight loads issue next to its activation work.
/// Every returned lane is l1DotsVnni16's exact integer dot.
inline fn l1DotsFusedVnni16(wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, half: usize, qa: i32) @Vector(16, i32) {
    return l1DotsFusedVnni16Impl(16, false, false, false, wb, us, them, half * 2, half * 2, qa);
}

inline fn vnniAct64(comptime rounded: bool, acc_ptr: [*]const i16, i: usize, half: usize, qa16: @Vector(32, i16), zero16: @Vector(32, i16)) @Vector(64, u8) {
    const H = 32;
    const lo0: @Vector(H, i16) = (acc_ptr + i)[0..H].*;
    const lo1: @Vector(H, i16) = (acc_ptr + i + H)[0..H].*;
    const hi0: @Vector(H, i16) = (acc_ptr + i + half)[0..H].*;
    const hi1: @Vector(H, i16) = (acc_ptr + i + half + H)[0..H].*;
    const a0: @Vector(H, i16) = @min(@max(lo0, zero16), qa16);
    const a1: @Vector(H, i16) = @min(@max(lo1, zero16), qa16);
    const b0: @Vector(H, i16) = @min(@max(hi0, zero16), qa16);
    const b1: @Vector(H, i16) = @min(@max(hi1, zero16), qa16);
    const x0: @Vector(H, u8) = if (comptime rounded) blk: {
        // Exact ((a*b)+128)>>8 via AVX-512BW vpmulhrsw(a<<7, b): 2 ZMM ops, zero +128 constant.
        const s0: @Vector(H, i16) = a0 << @as(@Vector(H, u4), @splat(7));
        const p0: @Vector(H, i16) = asm ("vpmulhrsw %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(H, i16)),
            : [a] "v" (s0),
              [b] "v" (b0),
        );
        break :blk @intCast(@as(@Vector(H, u16), @bitCast(p0)));
    } else @intCast((@as(@Vector(H, u16), @bitCast(a0)) *% @as(@Vector(H, u16), @bitCast(b0))) >> @splat(8));
    const x1: @Vector(H, u8) = if (comptime rounded) blk: {
        const s1: @Vector(H, i16) = a1 << @as(@Vector(H, u4), @splat(7));
        const p1: @Vector(H, i16) = asm ("vpmulhrsw %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(H, i16)),
            : [a] "v" (s1),
              [b] "v" (b1),
        );
        break :blk @intCast(@as(@Vector(H, u16), @bitCast(p1)));
    } else @intCast((@as(@Vector(H, u16), @bitCast(a1)) *% @as(@Vector(H, u16), @bitCast(b1))) >> @splat(8));
    return @shuffle(u8, x0, x1, laneMask(64, struct {
        fn f(j: usize) i32 {
            return if (j < 32) @intCast(j) else ~@as(i32, @intCast(j - 32));
        }
    }.f));
}

/// AVX-512BW activation of one 64-byte chunk in in-lane `vpackuswb` order:
/// for each 128-bit lane `q in 0..4`, `[8*q..+8, 32+8*q..+8]` (matched at load
/// time by `blockL1WeightsPerm64`). Combines P9-E1 (no negative clamp on `hi`
/// when `rounded == true`) with single-uop in-lane `vpackuswb` (replacing
/// `vpmovwb + vpmovwb + vinserti64x4`).
inline fn vnniAct64Packed(comptime rounded: bool, acc_ptr: [*]const i16, i: usize, half: usize, qa16: @Vector(32, i16), zero16: @Vector(32, i16)) @Vector(64, u8) {
    const H = 32;
    const lo0: @Vector(H, i16) = (acc_ptr + i)[0..H].*;
    const lo1: @Vector(H, i16) = (acc_ptr + i + H)[0..H].*;
    const hi0: @Vector(H, i16) = (acc_ptr + i + half)[0..H].*;
    const hi1: @Vector(H, i16) = (acc_ptr + i + half + H)[0..H].*;
    const a0: @Vector(H, i16) = @min(@max(lo0, zero16), qa16);
    const a1: @Vector(H, i16) = @min(@max(lo1, zero16), qa16);
    // Exact negative-clamp elimination for `rounded` (QA <= 255): `s = a << 7`
    // is in `[0, 32640]`, so any `hi < 0` yields `vpmulhrsw(s, hi)` in
    // `[-32640, 0]`, which `vpackuswb` saturates to 0 bit-identically.
    const b0: @Vector(H, i16) = if (comptime rounded) @min(hi0, qa16) else @min(@max(hi0, zero16), qa16);
    const b1: @Vector(H, i16) = if (comptime rounded) @min(hi1, qa16) else @min(@max(hi1, zero16), qa16);
    const p0: @Vector(H, i16) = if (comptime rounded) blk: {
        const s0: @Vector(H, i16) = a0 << @as(@Vector(H, u4), @splat(7));
        break :blk asm ("vpmulhrsw %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(H, i16)),
            : [a] "v" (s0),
              [b] "v" (b0),
        );
    } else @bitCast((@as(@Vector(H, u16), @bitCast(a0)) *% @as(@Vector(H, u16), @bitCast(b0))) >> @splat(8));
    const p1: @Vector(H, i16) = if (comptime rounded) blk: {
        const s1: @Vector(H, i16) = a1 << @as(@Vector(H, u4), @splat(7));
        break :blk asm ("vpmulhrsw %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(H, i16)),
            : [a] "v" (s1),
              [b] "v" (b1),
        );
    } else @bitCast((@as(@Vector(H, u16), @bitCast(a1)) *% @as(@Vector(H, u16), @bitCast(b1))) >> @splat(8));
    // AT&T: `vpackuswb src2(p1), src1(p0), dst` -> per 128-bit lane q in 0..4:
    // `[p0[8*q..+8], p1[8*q..+8]]`.
    return asm ("vpackuswb %[p1], %[p0], %[out]"
        : [out] "=v" (-> @Vector(64, u8)),
        : [p0] "v" (p0),
          [p1] "v" (p1),
    );
}

inline fn l1DotsFusedVnni16Impl(comptime rows: usize, comptime rounded: bool, comptime split_ft: bool, comptime packed64: bool, wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, ft_a: usize, h: usize, qa: i32) @Vector(16, i32) {
    comptime std.debug.assert(rows == 8 or rows == 12 or rows == 14 or rows == 16);
    const V = 64;
    const qa16: @Vector(32, i16) = @splat(@intCast(qa));
    const zero16: @Vector(32, i16) = @splat(0);
    var acc: [rows]@Vector(16, i32) = @splat(@splat(0));
    var p = wb;
    inline for (0..2) |side| {
        const acc_half: [*]const i16 = if (side == 0) us else them;
        if (comptime !split_ft) {
            const half = h / 2;
            var i: usize = 0;
            while (i < half) : (i += V) {
                const xv = if (comptime packed64)
                    vnniAct64Packed(rounded, acc_half, i, half, qa16, zero16)
                else
                    vnniAct64(rounded, acc_half, i, half, qa16, zero16);
                inline for (0..rows) |r| {
                    acc[r] = asm (std.fmt.comptimePrint("vpdpbusd {d}(%[p]), %[x], %[acc]", .{r * L1_BLOCK_SPAN})
                        : [acc] "=v" (-> @Vector(16, i32)),
                        : [p] "r" (p),
                          [x] "v" (xv),
                          [accin] "0" (acc[r]),
                    );
                }
                p += rows * L1_BLOCK_SPAN;
            }
        } else {
            const half_a = ft_a / 2;
            const half_b = (h - ft_a) / 2;
            var i: usize = 0;
            while (i < half_a) : (i += V) {
                const xv = if (comptime packed64)
                    vnniAct64Packed(rounded, acc_half, i, half_a, qa16, zero16)
                else
                    vnniAct64(rounded, acc_half, i, half_a, qa16, zero16);
                inline for (0..rows) |r| {
                    acc[r] = asm (std.fmt.comptimePrint("vpdpbusd {d}(%[p]), %[x], %[acc]", .{r * L1_BLOCK_SPAN})
                        : [acc] "=v" (-> @Vector(16, i32)),
                        : [p] "r" (p),
                          [x] "v" (xv),
                          [accin] "0" (acc[r]),
                    );
                }
                p += rows * L1_BLOCK_SPAN;
            }
            const acc_b = acc_half + ft_a;
            i = 0;
            while (i < half_b) : (i += V) {
                const xv = if (comptime packed64)
                    vnniAct64Packed(rounded, acc_b, i, half_b, qa16, zero16)
                else
                    vnniAct64(rounded, acc_b, i, half_b, qa16, zero16);
                inline for (0..rows) |r| {
                    acc[r] = asm (std.fmt.comptimePrint("vpdpbusd {d}(%[p]), %[x], %[acc]", .{r * L1_BLOCK_SPAN})
                        : [acc] "=v" (-> @Vector(16, i32)),
                        : [p] "r" (p),
                          [x] "v" (xv),
                          [accin] "0" (acc[r]),
                    );
                }
                p += rows * L1_BLOCK_SPAN;
            }
        }
    }
    return reduceRowsUpTo16(rows, acc);
}

/// The fused VNNI evaluation (activation + l1 + l2 + l3 + output) for the hot
/// shape (ZQBA L1=16 and ZQBB/ZQBC dual-head L1=16/32); null when it does not apply.
inline fn evalFusedVnni(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) ?i32 {
    if (comptime !(L1_BLOCK_ROWS == 16 and builtin.zig_backend == .stage2_llvm and has_avx512bw_512)) return null;
    const h = net.hidden;
    if (net.l1_blocked.len == 0 or h % 128 != 0) return null;
    if (net.rounded_pairwise or net.threat_hidden < h) {
        if (net.threat_hidden % 128 != 0 or (h - net.threat_hidden) % 128 != 0) return null;
        if (net.dual_head and net.posskip_head and net.rounded_pairwise and net.l2_size == DUAL16_L1 and net.l3_size == DUAL_L2) {
            return finishFusedVnniDual16L32PosSkipV3(net, us, them, piece_count, psqt, scale_percent);
        }
        return null;
    }
    if (net.dual_head) {
        if (net.l2_size == DUAL16_L1 and net.l3_size == DUAL_L2) {
            if (net.posskip_head) return finishFusedVnniDual16L32PosSkip(net, us, them, piece_count, psqt, scale_percent);
            return if (net.bipolar_head)
                finishFusedVnniDual16L32Bipolar(net, us, them, piece_count, psqt, scale_percent)
            else
                finishFusedVnniDual16L32(net, us, them, piece_count, psqt, scale_percent);
        }
        if (net.l2_size == DUAL16_L1 and net.l3_size == DUAL_L2_64) {
            if (net.posskip_head) return finishFusedVnniDual16L64PosSkip(net, us, them, piece_count, psqt, scale_percent);
            return if (net.bipolar_head)
                finishFusedVnniDual16L64Bipolar(net, us, them, piece_count, psqt, scale_percent)
            else
                finishFusedVnniDual16L64(net, us, them, piece_count, psqt, scale_percent);
        }
        if (net.bipolar_head or net.posskip_head or net.l2_size != DUAL_L1 or net.l3_size != DUAL_L2) return null;
        return finishFusedVnniDual32(net, us, them, piece_count, psqt, scale_percent);
    }
    if (net.l2_size != HOT_L2 or net.l3_size != HOT_L3) return null;
    return finishFusedVnni(net, us, them, piece_count, psqt, scale_percent);
}

inline fn l1DotsFusedVnni16Store(wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, half: usize, qa: i32, x: *[MAX_HIDDEN]u8) @Vector(16, i32) {
    const V = 64;
    const qa16: @Vector(V, i16) = @splat(@intCast(qa));
    const zero16: @Vector(V, i16) = @splat(0);
    var acc: [16]@Vector(16, i32) = @splat(@splat(0));
    var p = wb;
    var o: usize = 0;
    inline for (0..2) |side| {
        const acc_half = if (side == 0) us else them;
        var i: usize = 0;
        while (i < half) : (i += V) {
            const lo: @Vector(V, i16) = acc_half[i..][0..V].*;
            const hi: @Vector(V, i16) = acc_half[i + half ..][0..V].*;
            const a = @min(@max(lo, zero16), qa16);
            const b = @min(@max(hi, zero16), qa16);
            const au: @Vector(V, u16) = @bitCast(a);
            const bu: @Vector(V, u16) = @bitCast(b);
            const pu: @Vector(V, u16) = (au *% bu) >> @splat(8);
            const xv: @Vector(64, u8) = @intCast(pu);
            x[o..][0..64].* = xv;
            inline for (0..16) |r| {
                acc[r] = asm (std.fmt.comptimePrint("vpdpbusd {d}(%[p]), %[x], %[acc]", .{r * L1_BLOCK_SPAN})
                    : [acc] "=v" (-> @Vector(16, i32)),
                    : [p] "r" (p),
                      [x] "v" (xv),
                      [accin] "0" (acc[r]),
                );
            }
            p += 16 * L1_BLOCK_SPAN;
            o += 64;
        }
    }
    return reduceRows16(acc);
}

const DualAct = enum { sym, bipolar, posskip };

fn finishFusedVnniDual16L32(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16(DUAL_L2, .sym, net, us, them, piece_count, psqt, scale_percent);
}

fn finishFusedVnniDual16L64(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16(DUAL_L2_64, .sym, net, us, them, piece_count, psqt, scale_percent);
}

fn finishFusedVnniDual16L32Bipolar(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16(DUAL_L2, .bipolar, net, us, them, piece_count, psqt, scale_percent);
}

fn finishFusedVnniDual16L64Bipolar(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16(DUAL_L2_64, .bipolar, net, us, them, piece_count, psqt, scale_percent);
}

fn finishFusedVnniDual16L32PosSkip(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16(DUAL_L2, .posskip, net, us, them, piece_count, psqt, scale_percent);
}

fn finishFusedVnniDual16L64PosSkip(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16(DUAL_L2_64, .posskip, net, us, them, piece_count, psqt, scale_percent);
}

fn finishFusedVnniDual16L32PosSkipV3(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    return finishFusedVnniDual16Impl(DUAL_L2, .posskip, true, true, net, us, them, piece_count, psqt, scale_percent);
}

inline fn finishFusedVnniDual16(comptime l2_w: usize, comptime mode: DualAct, net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) i32 {
    return finishFusedVnniDual16Impl(l2_w, mode, false, false, net, us, them, piece_count, psqt, scale_percent);
}

inline fn finishFusedVnniDual16Rows(comptime rows: usize, comptime l2_w: usize, comptime mode: DualAct, comptime rounded: bool, comptime split_ft: bool, net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) i32 {
    @setEvalBranchQuota(100_000);
    const h = net.hidden;
    const wb = net.l1_blocked[bucket * DUAL16_L1 * h ..].ptr;
    const info = &net.l1_dual_residual[bucket];
    const l1b = &info.l1_bias_ord;
    const deq: @Vector(16, f32) = @splat(l1Dequant(net));
    const d0 = l1DotsFusedVnni16Impl(rows, rounded, split_ft, true, wb, us, them, net.threat_hidden, h, net.qa);
    const z1: [DUAL16_L1]f32 = @as(@Vector(16, f32), @floatFromInt(d0)) * deq + @as(@Vector(16, f32), l1b.*);
    const l2_in = 2 * DUAL16_L1;
    const l3_in = if (mode == .posskip) l2_w + DUAL16_L1 else 2 * l2_w + DUAL16_L1;
    const l2wt = net.l2_weights_t[bucket * l2_w * l2_in ..][0 .. l2_in * l2_w];
    const l2wt_ord: ?*const [2 * DUAL16_L1 * l2_w]f32 = if (net.l2_weights_ord.len != 0)
        net.l2_weights_ord[bucket * l2_w * l2_in ..][0 .. l2_in * l2_w]
    else
        null;
    const l2b = net.l2_bias[bucket * l2_w ..][0..l2_w];
    const l3w = net.l3_weights[bucket * l3_in ..][0..l3_in];
    const l3b = net.l3_bias[bucket];
    const z3 = dualTail16Z3(l2_w, rows, mode, &z1, l2wt, l2wt_ord, l2b, l3w, l3b, info);
    return combineOutput(net, z3, psqt, scale_percent);
}

inline fn finishFusedVnniDual16Impl(comptime l2_w: usize, comptime mode: DualAct, comptime rounded: bool, comptime split_ft: bool, net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) i32 {
    const bucket = net.bucketOf(piece_count);
    return switch (net.l1_dual_residual[bucket].rows) {
        inline 8, 12, 14 => |r| finishFusedVnniDual16Rows(r, l2_w, mode, rounded, split_ft, net, bucket, us, them, psqt, scale_percent),
        else => finishFusedVnniDual16Rows(DUAL16_L1, l2_w, mode, rounded, split_ft, net, bucket, us, them, psqt, scale_percent),
    };
}

/// Restore compacted `tv_v` lanes back to original 0..15 row order (`out[r] = v[slot[r]]`)
/// so the L1->L3 skip accumulation lands in the exact original vector lanes (100% bit-exact).
inline fn permRows16F32(comptime rows: usize, v: @Vector(16, f32), slot: *const [DUAL16_L1]i32) @Vector(16, f32) {
    if (comptime has_avx512bw_512 and builtin.zig_backend == .stage2_llvm) {
        const idx: @Vector(16, i32) = slot.*;
        return asm ("vpermps %[v], %[idx], %[out]"
            : [out] "=v" (-> @Vector(16, f32)),
            : [v] "v" (v),
              [idx] "v" (idx),
        );
    }
    if (comptime has_avx2 and builtin.zig_backend == .stage2_llvm) {
        const arr: [16]f32 = v;
        const lo: @Vector(8, i32) = @bitCast(arr[0..8].*);
        const hi: @Vector(8, i32) = @bitCast(arr[8..16].*);
        const ordered = l1RowOrder(rows, lo, hi, slot);
        const f_lo: @Vector(8, f32) = @bitCast(ordered[0]);
        const f_hi: @Vector(8, f32) = @bitCast(ordered[1]);
        return @shuffle(f32, f_lo, f_hi, laneMask(16, struct {
            fn f(j: usize) i32 {
                return if (j < 8) @intCast(j) else ~@as(i32, @intCast(j - 8));
            }
        }.f));
    }
    const arr: [16]f32 = v;
    var out: [16]f32 = undefined;
    for (0..16) |r| out[r] = arr[@intCast(slot[r])];
    return out;
}

/// Cold fallback L2+L3 tail when `l2_weights_ord` was not built (e.g. OOM at
/// load). Returning `f32` directly keeps `&z2` untaken on the hot `l2wt_ord != null`
/// path so LLVM holds all 32 `z2` lanes in YMM registers straight into L3 with
/// zero stack stores/reloads. Identical FP order.
noinline fn dualTail16FallbackCold(
    comptime l2_w: usize,
    comptime mode: DualAct,
    rows: usize,
    z1: *const [DUAL16_L1]f32,
    l2wt: *const [2 * DUAL16_L1 * l2_w]f32,
    l2b: *const [l2_w]f32,
    l3w: *const [if (mode == .posskip) l2_w + DUAL16_L1 else 2 * l2_w + DUAL16_L1]f32,
    l3b: f32,
    comp: ?*const DualL1Residual,
) f32 {
    @branchHint(.cold);
    const V = VECF_L2;
    const compacted = comp != null and comp.?.compacted;
    const loop_n: usize = if (comp) |c| c.live else rows;
    const neg1_16: @Vector(16, f32) = @splat(-1.0);
    const pos1_16: @Vector(16, f32) = @splat(1.0);
    const zero_16: @Vector(16, f32) = @splat(0.0);
    var tv_v = if (mode == .posskip)
        @min(@max(@as(@Vector(16, f32), z1.*), zero_16), pos1_16)
    else
        @min(@max(@as(@Vector(16, f32), z1.*), neg1_16), pos1_16);
    var tv: [DUAL16_L1]f32 align(64) = tv_v;
    if (rows < DUAL16_L1) {
        for (rows..DUAL16_L1) |r| tv[r] = 0.0;
        tv_v = tv;
    }
    const t2: [DUAL16_L1]f32 align(64) = tv_v * tv_v;
    var z2: [l2_w]f32 align(64) = undefined;
    if (mode == .bipolar) {
        const BTILE: usize = @min(l2_w, 8 * V);
        const BNT: usize = BTILE / V;
        inline for (0..l2_w / BTILE) |tile| {
            const base = tile * BTILE;
            var av: [BNT]@Vector(V, f32) = undefined;
            inline for (0..BNT) |b| av[b] = l2b[base + b * V ..][0..V].*;
            for (0..loop_n) |kk| {
                const orig: usize = if (compacted) comp.?.order[kk] else kk;
                const hk: @Vector(V, f32) = @splat(t2[kk]);
                const row_idx: usize = if (tv[kk] >= 0.0) orig else DUAL16_L1 + orig;
                const r = l2wt[row_idx * l2_w + base ..];
                inline for (0..BNT) |b| {
                    av[b] = @mulAdd(@Vector(V, f32), hk, r[b * V ..][0..V].*, av[b]);
                }
            }
            inline for (0..BNT) |b| z2[base + b * V ..][0..V].* = av[b];
        }
    } else {
        const TILE: usize = @min(l2_w, 4 * V);
        const NT: usize = TILE / V;
        inline for (0..l2_w / TILE) |tile| {
            const base = tile * TILE;
            var av0: [NT]@Vector(V, f32) = undefined;
            var av1: [NT]@Vector(V, f32) = @splat(@splat(0.0));
            inline for (0..NT) |b| av0[b] = l2b[base + b * V ..][0..V].*;
            for (0..loop_n) |kk| {
                const orig: usize = if (compacted) comp.?.order[kk] else kk;
                const h0: @Vector(V, f32) = @splat(tv[kk]);
                const h1: @Vector(V, f32) = @splat(t2[kk]);
                const r0 = l2wt[orig * l2_w + base ..];
                const r1 = l2wt[(DUAL16_L1 + orig) * l2_w + base ..];
                inline for (0..NT) |b| {
                    av0[b] = @mulAdd(@Vector(V, f32), h0, r0[b * V ..][0..V].*, av0[b]);
                    av1[b] = @mulAdd(@Vector(V, f32), h1, r1[b * V ..][0..V].*, av1[b]);
                }
            }
            inline for (0..NT) |b| z2[base + b * V ..][0..V].* = av0[b] + av1[b];
        }
    }
    const skip_v = if (compacted) permRows16F32(DUAL16_L1, tv_v, &comp.?.slot) else tv_v;
    var acc: @Vector(16, f32) = @splat(0.0);
    if (mode == .posskip) {
        inline for (0..l2_w / 16) |q| {
            const uq = @min(@max(@as(@Vector(16, f32), z2[q * 16 ..][0..16].*), zero_16), pos1_16);
            acc = @mulAdd(@Vector(16, f32), l3w[q * 16 ..][0..16].*, uq * uq, acc);
        }
        acc = @mulAdd(@Vector(16, f32), l3w[l2_w..][0..16].*, skip_v, acc);
    } else {
        inline for (0..l2_w / 16) |q| {
            const uq = @min(@max(@as(@Vector(16, f32), z2[q * 16 ..][0..16].*), neg1_16), pos1_16);
            if (mode == .bipolar) {
                const w_pos: @Vector(16, f32) = l3w[q * 16 ..][0..16].*;
                const w_neg: @Vector(16, f32) = l3w[l2_w + q * 16 ..][0..16].*;
                const w_sel = @select(f32, uq >= zero_16, w_pos, w_neg);
                acc = @mulAdd(@Vector(16, f32), w_sel, uq * uq, acc);
            } else {
                acc = @mulAdd(@Vector(16, f32), l3w[q * 16 ..][0..16].*, uq, acc);
                acc = @mulAdd(@Vector(16, f32), l3w[l2_w + q * 16 ..][0..16].*, uq * uq, acc);
            }
        }
        acc = @mulAdd(@Vector(16, f32), l3w[2 * l2_w ..][0..16].*, skip_v, acc);
    }
    return l3b + @reduce(.Add, acc);
}

/// Adaptive-tier ZQBB/ZQBC tail (L1=16 with `rows` in {8, 12, 16} live rows ->
/// [t, t^2], bipolar SCReLU [p^2, n^2], or positive-only [c1, c1^2] + c1 skip).
/// Uses a register-tiled FMA loop (zero register spills) with identical per-lane
/// floating-point order across AVX2 / AVX-512 / scalar -> 100% bit-exact.
inline fn dualTail16Z3(comptime l2_w: usize, comptime rows: usize, comptime mode: DualAct, z1: *const [DUAL16_L1]f32, l2wt: *const [2 * DUAL16_L1 * l2_w]f32, l2wt_ord: ?*const [2 * DUAL16_L1 * l2_w]f32, l2b: *const [l2_w]f32, l3w: *const [if (mode == .posskip) l2_w + DUAL16_L1 else 2 * l2_w + DUAL16_L1]f32, l3b: f32, comp: ?*const DualL1Residual) f32 {
    const V = VECF_L2;
    const TILE: usize = @min(l2_w, 4 * V);
    const NT: usize = TILE / V;
    comptime std.debug.assert(DUAL16_L1 == 16 and (l2_w == 32 or l2_w == 64) and (rows == 8 or rows == 12 or rows == 14 or rows == 16));
    comptime std.debug.assert(l2_w % TILE == 0 and TILE % V == 0 and NT <= 4);
    const ord_w = l2wt_ord orelse {
        @branchHint(.cold);
        return dualTail16FallbackCold(l2_w, mode, rows, z1, l2wt, l2b, l3w, l3b, comp);
    };
    const compacted = comp != null and comp.?.compacted;
    const loop_n: usize = if (comp) |c| c.live else rows;
    const neg1_16: @Vector(16, f32) = @splat(-1.0);
    const pos1_16: @Vector(16, f32) = @splat(1.0);
    const zero_16: @Vector(16, f32) = @splat(0.0);
    var tv_v = if (mode == .posskip)
        @min(@max(@as(@Vector(16, f32), z1.*), zero_16), pos1_16)
    else
        @min(@max(@as(@Vector(16, f32), z1.*), neg1_16), pos1_16);
    if (comptime rows < DUAL16_L1) {
        const keep: @Vector(DUAL16_L1, bool) = comptime blk: {
            var m: [DUAL16_L1]bool = undefined;
            for (0..DUAL16_L1) |r| m[r] = r < rows;
            break :blk m;
        };
        tv_v = @select(f32, keep, tv_v, zero_16);
    }
    var tv: [DUAL16_L1]f32 align(64) = tv_v;
    var z2: [l2_w]f32 align(64) = undefined;
    if (mode == .bipolar) {
        // Exact bipolar sparsity: for every L1 neuron kk, either tv[kk] >= 0
        // (p^2 = tv^2, n^2 = 0) or tv[kk] < 0 (p^2 = 0, n^2 = tv^2). Branchlessly
        // selecting the single active weight row halves L2 FMAs & weight loads
        // and fits all 64 outputs in 8 YMM registers in one pass on AVX2!
        var t2: [DUAL16_L1]f32 align(64) = tv_v * tv_v;
        // Hide `&tv` and `&t2` behind a zero-instruction pointer barrier so LLVM
        // stores each array ONCE before the loop and emits direct `vbroadcastss`
        // inside the loop (zero sunk `vmovaps` / store-forwarding stalls).
        var tv_p: [*]const f32 = &tv;
        var t2_p: [*]const f32 = &t2;
        if (comptime has_avx2 and builtin.zig_backend == .stage2_llvm) {
            tv_p = asm volatile (""
                : [p] "=r" (-> [*]const f32),
                : [in] "0" (tv_p),
                : .{ .memory = true });
            t2_p = asm volatile (""
                : [p] "=r" (-> [*]const f32),
                : [in] "0" (t2_p),
                : .{ .memory = true });
        }
        const BTILE: usize = @min(l2_w, 8 * V);
        const BNT: usize = BTILE / V;
        comptime std.debug.assert(l2_w % BTILE == 0 and BTILE % V == 0 and BNT <= 8);
        inline for (0..l2_w / BTILE) |tile| {
            const base = tile * BTILE;
            var av: [BNT]@Vector(V, f32) = undefined;
            inline for (0..BNT) |b| av[b] = l2b[base + b * V ..][0..V].*;
            var p: [*]const f32 = @as([*]const f32, ord_w) + base;
            for (0..loop_n) |kk| {
                const hk: @Vector(V, f32) = @splat(t2_p[kk]);
                const r = if (tv_p[kk] >= 0.0) p else p + l2_w;
                inline for (0..BNT) |b| {
                    av[b] = @mulAdd(@Vector(V, f32), hk, r[b * V ..][0..V].*, av[b]);
                }
                p += 2 * l2_w;
            }
            inline for (0..BNT) |b| z2[base + b * V ..][0..V].* = av[b];
        }
    } else {
        var a1_hi: [DUAL16_L1]f32 align(64) = tv_v * tv_v;
        // Hide `&tv` and `&a1_hi` behind a zero-instruction pointer barrier so
        // LLVM stores each array ONCE before the loop and emits direct
        // `vbroadcastss` inside the loop (killing all 6 sunk `vmovaps` + stalls!).
        var tv_p: [*]const f32 = &tv;
        var t2_p: [*]const f32 = &a1_hi;
        if (comptime has_avx2 and builtin.zig_backend == .stage2_llvm) {
            tv_p = asm volatile (""
                : [p] "=r" (-> [*]const f32),
                : [in] "0" (tv_p),
                : .{ .memory = true });
            t2_p = asm volatile (""
                : [p] "=r" (-> [*]const f32),
                : [in] "0" (t2_p),
                : .{ .memory = true });
        }
        inline for (0..l2_w / TILE) |tile| {
            const base = tile * TILE;
            var av0: [NT]@Vector(V, f32) = undefined;
            var av1: [NT]@Vector(V, f32) = @splat(@splat(0.0));
            inline for (0..NT) |b| av0[b] = l2b[base + b * V ..][0..V].*;
            // Pre-compacted interleaved `[kk][0=lin, 1=sq][l2_w]` streaming pointer:
            // compact L1I footprint (~90B), zero `ord[kk]` gather, zero 2 KB stride
            // jumps, zero sunk vector stores!
            var p: [*]const f32 = @as([*]const f32, ord_w) + base;
            for (0..loop_n) |kk| {
                const h0: @Vector(V, f32) = @splat(tv_p[kk]);
                const h1: @Vector(V, f32) = @splat(t2_p[kk]);
                inline for (0..NT) |b| {
                    av0[b] = @mulAdd(@Vector(V, f32), h0, p[b * V ..][0..V].*, av0[b]);
                    av1[b] = @mulAdd(@Vector(V, f32), h1, (p + l2_w)[b * V ..][0..V].*, av1[b]);
                }
                p += 2 * l2_w;
            }
            inline for (0..NT) |b| z2[base + b * V ..][0..V].* = av0[b] + av1[b];
        }
    }

    // Fixed 16-lane FMA accumulation for L3: identical across AVX2 / AVX-512 / scalar.
    const skip_v = if (compacted) permRows16F32(rows, tv_v, &comp.?.slot) else tv_v;
    var acc: @Vector(16, f32) = @splat(0.0);
    if (mode == .posskip) {
        inline for (0..l2_w / 16) |q| {
            const uq = @min(@max(@as(@Vector(16, f32), z2[q * 16 ..][0..16].*), zero_16), pos1_16);
            acc = @mulAdd(@Vector(16, f32), l3w[q * 16 ..][0..16].*, uq * uq, acc);
        }
        acc = @mulAdd(@Vector(16, f32), l3w[l2_w..][0..16].*, skip_v, acc);
    } else {
        inline for (0..l2_w / 16) |q| {
            const uq = @min(@max(@as(@Vector(16, f32), z2[q * 16 ..][0..16].*), neg1_16), pos1_16);
            if (mode == .bipolar) {
                const w_pos: @Vector(16, f32) = l3w[q * 16 ..][0..16].*;
                const w_neg: @Vector(16, f32) = l3w[l2_w + q * 16 ..][0..16].*;
                const w_sel = @select(f32, uq >= zero_16, w_pos, w_neg);
                acc = @mulAdd(@Vector(16, f32), w_sel, uq * uq, acc);
            } else {
                acc = @mulAdd(@Vector(16, f32), l3w[q * 16 ..][0..16].*, uq, acc);
                acc = @mulAdd(@Vector(16, f32), l3w[l2_w + q * 16 ..][0..16].*, uq * uq, acc);
            }
        }
        acc = @mulAdd(@Vector(16, f32), l3w[2 * l2_w ..][0..16].*, skip_v, acc);
    }
    return l3b + @reduce(.Add, acc);
}

fn finishFusedVnniDual32(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    const h = net.hidden;
    const bucket = net.bucketOf(piece_count);
    const wb = net.l1_blocked[bucket * DUAL_L1 * h ..].ptr;
    const l1b = net.l1_bias[bucket * DUAL_L1 ..][0..DUAL_L1];
    const deq: @Vector(16, f32) = @splat(l1Dequant(net));
    var x: [MAX_HIDDEN]u8 align(64) = undefined;
    const d0 = l1DotsFusedVnni16Store(wb, us, them, h / 2, net.qa, &x);
    const d1 = l1DotsVnni16(wb + 16 * h, x[0..h]);
    var z1: [DUAL_L1]f32 align(64) = undefined;
    z1[0..16].* = @as(@Vector(16, f32), @floatFromInt(d0)) * deq + @as(@Vector(16, f32), l1b[0..16].*);
    z1[16..32].* = @as(@Vector(16, f32), @floatFromInt(d1)) * deq + @as(@Vector(16, f32), l1b[16..32].*);
    const l2_in = 2 * DUAL_L1;
    const l3_in = 2 * DUAL_L2 + DUAL_L1;
    const z3 = dualTailZ3(&z1, net.l2_weights_t[bucket * DUAL_L2 * l2_in ..][0 .. l2_in * DUAL_L2], net.l2_bias[bucket * DUAL_L2 ..][0..DUAL_L2], net.l3_weights[bucket * l3_in ..][0..l3_in], net.l3_bias[bucket]);
    return combineOutput(net, z3, psqt, scale_percent);
}

/// Register-resident ZQBB tail (L1=32 -> [t, t^2] -> L2=32 -> [u, u^2, t] -> L3=1).
/// Uses a compact 2-chain FMA loop (accumulating `t` and `t^2` in parallel across
/// 2*NB independent vector chains to hide Zen3/Skylake FMA latency and cut icache)
/// shared identically by `finishDualHeadZ3`, `finishFusedAvx2Dual32`, and
/// `finishFusedVnniDual32` -> 100% bit-identical across AVX2 / AVX-512 / scalar.
inline fn dualTailZ3(z1: *const [DUAL_L1]f32, l2wt: *const [2 * DUAL_L1 * DUAL_L2]f32, l2b: *const [DUAL_L2]f32, l3w: *const [2 * DUAL_L2 + DUAL_L1]f32, l3b: f32) f32 {
    const V = VECF_L2;
    const NB = DUAL_L2 / V;
    comptime std.debug.assert(DUAL_L1 == 32 and DUAL_L2 == 32 and DUAL_L2 % V == 0 and NB <= 8);
    const neg1: @Vector(16, f32) = @splat(-1.0);
    const pos1: @Vector(16, f32) = @splat(1.0);
    const t0 = @min(@max(@as(@Vector(16, f32), z1[0..16].*), neg1), pos1);
    const t1 = @min(@max(@as(@Vector(16, f32), z1[16..32].*), neg1), pos1);
    var tv: [DUAL_L1]f32 align(64) = undefined;
    tv[0..16].* = t0;
    tv[16..32].* = t1;

    var av0: [NB]@Vector(V, f32) = undefined;
    var av1: [NB]@Vector(V, f32) = @splat(@splat(0.0));
    inline for (0..NB) |b| av0[b] = l2b[b * V ..][0..V].*;
    for (0..DUAL_L1) |kk| {
        const tk = tv[kk];
        const h0: @Vector(V, f32) = @splat(tk);
        const h1: @Vector(V, f32) = @splat(tk * tk);
        const r0 = l2wt[kk * DUAL_L2 ..];
        const r1 = l2wt[(DUAL_L1 + kk) * DUAL_L2 ..];
        inline for (0..NB) |b| {
            av0[b] = @mulAdd(@Vector(V, f32), h0, r0[b * V ..][0..V].*, av0[b]);
            av1[b] = @mulAdd(@Vector(V, f32), h1, r1[b * V ..][0..V].*, av1[b]);
        }
    }
    var z2: [32]f32 align(64) = undefined;
    inline for (0..NB) |b| z2[b * V ..][0..V].* = av0[b] + av1[b];
    const ua = @min(@max(@as(@Vector(16, f32), z2[0..16].*), neg1), pos1);
    const ub = @min(@max(@as(@Vector(16, f32), z2[16..32].*), neg1), pos1);

    // Fixed 16-lane FMA accumulation for L3: identical across AVX2 / AVX-512 / scalar.
    var acc: @Vector(16, f32) = @splat(0.0);
    acc = @mulAdd(@Vector(16, f32), l3w[0..16].*, ua, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[16..32].*, ub, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[32..48].*, ua * ua, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[48..64].*, ub * ub, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[64..80].*, tv[0..16].*, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[80..96].*, tv[16..32].*, acc);
    return l3b + @reduce(.Add, acc);
}

/// Single-pass ZQBB tail (L1=8 -> [t, t^2] (16) -> L2=32 (2 KB) -> [u, u^2, t] (72) -> L3=1).
/// Shared identically by `finishDualHeadZ3` and `finishFusedAvx2Dual8` -> 100% bit-exact.
inline fn dualTail8Z3(z1: *const [DUAL8_L1]f32, l2wt: *const [2 * DUAL8_L1 * DUAL_L2]f32, l2b: *const [DUAL_L2]f32, l3w: *const [2 * DUAL_L2 + DUAL8_L1]f32, l3b: f32) f32 {
    const V = VECF_L2;
    const NB = DUAL_L2 / V;
    comptime std.debug.assert(DUAL8_L1 == 8 and DUAL_L2 == 32 and DUAL_L2 % V == 0 and NB <= 8);
    const neg1_8: @Vector(8, f32) = @splat(-1.0);
    const pos1_8: @Vector(8, f32) = @splat(1.0);
    const tv_v = @min(@max(@as(@Vector(8, f32), z1.*), neg1_8), pos1_8);
    const tv: [DUAL8_L1]f32 = tv_v;

    var av0: [NB]@Vector(V, f32) = undefined;
    var av1: [NB]@Vector(V, f32) = @splat(@splat(0.0));
    inline for (0..NB) |b| av0[b] = l2b[b * V ..][0..V].*;
    inline for (0..DUAL8_L1) |kk| {
        const tk = tv[kk];
        const h0: @Vector(V, f32) = @splat(tk);
        const h1: @Vector(V, f32) = @splat(tk * tk);
        const r0 = l2wt[kk * DUAL_L2 ..];
        const r1 = l2wt[(DUAL8_L1 + kk) * DUAL_L2 ..];
        inline for (0..NB) |b| {
            av0[b] = @mulAdd(@Vector(V, f32), h0, r0[b * V ..][0..V].*, av0[b]);
            av1[b] = @mulAdd(@Vector(V, f32), h1, r1[b * V ..][0..V].*, av1[b]);
        }
    }
    var z2: [32]f32 align(64) = undefined;
    inline for (0..NB) |b| z2[b * V ..][0..V].* = av0[b] + av1[b];
    const neg1_16: @Vector(16, f32) = @splat(-1.0);
    const pos1_16: @Vector(16, f32) = @splat(1.0);
    const ua = @min(@max(@as(@Vector(16, f32), z2[0..16].*), neg1_16), pos1_16);
    const ub = @min(@max(@as(@Vector(16, f32), z2[16..32].*), neg1_16), pos1_16);

    var acc: @Vector(16, f32) = @splat(0.0);
    acc = @mulAdd(@Vector(16, f32), l3w[0..16].*, ua, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[16..32].*, ub, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[32..48].*, ua * ua, acc);
    acc = @mulAdd(@Vector(16, f32), l3w[48..64].*, ub * ub, acc);
    const skip_v: @Vector(8, f32) = @as(@Vector(8, f32), l3w[64..72].*) * tv_v;
    return l3b + (@reduce(.Add, acc) + @reduce(.Add, skip_v));
}

fn finishFusedVnni(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 { // align(64): pins hot entry placement (layout stability, not call speed)
    const h = net.hidden;
    const bucket = net.bucketOf(piece_count);
    const wb = net.l1_blocked[bucket * HOT_L2 * h ..].ptr;
    const l1b = net.l1_bias[bucket * HOT_L2 ..][0..HOT_L2];
    const hv = screluRows(16, l1DotsFusedVnni16(wb, us, them, h / 2, net.qa), l1b.*, l1Dequant(net));
    const z3 = hotTailZ3(hv, net.l2_weights_t[bucket * HOT_L3 * HOT_L2 ..][0 .. HOT_L2 * HOT_L3], net.l2_bias[bucket * HOT_L3 ..][0..HOT_L3], net.l3_weights[bucket * HOT_L3 ..][0..HOT_L3], net.l3_bias[bucket]);
    return combineOutput(net, z3, psqt, scale_percent);
}

/// AVX2 grouped (four-byte lane proof, see dotI8U8x4GroupSafe): 8 rows. Per
/// row and step: two `vpmaddubsw` with memory weight operands, their i16
/// lane-wise sum (proven overflow-free at load), one `vpmaddwd` widening.
inline fn l1DotsGroup8(wb: [*]const i8, x: []const u8) @Vector(8, i32) {
    return l1DotsGroupRows(8, wb, x);
}

/// l1DotsGroup8 over an `R`-row blocked group (R = 4 or 8; the group's weights
/// are blockL1Weights(R) blocked): lane r < R = row r's exact dot, lanes >= R = 0.
inline fn l1DotsGroupRows(comptime R: usize, wb: [*]const i8, x: []const u8) @Vector(8, i32) {
    var acc: [R]@Vector(8, i32) = @splat(@splat(0));
    const ones: @Vector(16, i16) = @splat(1);
    var p = wb;
    var i: usize = 0;
    while (i < x.len) : (i += L1_BLOCK_SPAN) {
        const xlo: @Vector(32, u8) = x[i..][0..32].*;
        const xhi: @Vector(32, u8) = x[i + 32 ..][0..32].*;
        inline for (0..R) |r| {
            // AT&T: `vpmaddubsw m256(i8), ymm(u8), dst` (x unsigned, weights signed).
            const plo = asm (std.fmt.comptimePrint("vpmaddubsw {d}(%[p]), %[x], %[pairs]", .{r * L1_BLOCK_SPAN})
                : [pairs] "=v" (-> @Vector(16, i16)),
                : [p] "r" (p),
                  [x] "v" (xlo),
            );
            const phi = asm (std.fmt.comptimePrint("vpmaddubsw {d}(%[p]), %[x], %[pairs]", .{r * L1_BLOCK_SPAN + 32})
                : [pairs] "=v" (-> @Vector(16, i16)),
                : [p] "r" (p),
                  [x] "v" (xhi),
            );
            acc[r] += madd16(plo +% phi, ones);
        }
        p += R * L1_BLOCK_SPAN;
    }
    return reduceRowsUpTo8(R, acc);
}

/// AVX2 activation of one 32-byte chunk in in-lane `vpackuswb` order
/// (`[0..7, 16..23, 8..15, 24..31]`): clamp to [0, qa], exact u16 product >> 8,
/// narrow directly without cross-lane `vpermq $0xd8` (matched at load time by
/// `blockL1WeightsPerm32` and `perm32Offset`).
inline fn act32Packed(acc_half: *const [MAX_HIDDEN]i16, i: usize, half: usize, qa16: @Vector(16, i16)) @Vector(32, u8) {
    return act32PackedImpl(false, acc_half, i, half, qa16);
}

inline fn act32PackedImpl(comptime rounded: bool, acc_half: [*]const i16, i: usize, half: usize, qa16: @Vector(16, i16)) @Vector(32, u8) {
    const zero16: @Vector(16, i16) = @splat(0);
    const lo0: @Vector(16, i16) = (acc_half + i)[0..16].*;
    const lo1: @Vector(16, i16) = (acc_half + i + 16)[0..16].*;
    const hi0: @Vector(16, i16) = (acc_half + i + half)[0..16].*;
    const hi1: @Vector(16, i16) = (acc_half + i + half + 16)[0..16].*;
    const ca0: @Vector(16, i16) = @min(@max(lo0, zero16), qa16);
    const ca1: @Vector(16, i16) = @min(@max(lo1, zero16), qa16);
    // Exact negative-clamp elimination for `rounded` (QA <= 255): since
    // `s = ca << 7` is in `[0, 32640]`, any `hi < 0` yields `vpmulhrsw(s, hi)`
    // in `[-32640, 0]` (never wraps `i16`), which `vpackuswb` saturates to 0
    // bit-identically across all 65,536^2 (lo, hi) pairs — saving 96 YMM ops/eval.
    const cb0: @Vector(16, i16) = if (comptime rounded) @min(hi0, qa16) else @min(@max(hi0, zero16), qa16);
    const cb1: @Vector(16, i16) = if (comptime rounded) @min(hi1, qa16) else @min(@max(hi1, zero16), qa16);
    const p0: @Vector(16, u16) = if (comptime rounded) blk: {
        // Exact ((a*b)+128)>>8 via vpmulhrsw(a<<7, b): for a,b in [0,255],
        // a<<7 <= 32640 fits signed i16, and ((a*128*b + 16384) >> 15) == (a*b + 128) >> 8.
        const s0: @Vector(16, i16) = ca0 << @as(@Vector(16, u4), @splat(7));
        break :blk @bitCast(asm ("vpmulhrsw %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(16, i16)),
            : [a] "v" (s0),
              [b] "v" (cb0),
        ));
    } else (@as(@Vector(16, u16), @bitCast(ca0)) *% @as(@Vector(16, u16), @bitCast(cb0))) >> @splat(8);
    const p1: @Vector(16, u16) = if (comptime rounded) blk: {
        const s1: @Vector(16, i16) = ca1 << @as(@Vector(16, u4), @splat(7));
        break :blk @bitCast(asm ("vpmulhrsw %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(16, i16)),
            : [a] "v" (s1),
              [b] "v" (cb1),
        ));
    } else (@as(@Vector(16, u16), @bitCast(ca1)) *% @as(@Vector(16, u16), @bitCast(cb1))) >> @splat(8);
    // AT&T: `vpackuswb src2(p1), src1(p0), dst` -> [p0[0..7], p1[0..7], p0[8..15], p1[8..15]].
    return asm ("vpackuswb %[p1], %[p0], %[out]"
        : [out] "=v" (-> @Vector(32, u8)),
        : [p0] "v" (p0),
          [p1] "v" (p1),
    );
}

inline fn avx2Step64(comptime R: usize, comptime store_x: bool, comptime rounded: bool, acc_ptr: [*]const i16, i: usize, half: usize, qa16: @Vector(16, i16), ones: @Vector(16, i16), acc: *[R]@Vector(8, i32), p: *[*]const i8, o: *usize, x: if (store_x) *[MAX_HIDDEN]u8 else void) void {
    const xlo = act32PackedImpl(rounded, acc_ptr, i, half, qa16);
    const xhi = act32PackedImpl(rounded, acc_ptr, i + 32, half, qa16);
    if (comptime store_x) {
        x[o.*..][0..32].* = xlo;
        x[o.* + 32 ..][0..32].* = xhi;
    }
    inline for (0..R) |r| {
        const plo = asm (std.fmt.comptimePrint("vpmaddubsw {d}(%[p]), %[x], %[pairs]", .{r * L1_BLOCK_SPAN})
            : [pairs] "=v" (-> @Vector(16, i16)),
            : [p] "r" (p.*),
              [x] "v" (xlo),
        );
        const phi = asm (std.fmt.comptimePrint("vpmaddubsw {d}(%[p]), %[x], %[pairs]", .{r * L1_BLOCK_SPAN + 32})
            : [pairs] "=v" (-> @Vector(16, i16)),
            : [p] "r" (p.*),
              [x] "v" (xhi),
        );
        acc[r] += madd16(plo +% phi, ones);
    }
    p.* += R * L1_BLOCK_SPAN;
    if (comptime store_x) o.* += 64;
}

/// AVX2 fused l1, rows 0 to R-1 (R = 4 or 8): for each 64-byte step of the l1
/// input (stm side, then ntm side) the two activation chunks are formed in
/// registers (`act32Packed`), optionally stored to `x` for pass 2 / residual
/// groups (`store_x`), and fed to l1DotsGroupRows's per-row grouped multiply
/// (two vpmaddubsw, i16 lane add, one vpmaddwd) on the fused copy's first row
/// group. The copy's residual groups are zero, so every lane group is within
/// the grouped bound (no saturation, no i16 overflow): each lane is exact.
inline fn l1FusedAvx2Pass1(comptime R: usize, comptime store_x: bool, wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, half: usize, qa: i32, x: if (store_x) *[MAX_HIDDEN]u8 else void) @Vector(8, i32) {
    return l1FusedAvx2Pass1Impl(R, store_x, false, false, wb, us, them, half * 2, half * 2, qa, x);
}

inline fn l1FusedAvx2Pass1Impl(comptime R: usize, comptime store_x: bool, comptime rounded: bool, comptime split_ft: bool, wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, ft_a: usize, h: usize, qa: i32, x: if (store_x) *[MAX_HIDDEN]u8 else void) @Vector(8, i32) {
    const qa16: @Vector(16, i16) = @splat(@intCast(qa));
    var acc: [R]@Vector(8, i32) = @splat(@splat(0));
    const ones: @Vector(16, i16) = @splat(1);
    var p = wb;
    var o: usize = 0;
    const sides = [2][*]const i16{ us, them };
    for (sides) |acc_half| {
        if (comptime !split_ft) {
            const half = h / 2;
            var i: usize = 0;
            while (i < half) : (i += 64) {
                avx2Step64(R, store_x, rounded, acc_half, i, half, qa16, ones, &acc, &p, &o, x);
            }
        } else {
            const half_a = ft_a / 2;
            const half_b = (h - ft_a) / 2;
            var i: usize = 0;
            while (i < half_a) : (i += 64) {
                avx2Step64(R, store_x, rounded, acc_half, i, half_a, qa16, ones, &acc, &p, &o, x);
            }
            const acc_b = acc_half + ft_a;
            i = 0;
            while (i < half_b) : (i += 64) {
                avx2Step64(R, store_x, rounded, acc_b, i, half_b, qa16, ones, &acc, &p, &o, x);
            }
        }
    }
    return reduceRowsUpTo8(R, acc);
}

/// AVX-VNNI (VEX) `vpdpbusd` on ymm: acc += u8(x) . i8(w) per 4-byte lane, exact
/// i32 accumulation without saturation; weights from memory at displacement `disp`.
/// Uses `"x"` (ymm0-15) instead of `"v"` (ymm0-31) because `{vex}` cannot encode ymm16-31
/// when compiling for AVX-512 targets without AVX-512VNNI (e.g. `-Dcpu=x86_64_v4`).
inline fn vpdpbusdYmm(acc: @Vector(8, i32), p: [*]const i8, x: @Vector(32, u8), comptime disp: usize) @Vector(8, i32) {
    return asm (std.fmt.comptimePrint("{{vex}} vpdpbusd {d}(%[p]), %[x], %[acc]", .{disp})
        : [acc] "=x" (-> @Vector(8, i32)),
        : [p] "r" (p),
          [x] "x" (x),
          [accin] "0" (acc),
    );
}

inline fn avxVnniStep64(comptime R: usize, comptime store_x: bool, comptime rounded: bool, acc_ptr: [*]const i16, i: usize, half: usize, qa16: @Vector(16, i16), acc: *[R]@Vector(8, i32), p: *[*]const i8, o: *usize, x: if (store_x) *[MAX_HIDDEN]u8 else void) void {
    const xlo = act32PackedImpl(rounded, acc_ptr, i, half, qa16);
    const xhi = act32PackedImpl(rounded, acc_ptr, i + 32, half, qa16);
    if (comptime store_x) {
        x[o.*..][0..32].* = xlo;
        x[o.* + 32 ..][0..32].* = xhi;
    }
    inline for (0..R) |r| {
        acc[r] = vpdpbusdYmm(acc[r], p.*, xlo, r * L1_BLOCK_SPAN);
        acc[r] = vpdpbusdYmm(acc[r], p.*, xhi, r * L1_BLOCK_SPAN + 32);
    }
    p.* += R * L1_BLOCK_SPAN;
    if (comptime store_x) o.* += 64;
}

/// l1FusedAvx2Pass1 on an AVX-VNNI CPU: the same activation chunks (optionally
/// stored for pass 2 / residual groups) and the same fused copy, multiplied
/// with two vpdpbusd per row and step. vpdpbusd neither saturates nor narrows,
/// so each lane is the exact sum of the same u8*i8 products as the grouped kernel's.
inline fn l1FusedAvxVnniPass1(comptime R: usize, comptime store_x: bool, wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, half: usize, qa: i32, x: if (store_x) *[MAX_HIDDEN]u8 else void) @Vector(8, i32) {
    return l1FusedAvxVnniPass1Impl(R, store_x, false, false, wb, us, them, half * 2, half * 2, qa, x);
}

inline fn l1FusedAvxVnniPass1Impl(comptime R: usize, comptime store_x: bool, comptime rounded: bool, comptime split_ft: bool, wb: [*]const i8, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, ft_a: usize, h: usize, qa: i32, x: if (store_x) *[MAX_HIDDEN]u8 else void) @Vector(8, i32) {
    const qa16: @Vector(16, i16) = @splat(@intCast(qa));
    var acc: [R]@Vector(8, i32) = @splat(@splat(0));
    var p = wb;
    var o: usize = 0;
    const sides = [2][*]const i16{ us, them };
    for (sides) |acc_half| {
        if (comptime !split_ft) {
            const half = h / 2;
            var i: usize = 0;
            while (i < half) : (i += 64) {
                avxVnniStep64(R, store_x, rounded, acc_half, i, half, qa16, &acc, &p, &o, x);
            }
        } else {
            const half_a = ft_a / 2;
            const half_b = (h - ft_a) / 2;
            var i: usize = 0;
            while (i < half_a) : (i += 64) {
                avxVnniStep64(R, store_x, rounded, acc_half, i, half_a, qa16, &acc, &p, &o, x);
            }
            const acc_b = acc_half + ft_a;
            i = 0;
            while (i < half_b) : (i += 64) {
                avxVnniStep64(R, store_x, rounded, acc_b, i, half_b, qa16, &acc, &p, &o, x);
            }
        }
    }
    return reduceRowsUpTo8(R, acc);
}

/// l1DotsGroupRows on an AVX-VNNI CPU (the second row group over the stored
/// activations).
inline fn l1DotsAvxVnniRows(comptime R: usize, wb: [*]const i8, x: []const u8) @Vector(8, i32) {
    var acc: [R]@Vector(8, i32) = @splat(@splat(0));
    var p = wb;
    var i: usize = 0;
    while (i < x.len) : (i += L1_BLOCK_SPAN) {
        const xlo: @Vector(32, u8) = x[i..][0..32].*;
        const xhi: @Vector(32, u8) = x[i + 32 ..][0..32].*;
        inline for (0..R) |r| {
            acc[r] = vpdpbusdYmm(acc[r], p, xlo, r * L1_BLOCK_SPAN);
            acc[r] = vpdpbusdYmm(acc[r], p, xhi, r * L1_BLOCK_SPAN + 32);
        }
        p += R * L1_BLOCK_SPAN;
    }
    return reduceRowsUpTo8(R, acc);
}

/// The exact contribution of a bucket's residual groups to fused-copy rows
/// (slots) [8*part, 8*part+8):
/// per group and column pair, the two activation bytes widened to an i16 pair,
/// broadcast, and `vpmaddwd`ed against the pair's i16 weights for the 8 rows
/// (x <= 254, |w| <= 128: every pair sum is exact in i32).
inline fn l1ResidualRows(info: *const L1Residual, rw: [*]const i16, x: *const [MAX_HIDDEN]u8, comptime part: usize) @Vector(8, i32) {
    var acc: @Vector(8, i32) = @splat(0);
    for (0..info.count) |k| {
        inline for (0..2) |pr| {
            const off: usize = info.off[k][pr];
            const pair: u32 = @as(u32, x[off]) | (@as(u32, x[off + 1]) << 16);
            const xb: @Vector(16, i16) = @bitCast(@as(@Vector(8, u32), @splat(pair)));
            const wv: @Vector(16, i16) = rw[((k * 2 + pr) * HOT_L2 + part * 8) * 2 ..][0..16].*;
            acc += madd16(wv, xb);
        }
    }
    return acc;
}

/// Load two adjacent u8 activations `[x[off], x[off+1]]` and broadcast them as
/// 8 pairs of i16 `[a, b, a, b, ...]` for `vpmaddwd`. Uses 2 vector ops
/// (`vpbroadcastw` + `vpmovzxbw`) on AVX2 — zero scalar byte shifts and zero
/// GPR->XMM cross-domain latency. 100% bit-exact.
inline fn loadPairBroadcast16(x: [*]const u8, off: usize) @Vector(16, i16) {
    if (comptime has_avx2 and builtin.zig_backend == .stage2_llvm) {
        const b16 = asm ("vpbroadcastw (%[xp], %[o], 1), %[tmp]"
            : [tmp] "=x" (-> @Vector(16, u8)),
            : [xp] "r" (x),
              [o] "r" (off),
        );
        return asm ("vpmovzxbw %[tmp], %[out]"
            : [out] "=v" (-> @Vector(16, i16)),
            : [tmp] "x" (b16),
        );
    }
    const pair: u32 = @as(u32, x[off]) | (@as(u32, x[off + 1]) << 16);
    return @bitCast(@as(@Vector(8, u32), @splat(pair)));
}

inline fn l1ResidualRowsDualN(comptime l1n: usize, info: *const DualL1Residual, rw: [*]const i16, x: *const [MAX_HIDDEN]u8, comptime part: usize) @Vector(8, i32) {
    var acc: @Vector(8, i32) = @splat(0);
    for (0..info.count) |k| {
        inline for (0..2) |pr| {
            const off: usize = info.off[2 * k + pr];
            const xb = loadPairBroadcast16(x, off);
            const wv: @Vector(16, i16) = rw[((k * 2 + pr) * l1n + part * 8) * 2 ..][0..16].*;
            acc += madd16(wv, xb);
        }
    }
    return acc;
}

/// Minimal split-half single-pair residual accumulation for Dual16 (`rows == 8`):
/// all active residual pairs live in Section 1 (`n_both == 0`, `n_p1 == 0`),
/// 2-way unrolled with `vpbroadcastw + vpmovzxbw`.
inline fn l1ResidualRowsDual16Half0(info: *const DualL1Residual, rw: [*]const i16, x: *const [MAX_HIDDEN]u8) @Vector(8, i32) {
    var a0: @Vector(8, i32) = @splat(0);
    var a1: @Vector(8, i32) = @splat(0);
    const n: usize = info.n_p0;
    var k: usize = 0;
    var w = rw;
    while (k + 2 <= n) : (k += 2) {
        const xb0 = loadPairBroadcast16(x, info.off[k]);
        const xb1 = loadPairBroadcast16(x, info.off[k + 1]);
        a0 +%= madd16Mem(w, 0, xb0);
        a1 +%= madd16Mem(w, 32, xb1);
        w += 32;
    }
    if (k < n) {
        const xb = loadPairBroadcast16(x, info.off[k]);
        a0 +%= madd16Mem(w, 0, xb);
    }
    return a0 +% a1;
}

/// Minimal split-half single-pair residual accumulation for Dual16 (`rows > 8`):
/// runs three tight contiguous sections (`both` -> 2 `vpmaddwd`, `p0_only` -> 1
/// `vpmaddwd`, `p1_only` -> 1 `vpmaddwd`) with `vpbroadcastw + vpmovzxbw` and
/// 2-way unrolled accumulators (cutting residual `vpmaddwd` ops by 3.1-4.0x
/// across all buckets vs 4-byte all-row extraction). 100% bit-exact.
inline fn l1ResidualRowsDual16(info: *const DualL1Residual, rw: [*]const i16, x: *const [MAX_HIDDEN]u8, d0: *@Vector(8, i32), d1: *@Vector(8, i32)) void {
    var a0: @Vector(8, i32) = @splat(0);
    var a1: @Vector(8, i32) = @splat(0);
    var w = rw;
    const nb: usize = info.n_both;
    const np0: usize = info.n_p0;
    const np1: usize = info.n_p1;
    for (0..nb) |k| {
        const xb = loadPairBroadcast16(x, info.off[k]);
        a0 +%= madd16Mem(w, 0, xb);
        a1 +%= madd16Mem(w, 32, xb);
        w += 32;
    }
    const p0_off = info.off[nb..];
    var a0_b: @Vector(8, i32) = @splat(0);
    var k0: usize = 0;
    while (k0 + 2 <= np0) : (k0 += 2) {
        const xb0 = loadPairBroadcast16(x, p0_off[k0]);
        const xb1 = loadPairBroadcast16(x, p0_off[k0 + 1]);
        a0 +%= madd16Mem(w, 0, xb0);
        a0_b +%= madd16Mem(w, 32, xb1);
        w += 32;
    }
    if (k0 < np0) {
        const xb = loadPairBroadcast16(x, p0_off[k0]);
        a0 +%= madd16Mem(w, 0, xb);
        w += 16;
    }
    const p1_off = info.off[nb + np0 ..];
    var a1_b: @Vector(8, i32) = @splat(0);
    var k1: usize = 0;
    while (k1 + 2 <= np1) : (k1 += 2) {
        const xb0 = loadPairBroadcast16(x, p1_off[k1]);
        const xb1 = loadPairBroadcast16(x, p1_off[k1 + 1]);
        a1 +%= madd16Mem(w, 0, xb0);
        a1_b +%= madd16Mem(w, 32, xb1);
        w += 32;
    }
    if (k1 < np1) {
        const xb = loadPairBroadcast16(x, p1_off[k1]);
        a1 +%= madd16Mem(w, 0, xb);
    }
    d0.* +%= a0 +% a0_b;
    d1.* +%= a1 +% a1_b;
}

/// Out-of-line cold Dual16 residual helpers: after load-time FT column-pair
/// permutation, `info.count == 0` on 7/8 buckets (and <=1 on the remaining one),
/// so keeping residual loops out-of-line saves ~1.7 KB of L1I across the 3 hot
/// `FusedAvx2Dual16V3Entry` instantiations with zero hot call overhead.
noinline fn applyDual16ResidualsHalf0Cold(
    info: *const DualL1Residual,
    rw: [*]const i16,
    x: *const [MAX_HIDDEN]u8,
) callconv(kernel_cc) @Vector(8, i32) {
    @branchHint(.cold);
    return l1ResidualRowsDual16Half0(info, rw, x);
}

noinline fn applyDual16ResidualsCold(
    info: *const DualL1Residual,
    rw: [*]const i16,
    x: *const [MAX_HIDDEN]u8,
) callconv(kernel_cc) @Vector(16, i32) {
    @branchHint(.cold);
    var r0: @Vector(8, i32) = @splat(0);
    var r1: @Vector(8, i32) = @splat(0);
    l1ResidualRowsDual16(info, rw, x, &r0, &r1);
    return std.simd.join(r0, r1);
}

/// The fused AVX2 evaluation (activation + l1 + l2 + l3 + output) for the hot
/// shape on buckets whose fused copy is valid (ZQBA L1=16, ZQBB L1=8/16/32); null otherwise.
inline fn evalFusedAvx2(net: *const Net, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, piece_count: usize, psqt: i64, scale_percent: u16) ?i32 {
    if (comptime !L1_FUSED_AVX2) return null;
    if (net.l1_fused.len == 0) return null;
    const bucket = net.bucketOf(piece_count);
    if (net.rounded_pairwise or net.threat_hidden < net.hidden) {
        if (!(net.dual_head and net.posskip_head and net.rounded_pairwise and net.l2_size == DUAL16_L1 and net.l3_size == DUAL_L2)) return null;
        const info = &net.l1_dual_residual[bucket];
        if (!info.ok) return null;
        if (net.l1_avxvnni) {
            return switch (info.rows) {
                inline 8, 12, 14 => |r| FusedAvxVnniDual16V3Entry(r).finish(net, bucket, us, them, psqt, scale_percent),
                else => FusedAvxVnniDual16V3Entry(DUAL16_L1).finish(net, bucket, us, them, psqt, scale_percent),
            };
        }
        return switch (info.rows) {
            inline 8, 12, 14 => |r| FusedAvx2Dual16V3Entry(r).finish(net, bucket, us, them, psqt, scale_percent),
            else => FusedAvx2Dual16V3Entry(DUAL16_L1).finish(net, bucket, us, them, psqt, scale_percent),
        };
    }
    if (net.dual_head) {
        const info = &net.l1_dual_residual[bucket];
        if (!info.ok) return null;
        if (net.l2_size == DUAL8_L1 and !net.bipolar_head and !net.posskip_head) {
            return finishFusedAvx2Dual8(net, bucket, us, them, psqt, scale_percent);
        }
        if (net.l2_size == DUAL16_L1) {
            if (net.l3_size == DUAL_L2) {
                if (net.l1_avxvnni) {
                    if (net.posskip_head) {
                        return switch (info.rows) {
                            inline 8, 12, 14 => |r| FusedAvxVnniDual16Entry(r, DUAL_L2, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                            else => FusedAvxVnniDual16Entry(DUAL16_L1, DUAL_L2, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                        };
                    }
                    if (net.bipolar_head) {
                        return switch (info.rows) {
                            inline 8, 12, 14 => |r| FusedAvxVnniDual16Entry(r, DUAL_L2, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                            else => FusedAvxVnniDual16Entry(DUAL16_L1, DUAL_L2, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                        };
                    }
                    return switch (info.rows) {
                        inline 8, 12, 14 => |r| FusedAvxVnniDual16Entry(r, DUAL_L2, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                        else => FusedAvxVnniDual16Entry(DUAL16_L1, DUAL_L2, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                    };
                }
                if (net.posskip_head) {
                    return switch (info.rows) {
                        inline 8, 12, 14 => |r| FusedAvx2Dual16Entry(r, DUAL_L2, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                        else => FusedAvx2Dual16Entry(DUAL16_L1, DUAL_L2, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                    };
                }
                if (net.bipolar_head) {
                    return switch (info.rows) {
                        inline 8, 12, 14 => |r| FusedAvx2Dual16Entry(r, DUAL_L2, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                        else => FusedAvx2Dual16Entry(DUAL16_L1, DUAL_L2, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                    };
                }
                return switch (info.rows) {
                    inline 8, 12, 14 => |r| FusedAvx2Dual16Entry(r, DUAL_L2, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                    else => FusedAvx2Dual16Entry(DUAL16_L1, DUAL_L2, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                };
            }
            if (net.l3_size == DUAL_L2_64) {
                if (net.l1_avxvnni) {
                    if (net.posskip_head) {
                        return switch (info.rows) {
                            inline 8, 12, 14 => |r| FusedAvxVnniDual16Entry(r, DUAL_L2_64, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                            else => FusedAvxVnniDual16Entry(DUAL16_L1, DUAL_L2_64, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                        };
                    }
                    if (net.bipolar_head) {
                        return switch (info.rows) {
                            inline 8, 12, 14 => |r| FusedAvxVnniDual16Entry(r, DUAL_L2_64, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                            else => FusedAvxVnniDual16Entry(DUAL16_L1, DUAL_L2_64, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                        };
                    }
                    return switch (info.rows) {
                        inline 8, 12, 14 => |r| FusedAvxVnniDual16Entry(r, DUAL_L2_64, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                        else => FusedAvxVnniDual16Entry(DUAL16_L1, DUAL_L2_64, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                    };
                }
                if (net.posskip_head) {
                    return switch (info.rows) {
                        inline 8, 12, 14 => |r| FusedAvx2Dual16Entry(r, DUAL_L2_64, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                        else => FusedAvx2Dual16Entry(DUAL16_L1, DUAL_L2_64, .posskip).finish(net, bucket, us, them, psqt, scale_percent),
                    };
                }
                if (net.bipolar_head) {
                    return switch (info.rows) {
                        inline 8, 12, 14 => |r| FusedAvx2Dual16Entry(r, DUAL_L2_64, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                        else => FusedAvx2Dual16Entry(DUAL16_L1, DUAL_L2_64, .bipolar).finish(net, bucket, us, them, psqt, scale_percent),
                    };
                }
                return switch (info.rows) {
                    inline 8, 12, 14 => |r| FusedAvx2Dual16Entry(r, DUAL_L2_64, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                    else => FusedAvx2Dual16Entry(DUAL16_L1, DUAL_L2_64, .sym).finish(net, bucket, us, them, psqt, scale_percent),
                };
            }
            return null;
        }
        if (net.bipolar_head or net.posskip_head) return null;
        return finishFusedAvx2Dual32(net, bucket, us, them, psqt, scale_percent);
    }
    const info = &net.l1_residual[bucket];
    if (!info.ok) return null;
    if (net.l1_avxvnni) {
        return switch (info.rows) {
            inline 4, 8, 12 => |r| FusedAvxVnniEntry(r).finish(net, bucket, us, them, psqt, scale_percent),
            else => FusedAvxVnniEntry(HOT_L2).finish(net, bucket, us, them, psqt, scale_percent),
        };
    }
    return switch (info.rows) {
        inline 4, 8, 12 => |r| FusedAvx2Entry(r).finish(net, bucket, us, them, psqt, scale_percent),
        else => FusedAvx2Entry(HOT_L2).finish(net, bucket, us, them, psqt, scale_percent),
    };
}

/// Out-of-line AVX-VNNI kernel_cc entry, kept separate from `FusedAvx2Entry` so
/// AVX2-only CPUs do not carry duplicate VNNI loops in L1I.
fn FusedAvxVnniEntry(comptime rows: usize) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            return finishFusedImpl(rows, true, true, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Out-of-line AVX2 residual entry for `rows <= 8` buckets with residual groups
/// (`info.count != 0`): keeps the 2 KB `x` stack buffer and store-x pass out of
/// the zero-residual `FusedAvx2Entry(4/8)` fast path.
fn FusedAvx2ResidualEntry(comptime rows: usize) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            return finishFusedImpl(rows, false, true, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Out-of-line AVX2 no-residual entry for `rows == 4` when `info.count == 0`
/// (bucket 7 in ZQBA has `res_count > 0`, so `FusedAvx2Entry(4)` keeps the
/// residual path inline while `FusedAvx2Entry(8)` keeps the zero-residual path
/// inline).
fn FusedAvx2NoResEntry(comptime rows: usize) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            return finishFusedImpl(rows, false, false, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Out-of-line AVX-VNNI Dual16 kernel_cc entry (hoisted out of AVX2 entry for L1I).
fn FusedAvxVnniDual16Entry(comptime rows: usize, comptime l2_w: usize, comptime mode: DualAct) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            return finishFusedDual16Impl(rows, l2_w, mode, true, true, false, false, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Out-of-line AVX-VNNI Dual16 V3 entry (ZQBC split-FT + rounded pairwise + PosSkip).
fn FusedAvxVnniDual16V3Entry(comptime rows: usize) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            if (comptime rows == 8) {
                if (net.l1_dual_residual[bucket].count != 0)
                    return finishFusedDual16Impl(8, DUAL_L2, .posskip, true, true, true, true, net, bucket, us, them, psqt, scale_percent);
                return finishFusedDual16Impl(8, DUAL_L2, .posskip, true, false, true, true, net, bucket, us, them, psqt, scale_percent);
            }
            return finishFusedDual16Impl(rows, DUAL_L2, .posskip, true, true, true, true, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Out-of-line AVX2 Dual16 residual entry for `rows == 8` with `info.count != 0`,
/// keeping the `x` stack buffer out of the zero-residual 8-row fast path.
fn FusedAvx2Dual16ResidualEntry(comptime l2_w: usize, comptime mode: DualAct) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            return finishFusedDual16Impl(8, l2_w, mode, false, true, false, false, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

fn FusedAvx2Dual16Entry(comptime rows: usize, comptime l2_w: usize, comptime mode: DualAct) type {
    return struct {
        fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            if (comptime rows == 8) {
                if (net.l1_dual_residual[bucket].count != 0)
                    return FusedAvx2Dual16ResidualEntry(l2_w, mode).finish(net, bucket, us, them, psqt, scale_percent);
                return finishFusedDual16Impl(rows, l2_w, mode, false, false, false, false, net, bucket, us, them, psqt, scale_percent);
            }
            return finishFusedDual16Impl(rows, l2_w, mode, false, true, false, false, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Out-of-line AVX2 Dual16 V3 entry (ZQBC split-FT + rounded pairwise + PosSkip,
/// supporting up to DUAL_RES_MAX=384 residual groups for QB=128 on non-VNNI CPUs).
fn FusedAvx2Dual16V3ResidualEntry() type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            return finishFusedDual16Impl(8, DUAL_L2, .posskip, false, true, true, true, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

fn FusedAvx2Dual16V3Entry(comptime rows: usize) type {
    return struct {
        noinline fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
            if (comptime rows == 8) {
                if (net.l1_dual_residual[bucket].count != 0)
                    return FusedAvx2Dual16V3ResidualEntry().finish(net, bucket, us, them, psqt, scale_percent);
                return finishFusedDual16Impl(8, DUAL_L2, .posskip, false, false, true, true, net, bucket, us, them, psqt, scale_percent);
            }
            return finishFusedDual16Impl(rows, DUAL_L2, .posskip, false, true, true, true, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// Adaptive-tier fused AVX2/AVX-VNNI dual-head finisher (L1=16 with per-bucket
/// `rows` in {8, 12, 16}, L2 in {32, 64}, <= 16 KB L1 + <= 8 KB L2 = strictly
/// L1D-resident). Uses zero-`vpermq` `act32Packed`; when `rows == 8` and
/// `!need_x` (`info.count == 0`), runs in ONE pass with zero `x[0..MAX_HIDDEN]`
/// stack buffer.
inline fn finishFusedDual16Impl(comptime rows: usize, comptime l2_w: usize, comptime mode: DualAct, comptime use_vnni: bool, comptime need_x: bool, comptime rounded: bool, comptime split_ft: bool, net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) i32 {
    @setEvalBranchQuota(100_000);
    comptime std.debug.assert(rows == 8 or rows == 12 or rows == 14 or rows == DUAL16_L1);
    comptime std.debug.assert(l2_w == DUAL_L2 or l2_w == DUAL_L2_64);
    const h = net.hidden;
    const ft_a = net.threat_hidden;
    const wb = net.l1_fused[bucket * DUAL16_L1 * h ..].ptr;
    const info = &net.l1_dual_residual[bucket];
    const l1b = &info.l1_bias_ord;
    const deq: @Vector(8, f32) = @splat(l1Dequant(net));
    var z1: [DUAL16_L1]f32 align(64) = [_]f32{0.0} ** DUAL16_L1;
    if (comptime rows == 8) {
        var d0: @Vector(8, i32) = undefined;
        if (comptime !need_x) {
            d0 = if (comptime use_vnni)
                l1FusedAvxVnniPass1Impl(8, false, rounded, split_ft, wb, us, them, ft_a, h, net.qa, {})
            else
                l1FusedAvx2Pass1Impl(8, false, rounded, split_ft, wb, us, them, ft_a, h, net.qa, {});
        } else {
            var x: [MAX_HIDDEN]u8 align(64) = undefined;
            d0 = if (comptime use_vnni)
                l1FusedAvxVnniPass1Impl(8, true, rounded, split_ft, wb, us, them, ft_a, h, net.qa, &x)
            else
                l1FusedAvx2Pass1Impl(8, true, rounded, split_ft, wb, us, them, ft_a, h, net.qa, &x);
            if (info.count != 0) {
                @branchHint(.cold);
                d0 +%= applyDual16ResidualsHalf0Cold(info, net.l1_res_w.ptr + info.res_off, &x);
            }
        }
        z1[0..8].* = @as(@Vector(8, f32), @floatFromInt(d0)) * deq + @as(@Vector(8, f32), l1b[0..8].*);
    } else {
        var x: [MAX_HIDDEN]u8 align(64) = undefined;
        const d0 = if (comptime use_vnni)
            l1FusedAvxVnniPass1Impl(8, true, rounded, split_ft, wb, us, them, ft_a, h, net.qa, &x)
        else
            l1FusedAvx2Pass1Impl(8, true, rounded, split_ft, wb, us, them, ft_a, h, net.qa, &x);
        var d0_acc = d0;
        var d1 = if (comptime use_vnni)
            l1DotsAvxVnniRows(rows - 8, wb + 8 * h, x[0..h])
        else
            l1DotsGroupRows(rows - 8, wb + 8 * h, x[0..h]);
        if (info.count != 0) {
            @branchHint(.cold);
            const res_both = applyDual16ResidualsCold(info, net.l1_res_w.ptr + info.res_off, &x);
            const r_arr: [16]i32 = res_both;
            d0_acc +%= r_arr[0..8].*;
            d1 +%= r_arr[8..16].*;
        }
        z1[0..8].* = @as(@Vector(8, f32), @floatFromInt(d0_acc)) * deq + @as(@Vector(8, f32), l1b[0..8].*);
        z1[8..16].* = @as(@Vector(8, f32), @floatFromInt(d1)) * deq + @as(@Vector(8, f32), l1b[8..16].*);
    }
    const l2_in = 2 * DUAL16_L1;
    const l3_in = if (mode == .posskip) l2_w + DUAL16_L1 else 2 * l2_w + DUAL16_L1;
    const l2wt_ord: ?*const [2 * DUAL16_L1 * l2_w]f32 = if (net.l2_weights_ord.len != 0)
        net.l2_weights_ord[bucket * l2_w * l2_in ..][0 .. l2_in * l2_w]
    else
        null;
    const z3 = dualTail16Z3(l2_w, rows, mode, &z1, net.l2_weights_t[bucket * l2_w * l2_in ..][0 .. l2_in * l2_w], l2wt_ord, net.l2_bias[bucket * l2_w ..][0..l2_w], net.l3_weights[bucket * l3_in ..][0..l3_in], net.l3_bias[bucket], info);
    return combineOutput(net, z3, psqt, scale_percent);
}

/// Single-pass fused AVX2 dual-head finisher (L1=8, L2=32, 10 KB total weights):
/// zero second pass, zero `vpermq` via `act32Packed`, and zero `x[0..1024]` stack
/// spill when `info.count == 0`.
fn finishFusedAvx2Dual8(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    @setEvalBranchQuota(100_000);
    const h = net.hidden;
    const wb = net.l1_fused[bucket * DUAL8_L1 * h ..].ptr;
    const l1b = net.l1_bias[bucket * DUAL8_L1 ..][0..DUAL8_L1];
    const info = &net.l1_dual_residual[bucket];
    const deq: @Vector(8, f32) = @splat(l1Dequant(net));
    var d: @Vector(8, i32) = undefined;
    if (info.count == 0) {
        d = if (net.l1_avxvnni)
            l1FusedAvxVnniPass1(8, false, wb, us, them, h / 2, net.qa, {})
        else
            l1FusedAvx2Pass1(8, false, wb, us, them, h / 2, net.qa, {});
    } else {
        var x: [MAX_HIDDEN]u8 align(64) = undefined;
        d = if (net.l1_avxvnni)
            l1FusedAvxVnniPass1(8, true, wb, us, them, h / 2, net.qa, &x)
        else
            l1FusedAvx2Pass1(8, true, wb, us, them, h / 2, net.qa, &x);
        const rw = net.l1_res_w[bucket * DUAL_RES_MAX * 2 * DUAL8_L1 * 2 ..].ptr;
        d +%= l1ResidualRowsDualN(DUAL8_L1, info, rw, &x, 0);
    }
    const z1: [DUAL8_L1]f32 = @as(@Vector(8, f32), @floatFromInt(d)) * deq + @as(@Vector(8, f32), l1b.*);
    const l2_in = 2 * DUAL8_L1;
    const l3_in = 2 * DUAL_L2 + DUAL8_L1;
    const z3 = dualTail8Z3(&z1, net.l2_weights_t[bucket * DUAL_L2 * l2_in ..][0 .. l2_in * DUAL_L2], net.l2_bias[bucket * DUAL_L2 ..][0..DUAL_L2], net.l3_weights[bucket * l3_in ..][0..l3_in], net.l3_bias[bucket]);
    return combineOutput(net, z3, psqt, scale_percent);
}

fn finishFusedAvx2Dual32(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 {
    @setEvalBranchQuota(100_000);
    const h = net.hidden;
    const wb = net.l1_fused[bucket * DUAL_L1 * h ..].ptr;
    const l1b = net.l1_bias[bucket * DUAL_L1 ..][0..DUAL_L1];
    const info = &net.l1_dual_residual[bucket];
    const rw = net.l1_res_w[bucket * DUAL_RES_MAX * 2 * DUAL_L1 * 2 ..].ptr;
    const deq: @Vector(8, f32) = @splat(l1Dequant(net));
    var x: [MAX_HIDDEN]u8 align(64) = undefined;
    var d: [4]@Vector(8, i32) = undefined;
    if (net.l1_avxvnni) {
        d[0] = l1FusedAvxVnniPass1(8, true, wb, us, them, h / 2, net.qa, &x);
        for (1..4) |part| d[part] = l1DotsAvxVnniRows(8, wb + part * 8 * h, x[0..h]);
    } else {
        d[0] = l1FusedAvx2Pass1(8, true, wb, us, them, h / 2, net.qa, &x);
        for (1..4) |part| d[part] = l1DotsGroupRows(8, wb + part * 8 * h, x[0..h]);
    }
    if (info.count != 0) {
        inline for (0..4) |part| d[part] +%= l1ResidualRowsDualN(DUAL_L1, info, rw, &x, part);
    }
    var z1: [DUAL_L1]f32 align(64) = undefined;
    inline for (0..4) |part| {
        z1[part * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(d[part])) * deq + @as(@Vector(8, f32), l1b[part * 8 ..][0..8].*);
    }
    const l2_in = 2 * DUAL_L1;
    const l3_in = 2 * DUAL_L2 + DUAL_L1;
    const z3 = dualTailZ3(&z1, net.l2_weights_t[bucket * DUAL_L2 * l2_in ..][0 .. l2_in * DUAL_L2], net.l2_bias[bucket * DUAL_L2 ..][0..DUAL_L2], net.l3_weights[bucket * l3_in ..][0..l3_in], net.l3_bias[bucket]);
    return combineOutput(net, z3, psqt, scale_percent);
}

/// The out-of-line kernel_cc entry of finishFusedAvx2 for one row count
/// (kernel_cc functions cannot take comptime parameters).
fn FusedAvx2Entry(comptime rows: usize) type {
    return struct {
        fn finish(net: *const Net, bucket: usize, us: *const [MAX_HIDDEN]i16, them: *const [MAX_HIDDEN]i16, psqt: i64, scale_percent: u16) align(64) callconv(kernel_cc) i32 { // align(64): pins hot entry placement (layout stability, not call speed)
            if (comptime rows == 4) {
                if (net.l1_residual[bucket].count == 0)
                    return FusedAvx2NoResEntry(rows).finish(net, bucket, us, them, psqt, scale_percent);
                return finishFusedImpl(rows, false, true, net, bucket, us, them, psqt, scale_percent);
            }
            if (comptime rows == 8) {
                if (net.l1_residual[bucket].count != 0)
                    return FusedAvx2ResidualEntry(rows).finish(net, bucket, us, them, psqt, scale_percent);
                return finishFusedImpl(rows, false, false, net, bucket, us, them, psqt, scale_percent);
            }
            return finishFusedImpl(rows, false, true, net, bucket, us, them, psqt, scale_percent);
        }
    };
}

/// `vpermd`: lane j = v[idx[j] & 7].
inline fn permLanes8(v: @Vector(8, i32), idx: @Vector(8, i32)) @Vector(8, i32) {
    // AT&T: `vpermd src, idx, dst`.
    return asm ("vpermd %[v], %[idx], %[out]"
        : [out] "=v" (-> @Vector(8, i32)),
        : [v] "v" (v),
          [idx] "v" (idx),
    );
}

/// The fused copy's row-order dots (lo = slots 0-7, hi = slots 8-15) back in l1
/// row order: row j takes slot[j]. When `rows` <= 8, hi is all zero (slots 8-15
/// are all-zero rows) and is not read.
inline fn l1RowOrder(comptime rows: usize, lo: @Vector(8, i32), hi: @Vector(8, i32), slot: *const [HOT_L2]i32) [2]@Vector(8, i32) {
    const eight: @Vector(8, i32) = @splat(8);
    const zero: @Vector(8, i32) = @splat(0);
    var out: [2]@Vector(8, i32) = undefined;
    inline for (0..2) |half| {
        const idx: @Vector(8, i32) = slot[half * 8 ..][0..8].*;
        const from_hi = if (rows <= 8) zero else permLanes8(hi, idx);
        out[half] = @select(i32, idx < eight, permLanes8(lo, idx), from_hi);
    }
    return out;
}

/// The fused AVX2/AVX-VNNI finisher for a bucket whose fused copy has `rows`
/// leading rows (L1Residual): the kernels multiply only those rows, every later
/// row's dot is exactly 0 (all-zero weights, residual pairs included), and the
/// dots return to l1 row order before the unchanged dequant/screlu/l2/l3 tail,
/// so every l1 dot, and hence the result, equals the 16-row computation.
inline fn finishFusedImpl(
    comptime rows: usize,
    comptime use_vnni: bool,
    comptime need_x: bool,
    net: *const Net,
    bucket: usize,
    us: *const [MAX_HIDDEN]i16,
    them: *const [MAX_HIDDEN]i16,
    psqt: i64,
    scale_percent: u16,
) i32 {
    comptime std.debug.assert(rows == 4 or rows == 8 or rows == 12 or rows == HOT_L2);
    const first = if (rows == 4) 4 else 8;
    const h = net.hidden;
    const wb = net.l1_fused[bucket * HOT_L2 * h ..].ptr;
    const l1b = net.l1_bias[bucket * HOT_L2 ..][0..HOT_L2];
    const info = &net.l1_residual[bucket];
    const rw = net.l1_res_w[bucket * L1_RES_MAX * 2 * HOT_L2 * 2 ..].ptr;
    const l1_dequant = l1Dequant(net);
    var lo: @Vector(8, i32) = undefined;
    var hi: @Vector(8, i32) = @splat(0);
    if (comptime !need_x) {
        // rows <= 8 and info.count == 0: no stack `x` buffer, no residual pass.
        lo = l1FusedAvx2Pass1(first, false, wb, us, them, h / 2, net.qa, {});
    } else if (comptime use_vnni) {
        if (rows <= 8 and info.count == 0) {
            lo = l1FusedAvxVnniPass1(first, false, wb, us, them, h / 2, net.qa, {});
        } else {
            var x: [MAX_HIDDEN]u8 align(64) = undefined;
            lo = l1FusedAvxVnniPass1(first, true, wb, us, them, h / 2, net.qa, &x) +% l1ResidualRows(info, rw, &x, 0);
            if (rows > 8) hi = l1DotsAvxVnniRows(rows - 8, wb + 8 * h, x[0..h]) +% l1ResidualRows(info, rw, &x, 1);
        }
    } else {
        var x: [MAX_HIDDEN]u8 align(64) = undefined;
        lo = l1FusedAvx2Pass1(first, true, wb, us, them, h / 2, net.qa, &x) +% l1ResidualRows(info, rw, &x, 0);
        if (rows > 8) hi = l1DotsGroupRows(rows - 8, wb + 8 * h, x[0..h]) +% l1ResidualRows(info, rw, &x, 1);
    }
    if (rows < HOT_L2) {
        const ordered = l1RowOrder(rows, lo, hi, &info.slot);
        lo = ordered[0];
        hi = ordered[1];
    }
    const hv: @Vector(HOT_L2, f32) = @shuffle(f32, screluRows(8, lo, l1b[0..8].*, l1_dequant), screluRows(8, hi, l1b[8..16].*, l1_dequant), laneMask(16, struct {
        fn f(j: usize) i32 {
            return if (j < 8) @intCast(j) else ~@as(i32, @intCast(j - 8));
        }
    }.f));
    const z3 = hotTailZ3(hv, net.l2_weights_t[bucket * HOT_L3 * HOT_L2 ..][0 .. HOT_L2 * HOT_L3], net.l2_bias[bucket * HOT_L3 ..][0..HOT_L3], net.l3_weights[bucket * HOT_L3 ..][0..HOT_L3], net.l3_bias[bucket]);
    return combineOutput(net, z3, psqt, scale_percent);
}

/// Shuffle mask helper: `n` lanes of a @shuffle mask from a comptime function.
fn laneMask(comptime n: usize, comptime f: fn (usize) i32) [n]i32 {
    var m: [n]i32 = undefined;
    for (&m, 0..) |*v, j| v.* = f(j);
    return m;
}

/// 16 row accumulators (16 i32 lanes each) -> lane k = total of row k.
/// Level 1 folds 128-bit quarters (q0+q2, q1+q3) of each row pair into one
/// vector (row 2j in lanes 0-7, 2j+1 in 8-15); level 2 folds quarter pairs
/// across two such vectors (4 rows x 4 lanes); levels 3 and 4 fold 64-bit then
/// 32-bit pairs inside each quarter, leaving row k+4j in lane 4k+j; one
/// permutation restores row order.
inline fn reduceRows16(a: [16]@Vector(16, i32)) @Vector(16, i32) {
    const V = @Vector(16, i32);
    const m1lo = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            return if (j < 8) @intCast(j) else ~@as(i32, @intCast(j - 8));
        }
    }.f);
    const m1hi = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            return if (j < 8) @intCast(j + 8) else ~@as(i32, @intCast(j));
        }
    }.f);
    var t: [8]V = undefined;
    inline for (0..8) |j| t[j] = @shuffle(i32, a[2 * j], a[2 * j + 1], m1lo) +% @shuffle(i32, a[2 * j], a[2 * j + 1], m1hi);
    // Quarter q of the result takes quarter src_q of (q < 2 ? first : second).
    const m2lo = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            const q = j / 4;
            const src: i32 = @intCast((q % 2) * 8 + j % 4); // quarters 0 and 2
            return if (q < 2) src else ~src;
        }
    }.f);
    const m2hi = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            const q = j / 4;
            const src: i32 = @intCast((q % 2) * 8 + 4 + j % 4); // quarters 1 and 3
            return if (q < 2) src else ~src;
        }
    }.f);
    var u: [4]V = undefined;
    inline for (0..4) |m| u[m] = @shuffle(i32, t[2 * m], t[2 * m + 1], m2lo) +% @shuffle(i32, t[2 * m], t[2 * m + 1], m2hi);
    // Inside each quarter: [a0 a1 b0 b1] + [a2 a3 b2 b3].
    const m3lo = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            const base: i32 = @intCast(j - j % 4);
            const e: i32 = @intCast(j % 2);
            return if (j % 4 < 2) base + e else ~(base + e);
        }
    }.f);
    const m3hi = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            const base: i32 = @intCast(j - j % 4);
            const e: i32 = @intCast(2 + j % 2);
            return if (j % 4 < 2) base + e else ~(base + e);
        }
    }.f);
    var v: [2]V = undefined;
    inline for (0..2) |n| v[n] = @shuffle(i32, u[2 * n], u[2 * n + 1], m3lo) +% @shuffle(i32, u[2 * n], u[2 * n + 1], m3hi);
    // Inside each quarter: [a0 a2 b0 b2] + [a1 a3 b1 b3].
    const m4lo = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            const base: i32 = @intCast(j - j % 4);
            const e: i32 = @intCast(2 * (j % 2));
            return if (j % 4 < 2) base + e else ~(base + e);
        }
    }.f);
    const m4hi = comptime laneMask(16, struct {
        fn f(j: usize) i32 {
            const base: i32 = @intCast(j - j % 4);
            const e: i32 = @intCast(2 * (j % 2) + 1);
            return if (j % 4 < 2) base + e else ~(base + e);
        }
    }.f);
    const s = @shuffle(i32, v[0], v[1], m4lo) +% @shuffle(i32, v[0], v[1], m4hi);
    // Row n sits in lane 4*(n%4) + n/4.
    const order = comptime laneMask(16, struct {
        fn f(n: usize) i32 {
            return @intCast(4 * (n % 4) + n / 4);
        }
    }.f);
    return @shuffle(i32, s, undefined, order);
}

/// reduceRows16 for R <= 16 row accumulators: lane k < R = total of row k,
/// lanes >= R = 0 (missing rows reduce as zero accumulators).
inline fn reduceRowsUpTo16(comptime R: usize, a: [R]@Vector(16, i32)) @Vector(16, i32) {
    comptime std.debug.assert(R >= 1 and R <= 16);
    if (R == 16) return reduceRows16(a);
    var full: [16]@Vector(16, i32) = @splat(@splat(0));
    inline for (0..R) |r| full[r] = a[r];
    return reduceRows16(full);
}

/// 8 row accumulators (8 i32 lanes each) -> lane k = total of row k:
/// 64-bit then 32-bit pair folds inside each 128-bit half, then the two halves.
inline fn reduceRows8(a: [8]@Vector(8, i32)) @Vector(8, i32) {
    const V = @Vector(8, i32);
    // [a0 a1 b0 b1 | a4 a5 b4 b5] + [a2 a3 b2 b3 | a6 a7 b6 b7]
    const m1lo = [8]i32{ 0, 1, ~@as(i32, 0), ~@as(i32, 1), 4, 5, ~@as(i32, 4), ~@as(i32, 5) };
    const m1hi = [8]i32{ 2, 3, ~@as(i32, 2), ~@as(i32, 3), 6, 7, ~@as(i32, 6), ~@as(i32, 7) };
    var t: [4]V = undefined;
    inline for (0..4) |j| t[j] = @shuffle(i32, a[2 * j], a[2 * j + 1], m1lo) +% @shuffle(i32, a[2 * j], a[2 * j + 1], m1hi);
    // [a0 a2 b0 b2 | ...] + [a1 a3 b1 b3 | ...] -> rows (4 per half-vector)
    const m2lo = [8]i32{ 0, 2, ~@as(i32, 0), ~@as(i32, 2), 4, 6, ~@as(i32, 4), ~@as(i32, 6) };
    const m2hi = [8]i32{ 1, 3, ~@as(i32, 1), ~@as(i32, 3), 5, 7, ~@as(i32, 5), ~@as(i32, 7) };
    var u: [2]V = undefined;
    inline for (0..2) |m| u[m] = @shuffle(i32, t[2 * m], t[2 * m + 1], m2lo) +% @shuffle(i32, t[2 * m], t[2 * m + 1], m2hi);
    // Low halves + high halves: rows 0-3 then 4-7.
    const m3lo = [8]i32{ 0, 1, 2, 3, ~@as(i32, 0), ~@as(i32, 1), ~@as(i32, 2), ~@as(i32, 3) };
    const m3hi = [8]i32{ 4, 5, 6, 7, ~@as(i32, 4), ~@as(i32, 5), ~@as(i32, 6), ~@as(i32, 7) };
    return @shuffle(i32, u[0], u[1], m3lo) +% @shuffle(i32, u[0], u[1], m3hi);
}

/// reduceRows8 for R <= 8 row accumulators: lane k < R = total of row k, lanes
/// >= R = 0 (the missing rows reduce as zero accumulators).
inline fn reduceRowsUpTo8(comptime R: usize, a: [R]@Vector(8, i32)) @Vector(8, i32) {
    comptime std.debug.assert(R >= 1 and R <= 8);
    if (R == 8) return reduceRows8(a);
    var full: [8]@Vector(8, i32) = @splat(@splat(0));
    inline for (0..R) |r| full[r] = a[r];
    return reduceRows8(full);
}

const L1BlockKind = enum { vnni16, group8 };

/// l1 over whole blocked groups: dots -> dequant + bias -> screlu, vectorized
/// over the group's rows. Per lane these are exactly l1ForwardPairs' scalar
/// f32 ops (int->f32 convert, *l1_dequant, +bias, clamp to [0,1], square),
/// elementwise with no contraction, so every hl2 value is bit-identical.
inline fn l1ForwardBlocked(comptime kind: L1BlockKind, wb: []const i8, l1b: []const f32, x: []const u8, hl2: []f32, l1_dequant: f32) void {
    const R = switch (kind) {
        .vnni16 => 16,
        .group8 => 8,
    };
    const h = x.len;
    const deq: @Vector(R, f32) = @splat(l1_dequant);
    const zero: @Vector(R, f32) = @splat(0.0);
    const one: @Vector(R, f32) = @splat(1.0);
    var k: usize = 0;
    while (k < hl2.len) : (k += R) {
        const dots = switch (kind) {
            .vnni16 => l1DotsVnni16(wb[k * h ..].ptr, x),
            .group8 => l1DotsGroup8(wb[k * h ..].ptr, x),
        };
        const bias: @Vector(R, f32) = l1b[k..][0..R].*;
        const z = @as(@Vector(R, f32), @floatFromInt(dots)) * deq + bias;
        const c = std.math.clamp(z, zero, one);
        hl2[k..][0..R].* = c * c;
    }
}

inline fn dotI8U8x4(w0: []const i8, w1: []const i8, w2: []const i8, w3: []const i8, x: []const u8, out: *[4]i32) void {
    const n = x.len;
    var i: usize = 0;
    if (comptime has_avx512vnni and builtin.zig_backend == .stage2_llvm) {
        var a0: @Vector(16, i32) = @splat(0);
        var a1: @Vector(16, i32) = @splat(0);
        var a2: @Vector(16, i32) = @splat(0);
        var a3: @Vector(16, i32) = @splat(0);
        while (i + 64 <= n) : (i += 64) {
            const xv: @Vector(64, u8) = x[i..][0..64].*;
            const w0v: @Vector(64, i8) = w0[i..][0..64].*;
            const w1v: @Vector(64, i8) = w1[i..][0..64].*;
            const w2v: @Vector(64, i8) = w2[i..][0..64].*;
            const w3v: @Vector(64, i8) = w3[i..][0..64].*;
            a0 = asm ("vpdpbusd %[w], %[x], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [w] "v" (w0v),
                  [x] "v" (xv),
                  [accin] "0" (a0),
            );
            a1 = asm ("vpdpbusd %[w], %[x], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [w] "v" (w1v),
                  [x] "v" (xv),
                  [accin] "0" (a1),
            );
            a2 = asm ("vpdpbusd %[w], %[x], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [w] "v" (w2v),
                  [x] "v" (xv),
                  [accin] "0" (a2),
            );
            a3 = asm ("vpdpbusd %[w], %[x], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [w] "v" (w3v),
                  [x] "v" (xv),
                  [accin] "0" (a3),
            );
        }
        out[0] = @reduce(.Add, a0);
        out[1] = @reduce(.Add, a1);
        out[2] = @reduce(.Add, a2);
        out[3] = @reduce(.Add, a3);
    } else if (comptime has_avx2 and builtin.zig_backend == .stage2_llvm) {
        // AVX2 (no vpdpbusd): widen x/w chunks to i16 lanes (vpmovzxbw/vpmovsxbw)
        // and vpmaddwd 16 pairs -> 8 i32 per instruction, one shared widened x per
        // 4 weight rows. Exact: every pair sum fits i32 (see madd16) and the i32
        // lane accumulators stay <= (n/16)*64770 < 2^23 for any legal net width,
        // so the reassociated sum == the scalar/VNNI sum bit-for-bit.
        var a0: @Vector(8, i32) = @splat(0);
        var a1: @Vector(8, i32) = @splat(0);
        var a2: @Vector(8, i32) = @splat(0);
        var a3: @Vector(8, i32) = @splat(0);
        while (i + 32 <= n) : (i += 32) {
            const x0: @Vector(16, i16) = @as(@Vector(16, u8), x[i..][0..16].*);
            const x1: @Vector(16, i16) = @as(@Vector(16, u8), x[i + 16 ..][0..16].*);
            a0 += madd16(@as(@Vector(16, i8), w0[i..][0..16].*), x0);
            a0 += madd16(@as(@Vector(16, i8), w0[i + 16 ..][0..16].*), x1);
            a1 += madd16(@as(@Vector(16, i8), w1[i..][0..16].*), x0);
            a1 += madd16(@as(@Vector(16, i8), w1[i + 16 ..][0..16].*), x1);
            a2 += madd16(@as(@Vector(16, i8), w2[i..][0..16].*), x0);
            a2 += madd16(@as(@Vector(16, i8), w2[i + 16 ..][0..16].*), x1);
            a3 += madd16(@as(@Vector(16, i8), w3[i..][0..16].*), x0);
            a3 += madd16(@as(@Vector(16, i8), w3[i + 16 ..][0..16].*), x1);
        }
        out[0] = @reduce(.Add, a0);
        out[1] = @reduce(.Add, a1);
        out[2] = @reduce(.Add, a2);
        out[3] = @reduce(.Add, a3);
    } else {
        out.* = .{ 0, 0, 0, 0 };
    }
    while (i < n) : (i += 1) {
        const xi: i32 = x[i];
        out[0] += @as(i32, w0[i]) * xi;
        out[1] += @as(i32, w1[i]) * xi;
        out[2] += @as(i32, w2[i]) * xi;
        out[3] += @as(i32, w3[i]) * xi;
    }
}

inline fn dotI8U8(w: []const i8, x: []const u8) i32 {
    const n = w.len;
    var i: usize = 0;
    var s: i32 = 0;
    // The vector asm constraint only compiles under the LLVM backend (Release);
    // the self-hosted backend (Debug/test) takes the scalar fallback — correctness
    // is identical, only speed differs, which is irrelevant for tests.
    if (comptime has_avx512vnni and builtin.zig_backend == .stage2_llvm) {
        var acc: @Vector(16, i32) = @splat(0);
        while (i + 64 <= n) : (i += 64) {
            const wv: @Vector(64, i8) = w[i..][0..64].*;
            const xv: @Vector(64, u8) = x[i..][0..64].*;
            // AT&T order: `vpdpbusd src2(i8), src1(u8), dst`; dst += src1(u8)·src2(i8).
            acc = asm ("vpdpbusd %[w], %[x], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [w] "v" (wv),
                  [x] "v" (xv),
                  [accin] "0" (acc),
            );
        }
        s = @reduce(.Add, acc);
    } else if (comptime has_avx2 and builtin.zig_backend == .stage2_llvm) {
        // Single-row AVX2 twin of the dotI8U8x4 kernel (see there for exactness).
        var acc: @Vector(8, i32) = @splat(0);
        while (i + 32 <= n) : (i += 32) {
            const x0: @Vector(16, i16) = @as(@Vector(16, u8), x[i..][0..16].*);
            const x1: @Vector(16, i16) = @as(@Vector(16, u8), x[i + 16 ..][0..16].*);
            acc += madd16(@as(@Vector(16, i8), w[i..][0..16].*), x0);
            acc += madd16(@as(@Vector(16, i8), w[i + 16 ..][0..16].*), x1);
        }
        s = @reduce(.Add, acc);
    }
    while (i < n) : (i += 1) s += @as(i32, w[i]) * @as(i32, x[i]);
    return s;
}

/// ZQB4 multi-layer forward pass from a maintained accumulator. The narrow
/// accumulator (integer, scale qa) feeds crelu+pairwise_mul (stm half then ntm
/// half) -> l1 -> screlu -> l2 -> screlu -> l3 -> scalar. crelu+pairwise is exact
/// integer; the layerstack runs in f32 (l1 dequantised i8/qb at load, l2/l3 f32).
/// Matches bullet `examples/progression/4_multi_layer.rs`.
fn evaluateAccMulti(net: *const Net, acc: *const Accumulator, stm: types.Color, piece_count: usize, scale_percent: u16) i32 {
    const h = net.hidden;
    const half = h / 2;
    const l2n = net.l2_size;
    const l3n = net.l3_size;
    const qa: i32 = net.qa;
    const qaf: f32 = @floatFromInt(qa);
    const us = if (stm == .white) &acc.white else &acc.black;
    const them = if (stm == .white) &acc.black else &acc.white;

    // Per-phase output bucket: each layer's weights/biases are bucket-major; offset
    // into the bucket's slice (bucket 0 for a single-bucket net -> identical play).
    const bucket = net.bucketIndex(piece_count);
    const l1w = net.l1_weights[bucket * l2n * h ..];
    const l1b = net.l1_bias[bucket * l2n ..];
    const l2w = net.l2_weights[bucket * l3n * l2n ..];
    const l2b = net.l2_bias[bucket * l3n ..];
    const l3w = net.l3_weights[bucket * l3n ..][0..l3n];
    const l3b = net.l3_bias[bucket];

    // crelu + pairwise_mul -> p_u8[0..h] (u8); concat(stm half, ntm half).
    var p_u8: [MAX_HIDDEN]u8 align(64) = undefined;
    fillPairwiseU8(p_u8[0..half], us[0..h], qa);
    fillPairwiseU8(p_u8[half..h], them[0..h], qa);

    // l1: p_u8(h) -> z1(l2_size) via i8*u8 dot; dequant z1 = dot*256/(qb*qa^2) + l1b
    // (the 256 folds the pairwise >>8 — see fillPairwiseU8); screlu -> hl2.
    const l1_dequant: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * qaf * qaf);
    var hl2: [MAX_L2]f32 align(64) = undefined;
    for (0..l2n) |k| {
        const dot = dotI8U8(l1w[k * h ..][0..h], p_u8[0..h]);
        hl2[k] = screluF(@as(f32, @floatFromInt(dot)) * l1_dequant + l1b[k]);
    }

    // l2: hl2(l2_size) -> z2(l3_size); screlu -> hl3
    var hl3: [MAX_L3]f32 align(64) = undefined;
    for (0..l3n) |k| {
        hl3[k] = screluF(l2b[k] + dotF(l2w[k * l2n ..][0..l2n], hl2[0..l2n]));
    }

    // l3: hl3(l3_size) -> scalar eval
    const z3: f32 = l3b + dotF(l3w, hl3[0..l3n]);

    var out: f32 = z3 * @as(f32, @floatFromInt(net.scale)); // eval (cp) = z3 * scale
    if (scale_percent != 100) out = out * @as(f32, @floatFromInt(scale_percent)) / 100.0;
    return @intFromFloat(@round(out));
}

fn readU32(bytes: []const u8, idx: *usize) u32 {
    const v = std.mem.readInt(u32, bytes[idx.*..][0..4], .little);
    idx.* += 4;
    return v;
}
fn readI32(bytes: []const u8, idx: *usize) i32 {
    const v = std.mem.readInt(i32, bytes[idx.*..][0..4], .little);
    idx.* += 4;
    return v;
}
fn readI16(bytes: []const u8, idx: *usize) i16 {
    const v = std.mem.readInt(i16, bytes[idx.*..][0..2], .little);
    idx.* += 2;
    return v;
}
fn readI8(bytes: []const u8, idx: *usize) i8 {
    const v: i8 = @bitCast(bytes[idx.*]);
    idx.* += 1;
    return v;
}
/// PSQT fixed-point precision (Q20) — see `Net.psqtw`.
const PSQT_Q: u6 = 20;

/// Quantize one raw f32 PSQT weight to Q20 at load time.
inline fn quantPsqt(x: f32) i32 {
    return @intFromFloat(@round(@as(f64, x) * @as(f64, @floatFromInt(@as(i64, 1) << PSQT_Q))));
}

inline fn quantPsqtI16(x: f32, q: u6) i16 {
    return @intFromFloat(@round(@as(f64, x) * @as(f64, @floatFromInt(@as(i64, 1) << q))));
}

inline fn quantPsqtI64(x: f32, q: u6) i64 {
    return @intFromFloat(@round(@as(f64, x) * @as(f64, @floatFromInt(@as(i64, 1) << q))));
}

fn readF32(bytes: []const u8, idx: *usize) f32 {
    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[idx.*..][0..4], .little));
    idx.* += 4;
    return v;
}

/// One serialized float the evaluation can use: NaN and infinity are file
/// corruption, not weights.
fn readFiniteF32(bytes: []const u8, idx: *usize) error{UnsupportedShape}!f32 {
    const v = readF32(bytes, idx);
    if (!std.math.isFinite(v)) return error.UnsupportedShape;
    return v;
}

/// Magnitudes below this in the layers after the first are read as zero.
pub const TAIL_FLUSH: f32 = 1e-20;

/// One float of the layers after the first (their biases and weights). A unit
/// that died in training leaves vanished values rather than zeros: the
/// shipped net holds 1,866 of them between 9e-41 and 2e-28 (98 denormal),
/// where its smallest working weight is 8e-4. They are below any effect on a
/// score, but they make the float tail compute with denormal operands and
/// results at every evaluation, which costs a microcode assist per operation
/// on processors that do not handle denormals in hardware. Read as exact
/// zeros they cost nothing anywhere; the evaluations are the same. `flushed`
/// counts the nonzero values read as zero (Net.tail_flushed).
fn readTailF32(bytes: []const u8, idx: *usize, flushed: *u32) error{UnsupportedShape}!f32 {
    const v = try readFiniteF32(bytes, idx);
    if (@abs(v) >= TAIL_FLUSH) return v;
    if (v != 0) flushed.* += 1;
    return 0;
}

/// One serialized PSQT float as Q20. 2048 * 2^20 is the first value past i32.
fn readPsqtQ20(bytes: []const u8, idx: *usize) error{UnsupportedShape}!i32 {
    const v = try readFiniteF32(bytes, idx);
    if (@abs(v) >= 2048.0) return error.UnsupportedShape;
    return quantPsqt(v);
}

/// Load-time ceiling on a net's score magnitude, so the conversions to i32 at
/// the end of evaluation cannot leave their range. Half of i32: the layerstack
/// and PSQT terms are bounded separately and then added.
const SCORE_TERM_LIMIT: f64 = @floatFromInt(@as(i64, 1) << 30);
/// NNUE Scale Percent goes to 400.
const MAX_SCALE_PERCENT_FACTOR: f64 = 4.0;
/// PSQT rows that can be active at once: 32 pieces plus every attacker-target
/// pair (each piece attacks at most 8 others), with room to spare.
const MAX_ACTIVE_PSQT_ROWS: f64 = 32 + 32 * 8 * 2;

/// The activations feeding l3 lie in [0, 1] (SCReLU) or [-1, 1] (ZQBB dual-act
/// + skip), so for each bucket |z3| <= |l3_bias| + sum|l3_weights|, and the
/// score is z3 * scale.
fn layerstackScoreFits(net: *const Net) bool {
    const scale: f64 = @floatFromInt(@abs(@as(i64, net.scale)));
    const l3_in: usize = if (net.posskip_head) net.l3_size + net.l2_size else if (net.dual_head) 2 * net.l3_size + net.l2_size else net.l3_size;
    for (0..net.buckets) |bucket| {
        var bound: f64 = @abs(@as(f64, net.l3_bias[bucket]));
        for (net.l3_weights[bucket * l3_in ..][0..l3_in]) |w| bound += @abs(@as(f64, w));
        if (!(bound * scale * MAX_SCALE_PERCENT_FACTOR < SCORE_TERM_LIMIT)) return false;
    }
    return true;
}

/// The integer readout of the single-layer families is
/// (dot / qa + bias) * scale / (qa * qb). Accumulators are clamped to [0, qa],
/// so |dot| <= 2h * qa^2 * max|output weight|.
fn readoutScoreFits(net: *const Net) bool {
    var largest_weight: f64 = 0;
    for (net.output_weights) |w| largest_weight = @max(largest_weight, @abs(@as(f64, @floatFromInt(w))));
    var largest_bias: f64 = 0;
    for (net.output_biases) |b| largest_bias = @max(largest_bias, @abs(@as(f64, @floatFromInt(b))));
    const qa: f64 = @floatFromInt(net.qa);
    const qb: f64 = @floatFromInt(net.qb);
    const scale: f64 = @floatFromInt(@abs(@as(i64, net.scale)));
    const width: f64 = @floatFromInt(2 * net.hidden);
    const bound = (width * qa * largest_weight + largest_bias) * scale / (qa * qb);
    return bound * MAX_SCALE_PERCENT_FACTOR < SCORE_TERM_LIMIT;
}

/// The PSQT term is (bias + sum of active rows) * scale / 2^Q.
fn psqtScoreFits(net: *const Net, rows: usize) bool {
    return psqtScoreFitsActive(net, rows, MAX_ACTIVE_PSQT_ROWS);
}

/// ZQBA: the pawn-pair rows that no legal pawn pair can activate (the 210
/// threat duplicates of PP1) must be zero in the i8 block and the PSQT column.
/// A non-zero dead row means the file was written with a different index
/// layout than the engine reads.
fn pawnDeadRowsZero(net: *const Net) bool {
    if (net.pawn_inputs == 0) return true;
    const h = net.hidden;
    const pb = net.psqt_buckets;
    const base = net.king_buckets * INPUTS + net.threat_inputs;
    for (0..net.pawn_inputs) |p| {
        if (pawnpairs_mod.LIVE[p]) continue;
        if (net.pawn_psqt_bucketed) {
            const hk_n = net.king_buckets * INPUTS;
            for (0..pb) |b| if (net.psqtw16[(hk_n + p) * pb + b] != 0) return false;
        } else if (net.threat_psqt_shared) {
            if (net.psqtw[net.threat_inputs + p] != 0) return false;
        } else if (net.psqtw16.len != 0) {
            for (0..pb) |b| if (net.psqtw16[(base + p) * pb + b] != 0) return false;
        } else {
            for (0..pb) |b| if (net.psqtw[(base + p) * pb + b] != 0) return false;
        }
        for (net.pawn_w8[p * h ..][0..h]) |w| if (w != 0) return false;
    }
    return true;
}

fn psqtScoreFitsActive(net: *const Net, rows: usize, active_rows: f64) bool {
    var largest_bias: u64 = 0;
    for (net.psqtb) |b| largest_bias = @max(largest_bias, @abs(b));
    const scale: f64 = @floatFromInt(@abs(@as(i64, net.scale)));
    if (net.pawn_psqt_bucketed) {
        var max_hp: u64 = 0;
        for (net.psqtw16[0 .. (net.king_buckets * INPUTS + net.pawn_inputs) * net.psqt_buckets]) |w| {
            max_hp = @max(max_hp, @abs(@as(i64, w)));
        }
        var max_th: u64 = 0;
        for (net.psqtw[0..net.threat_inputs]) |w| max_th = @max(max_th, @abs(@as(i64, w)));
        const unit_hp: f64 = @floatFromInt(@as(i64, 1) << net.psqt_q);
        const unit_th: f64 = @floatFromInt(@as(i64, 1) << PSQT_Q);
        const hp_active: f64 = 32.0 + @as(f64, @floatFromInt(pawnpairs_mod.MAX_ACTIVE));
        const bound = (@as(f64, @floatFromInt(max_hp)) * hp_active) / unit_hp +
            (@as(f64, @floatFromInt(max_th)) * MAX_ACTIVE_PSQT_ROWS + @as(f64, @floatFromInt(largest_bias))) / unit_th;
        return bound * scale * MAX_SCALE_PERCENT_FACTOR < SCORE_TERM_LIMIT;
    }
    if (net.threat_psqt_shared) {
        var max_h: u64 = 0;
        for (net.psqtw16[0 .. net.king_buckets * INPUTS * net.psqt_buckets]) |w| max_h = @max(max_h, @abs(@as(i64, w)));
        var max_tp: u64 = 0;
        for (net.psqtw[0 .. net.threat_inputs + net.pawn_inputs]) |w| max_tp = @max(max_tp, @abs(@as(i64, w)));
        const unit_h: f64 = @floatFromInt(@as(i64, 1) << net.psqt_q);
        const unit_tp: f64 = @floatFromInt(@as(i64, 1) << PSQT_Q);
        const bound = (@as(f64, @floatFromInt(max_h)) * 32.0) / unit_h +
            (@as(f64, @floatFromInt(max_tp)) * active_rows + @as(f64, @floatFromInt(largest_bias))) / unit_tp;
        return bound * scale * MAX_SCALE_PERCENT_FACTOR < SCORE_TERM_LIMIT;
    }
    var largest: u64 = 0;
    if (net.psqtw16.len != 0) {
        for (net.psqtw16[0..rows]) |w| largest = @max(largest, @abs(@as(i64, w)));
    } else {
        for (net.psqtw[0..rows]) |w| largest = @max(largest, @abs(@as(i64, w)));
    }
    const unit: f64 = @floatFromInt(@as(i64, 1) << net.psqt_q);
    const bound = (@as(f64, @floatFromInt(largest)) * active_rows + @as(f64, @floatFromInt(largest_bias))) / unit;
    return bound * scale * MAX_SCALE_PERCENT_FACTOR < SCORE_TERM_LIMIT;
}

test "nnue768 evaluates a material imbalance from the side to move" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const H: usize = 256;

    // Build a tiny synthetic net: validate the load round-trip + that evaluate
    // runs and is sign-correct on a constructed net.
    const net = try allocator.create(Net);
    net.feature_weights_i8 = &.{};
    net.halfka_row_stride = 0;
    net.halfka_out_packed = &.{};
    net.l1_byte_weights = &.{};
    net.l1_permutations = [_]pair_permutation.Permutation{.{}} ** MAX_BUCKETS;
    net.l1_blocked = &.{};
    net.l1_fused = &.{};
    net.l1_res_w = &.{};
    net.l2_weights_ord = &.{};
    net.l1_residual = [_]L1Residual{.{}} ** MAX_BUCKETS;
    net.l1_dual_residual = [_]DualL1Residual{.{}} ** MAX_BUCKETS;
    net.l1_avxvnni = false;
    net.eval_v3_fn = [_]?EvalV3Fn{null} ** MAX_BUCKETS;
    defer net.destroy(allocator);
    net.scale = 400;
    net.qa = 255;
    net.qb = 64;
    net.l1_dequant = computeL1Dequant(net.qa, net.qb);
    net.hidden = H;
    net.threat_hidden = H;
    net.buckets = 1;
    net.initBucketTable();
    net.king_buckets = 1;
    net.mirror = false;
    net.table = [_]u8{0} ** 64;
    // `allocator.create` applies NO field defaults — every field `destroy` or
    // `evaluate` inspects must be set explicitly or it reads undefined memory
    // (threats/full_threats/multilayer/threat_w8).
    net.threats = false;
    net.full_threats = false;
    net.multilayer = false;
    net.dual_head = false;
    net.bipolar_head = false;
    net.posskip_head = false;
    net.rounded_pairwise = false;
    net.psqtw = &.{};
    net.psqtw16 = &.{};
    net.psqtb = &.{};
    net.psqt_buckets = 1;
    net.psqt_q = PSQT_Q;
    net.threat_psqt_shared = false;
    net.pawn_psqt_bucketed = false;
    net.tail_flushed = 0;
    net.threat_w8 = &.{};
    net.pawn_inputs = 0;
    net.pawn_w8 = &.{};
    net.weight_methods = .{}; // plain heap allocs below
    net.shared_blob = null;
    net.feature_weights = try allocator.alignedAlloc(i16, .@"64", INPUTS * H);
    net.feature_bias = try allocator.alloc(i16, H);
    net.output_weights = try allocator.alignedAlloc(i16, .@"64", 2 * H);
    net.output_biases = try allocator.alloc(i16, 1);
    @memset(net.feature_weights, 0);
    @memset(net.feature_bias, 0);
    @memset(net.output_weights, 0);
    net.output_biases[0] = 0;

    // own queen (c=0, pt=4) on d1 (sq=3) from white's perspective: feat = 0 + 64*4 + 3 = 259.
    net.feature_weights[259 * H + 0] = 255; // pushes accumulator[0] to QA when that queen is present
    net.output_weights[0] = 64; // stm half, hidden 0

    const pos = try fen.parse("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"); // white (stm) has a queen on d1
    const score = evaluate(net, &pos, 100);
    try std.testing.expect(score > 0);

    const pos_b = try fen.parse("4k3/8/8/8/8/8/8/3QK3 b - - 0 1");
    const score_b = evaluate(net, &pos_b, 100);
    try std.testing.expect(score_b <= 0);
}

test "nnue768 load rejects bad magic and wrong shape" {
    const allocator = std.testing.allocator;
    var buf = [_]u8{0} ** 64;
    try std.testing.expectError(error.InvalidMagic, loadFromBytes(allocator, &buf));
    @memcpy(buf[0..4], MAGIC);
    std.mem.writeInt(u32, buf[4..8], 999, .little); // wrong inputs
    std.mem.writeInt(u32, buf[8..12], 256, .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &buf));
    // hidden over MAX_HIDDEN is rejected too
    std.mem.writeInt(u32, buf[4..8], INPUTS, .little);
    std.mem.writeInt(u32, buf[8..12], MAX_HIDDEN + 1, .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &buf));
}

test "nnue768 embedded default net loads and is materially aware" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    const start = try fen.startpos();
    const up_queen = try fen.parse("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    // At the default scale (backend.default_nnue_scale_percent = 54) the eval is
    // ~HCE centipawns: startpos near 0, a queen up is decisively positive.
    try std.testing.expect(@abs(evaluate(net, &start, 54)) < 120);
    try std.testing.expect(evaluate(net, &up_queen, 54) > 300);
}

test "tail floats below the flush threshold read as exact zero" {
    const values = [_]f32{ 5.34e-35, -1.6e-28, 9.3e-41, 8.5e-4, -0.105, 0.0, 1e-20 };
    const expect = [_]f32{ 0, 0, 0, 8.5e-4, -0.105, 0, 1e-20 };
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |v, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
    var idx: usize = 0;
    var flushed: u32 = 0;
    for (expect) |want| {
        const got = try readTailF32(&bytes, &idx, &flushed);
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
    // The three vanished values count; the stored zero does not.
    try std.testing.expectEqual(@as(u32, 3), flushed);
    const nan = [_]u8{ 0, 0, 0xc0, 0x7f };
    idx = 0;
    try std.testing.expectError(error.UnsupportedShape, readTailF32(&nan, &idx, &flushed));
}

test "the embedded net's layers after the first hold no vanished value" {
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    try std.testing.expect(net.multilayer);
    inline for (.{ "l1_bias", "l2_weights", "l2_weights_t", "l2_bias", "l3_weights", "l3_bias" }) |name| {
        for (@field(net, name)) |w| try std.testing.expect(w == 0 or @abs(w) >= TAIL_FLUSH);
    }
}

const TreeVerifier = struct {
    net: *const Net,
    finny: *FinnyTable,
    fn walk(self: TreeVerifier, pos: *position.Position, acc: *const Accumulator, depth: u8, ply: usize) !void {
        const legal = @import("../movegen/legal.zig");
        // The maintained accumulator (incremental + finny king-refresh, plus the
        // ZQB5 threat bitsets / PSQT scalars for threats nets) must evaluate
        // identically to a from-scratch full refresh.
        const refresh_eval = evaluate(self.net, pos, 100);
        const inc_eval = if (self.net.threats)
            evaluateThreatsIncremental(self.net, acc, pos, 100)
        else
            evaluateAcc(self.net, acc, pos.side_to_move, @popCount(pos.occupancy()), 100);
        try std.testing.expectEqual(refresh_eval, inc_eval);
        if (depth == 0) return;
        var moves = move_mod.MoveList.init();
        legal.generate(pos, &moves);
        for (moves.slice()) |mv| {
            var state: make_unmake.StateInfo = .{};
            _ = make_unmake.makeMove(pos, mv, &state);
            var child: Accumulator = undefined;
            var chg: [MAX_MOVE_CHANGES]Change = undefined;
            const nchg = decodeMoveChanges(mv, &state, &chg);
            if (self.net.threats and !self.net.full_threats) {
                const aux = self.finny.lean_aux.?;
                child.applyMoveWithLean(acc, self.net, mv, &state, pos, self.finny, &aux.accs[ply + 1], &aux.accs[ply], chg[0..nchg]);
            } else {
                child.applyMove(acc, self.net, mv, &state, pos, self.finny, chg[0..nchg]);
            }
            try self.walk(pos, &child, depth - 1, ply + 1);
            make_unmake.unmakeMove(pos, mv, &state);
        }
    }
};

test "nnue768 ZQB7 bucketed-psqt incremental matches refresh over a game tree" {
    // Synthetic ZQB7 (HalfKA-8 mirror, h=32, 8 output buckets, i8 threats, PER-BUCKET
    // seeded-style PSQT) with deterministic pseudo-random weights: any indexing or
    // per-bucket-scalar maintenance bug breaks incremental == refresh. This is the
    // pre-train correctness gate for the bucketed-PSQT machinery (the SF-style fix
    // for the w1024+b8 head-stall collapse).
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const H: u32 = 32;
    const B: u32 = 8;
    const KB: u32 = 8;
    const THREAT: u32 = threats_mod.NUM_THREAT_FEATURES;
    const HALFKA: u32 = INPUTS * KB;
    const FEATS: u32 = HALFKA + THREAT;
    const layout = [_]u8{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7 };
    const table = expandMirrorTable(layout);

    const i16_count: usize = HALFKA * H + H + B * 2 * H + B;
    const blob_len: usize = header5_bytes + i16_count * 2 + THREAT * H + (FEATS * B + B) * 4;
    const blob = try allocator.alloc(u8, blob_len);
    defer allocator.free(blob);

    var off: usize = 0;
    @memcpy(blob[0..4], MAGIC7);
    off = 4;
    for ([_]u32{ HALFKA, H, B, KB, 1, THREAT }) |v| {
        std.mem.writeInt(u32, blob[off..][0..4], v, .little);
        off += 4;
    }
    for ([_]i32{ 400, 255, 64 }) |v| {
        std.mem.writeInt(i32, blob[off..][0..4], v, .little);
        off += 4;
    }
    @memcpy(blob[off..][0..64], &table);
    off += 64;

    var rng: u32 = 0x9e3779b9;
    const next = struct {
        fn f(r: *u32) u32 {
            r.* = r.* *% 1664525 +% 1013904223;
            return r.* >> 8;
        }
    }.f;
    // feature rows + bias + readout: small i16s (accumulator stays far inside i16)
    for (0..i16_count) |_| {
        const v: i16 = @intCast(@as(i32, @intCast(next(&rng) % 81)) - 40);
        std.mem.writeInt(i16, blob[off..][0..2], v, .little);
        off += 2;
    }
    // threat rows: i8
    for (0..THREAT * H) |_| {
        blob[off] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(next(&rng) % 41)) - 20)));
        off += 1;
    }
    // psqtw (feature-major, B per feature) + psqtb: f32 in [-2, 2]
    for (0..FEATS * B + B) |_| {
        const v: f32 = (@as(f32, @floatFromInt(next(&rng) % 4001)) - 2000.0) / 1000.0;
        std.mem.writeInt(u32, blob[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    try std.testing.expectEqual(blob_len, off);

    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);
    try std.testing.expect(net.threats);
    try std.testing.expectEqual(@as(usize, B), net.psqt_buckets);
    try std.testing.expectEqual(@as(usize, THREAT * H), net.threat_w8.len);

    const finny = try allocator.create(FinnyTable);
    defer allocator.destroy(finny);
    const lean_aux = try allocator.create(LeanThreatAux);
    defer allocator.destroy(lean_aux);
    lean_aux.* = .{};
    finny.* = .{ .lean_aux = lean_aux };
    const cases = [_]struct { f: []const u8, d: u8 }{
        .{ .f = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", .d = 2 },
        .{ .f = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", .d = 2 }, // captures + castling (bucket crossings)
        .{ .f = "4k3/PPPPPPPP/8/8/8/8/pppppppp/4K3 w - - 0 1", .d = 2 }, // promotions
        .{ .f = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", .d = 2 }, // en passant
        .{ .f = "8/8/8/3k4/3K4/8/8/8 w - - 0 1", .d = 4 }, // king walk (finny + low-bucket psqt)
    };
    for (cases) |c| {
        var pos = try fen.parse(c.f);
        var root_acc: Accumulator = undefined;
        root_acc.refreshWithLean(net, &pos, &lean_aux.accs[0]);
        finny.reset();
        try (TreeVerifier{ .net = net, .finny = finny }).walk(&pos, &root_acc, c.d, 0);
    }
}

test "nnue768 ZQB8 layerstack incremental matches refresh over a game tree" {
    // Synthetic ZQB8 (HalfKA-8 mirror, h=32 EVEN for pairwise, i8 threats, single-head
    // PSQT, 8 MATERIAL-BUCKETED layerstacks l1 i8 16-wide -> l2 f32 8-wide -> l3) with
    // deterministic pseudo-random weights: exercises the ZQB8 loader, the bucket-sliced
    // crelu+pairwise finisher on both eval paths (incremental == refresh), and bucket
    // crossings (captures change piece count -> different stack).
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const H: u32 = 32;
    const L2S: u32 = 16;
    const L3S: u32 = 8;
    const B: u32 = 8; // material-bucketed stacks
    const KB: u32 = 8;
    const THREAT: u32 = threats_mod.NUM_THREAT_FEATURES;
    const HALFKA: u32 = INPUTS * KB;
    const FEATS: u32 = HALFKA + THREAT;
    const layout = [_]u8{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7 };
    const table = expandMirrorTable(layout);

    const i16_count: usize = HALFKA * H + H; // l0w + l0b only (readout is the layerstack)
    const layer_bytes: usize = B * (L2S * H) + B * (L2S + L3S * L2S + L3S + L3S + 1) * 4;
    const blob_len: usize = header8_bytes + i16_count * 2 + layer_bytes + THREAT * H + (FEATS + 1) * 4;
    const blob = try allocator.alloc(u8, blob_len);
    defer allocator.free(blob);

    var off: usize = 0;
    @memcpy(blob[0..4], MAGIC8);
    off = 4;
    for ([_]u32{ HALFKA, H, B, KB, 1, L2S, L3S, THREAT }) |v| {
        std.mem.writeInt(u32, blob[off..][0..4], v, .little);
        off += 4;
    }
    for ([_]i32{ 400, 255, 64 }) |v| {
        std.mem.writeInt(i32, blob[off..][0..4], v, .little);
        off += 4;
    }
    @memcpy(blob[off..][0..64], &table);
    off += 64;

    var rng: u32 = 0x2545f491;
    const next = struct {
        fn f(r: *u32) u32 {
            r.* = r.* *% 1664525 +% 1013904223;
            return r.* >> 8;
        }
    }.f;
    // l0w + l0b: small i16s (accumulator stays far inside i16)
    for (0..i16_count) |_| {
        const v: i16 = @intCast(@as(i32, @intCast(next(&rng) % 81)) - 40);
        std.mem.writeInt(i16, blob[off..][0..2], v, .little);
        off += 2;
    }
    // l1w: i8 (bucket-major)
    for (0..B * L2S * H) |_| {
        blob[off] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(next(&rng) % 41)) - 20)));
        off += 1;
    }
    // l1b, l2w, l2b, l3w, l3b: f32 in [-1, 1] (each bucket-major)
    for (0..B * (L2S + L3S * L2S + L3S + L3S + 1)) |_| {
        const v: f32 = (@as(f32, @floatFromInt(next(&rng) % 2001)) - 1000.0) / 1000.0;
        std.mem.writeInt(u32, blob[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    // threat rows: i8
    for (0..THREAT * H) |_| {
        blob[off] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(next(&rng) % 41)) - 20)));
        off += 1;
    }
    // psqtw + psqtb: f32 in [-2, 2]
    for (0..FEATS + 1) |_| {
        const v: f32 = (@as(f32, @floatFromInt(next(&rng) % 4001)) - 2000.0) / 1000.0;
        std.mem.writeInt(u32, blob[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    try std.testing.expectEqual(blob_len, off);

    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);
    try std.testing.expect(net.threats);
    try std.testing.expect(net.multilayer);
    try std.testing.expectEqual(@as(usize, L2S), net.l2_size);
    try std.testing.expectEqual(@as(usize, L3S), net.l3_size);
    try std.testing.expectEqual(@as(usize, THREAT * H), net.threat_w8.len);

    const finny = try allocator.create(FinnyTable);
    defer allocator.destroy(finny);
    const lean_aux = try allocator.create(LeanThreatAux);
    defer allocator.destroy(lean_aux);
    lean_aux.* = .{};
    finny.* = .{ .lean_aux = lean_aux };
    const cases = [_]struct { f: []const u8, d: u8 }{
        .{ .f = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", .d = 2 },
        .{ .f = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", .d = 2 }, // captures + castling
        .{ .f = "4k3/PPPPPPPP/8/8/8/8/pppppppp/4K3 w - - 0 1", .d = 2 }, // promotions
        .{ .f = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", .d = 2 }, // en passant
        .{ .f = "8/8/8/3k4/3K4/8/8/8 w - - 0 1", .d = 4 }, // king walk (finny crossings)
    };
    for (cases) |c| {
        var pos = try fen.parse(c.f);
        var root_acc: Accumulator = undefined;
        root_acc.refreshWithLean(net, &pos, &lean_aux.accs[0]);
        finny.reset();
        try (TreeVerifier{ .net = net, .finny = finny }).walk(&pos, &root_acc, c.d, 0);
    }
}

/// Colour-mirror a FEN: rank-flip the board, swap piece colours + castling case, flip
/// the side to move and the EP rank. The two perspectives then swap roles exactly
/// (own-frame ^56 anchoring), so evaluate(pos) == evaluate(colorMirror(pos)) must hold
/// bit-for-bit for ANY net in this module — the colour-symmetry gate for feature maps.
fn colorMirrorFen(f: []const u8, buf: []u8) []const u8 {
    const swapCase = struct {
        fn s(c: u8) u8 {
            if (c >= 'a' and c <= 'z') return c - 32;
            if (c >= 'A' and c <= 'Z') return c + 32;
            return c;
        }
    }.s;
    var it = std.mem.splitScalar(u8, f, ' ');
    const board = it.next().?;
    const stm = it.next().?;
    const castle = it.next().?;
    const ep = it.next().?;
    const rest = it.rest(); // halfmove/fullmove tail (eval-irrelevant, copied verbatim)
    var ranks: [8][]const u8 = undefined;
    var nr: usize = 0;
    var rit = std.mem.splitScalar(u8, board, '/');
    while (rit.next()) |r| : (nr += 1) ranks[nr] = r;
    var n: usize = 0;
    var i = nr;
    while (i > 0) {
        i -= 1;
        for (ranks[i]) |c| {
            buf[n] = swapCase(c);
            n += 1;
        }
        if (i != 0) {
            buf[n] = '/';
            n += 1;
        }
    }
    buf[n] = ' ';
    buf[n + 1] = if (stm[0] == 'w') 'b' else 'w';
    buf[n + 2] = ' ';
    n += 3;
    if (castle[0] == '-') {
        buf[n] = '-';
        n += 1;
    } else for ([_]u8{ 'K', 'Q', 'k', 'q' }) |want| { // canonical KQkq order after the case swap
        for (castle) |c| {
            if (swapCase(c) == want) {
                buf[n] = want;
                n += 1;
            }
        }
    }
    buf[n] = ' ';
    n += 1;
    if (ep[0] == '-') {
        buf[n] = '-';
        n += 1;
    } else {
        buf[n] = ep[0];
        buf[n + 1] = if (ep[1] == '3') '6' else '3';
        n += 2;
    }
    if (rest.len != 0) {
        buf[n] = ' ';
        n += 1;
        @memcpy(buf[n..][0..rest.len], rest);
        n += rest.len;
    }
    return buf[0..n];
}

/// Build the synthetic ZQB9 test net blob (HalfKA-8 mirror, h=32 EVEN for pairwise,
/// FULL 60,144-feature i8 threat block, single-head PSQT, 8 material-bucketed
/// layerstacks l1 i8 16-wide -> l2 f32 8-wide -> l3), deterministic pseudo-random
/// weights following the ZQB8 test pattern. Shared by the loader/refresh test here
/// and the Block B incremental tree tests in eval/backend.zig + search/engine.zig
/// (test support only — never a shipping code path). Caller frees the blob.
pub fn buildZqb9TestBlob(allocator: std.mem.Allocator) ![]u8 {
    const H: u32 = 32;
    const L2S: u32 = 16;
    const L3S: u32 = 8;
    const B: u32 = 8; // material-bucketed stacks
    const KB: u32 = 8;
    const THREAT: u32 = @intCast(MAX_FULL_THREAT_INPUTS); // 60144, the only legal value
    const HALFKA: u32 = INPUTS * KB;
    const FEATS: u32 = HALFKA + THREAT;
    const layout = [_]u8{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7 };
    const table = expandMirrorTable(layout);

    const i16_count: usize = HALFKA * H + H; // l0w + l0b only (readout is the layerstack)
    const layer_bytes: usize = B * (L2S * H) + B * (L2S + L3S * L2S + L3S + L3S + 1) * 4;
    const blob_len: usize = header9_bytes + i16_count * 2 + layer_bytes + THREAT * H + (FEATS + 1) * 4;
    const blob = try allocator.alloc(u8, blob_len);
    errdefer allocator.free(blob);

    var off: usize = 0;
    @memcpy(blob[0..4], MAGIC9);
    off = 4;
    for ([_]u32{ HALFKA, H, B, KB, 1, L2S, L3S, THREAT }) |v| {
        std.mem.writeInt(u32, blob[off..][0..4], v, .little);
        off += 4;
    }
    for ([_]i32{ 400, 255, 64 }) |v| {
        std.mem.writeInt(i32, blob[off..][0..4], v, .little);
        off += 4;
    }
    @memcpy(blob[off..][0..64], &table);
    off += 64;

    var rng: u32 = 0x00c0ffee;
    const next = struct {
        fn f(r: *u32) u32 {
            r.* = r.* *% 1664525 +% 1013904223;
            return r.* >> 8;
        }
    }.f;
    // l0w + l0b: small i16s (accumulator stays far inside i16 even with ~50 threat rows)
    for (0..i16_count) |_| {
        const v: i16 = @intCast(@as(i32, @intCast(next(&rng) % 81)) - 40);
        std.mem.writeInt(i16, blob[off..][0..2], v, .little);
        off += 2;
    }
    // l1w: i8 (bucket-major)
    for (0..B * L2S * H) |_| {
        blob[off] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(next(&rng) % 41)) - 20)));
        off += 1;
    }
    // l1b, l2w, l2b, l3w, l3b: f32 in [-1, 1] (each bucket-major)
    for (0..B * (L2S + L3S * L2S + L3S + L3S + 1)) |_| {
        const v: f32 = (@as(f32, @floatFromInt(next(&rng) % 2001)) - 1000.0) / 1000.0;
        std.mem.writeInt(u32, blob[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    // threat rows: i8
    for (0..THREAT * H) |_| {
        blob[off] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(next(&rng) % 41)) - 20)));
        off += 1;
    }
    // psqtw + psqtb: f32 in [-0.5, 0.5] — tighter than the ZQB8 test's [-2, 2] so the
    // stm PSQT sum (~80 HalfKA+threat features in dense positions) keeps |eval| well
    // inside the refresh test's 20000 sanity bound.
    for (0..FEATS + 1) |_| {
        const v: f32 = (@as(f32, @floatFromInt(next(&rng) % 1001)) - 500.0) / 1000.0;
        std.mem.writeInt(u32, blob[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    std.debug.assert(off == blob_len);
    return blob;
}

/// Test/tool helper: turn a ZQB9 blob into a ZQBA blob (magic, the two pawn
/// header fields after threat_inputs, the pawn block appended). `seed == null`
/// writes an all-zero block; otherwise live rows get seeded i8 weights in
/// [-20, 20] and PSQT weights in [-0.25, 0.25], dead rows stay zero.
pub fn zqb9ToZqba(allocator: std.mem.Allocator, zqb9: []const u8, seed: ?u32) ![]u8 {
    if (zqb9.len < header9_bytes or !std.mem.eql(u8, zqb9[0..4], MAGIC9)) return error.InvalidMagic;
    const h: usize = std.mem.readInt(u32, zqb9[8..12], .little);
    const p: usize = MAX_PAWN_INPUTS;
    const threat_field_end = 4 + 8 * 4; // magic + 8 u32
    const out = try allocator.alloc(u8, zqb9.len + 8 + p * h + p * 4);
    errdefer allocator.free(out);
    var off: usize = 0;
    @memcpy(out[0..threat_field_end], zqb9[0..threat_field_end]);
    @memcpy(out[0..4], MAGIC_A);
    off = threat_field_end;
    std.mem.writeInt(u32, out[off..][0..4], @intCast(p), .little);
    std.mem.writeInt(u32, out[off + 4 ..][0..4], pawnpairs_mod.LAYOUT_ID, .little);
    off += 8;
    @memcpy(out[off..][0 .. zqb9.len - threat_field_end], zqb9[threat_field_end..]);
    off += zqb9.len - threat_field_end;
    var rng: u32 = seed orelse 0;
    const next = struct {
        fn f(r: *u32) u32 {
            r.* = r.* *% 1664525 +% 1013904223;
            return r.* >> 8;
        }
    }.f;
    for (0..p) |row| {
        for (0..h) |_| {
            const v: i8 = if (seed != null and pawnpairs_mod.LIVE[row]) @intCast(@as(i32, @intCast(next(&rng) % 41)) - 20) else 0;
            out[off] = @bitCast(v);
            off += 1;
        }
    }
    for (0..p) |row| {
        const v: f32 = if (seed != null and pawnpairs_mod.LIVE[row]) (@as(f32, @floatFromInt(next(&rng) % 501)) - 250.0) / 1000.0 else 0.0;
        std.mem.writeInt(u32, out[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    std.debug.assert(off == out.len);
    return out;
}

/// v2's 16 king buckets (B2 arm (e) layout): each deployed 8-bucket split in two.
pub const KB16_LAYOUT = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15 };

/// Test/tool helper: an 8-king-bucket ZQB9 blob as a 16-bucket ZQB9 (KB16_LAYOUT),
/// every new bucket's HalfKA rows and PSQT entries copied from the 8-bucket bucket
/// that contains it — so the result evaluates every position exactly like the
/// source. `perturb_seed` != null then adds a seeded offset in [-3, 3] to every
/// HalfKA weight (and [-1/64, 1/64] to every HalfKA PSQT entry), so the two halves
/// of each split bucket differ (incremental-vs-refresh tests).
pub fn zqb9SplitKingBuckets16(allocator: std.mem.Allocator, zqb9: []const u8, perturb_seed: ?u32) ![]u8 {
    if (zqb9.len < header9_bytes or !std.mem.eql(u8, zqb9[0..4], MAGIC9)) return error.InvalidMagic;
    const inputs: usize = std.mem.readInt(u32, zqb9[4..8], .little);
    const h: usize = std.mem.readInt(u32, zqb9[8..12], .little);
    const kb: usize = std.mem.readInt(u32, zqb9[16..20], .little);
    if (kb != 8 or inputs != INPUTS * 8) return error.UnsupportedShape;
    const table_off = header9_bytes - 64;
    const table8 = zqb9[table_off..header9_bytes];
    // Parent (8-bucket) of every 16-bucket, read off the two expanded tables.
    const table16 = expandMirrorTable(KB16_LAYOUT);
    var parent: [16]u8 = [_]u8{0xFF} ** 16;
    for (0..64) |sq| {
        const p = &parent[table16[sq]];
        if (p.* == 0xFF) p.* = table8[sq] else if (p.* != table8[sq]) return error.UnsupportedShape;
    }
    const halfka8 = INPUTS * 8;
    const halfka16 = INPUTS * 16;
    const out = try allocator.alloc(u8, zqb9.len + (halfka16 - halfka8) * (h * 2 + 4));
    errdefer allocator.free(out);
    @memcpy(out[0..header9_bytes], zqb9[0..header9_bytes]);
    std.mem.writeInt(u32, out[4..8], @intCast(halfka16), .little);
    std.mem.writeInt(u32, out[16..20], 16, .little);
    @memcpy(out[table_off..header9_bytes], &table16);
    var rng: u32 = perturb_seed orelse 0;
    const next = struct {
        fn f(r: *u32) u32 {
            r.* = r.* *% 1664525 +% 1013904223;
            return r.* >> 8;
        }
    }.f;
    var src: usize = header9_bytes;
    var dst: usize = header9_bytes;
    for (0..16) |b| {
        const rows = zqb9[src + @as(usize, parent[b]) * INPUTS * h * 2 ..][0 .. INPUTS * h * 2];
        for (0..INPUTS * h) |i| {
            var v: i32 = std.mem.readInt(i16, rows[i * 2 ..][0..2], .little);
            if (perturb_seed != null) v += @as(i32, @intCast(next(&rng) % 7)) - 3;
            std.mem.writeInt(i16, out[dst..][0..2], @intCast(v), .little);
            dst += 2;
        }
    }
    src += halfka8 * h * 2;
    // bias .. threat rows unchanged; then the PSQT column: HalfKA part split, rest copied.
    const psqt_src = zqb9.len - (halfka8 + MAX_FULL_THREAT_INPUTS + 1) * 4;
    @memcpy(out[dst..][0 .. psqt_src - src], zqb9[src..psqt_src]);
    dst += psqt_src - src;
    for (0..16) |b| {
        for (0..INPUTS) |f| {
            var v: f32 = @bitCast(std.mem.readInt(u32, zqb9[psqt_src + (@as(usize, parent[b]) * INPUTS + f) * 4 ..][0..4], .little));
            if (perturb_seed != null) v += (@as(f32, @floatFromInt(next(&rng) % 129)) - 64.0) / 4096.0;
            std.mem.writeInt(u32, out[dst..][0..4], @bitCast(v), .little);
            dst += 4;
        }
    }
    const rest = zqb9[psqt_src + halfka8 * 4 ..];
    @memcpy(out[dst..][0..rest.len], rest);
    dst += rest.len;
    std.debug.assert(dst == out.len);
    return out;
}

/// Synthetic ZQBA: buildZqb9TestBlob plus a seeded random pawn block.
pub fn buildZqbaTestBlob(allocator: std.mem.Allocator) ![]u8 {
    const base = try buildZqb9TestBlob(allocator);
    defer allocator.free(base);
    return zqb9ToZqba(allocator, base, 0x0bad_5eed);
}

/// Synthetic ZQB1 (the single-layer family: no threats, no pawn block): hidden 32, scale 400,
/// QA 255, QB 64, zero weights except one output weight. Its family default scale differs
/// from ZQB9's and ZQBA's, so scale-adoption tests stay observable whatever the builtin
/// scale is (test support only). Caller frees the blob.
pub fn buildZqb1TestBlob(allocator: std.mem.Allocator) ![]u8 {
    const hidden: usize = 32;
    const blob = try allocator.alloc(u8, header1_bytes + (INPUTS * hidden + hidden + 2 * hidden + 1) * 2);
    @memset(blob, 0);
    @memcpy(blob[0..4], MAGIC);
    std.mem.writeInt(u32, blob[4..8], INPUTS, .little);
    std.mem.writeInt(u32, blob[8..12], @intCast(hidden), .little);
    for ([_]i32{ 400, 255, 64 }, 0..) |v, i| std.mem.writeInt(i32, blob[12 + 4 * i ..][0..4], v, .little);
    const first_output_weight = header1_bytes + (INPUTS * hidden + hidden) * 2;
    std.mem.writeInt(i16, blob[first_output_weight..][0..2], 100, .little);
    return blob;
}

const zqba_test_fens = [_][]const u8{
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/8/2pp4/8/3p4/4K3/4P3/k7 w - - 0 1",
    "4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 2",
    "2k5/pp3p2/2p1p1p1/3pP2p/3P1P1P/2P3P1/PP6/2K5 b - - 0 30",
};

test "nnue768 v2 shape: 16 king buckets split from 8 evaluate identically (ZQB9 and ZQBA)" {
    // The v2 net is ZQBA with 16 king buckets. A 16-bucket net whose buckets copy
    // their 8-bucket parents is the same function, so every eval must match the
    // 8-bucket source exactly: bucket table, mirror and HalfKA/PSQT indexing at 16.
    // The source is the synthetic 8-bucket ZQB9 (the embedded net is a v2-shape ZQBA itself).
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const zqb9 = try buildZqb9TestBlob(allocator);
    defer allocator.free(zqb9);
    const blob16 = try zqb9SplitKingBuckets16(allocator, zqb9, null);
    defer allocator.free(blob16);
    const zqba8 = try zqb9ToZqba(allocator, zqb9, 0x5eed_0016);
    defer allocator.free(zqba8);
    const zqba16 = try zqb9ToZqba(allocator, blob16, 0x5eed_0016);
    defer allocator.free(zqba16);
    const pairs = [_][2][]const u8{ .{ zqb9, blob16 }, .{ zqba8, zqba16 } };
    for (pairs) |p| {
        const n8 = try loadFromBytes(allocator, p[0]);
        defer n8.destroy(allocator);
        const n16 = try loadFromBytes(allocator, p[1]);
        defer n16.destroy(allocator);
        try std.testing.expectEqual(@as(usize, 8), n8.king_buckets);
        try std.testing.expectEqual(@as(usize, 16), n16.king_buckets);
        try std.testing.expectEqual(n8.pawn_inputs, n16.pawn_inputs);
        for (zqba_test_fens) |f| {
            const pos = try fen.parse(f);
            inline for (.{ 100, 45 }) |sp| try std.testing.expectEqual(evaluate(n8, &pos, sp), evaluate(n16, &pos, sp));
        }
    }
    // Perturbed: the halves of each split bucket now differ, and so do some evals.
    const pert = try zqb9SplitKingBuckets16(allocator, zqb9, 0x0016_0016);
    defer allocator.free(pert);
    const np = try loadFromBytes(allocator, pert);
    defer np.destroy(allocator);
    const n8 = try loadFromBytes(allocator, zqb9);
    defer n8.destroy(allocator);
    var differ: usize = 0;
    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        if (evaluate(n8, &pos, 100) != evaluate(np, &pos, 100)) differ += 1;
    }
    try std.testing.expect(differ > 0);
}

test "nnue768 ZQBA with a zero pawn block evaluates bit-identically to its ZQB9" {
    // The identity gate: every refresh eval and every accumulator half of the
    // ZQBA(zero block) equals the ZQB9's, at the runtime scale and at 100. The
    // source is the synthetic ZQB9 (the embedded net is a v2-shape ZQBA itself).
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const zqb9 = try buildZqb9TestBlob(allocator);
    defer allocator.free(zqb9);
    const base = try loadFromBytes(allocator, zqb9);
    defer base.destroy(allocator);
    const blob = try zqb9ToZqba(allocator, zqb9, null);
    defer allocator.free(blob);
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);
    try std.testing.expect(net.full_threats);
    try std.testing.expectEqual(MAX_PAWN_INPUTS, net.pawn_inputs);
    const h = net.hidden;
    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        inline for (.{ 100, 48 }) |sp| try std.testing.expectEqual(evaluate(base, &pos, sp), evaluate(net, &pos, sp));
        var a: Accumulator = undefined;
        var b: Accumulator = undefined;
        a.refresh(base, &pos);
        b.refresh(net, &pos);
        try std.testing.expectEqualSlices(i16, a.white[0..h], b.white[0..h]);
        try std.testing.expectEqualSlices(i16, a.black[0..h], b.black[0..h]);
        try std.testing.expectEqual(a.psqt_tw[0], b.psqt_tw[0]);
        try std.testing.expectEqual(a.psqt_tb[0], b.psqt_tb[0]);
        try std.testing.expectEqual(evaluateFull9Incremental(base, &a, &pos, 48), evaluateFull9Incremental(net, &b, &pos, 48));
    }
}

test "nnue768 ZQBA refresh eval: pawn rows count, colour-mirror symmetric, incremental root equals reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const base_blob = try buildZqb9TestBlob(allocator);
    defer allocator.free(base_blob);
    const base = try loadFromBytes(allocator, base_blob);
    defer base.destroy(allocator);
    const blob = try buildZqbaTestBlob(allocator);
    defer allocator.free(blob);
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);
    var mbuf: [128]u8 = undefined;
    var differs: usize = 0;
    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        const e = evaluate(net, &pos, 100);
        try std.testing.expect(@abs(e) < 20000);
        if (e != evaluate(base, &pos, 100)) differs += 1;
        const mpos = try fen.parse(colorMirrorFen(f, &mbuf));
        try std.testing.expectEqual(e, evaluate(net, &mpos, 100));
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        try std.testing.expectEqual(e, evaluateFull9Incremental(net, &acc, &pos, 100));
    }
    // Every fixture position has at least one pawn pair: the block must matter.
    try std.testing.expect(differs >= zqba_test_fens.len - 1);
}

test "nnue768 ZQBA loader rejects foreign pawn blocks" {
    const allocator = std.testing.allocator;
    const blob = try buildZqbaTestBlob(allocator);
    defer allocator.free(blob);
    (try loadFromBytes(allocator, blob)).destroy(allocator);
    const pawn_inputs_field = 36;
    const pawn_layout_field = 40;
    const mirror_field = 20;
    const h: usize = 32;
    const pawn_w8 = blob.len - MAX_PAWN_INPUTS * 4 - MAX_PAWN_INPUTS * h;
    const pawn_psqt = blob.len - MAX_PAWN_INPUTS * 4;
    var dead: usize = 0;
    while (pawnpairs_mod.LIVE[dead]) dead += 1;

    const Field = struct { off: usize, value: u32 };
    for ([_]Field{
        .{ .off = pawn_inputs_field, .value = MAX_PAWN_INPUTS - 1 },
        .{ .off = pawn_inputs_field, .value = 1248 },
        .{ .off = pawn_layout_field, .value = 1 },
        .{ .off = pawn_layout_field, .value = 3 },
        .{ .off = mirror_field, .value = 0 },
    }) |c| {
        const original = std.mem.readInt(u32, blob[c.off..][0..4], .little);
        std.mem.writeInt(u32, blob[c.off..][0..4], c.value, .little);
        try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
        std.mem.writeInt(u32, blob[c.off..][0..4], original, .little);
    }
    // A non-zero dead row (weights or PSQT) means a different index layout.
    blob[pawn_w8 + dead * h + 5] = 1;
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
    blob[pawn_w8 + dead * h + 5] = 0;
    std.mem.writeInt(u32, blob[pawn_psqt + dead * 4 ..][0..4], @bitCast(@as(f32, 0.5)), .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
    std.mem.writeInt(u32, blob[pawn_psqt + dead * 4 ..][0..4], 0, .little);
    // Non-finite pawn PSQT and a truncated pawn block.
    const live_psqt = pawn_psqt + 0;
    const original = std.mem.readInt(u32, blob[live_psqt..][0..4], .little);
    std.mem.writeInt(u32, blob[live_psqt..][0..4], @bitCast(std.math.nan(f32)), .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
    std.mem.writeInt(u32, blob[live_psqt..][0..4], original, .little);
    try std.testing.expectError(error.TruncatedFile, loadFromBytes(allocator, blob[0 .. blob.len - 4]));
    (try loadFromBytes(allocator, blob)).destroy(allocator);
}

test "nnue768 ZQB9 loader requires the mirrored frame" {
    // Audit B (E-ZQB9-MIRROR): a ZQB9 with mirror = 0 loaded, unlike ZQB5-8 and ZQBA.
    const allocator = std.testing.allocator;
    const blob = try buildZqb9TestBlob(allocator);
    defer allocator.free(blob);
    const mirror_field = 20;
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, blob[mirror_field..][0..4], .little));
    (try loadFromBytes(allocator, blob)).destroy(allocator);
    std.mem.writeInt(u32, blob[mirror_field..][0..4], 0, .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
    std.mem.writeInt(u32, blob[mirror_field..][0..4], 1, .little);
    (try loadFromBytes(allocator, blob)).destroy(allocator);
}

test "nnue768 ZQB9 full-threats refresh eval" {
    // Synthetic ZQB9 (buildZqb9TestBlob). Gates: the ZQB9 loader (full_threats flag +
    // exact-threat_inputs check), the evaluateFull9 full-refresh path (determinism +
    // sane bounds on both-colour and flipped-/mixed-king positions), and colour-mirror
    // symmetry of the whole HalfKA + full-threat + PSQT + layerstack mapping.
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const H: u32 = 32; // buildZqb9TestBlob's fixed shape
    const THREAT: u32 = @intCast(MAX_FULL_THREAT_INPUTS);
    const HALFKA: u32 = INPUTS * 8; // KB = 8
    const blob = try buildZqb9TestBlob(allocator);
    defer allocator.free(blob);
    const blob_len = blob.len;

    // (a) loads with full_threats=true and the ZQB8-shaped body split (HalfKA-only l0).
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);
    try std.testing.expect(net.full_threats);
    try std.testing.expect(net.threats);
    try std.testing.expect(net.multilayer);
    try std.testing.expectEqual(@as(usize, H), net.hidden);
    try std.testing.expectEqual(MAX_FULL_THREAT_INPUTS, net.threat_inputs);
    try std.testing.expectEqual(@as(usize, THREAT * H), net.threat_w8.len);
    try std.testing.expectEqual(@as(usize, HALFKA * H), net.feature_weights.len);

    // (b)+(c): deterministic, sanely bounded, colour-mirror symmetric.
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // e-file kings: both perspectives flipped
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", // both-colour: black to move
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // kiwipete: dense threats
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", // castled kings, g-file
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", // MIXED flips: Ka5 (0) vs Kh4 (7)
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", // promotion tactics
    };
    var mbuf: [128]u8 = undefined;
    for (fens) |f| {
        const pos = try fen.parse(f);
        const e1 = evaluate(net, &pos, 100);
        const e2 = evaluate(net, &pos, 100);
        try std.testing.expectEqual(e1, e2);
        try std.testing.expect(@abs(e1) < 20000);
        const mpos = try fen.parse(colorMirrorFen(f, &mbuf));
        try std.testing.expectEqual(e1, evaluate(net, &mpos, 100));
    }

    // Truncated body fails to load.
    try std.testing.expectError(error.TruncatedFile, loadFromBytes(allocator, blob[0 .. blob_len - 64]));
    // A ZQB9 header carrying the LEAN threat count (7680) is rejected outright.
    var hdr: [header9_bytes]u8 = undefined;
    @memcpy(hdr[0..header9_bytes], blob[0..header9_bytes]);
    std.mem.writeInt(u32, hdr[32..36], @intCast(threats_mod.NUM_THREAT_FEATURES), .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &hdr));
}

test "nnue768 load rejects values the evaluation cannot represent" {
    const allocator = std.testing.allocator;
    const blob = try buildZqb9TestBlob(allocator);
    defer allocator.free(blob);
    const Patch = struct {
        fn f32At(bytes: []u8, off: usize, v: f32) void {
            std.mem.writeInt(u32, bytes[off..][0..4], @bitCast(v), .little);
        }
    };

    // Offsets in the synthetic blob (see buildZqb9TestBlob for the dimensions).
    const h: usize = 32;
    const l2: usize = 16;
    const l3: usize = 8;
    const b: usize = 8;
    const floats = header9_bytes + (INPUTS * 8 * h + h) * 2 + b * l2 * h;
    const l3_bias = floats + (b * l2 + b * l3 * l2 + b * l3 + b * l3) * 4;
    const psqt_bias = blob.len - 4;
    const psqt_first = blob.len - (INPUTS * 8 + MAX_FULL_THREAT_INPUTS + 1) * 4;
    const qa_field = 40;

    // The untouched blob loads.
    (try loadFromBytes(allocator, blob)).destroy(allocator);

    // QA past the byte activation domain of the layerstack kernels.
    std.mem.writeInt(i32, blob[qa_field..][0..4], 256, .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
    std.mem.writeInt(i32, blob[qa_field..][0..4], 255, .little);

    const cases = [_]struct { off: usize, value: f32 }{
        .{ .off = floats, .value = std.math.nan(f32) }, // first l1 bias
        .{ .off = l3_bias, .value = std.math.inf(f32) },
        .{ .off = l3_bias, .value = 1.0e30 }, // finite, but z3 * scale leaves i32
        .{ .off = psqt_first, .value = std.math.nan(f32) },
        .{ .off = psqt_bias, .value = -std.math.inf(f32) },
        .{ .off = psqt_bias, .value = 10_000.0 }, // Q20 form leaves i32
        .{ .off = psqt_first, .value = 2_000.0 }, // representable, but the summed score is not
    };
    for (cases) |case| {
        const original = std.mem.readInt(u32, blob[case.off..][0..4], .little);
        Patch.f32At(blob, case.off, case.value);
        try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, blob));
        std.mem.writeInt(u32, blob[case.off..][0..4], original, .little);
    }
    (try loadFromBytes(allocator, blob)).destroy(allocator);

    // Lean threat families (ZQB5-8): the enumerator's full 7,680-row space and
    // king-file mirroring are the only supported shape. A valid header fails
    // later as truncated; the unsupported ones fail on the header itself.
    var hdr = [_]u8{0} ** header6_bytes;
    @memcpy(hdr[0..4], MAGIC6);
    const lean: u32 = @intCast(threats_mod.NUM_THREAT_FEATURES);
    for ([_]u32{ INPUTS, 32, 1, 1, 1, lean }, 0..) |v, i| std.mem.writeInt(u32, hdr[4 + 4 * i ..][0..4], v, .little);
    for ([_]i32{ 400, 255, 64 }, 0..) |v, i| std.mem.writeInt(i32, hdr[28 + 4 * i ..][0..4], v, .little);
    try std.testing.expectError(error.TruncatedFile, loadFromBytes(allocator, &hdr));
    std.mem.writeInt(u32, hdr[24..28], lean - 1, .little); // one threat row short
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &hdr));
    std.mem.writeInt(u32, hdr[24..28], 1, .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &hdr));
    std.mem.writeInt(u32, hdr[24..28], lean, .little);
    std.mem.writeInt(u32, hdr[20..24], 0, .little); // unmirrored
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &hdr));
    std.mem.writeInt(u32, hdr[20..24], 1, .little);
    std.mem.writeInt(i32, hdr[32..36], std.math.maxInt(i32), .little); // QA past i16
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, &hdr));

    // Single-layer family (ZQB1): a complete file whose scale would carry the
    // integer readout past i32. The same file with an ordinary scale loads.
    const legacy = try buildZqb1TestBlob(allocator);
    defer allocator.free(legacy);
    (try loadFromBytes(allocator, legacy)).destroy(allocator);
    for ([_]i32{ 2_000_000_000, 1, 1 }, 0..) |v, i| std.mem.writeInt(i32, legacy[12 + 4 * i ..][0..4], v, .little);
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, legacy));
}

test "nnue768 incremental accumulator matches full refresh over a game tree" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    // This walk drives the LEAN incremental path (`evaluateThreatsIncremental`),
    // which does not apply to a ZQB9 full-threats net: that family maintains a
    // separate threat accumulator owned by `FullThreatState` in the backend, and
    // its incremental-vs-refresh equality is covered by the backend ZQB9 tree
    // tests (game trees, lazy materialization, and real searches). Lean-threats
    // incremental stays covered here by the synthetic ZQB6/ZQB7 tests above.
    if (net.full_threats) return error.SkipZigTest;
    const finny = try allocator.create(FinnyTable);
    defer allocator.destroy(finny);
    const lean_aux: ?*LeanThreatAux = if (net.threats) blk: {
        const aux = try allocator.create(LeanThreatAux);
        aux.* = .{};
        break :blk aux;
    } else null;
    defer if (lean_aux) |aux| allocator.destroy(aux);
    finny.* = .{ .lean_aux = lean_aux };
    const cases = [_]struct { f: []const u8, d: u8 }{
        .{ .f = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", .d = 3 },
        .{ .f = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", .d = 2 }, // captures + castling
        .{ .f = "4k3/PPPPPPPP/8/8/8/8/pppppppp/4K3 w - - 0 1", .d = 2 }, // promotions (incl. capture-promos)
        .{ .f = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", .d = 2 }, // en passant
    };
    for (cases) |c| {
        var pos = try fen.parse(c.f);
        var root_acc: Accumulator = undefined;
        root_acc.refreshWithLean(net, &pos, if (lean_aux) |aux| &aux.accs[0] else null);
        finny.reset();
        try (TreeVerifier{ .net = net, .finny = finny }).walk(&pos, &root_acc, c.d, 0);
    }
}

/// Expand a 32-entry mirrored king-bucket layout (files a-d x 8 ranks) to the
/// full 64-entry table, matching bullet's `ChessBucketsMirrored` expansion.
fn expandMirrorTable(layout: [32]u8) [64]u8 {
    const mirror = [8]usize{ 0, 1, 2, 3, 3, 2, 1, 0 };
    var t: [64]u8 = undefined;
    for (0..64) |idx| t[idx] = layout[(idx / 8) * 4 + mirror[idx % 8]];
    return t;
}

/// Build a synthetic net with deterministic, mid-range weights so any feature-
/// indexing bug (wrong bucket/flip/perspective) perturbs the eval and breaks the
/// incremental==refresh invariant. Accumulator values stay inside (0, qa)
/// unsaturated, so screlu is sensitive to even a one-unit difference.
fn buildTestNet(allocator: std.mem.Allocator, hidden: usize, king_buckets: usize, mirror: bool, table: [64]u8) !*Net {
    const inputs = INPUTS * king_buckets;
    const net = try allocator.create(Net);
    net.feature_weights_i8 = &.{};
    net.halfka_row_stride = 0;
    net.halfka_out_packed = &.{};
    net.l1_byte_weights = &.{};
    net.l1_permutations = [_]pair_permutation.Permutation{.{}} ** MAX_BUCKETS;
    net.l1_blocked = &.{};
    net.l1_fused = &.{};
    net.l1_res_w = &.{};
    net.l2_weights_ord = &.{};
    net.l1_residual = [_]L1Residual{.{}} ** MAX_BUCKETS;
    net.l1_dual_residual = [_]DualL1Residual{.{}} ** MAX_BUCKETS;
    net.l1_avxvnni = false;
    net.eval_v3_fn = [_]?EvalV3Fn{null} ** MAX_BUCKETS;
    errdefer allocator.destroy(net);
    net.scale = 400;
    net.qa = 255;
    net.qb = 64;
    net.l1_dequant = computeL1Dequant(net.qa, net.qb);
    net.hidden = hidden;
    net.threat_hidden = hidden;
    net.buckets = 1;
    net.initBucketTable();
    net.king_buckets = king_buckets;
    net.mirror = mirror;
    net.table = table;
    // `allocator.create` applies NO field defaults — every field `destroy` or
    // `evaluate` inspects must be set explicitly or it reads undefined memory
    // (threats/full_threats/multilayer/threat_w8).
    net.threats = false;
    net.full_threats = false;
    net.multilayer = false;
    net.dual_head = false;
    net.bipolar_head = false;
    net.posskip_head = false;
    net.rounded_pairwise = false;
    net.psqtw = &.{};
    net.psqtw16 = &.{};
    net.psqtb = &.{};
    net.psqt_buckets = 1;
    net.psqt_q = PSQT_Q;
    net.threat_psqt_shared = false;
    net.pawn_psqt_bucketed = false;
    net.tail_flushed = 0;
    net.threat_w8 = &.{};
    net.pawn_inputs = 0;
    net.pawn_w8 = &.{};
    net.weight_methods = .{}; // plain heap allocs below
    net.shared_blob = null;
    net.feature_weights = try allocator.alignedAlloc(i16, .@"64", inputs * hidden);
    errdefer allocator.free(net.feature_weights);
    net.feature_bias = try allocator.alloc(i16, hidden);
    errdefer allocator.free(net.feature_bias);
    net.output_weights = try allocator.alignedAlloc(i16, .@"64", 2 * hidden);
    errdefer allocator.free(net.output_weights);
    net.output_biases = try allocator.alloc(i16, 1);
    for (net.feature_weights, 0..) |*w, i| w.* = @as(i16, @intCast(i % 5)) - 2;
    @memset(net.feature_bias, 100);
    @memset(net.output_weights, 1);
    net.output_biases[0] = 0;
    return net;
}

test "nnue768 HalfKA incremental accumulator matches full refresh (king buckets + mirror)" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    var layout: [32]u8 = undefined;
    for (0..32) |i| layout[i] = @intCast(i / 2); // 16 distinct buckets (0..15)
    const net = try buildTestNet(allocator, 16, 16, true, expandMirrorTable(layout));
    defer net.destroy(allocator);
    const finny = try allocator.create(FinnyTable);
    defer allocator.destroy(finny);
    finny.* = .{};
    const cases = [_]struct { f: []const u8, d: u8 }{
        .{ .f = "8/8/8/3k4/3K4/8/8/8 w - - 0 1", .d = 4 }, // king walk: repeated bucket/flip changes -> finny warm-diff
        .{ .f = "4k3/8/8/4r3/4K3/8/8/8 w - - 0 1", .d = 2 }, // king capture (Kxe5)
        .{ .f = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", .d = 2 }, // castling + captures
        .{ .f = "4k3/PPPPPPPP/8/8/8/8/pppppppp/4K3 w - - 0 1", .d = 2 }, // promotions (incl. capture-promos)
        .{ .f = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", .d = 2 }, // en passant
    };
    for (cases) |c| {
        var pos = try fen.parse(c.f);
        var root_acc: Accumulator = undefined;
        root_acc.refresh(net, &pos);
        finny.reset();
        try (TreeVerifier{ .net = net, .finny = finny }).walk(&pos, &root_acc, c.d, 0);
    }
}

test "nnue768 ZQB3 round-trips king-bucket fields and validates the table" {
    const allocator = std.testing.allocator;
    const king_buckets: usize = 2;
    const hidden: usize = 4;
    const inputs = INPUTS * king_buckets;
    const weights_i16 = inputs * hidden + hidden + 2 * hidden + 1;
    const buf = try allocator.alloc(u8, header3_bytes + weights_i16 * @sizeOf(i16));
    defer allocator.free(buf);
    @memset(buf, 0);
    @memcpy(buf[0..4], MAGIC3);
    std.mem.writeInt(u32, buf[4..][0..4], @intCast(inputs), .little);
    std.mem.writeInt(u32, buf[8..][0..4], @intCast(hidden), .little);
    std.mem.writeInt(u32, buf[12..][0..4], 1, .little); // material buckets
    std.mem.writeInt(u32, buf[16..][0..4], @intCast(king_buckets), .little);
    std.mem.writeInt(u32, buf[20..][0..4], 1, .little); // mirror
    std.mem.writeInt(i32, buf[24..][0..4], 400, .little);
    std.mem.writeInt(i32, buf[28..][0..4], 255, .little);
    std.mem.writeInt(i32, buf[32..][0..4], 64, .little);
    for (0..64) |i| buf[36 + i] = @intCast(i % 2); // table -> 2 distinct buckets

    const net = try loadFromBytes(allocator, buf);
    defer net.destroy(allocator);
    try std.testing.expectEqual(@as(usize, 2), net.king_buckets);
    try std.testing.expect(net.mirror);
    try std.testing.expectEqual(@as(usize, inputs * hidden), net.feature_weights.len);
    try std.testing.expectEqual(@as(u8, 1), net.table[63]);

    // A table whose (max bucket + 1) disagrees with king_buckets is rejected.
    @memset(buf[36 .. 36 + 64], 0); // only bucket 0 present, but king_buckets=2
    try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, buf));
}

/// bullet-faithful perspective accumulators, computed directly from `pos` using
/// bullet's stm/ntm split + own-frame king buckets (king & piece squares `^56` for
/// the black-anchored frame, matching bulletformat's stm-relative reorientation and
/// `our_ksq/opp_ksq`). Structured by side-to-move, INDEPENDENT of the engine's
/// color-anchored refresh, and compared element-wise on the exact i64 accumulator
/// (no output-layer quantization) — so a wrong king-bucket index (e.g. raw vs `^56`)
/// is detected, which the incremental==refresh TreeVerifier cannot do (it only
/// checks self-consistency). `us` = stm perspective, `them` = ntm.
fn referenceAccums(net: *const Net, pos: *const position.Position, us: []i64, them: []i64) void {
    const ownFrame = struct {
        fn f(c: types.Color, sq: u6) u6 {
            return if (c == .white) sq else sq ^ 56;
        }
    }.f;
    const h = net.hidden;
    const stm = pos.side_to_move;
    const ntm = stm.other();
    const ourk = ownFrame(stm, @intFromEnum(pos.kingSquare(stm).?));
    const oppk = ownFrame(ntm, @intFromEnum(pos.kingSquare(ntm).?));
    const stm_bucket: usize = net.table[ourk];
    const ntm_bucket: usize = net.table[oppk];
    const stm_flip: u6 = if (net.mirror and (ourk & 7) > 3) 7 else 0;
    const ntm_flip: u6 = if (net.mirror and (oppk & 7) > 3) 7 else 0;
    for (0..h) |i| {
        us[i] = net.feature_bias[i];
        them[i] = net.feature_bias[i];
    }
    var occ = pos.occupancy();
    while (occ != 0) {
        const sq = bitboard.popLsbUnchecked(&occ);
        const p = pos.pieceAt(sq);
        const c = p.color() orelse continue;
        const ptn: usize = @intFromEnum(p.pieceType());
        const orsq = ownFrame(stm, @intFromEnum(sq)); // piece square in stm's frame
        const c_is_stm = (c == stm);
        const us_local: usize = (if (c_is_stm) @as(usize, 0) else 384) + 64 * ptn + @as(usize, orsq ^ stm_flip);
        const them_local: usize = (if (c_is_stm) @as(usize, 384) else 0) + 64 * ptn + @as(usize, (orsq ^ 56) ^ ntm_flip);
        const uf = net.feature_weights[(768 * stm_bucket + us_local) * h ..][0..h];
        const tf = net.feature_weights[(768 * ntm_bucket + them_local) * h ..][0..h];
        for (0..h) |i| {
            us[i] += uf[i];
            them[i] += tf[i];
        }
    }
}

test "nnue768 HalfKA feature mapping matches the bullet reference (king-relative buckets)" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    var layout: [32]u8 = undefined;
    for (0..32) |i| layout[i] = @intCast(i / 2); // 16 distinct buckets (0..15), NOT rank-symmetric
    const net = try buildTestNet(allocator, 16, 16, true, expandMirrorTable(layout));
    defer net.destroy(allocator);
    const fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // black king e8: table[60]=15 vs table[60^56]=1
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", // black to move -> black is "us"
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 b kq - 0 1",
        "8/8/8/3k4/4K3/8/8/8 w - - 0 1",
        "8/2k5/8/8/8/8/5K2/8 b - - 0 1",
        "4k3/8/8/8/8/8/8/4K2R w K - 0 1", // white king on the king side -> mirror flip
    };
    var us_ref: [16]i64 = undefined;
    var them_ref: [16]i64 = undefined;
    for (fens) |f| {
        const pos = try fen.parse(f);
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        referenceAccums(net, &pos, us_ref[0..16], them_ref[0..16]);
        const us = if (pos.side_to_move == .white) &acc.white else &acc.black;
        const them = if (pos.side_to_move == .white) &acc.black else &acc.white;
        for (0..16) |i| {
            try std.testing.expectEqual(us_ref[i], @as(i64, us[i]));
            try std.testing.expectEqual(them_ref[i], @as(i64, them[i]));
        }
    }
}

test "grouped AVX2 byte dots equal the scalar dot at activation extremes" {
    if (comptime !has_avx2 or has_avx512vnni or builtin.zig_backend != .stage2_llvm) return;
    for ([_]usize{ 64, 128, 1024, 1600 }) |n| {
        var original: [4 * MAX_HIDDEN]i8 = undefined;
        for (0..4) |row| {
            for (0..n) |i| original[row * n + i] = @intCast(@as(i32, @intCast((i * 17 + row * 7) % 11)) - 5);
            // Unsafe lane groups the repair must move apart (each large weight
            // alone fits beside three small ones, so a repair exists).
            original[row * n] = 110;
            original[row * n + 32] = 100;
            original[row * n + 3] = -110;
            original[row * n + 35] = -100;
        }
        var weights = original;
        const permutation = pair_permutation.repairGrouped(weights[0 .. 4 * n], n, 4);
        try std.testing.expect(permutation.ready and permutation.grouped);
        var x: [MAX_HIDDEN]u8 = undefined;
        for (0..24) |trial| {
            for (0..n) |i| x[i] = switch (trial) {
                0 => 0,
                1 => 255,
                2 => if (i % 2 == 0) 255 else 0,
                3 => if (i % 64 < 32) 255 else 0,
                else => @intCast((i * 173 + trial * 97) % 256),
            };
            var expected: [4]i32 = @splat(0);
            for (0..4) |row| {
                for (0..n) |i| expected[row] += @as(i32, original[row * n + i]) * x[i];
            }
            permutation.apply(x[0..n]);
            var grouped: [4]i32 = undefined;
            dotI8U8x4GroupSafe(weights[0..n], weights[n .. 2 * n], weights[2 * n .. 3 * n], weights[3 * n .. 4 * n], x[0..n], &grouped);
            try std.testing.expectEqualSlices(i32, &expected, &grouped);
            var paired: [4]i32 = undefined;
            dotI8U8x4ByteSafe(weights[0..n], weights[n .. 2 * n], weights[2 * n .. 3 * n], weights[3 * n .. 4 * n], x[0..n], &paired);
            try std.testing.expectEqualSlices(i32, &expected, &paired);
        }
    }
}

test "permuted AVX2 byte dots preserve full-range activations and scalar tails" {
    if (comptime !has_avx2 or has_avx512vnni or builtin.zig_backend != .stage2_llvm) return;
    for ([_]usize{ 32, 64, 66, 1024, 1536, 1600 }) |n| {
        var original: [4 * MAX_HIDDEN]i8 = undefined;
        for (0..4) |row| {
            for (0..n) |i| original[row * n + i] = @intCast(@as(i32, @intCast((i * 17 + row * 7) % 31)) - 15);
            original[row * n] = 127;
            original[row * n + 1] = 127;
            original[row * n + 2] = -128;
            original[row * n + 3] = -128;
        }
        var weights = original;
        const permutation = pair_permutation.repair(weights[0 .. 4 * n], n, 4);
        try std.testing.expect(permutation.ready);
        var x: [MAX_HIDDEN]u8 = undefined;
        for (0..20) |trial| {
            for (0..n) |i| x[i] = if (trial == 0) 0 else if (trial == 1) 255 else @intCast((i * 173 + trial * 97) % 256);
            var expected: [4]i32 = @splat(0);
            for (0..4) |row| {
                for (0..n) |i| expected[row] += @as(i32, original[row * n + i]) * x[i];
            }
            permutation.apply(x[0..n]);
            var actual: [4]i32 = undefined;
            dotI8U8x4ByteSafe(weights[0..n], weights[n .. 2 * n], weights[2 * n .. 3 * n], weights[3 * n .. 4 * n], x[0..n], &actual);
            try std.testing.expectEqualSlices(i32, &expected, &actual);
        }
    }
}

/// Deterministic test PRNG (xorshift32).
fn testRand(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

/// Activation patterns for the l1 kernel tests: all-zero, all-255, alternating,
/// half-block, per-row adversarial vertices (255 exactly where the row's weight
/// is positive / negative), random vertices and uniform random bytes.
fn fillTestActivation(x: []u8, trial: usize, row_w: []const i8, rng: *u32) void {
    for (x, 0..) |*v, i| v.* = switch (trial) {
        0 => 0,
        1 => 255,
        2 => if (i % 2 == 0) 255 else 0,
        3 => if (i % 64 < 32) 255 else 0,
        4 => if (row_w[i] > 0) 255 else 0,
        5 => if (row_w[i] < 0) 255 else 0,
        6, 7 => if (testRand(rng) & 1 == 0) 255 else 0,
        else => @truncate(testRand(rng)),
    };
}

test "blocked l1 dots equal the scalar dot and the row-major kernels" {
    if (comptime L1_BLOCK_ROWS == 0) return error.SkipZigTest;
    const R = L1_BLOCK_ROWS;
    var rng: u32 = 0x9E3779B9;
    for ([_]usize{ 64, 128, 256, 1024, 1600 }) |n| {
        // Two blocked groups, weights with the grouped kernel's outlier shapes
        // (AVX2 must first pass the four-byte lane proof, exactly as at load).
        const rows = 2 * R;
        var original: [2 * 16 * MAX_HIDDEN]i8 = undefined;
        for (0..rows) |row| {
            for (0..n) |i| original[row * n + i] = @intCast(@as(i32, @intCast(testRand(&rng) % 23)) - 11);
            original[row * n] = 110;
            original[row * n + 32] = 100;
            original[row * n + 3] = -110;
            original[row * n + 35] = -100;
            if (comptime has_avx512vnni) {
                // VNNI needs no proof: exercise the full i8 range too.
                original[row * n + 7] = 127;
                original[row * n + 9] = -128;
            }
        }
        var weights = original;
        const w = weights[0 .. rows * n];
        var permutation: pair_permutation.Permutation = .{};
        if (comptime !has_avx512vnni) {
            permutation = pair_permutation.repairGrouped(w, n, rows);
            try std.testing.expect(permutation.ready and permutation.grouped);
        }
        var blocked: [2 * 16 * MAX_HIDDEN]i8 align(64) = undefined;
        blockL1Weights(R, blocked[0 .. rows * n], w, rows, n);
        var x: [MAX_HIDDEN]u8 align(64) = undefined;
        for (0..40) |trial| {
            fillTestActivation(x[0..n], trial, original[(trial % rows) * n ..][0..n], &rng);
            var expected: [2 * 16]i64 = @splat(0);
            for (0..rows) |row| {
                for (0..n) |i| expected[row] += @as(i64, original[row * n + i]) * x[i];
            }
            permutation.apply(x[0..n]);
            for (0..2) |g| {
                const got: [R]i32 = if (comptime has_avx512vnni)
                    l1DotsVnni16(blocked[g * R * n ..].ptr, x[0..n])
                else
                    l1DotsGroup8(blocked[g * R * n ..].ptr, x[0..n]);
                for (0..R) |r| {
                    try std.testing.expectEqual(expected[g * R + r], @as(i64, got[r]));
                    // The row-major kernel on the same (permuted) weights agrees.
                    var four: [4]i32 = undefined;
                    const row = g * R + r - (g * R + r) % 4;
                    if (comptime has_avx512vnni)
                        dotI8U8x4(w[row * n ..][0..n], w[(row + 1) * n ..][0..n], w[(row + 2) * n ..][0..n], w[(row + 3) * n ..][0..n], x[0..n], &four)
                    else
                        dotI8U8x4GroupSafe(w[row * n ..][0..n], w[(row + 1) * n ..][0..n], w[(row + 2) * n ..][0..n], w[(row + 3) * n ..][0..n], x[0..n], &four);
                    try std.testing.expectEqual(four[(g * R + r) % 4], got[r]);
                }
            }
        }
    }
}

test "blocked l1 forward matches the row-major forward bit-for-bit on the embedded net" {
    if (comptime L1_BLOCK_ROWS == 0) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    if (net.dual_head and (!has_avx512vnni or net.l2_size == DUAL16_L1)) return error.SkipZigTest;
    // The shipped net's shape is covered, so load built the blocked copy.
    try std.testing.expect(net.l1_blocked.len == net.l1_weights.len);
    const h = net.hidden;
    const l2n = net.l2_size;
    const qaf: f32 = @floatFromInt(net.qa);
    const l1_dequant: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * qaf * qaf);
    var rng: u32 = 0x1234567;
    for (0..net.buckets) |bucket| {
        const l1b = net.l1_bias[bucket * l2n ..];
        const row0 = net.l1_weights[bucket * l2n * h ..][0..h];
        for (0..60) |trial| {
            var x: [MAX_HIDDEN]u8 align(64) = undefined;
            fillTestActivation(x[0..h], trial, row0, &rng);
            if (trial >= 8) {
                // Realistic sparsity: pairwise products are mostly small or zero.
                for (x[0..h]) |*v| {
                    if (testRand(&rng) % 3 == 0) v.* = 0 else v.* >>= @intCast(testRand(&rng) % 8);
                }
            }
            var ref_hl2: [MAX_L2]f32 = undefined;
            var ref_x = x;
            // Reference: the untouched serialized weights through the generic kernel.
            l1ForwardPairs(.generic, net.l1_weights[bucket * l2n * h ..], l1b, ref_x[0..h], ref_hl2[0..l2n], l1_dequant);
            var hl2: [MAX_L2]f32 align(64) = undefined;
            if (comptime has_avx512vnni) {
                l1ForwardBlocked(.vnni16, net.l1_blocked[bucket * l2n * h ..], l1b, x[0..h], hl2[0..l2n], l1_dequant);
            } else {
                const permutation = &net.l1_permutations[bucket];
                try std.testing.expect(permutation.ready and permutation.grouped);
                permutation.apply(x[0..h]);
                l1ForwardBlocked(.group8, net.l1_blocked[bucket * l2n * h ..], l1b, x[0..h], hl2[0..l2n], l1_dequant);
            }
            for (0..l2n) |k| try std.testing.expectEqual(@as(u32, @bitCast(ref_hl2[k])), @as(u32, @bitCast(hl2[k])));
        }
    }
}

test "register-resident hot finisher equals the general finisher bit-for-bit on the embedded net" {
    if (comptime L1_BLOCK_ROWS == 0) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    if (net.dual_head) return error.SkipZigTest;
    const h = net.hidden;
    var rng: u32 = 0x5EED1234;
    var hot_buckets: usize = 0;
    for (0..net.buckets) |bucket| {
        const row0 = net.l1_weights[bucket * net.l2_size * h ..][0..h];
        for (0..80) |trial| {
            var x: [MAX_HIDDEN]u8 align(64) = undefined;
            fillTestActivation(x[0..h], trial, row0, &rng);
            if (trial >= 8) {
                // Realistic sparsity: pairwise products are mostly small or zero.
                for (x[0..h]) |*v| {
                    if (testRand(&rng) % 3 != 0) v.* = 0 else v.* >>= @intCast(testRand(&rng) % 8);
                }
            }
            var x_hot = x;
            var x_gen = x;
            const hot = finishHotBucket(net, bucket, &x_hot) orelse continue;
            if (trial == 0) hot_buckets += 1;
            const gen = finishGeneralZ3(net, bucket, &x_gen);
            try std.testing.expectEqual(@as(u32, @bitCast(gen)), @as(u32, @bitCast(hot)));
            // Same permuted activations handed on (AVX2 applies the bucket's swaps).
            try std.testing.expectEqualSlices(u8, x_gen[0..h], x_hot[0..h]);
        }
    }
    // The shipped shape takes the hot path on every bucket.
    try std.testing.expectEqual(net.buckets, hot_buckets);
}

test "fused VNNI activation+l1 evaluation equals the activation pass + finisher bit-for-bit" {
    if (comptime !(L1_BLOCK_ROWS == 16 and builtin.zig_backend == .stage2_llvm and has_avx512bw_512)) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    const h = net.hidden;
    var rng: u32 = 0xF00DF00D;
    var halves: [2][MAX_HIDDEN]i16 align(64) = undefined;
    const edge = [_]i16{ -32768, -1, 0, 1, 127, 128, 254, 255, 256, 32767 };
    for (0..400) |trial| {
        for (&halves) |*hv| for (hv[0..h]) |*v| {
            const r = testRand(&rng);
            v.* = if (r % 7 == 0) edge[(r >> 8) % edge.len] else @intCast(@as(i32, @intCast((r >> 8) % 600)) - 300);
        };
        const pc: usize = 2 + trial % 31;
        const psqt: i64 = @as(i64, @intCast(testRand(&rng) % 4_000_000)) - 2_000_000;
        const sp: u16 = if (trial % 5 == 0) 44 else 100;
        const fused = evalFusedVnni(net, &halves[0], &halves[1], pc, psqt, sp) orelse return error.TestUnexpectedResult;
        var p_u8: [MAX_HIDDEN]u8 align(64) = undefined;
        fillPairwiseNet(net, p_u8[0 .. h / 2], halves[0][0..h]);
        fillPairwiseNet(net, p_u8[h / 2 .. h], halves[1][0..h]);
        try std.testing.expectEqual(finishMultiActivated(net, &p_u8, pc, psqt, sp), fused);
    }
}

test "fused AVX2 activation+l1 evaluation equals the activation pass + finisher bit-for-bit" {
    if (comptime !L1_FUSED_AVX2) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const net = try loadDefault(allocator);
    defer net.destroy(allocator);
    const h = net.hidden;
    // The embedded net's buckets all fit the residual budget, and some need residual groups.
    var residual_groups: usize = 0;
    for (0..net.buckets) |b| {
        if (net.dual_head) {
            try std.testing.expect(net.l1_dual_residual[b].ok);
            residual_groups += net.l1_dual_residual[b].count;
        } else {
            try std.testing.expect(net.l1_residual[b].ok);
            residual_groups += net.l1_residual[b].count;
        }
    }
    if (!net.l1_avxvnni) try std.testing.expect(residual_groups > 0);
    var rng: u32 = 0xA5A5F00D;
    var halves: [2][MAX_HIDDEN]i16 align(64) = undefined;
    const edge = [_]i16{ -32768, -1, 0, 1, 127, 128, 254, 255, 256, 32767 };
    for (0..400) |trial| {
        for (&halves) |*hv| for (hv[0..h]) |*v| {
            const r = testRand(&rng);
            v.* = if (r % 7 == 0) edge[(r >> 8) % edge.len] else @intCast(@as(i32, @intCast((r >> 8) % 600)) - 300);
        };
        // Every fourth trial saturates whole halves so residual columns see 254s.
        if (trial % 4 == 3) for (0..h) |i| {
            halves[0][i] = 255;
            halves[1][i] = 255;
        };
        const pc: usize = 2 + trial % 31;
        const psqt: i64 = @as(i64, @intCast(testRand(&rng) % 4_000_000)) - 2_000_000;
        const sp: u16 = if (trial % 5 == 0) 44 else 100;
        const fused = evalFusedAvx2(net, &halves[0], &halves[1], pc, psqt, sp) orelse return error.TestUnexpectedResult;
        var p_u8: [MAX_HIDDEN]u8 align(64) = undefined;
        fillPairwiseNet(net, p_u8[0 .. h / 2], halves[0][0..h]);
        fillPairwiseNet(net, p_u8[h / 2 .. h], halves[1][0..h]);
        const want = finishMultiActivated(net, &p_u8, pc, psqt, sp);
        try std.testing.expectEqual(want, fused);
        // Both multiply kernels of the fused path: the vpmaddubsw one always, the
        // AVX-VNNI one where this CPU has it (a shallow copy of the net differs
        // only in the kernel flag). Skip toggling off AVX-VNNI on QB>64 nets
        // whose load skipped vpmaddubsw residual extraction.
        if (!(net.l1_avxvnni and net.qb > 64)) {
            var other = net.*;
            other.l1_avxvnni = !net.l1_avxvnni;
            if (!other.l1_avxvnni or cpuHasAvxVnni()) {
                const alt = evalFusedAvx2(&other, &halves[0], &halves[1], pc, psqt, sp) orelse return error.TestUnexpectedResult;
                try std.testing.expectEqual(want, alt);
            }
        }
    }
}

test "fused AVX2 l1 with all-zero rows skipped equals the activation pass + finisher bit-for-bit" {
    if (comptime !L1_FUSED_AVX2) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    if (std.mem.eql(u8, default_net_bytes[0..4], MAGIC_B) or std.mem.eql(u8, default_net_bytes[0..4], MAGIC_C)) return error.SkipZigTest;
    var rng: u32 = 0x0D15EA5E;
    var seen = [_]bool{false} ** (HOT_L2 + 1);
    for (0..6) |variant| {
        // The embedded net with random l1 rows zeroed per bucket (0-16 rows,
        // some with a positive bias, so their constant screlu output must survive),
        // then the load-time copies built exactly as loadFromBytes builds them.
        const net = try loadFromBytesInner(allocator, default_net_bytes);
        defer net.destroy(allocator);
        const h = net.hidden;
        var live = [_]usize{0} ** MAX_BUCKETS;
        for (0..net.buckets) |b| {
            // Variant 0 keeps the net's own rows (its widest buckets take 16 rows).
            const zeroed = if (variant == 0) 0 else (testRand(&rng) + variant * 5 + b) % (HOT_L2 + 1);
            var mask: u32 = 0;
            while (@popCount(mask) < zeroed) mask |= @as(u32, 1) << @intCast(testRand(&rng) % HOT_L2);
            for (0..HOT_L2) |r| {
                if (mask & (@as(u32, 1) << @intCast(r)) == 0) continue;
                @memset(net.l1_weights[(b * HOT_L2 + r) * h ..][0..h], 0);
                if (testRand(&rng) % 2 == 0) net.l1_bias[b * HOT_L2 + r] = 0.25;
            }
            // The net's own all-zero rows count too.
            for (0..HOT_L2) |r| live[b] += @intFromBool(!std.mem.allEqual(i8, net.l1_weights[(b * HOT_L2 + r) * h ..][0..h], 0));
        }
        initL1BytePairs(net, allocator);
        initL1Blocked(net, allocator);
        initL1Fused(net, allocator);
        if (net.l1_fused.len == 0) return error.TestUnexpectedResult;
        for (0..net.buckets) |b| {
            const info = &net.l1_residual[b];
            try std.testing.expect(info.ok);
            try std.testing.expectEqual(fusedRowCount(live[b]), info.rows);
            seen[info.rows] = true;
            // slot is a permutation: the identity at 16 rows, else the rows with a
            // nonzero weight sit in the first `live` slots.
            var used: u32 = 0;
            for (0..HOT_L2) |r| {
                const sl: usize = @intCast(info.slot[r]);
                used |= @as(u32, 1) << @intCast(sl);
                const nonzero = !std.mem.allEqual(i8, net.l1_weights[(b * HOT_L2 + r) * h ..][0..h], 0);
                if (info.rows == HOT_L2) try std.testing.expectEqual(r, sl) else if (nonzero) try std.testing.expect(sl < live[b]);
            }
            try std.testing.expectEqual(@as(u32, 0xFFFF), used);
        }
        var halves: [2][MAX_HIDDEN]i16 align(64) = undefined;
        const edge = [_]i16{ -32768, -1, 0, 1, 127, 128, 254, 255, 256, 32767 };
        for (0..124) |trial| {
            for (&halves) |*hv| for (hv[0..h]) |*v| {
                const r = testRand(&rng);
                v.* = if (r % 7 == 0) edge[(r >> 8) % edge.len] else @intCast(@as(i32, @intCast((r >> 8) % 600)) - 300);
            };
            if (trial % 4 == 3) for (0..h) |i| {
                halves[0][i] = 255;
                halves[1][i] = 255;
            };
            const pc: usize = 2 + trial % 31;
            const psqt: i64 = @as(i64, @intCast(testRand(&rng) % 4_000_000)) - 2_000_000;
            const sp: u16 = if (trial % 5 == 0) 44 else 100;
            var p_u8: [MAX_HIDDEN]u8 align(64) = undefined;
            fillPairwiseU8(p_u8[0 .. h / 2], halves[0][0..h], net.qa);
            fillPairwiseU8(p_u8[h / 2 .. h], halves[1][0..h], net.qa);
            const want = finishMultiActivated(net, &p_u8, pc, psqt, sp);
            var other = net.*;
            for ([_]bool{ false, true }) |vnni| {
                if (vnni and !cpuHasAvxVnni()) continue;
                other.l1_avxvnni = vnni;
                const got = evalFusedAvx2(&other, &halves[0], &halves[1], pc, psqt, sp) orelse return error.TestUnexpectedResult;
                try std.testing.expectEqual(want, got);
            }
        }
    }
    // Every kernel shape was exercised.
    for ([_]usize{ 4, 8, 12, 16 }) |r| try std.testing.expect(seen[r]);
}

test "bucket table equals bucketIndex for every piece count and bucket count" {
    var net: Net = undefined;
    for (1..MAX_BUCKETS + 1) |b| {
        net.buckets = b;
        net.initBucketTable();
        for (0..200) |n| try std.testing.expectEqual(net.bucketIndex(n), net.bucketOf(n));
    }
}

test "VEC16-wide accumulator and activation kernels equal their scalar definitions" {
    // Lane-wise integer kernels at this build's VEC16 (32 lanes on AVX-512BW
    // targets, 16 on AVX2; the activation pass at ACT_LANES) against
    // per-element scalar references, including
    // widths with super-chunk, vector and scalar tails, wrapping sums and
    // clamp-edge activations.
    var rng: u32 = 0xC0FFEE11;
    const widths = [_]usize{ 1024, 1600, 768, 544, 96, 40, 2 };
    for (widths) |h| {
        for (0..6) |trial| {
            var src: [MAX_HIDDEN]i16 align(64) = undefined;
            var rows8: [6][MAX_HIDDEN]i8 = undefined;
            var rows16: [4][MAX_HIDDEN]i16 = undefined;
            for (0..h) |i| src[i] = @bitCast(@as(u16, @truncate(testRand(&rng))));
            for (&rows8) |*r| for (r[0..h]) |*v| {
                v.* = @bitCast(@as(u8, @truncate(testRand(&rng))));
            };
            for (&rows16) |*r| for (r[0..h]) |*v| {
                v.* = @bitCast(@as(u16, @truncate(testRand(&rng))));
            };
            const na = trial % 4;
            const ns = (trial * 7 + 1) % 3;
            // flushInto (i8 rows, the ZQB9 threat path), dst != src and in place.
            var pend: PendingThreatRowsT(i8) = undefined;
            pend.initEmpty();
            var dst: [MAX_HIDDEN]i16 align(64) = undefined;
            var src_ptr: *const [MAX_HIDDEN]i16 = &src;
            for (0..na) |k| pend.pushAddFrom(&dst, &src_ptr, h, rows8[k][0..h]);
            for (0..ns) |k| pend.pushSubFrom(&dst, &src_ptr, h, rows8[3 + k][0..h]);
            pend.flushInto(&dst, src_ptr, h);
            var dual_a: [MAX_HIDDEN]i16 align(64) = src;
            var dual_b: [MAX_HIDDEN]i16 align(64) = undefined;
            var pend2: PendingThreatRowsT(i8) = undefined;
            pend2.initEmpty();
            for (0..na) |k| pend2.pushAdd(&dual_a, h, rows8[k][0..h]);
            for (0..ns) |k| pend2.pushSub(&dual_a, h, rows8[3 + k][0..h]);
            pend2.flushIntoDual(&dual_a, &dual_b, &dual_a, h);
            for (0..h) |i| {
                var v: i16 = src[i];
                for (0..na) |k| v +%= rows8[k][i];
                for (0..ns) |k| v -%= rows8[3 + k][i];
                try std.testing.expectEqual(v, dst[i]);
                try std.testing.expectEqual(v, dual_a[i]);
                try std.testing.expectEqual(v, dual_b[i]);
            }
            // fusedRowsDual (i16 HalfKA rows), every (adds, subs) combo it serves.
            var wchild: [MAX_HIDDEN]i16 align(64) = undefined;
            var bchild: [MAX_HIDDEN]i16 align(64) = undefined;
            var bpar: [MAX_HIDDEN]i16 align(64) = undefined;
            for (0..h) |i| bpar[i] = src[h - 1 - i];
            const add_rows = [4][]const i16{ rows16[0][0..h], rows16[1][0..h], rows16[0][0..h], rows16[0][0..h] };
            const sub_rows = [4][]const i16{ rows16[2][0..h], rows16[3][0..h], rows16[2][0..h], rows16[2][0..h] };
            const badd = [4][]const i16{ rows16[3][0..h], rows16[2][0..h], rows16[3][0..h], rows16[3][0..h] };
            const bsub = [4][]const i16{ rows16[1][0..h], rows16[0][0..h], rows16[1][0..h], rows16[1][0..h] };
            inline for (.{ .{ 1, 1 }, .{ 1, 2 }, .{ 2, 2 }, .{ 2, 1 } }) |combo| {
                fusedRowsDual(&wchild, &src, &bchild, &bpar, h, combo[0], add_rows, badd, combo[1], sub_rows, bsub);
                for (0..h) |i| {
                    var w: i16 = src[i];
                    var b: i16 = bpar[i];
                    for (0..combo[0]) |k| {
                        w +%= add_rows[k][i];
                        b +%= badd[k][i];
                    }
                    for (0..combo[1]) |k| {
                        w -%= sub_rows[k][i];
                        b -%= bsub[k][i];
                    }
                    try std.testing.expectEqual(w, wchild[i]);
                    try std.testing.expectEqual(b, bchild[i]);
                }
            }
            // Activation: pairwise products of a wrapped half sum, clamp edges forced.
            if (h % 2 == 0) {
                var ha: [MAX_HIDDEN]i16 align(64) = undefined;
                var ta: [MAX_HIDDEN]i16 align(64) = undefined;
                for (0..h) |i| {
                    const edge = [_]i16{ -32768, -1, 0, 1, 254, 255, 256, 32767 };
                    ha[i] = if (testRand(&rng) % 4 == 0) edge[testRand(&rng) % 8] else @intCast(@as(i32, @intCast(testRand(&rng) % 700)) - 200);
                    ta[i] = if (testRand(&rng) % 4 == 0) edge[testRand(&rng) % 8] else @intCast(@as(i32, @intCast(testRand(&rng) % 500)) - 250);
                }
                var out_comb: [MAX_HIDDEN]u8 = undefined;
                var comb: [MAX_HIDDEN]i16 = undefined;
                for (0..h) |i| comb[i] = ha[i] +% ta[i];
                // Runtime qa, as from a loaded net (a comptime bound would let
                // @min narrow the clamp's result type inside the inline kernel).
                var qa: i32 = 255;
                _ = &qa;
                fillPairwiseU8(out_comb[0 .. h / 2], comb[0..h], qa);
                for (0..h / 2) |i| {
                    const a: i32 = std.math.clamp(@as(i32, comb[i]), 0, 255);
                    const b: i32 = std.math.clamp(@as(i32, comb[i + h / 2]), 0, 255);
                    const want: u8 = @intCast((a * b) >> 8);
                    try std.testing.expectEqual(want, out_comb[i]);
                }
            }
        }
    }
}

/// Synthetic ZQBB test blob: 16 king buckets, hidden=128, 8 output buckets,
/// L1=32, L2=32 (dual-act + L1->L3 skip), 60,144 full threats, 1,488 PP1 pawn
/// pairs (dead rows exact zero), and 8 PSQT buckets with distinct per-bucket values.
pub fn buildZqbbTestBlob(allocator: std.mem.Allocator) ![]u8 {
    const kb: usize = 16;
    const h: usize = 128;
    const nb: usize = 8;
    const pb: usize = 8;
    const l2n: usize = 32;
    const l3n: usize = 32;
    const l2_in: usize = 2 * l2n;
    const l3_in: usize = 2 * l3n + l2n;
    const inputs: usize = INPUTS * kb;
    const threats_n: usize = MAX_FULL_THREAT_INPUTS;
    const pawns_n: usize = MAX_PAWN_INPUTS;
    const psqt_rows: usize = inputs + threats_n + pawns_n;

    const body = (inputs * h + h) * @sizeOf(i16) +
        nb * (l2n * h) +
        nb * (l2n + l3n * l2_in + l3n + l3_in + 1) * @sizeOf(f32) +
        (threats_n + pawns_n) * h +
        (psqt_rows * pb + pb) * @sizeOf(f32);
    const buf = try allocator.alloc(u8, headerB_bytes + body);
    var idx: usize = 0;

    const putU32 = struct {
        fn f(b: []u8, p: *usize, v: u32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI32 = struct {
        fn f(b: []u8, p: *usize, v: i32) void {
            std.mem.writeInt(i32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI16 = struct {
        fn f(b: []u8, p: *usize, v: i16) void {
            std.mem.writeInt(i16, b[p.*..][0..2], v, .little);
            p.* += 2;
        }
    }.f;
    const putF32 = struct {
        fn f(b: []u8, p: *usize, v: f32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], @bitCast(v), .little);
            p.* += 4;
        }
    }.f;

    @memcpy(buf[0..4], MAGIC_B);
    idx += 4;
    for ([_]u32{
        @intCast(inputs),
        @intCast(h),
        @intCast(nb),
        @intCast(kb),
        1,
        @intCast(l2n),
        @intCast(l3n),
        @intCast(threats_n),
        @intCast(pawns_n),
        pawnpairs_mod.LAYOUT_ID,
        @intCast(pb),
    }) |v| putU32(buf, &idx, v);
    for ([_]i32{ 400, 255, 64 }) |v| putI32(buf, &idx, v);
    const layout = [32]u8{
        0,  1,  2,  3,  4,  5,  6,  7,
        8,  8,  9,  9,  10, 10, 11, 11,
        12, 12, 13, 13, 12, 12, 13, 13,
        14, 14, 15, 15, 14, 14, 15, 15,
    };
    const tbl = expandMirrorTable(layout);
    @memcpy(buf[idx .. idx + 64], &tbl);
    idx += 64;
    std.debug.assert(idx == headerB_bytes);

    var rng: u64 = 0x29bb_7357_5eed;
    const nextU = struct {
        fn f(s: *u64) u64 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return s.* >> 33;
        }
    }.f;
    const nextF = struct {
        fn f(s: *u64, amp: f32) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u: i32 = @as(i32, @intCast((s.* >> 48) & 1023)) - 512;
            return (@as(f32, @floatFromInt(u)) / 512.0) * amp;
        }
    }.f;

    // l0w (small i16 so sums never overflow) & l0b
    for (0..inputs * h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 21)) - 10);
    for (0..h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 120)) + 20);
    // l1w (i8 in [-32, 31]), l1b, l2w, l2b, l3w, l3b
    for (0..nb * l2n * h) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 64)) - 32);
        idx += 1;
    }
    for (0..nb * l2n) |_| putF32(buf, &idx, nextF(&rng, 0.5));
    for (0..nb * l3n * l2_in) |_| putF32(buf, &idx, nextF(&rng, 0.25));
    for (0..nb * l3n) |_| putF32(buf, &idx, nextF(&rng, 0.4));
    for (0..nb * l3_in) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    for (0..nb) |_| putF32(buf, &idx, nextF(&rng, 0.3));
    // threat_w8 & pawn_w8 (dead PP1 rows exact 0)
    for (0..threats_n * h) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5);
        idx += 1;
    }
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..h) |_| {
            buf[idx] = if (live) @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5) else 0;
            idx += 1;
        }
    }
    // psqtw [psqt_rows * pb] (dead PP1 rows exact 0) & psqtb [pb]
    for (0..psqt_rows) |r| {
        const is_dead_pawn = (r >= inputs + threats_n) and !pawnpairs_mod.LIVE[r - (inputs + threats_n)];
        for (0..pb) |_| {
            putF32(buf, &idx, if (is_dead_pawn) 0.0 else nextF(&rng, 0.3));
        }
    }
    for (0..pb) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    std.debug.assert(idx == buf.len);
    return buf;
}

test "nnue768 ZQBB dual-activation + skip head + PSQT8 matches independent scalar reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const blob = try buildZqbbTestBlob(allocator);
    defer allocator.free(blob);
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);

    try std.testing.expect(net.dual_head);
    try std.testing.expect(net.full_threats);
    try std.testing.expectEqual(@as(usize, 8), net.psqt_buckets);
    try std.testing.expectEqual(@as(u6, 12), net.psqt_q);
    try std.testing.expect(net.psqtw16.len != 0);
    try std.testing.expectEqual(@as(usize, 32), net.l2_size);
    try std.testing.expectEqual(@as(usize, 32), net.l3_size);

    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        const pc: usize = @popCount(pos.occupancy());
        const bkt = net.bucketIndex(pc);
        const stm = pos.side_to_move;

        // Independent scalar reference for ZQBB head + PSQT8
        const h = net.hidden;
        const half = h / 2;
        var x: [MAX_HIDDEN]u8 = undefined;
        const us = if (stm == .white) &acc.white else &acc.black;
        const them = if (stm == .white) &acc.black else &acc.white;
        for (0..half) |i| {
            const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
            const ub: i32 = std.math.clamp(@as(i32, us[i + half]), 0, net.qa);
            x[i] = @intCast((ua * ub) >> 8);
            const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
            const tb: i32 = std.math.clamp(@as(i32, them[i + half]), 0, net.qa);
            x[half + i] = @intCast((ta * tb) >> 8);
        }
        const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
        const l2n = net.l2_size;
        const l3n = net.l3_size;
        const l2_in = 2 * l2n;
        const l3_in = 2 * l3n + l2n;
        var a1: [64]f32 = undefined;
        for (0..l2n) |r| {
            var dot: i32 = 0;
            const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
            for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
            const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
            const t = std.math.clamp(z1, -1.0, 1.0);
            a1[r] = t;
            a1[l2n + r] = t * t;
        }
        var a2: [96]f32 = undefined;
        for (0..l3n) |r| {
            var z2: f32 = net.l2_bias[bkt * l3n + r];
            const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
            for (0..l2_in) |c| z2 += a1[c] * row[c];
            const u = std.math.clamp(z2, -1.0, 1.0);
            a2[r] = u;
            a2[l3n + r] = u * u;
        }
        @memcpy(a2[2 * l3n ..][0..l2n], a1[0..l2n]);
        const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
        const psqt = net.psqtb[bkt] + (if (stm == .white) acc.psqt_hw[bkt] + acc.psqt_tw[bkt] else acc.psqt_hb[bkt] + acc.psqt_tb[bkt]);
        const want = combineOutput(net, z3, psqt, 44);
        const got_ref = evaluate(net, &pos, 44);
        const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
        try std.testing.expectEqual(got_ref, got_inc);
        try std.testing.expect(@abs(want - got_inc) <= 1);
    }
}

/// Synthetic ZQBB hybrid-PSQT test blob (`hdr[11] = 0x100 | 8`): HalfKA PSQT8
/// (Q12 packed) + shared 1-bucket Threat+Pawn PSQT1 (Q20), L1=`l1n`, L2=32 dual-head.
pub fn buildZqbbHybridTestBlobL1(allocator: std.mem.Allocator, comptime l1n: usize) ![]u8 {
    const kb: usize = 16;
    const h: usize = 128;
    const nb: usize = 8;
    const pb: usize = 8;
    const l2n: usize = l1n;
    const l3n: usize = 32;
    const l2_in: usize = 2 * l2n;
    const l3_in: usize = 2 * l3n + l2n;
    const inputs: usize = INPUTS * kb;
    const threats_n: usize = MAX_FULL_THREAT_INPUTS;
    const pawns_n: usize = MAX_PAWN_INPUTS;
    const tp_rows: usize = threats_n + pawns_n;

    const body = (inputs * h + h) * @sizeOf(i16) +
        nb * (l2n * h) +
        nb * (l2n + l3n * l2_in + l3n + l3_in + 1) * @sizeOf(f32) +
        tp_rows * h +
        (inputs * pb + tp_rows + pb) * @sizeOf(f32);
    const buf = try allocator.alloc(u8, headerB_bytes + body);
    var idx: usize = 0;

    const putU32 = struct {
        fn f(b: []u8, p: *usize, v: u32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI32 = struct {
        fn f(b: []u8, p: *usize, v: i32) void {
            std.mem.writeInt(i32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI16 = struct {
        fn f(b: []u8, p: *usize, v: i16) void {
            std.mem.writeInt(i16, b[p.*..][0..2], v, .little);
            p.* += 2;
        }
    }.f;
    const putF32 = struct {
        fn f(b: []u8, p: *usize, v: f32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], @bitCast(v), .little);
            p.* += 4;
        }
    }.f;

    @memcpy(buf[0..4], MAGIC_B);
    idx += 4;
    for ([_]u32{
        @intCast(inputs),
        @intCast(h),
        @intCast(nb),
        @intCast(kb),
        1,
        @intCast(l2n),
        @intCast(l3n),
        @intCast(threats_n),
        @intCast(pawns_n),
        pawnpairs_mod.LAYOUT_ID,
        @intCast(0x100 | pb),
    }) |v| putU32(buf, &idx, v);
    for ([_]i32{ 400, 255, 64 }) |v| putI32(buf, &idx, v);
    const layout = [32]u8{
        0,  1,  2,  3,  4,  5,  6,  7,
        8,  8,  9,  9,  10, 10, 11, 11,
        12, 12, 13, 13, 12, 12, 13, 13,
        14, 14, 15, 15, 14, 14, 15, 15,
    };
    const tbl = expandMirrorTable(layout);
    @memcpy(buf[idx .. idx + 64], &tbl);
    idx += 64;
    std.debug.assert(idx == headerB_bytes);

    var rng: u64 = 0x29bb_670b_5eed;
    const nextU = struct {
        fn f(s: *u64) u64 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return s.* >> 33;
        }
    }.f;
    const nextF = struct {
        fn f(s: *u64, amp: f32) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u: i32 = @as(i32, @intCast((s.* >> 48) & 1023)) - 512;
            return (@as(f32, @floatFromInt(u)) / 512.0) * amp;
        }
    }.f;

    for (0..inputs * h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 21)) - 10);
    for (0..h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 120)) + 20);
    for (0..nb * l2n * h) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 64)) - 32);
        idx += 1;
    }
    for (0..nb * l2n) |_| putF32(buf, &idx, nextF(&rng, 0.5));
    for (0..nb * l3n * l2_in) |_| putF32(buf, &idx, nextF(&rng, 0.25));
    for (0..nb * l3n) |_| putF32(buf, &idx, nextF(&rng, 0.4));
    for (0..nb * l3_in) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    for (0..nb) |_| putF32(buf, &idx, nextF(&rng, 0.3));
    for (0..threats_n * h) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5);
        idx += 1;
    }
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..h) |_| {
            buf[idx] = if (live) @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5) else 0;
            idx += 1;
        }
    }
    // HalfKA PSQT8 [inputs * 8], then Threat+Pawn PSQT1 [threats_n + pawns_n] (dead PP1 exact 0), then psqtb [8].
    for (0..inputs * pb) |_| putF32(buf, &idx, nextF(&rng, 0.8));
    for (0..tp_rows) |r| {
        const is_dead_pawn = (r >= threats_n) and !pawnpairs_mod.LIVE[r - threats_n];
        putF32(buf, &idx, if (is_dead_pawn) 0.0 else nextF(&rng, 0.3));
    }
    for (0..pb) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    std.debug.assert(idx == buf.len);
    return buf;
}

pub fn buildZqbbHybridTestBlob(allocator: std.mem.Allocator) ![]u8 {
    return buildZqbbHybridTestBlobL1(allocator, 32);
}

pub fn buildZqbbDual8TestBlob(allocator: std.mem.Allocator) ![]u8 {
    return buildZqbbHybridTestBlobL1(allocator, 8);
}

/// Synthetic adaptive-tier ZQBB dual-head test blob (`hdr[11] = 0x108`, L1=16,
/// L2 in {32, 64}) with per-bucket active row tiers (`rows = [16,16,16,16,16,12,12,8]`
/// for L2=64 or `[12,16,16,12,12,8,8,8]` for L2=32) and deliberate residual-group
/// triggers in the first 4 columns so both the grouped and residual AVX2 paths run.
pub fn buildZqbbDual16AdaptiveTestBlob(allocator: std.mem.Allocator, comptime l2_w: usize) ![]u8 {
    return buildZqbbDual16AdaptiveTestBlobFlags(allocator, l2_w, 0x108);
}

pub fn buildZqbbDual16BipolarTestBlob(allocator: std.mem.Allocator, comptime l2_w: usize) ![]u8 {
    return buildZqbbDual16AdaptiveTestBlobFlags(allocator, l2_w, 0x508);
}

pub fn buildZqbbPosSkipTestBlob(allocator: std.mem.Allocator, comptime l2_w: usize) ![]u8 {
    return buildZqbbDual16AdaptiveTestBlobFlags(allocator, l2_w, 0x708);
}

fn buildZqbbDual16AdaptiveTestBlobFlags(allocator: std.mem.Allocator, comptime l2_w: usize, comptime hdr11: u32) ![]u8 {
    const kb: usize = 16;
    const h: usize = 128;
    const nb: usize = 8;
    const pb: usize = 8;
    const l2n: usize = 16;
    const l3n: usize = l2_w;
    const l2_in: usize = 2 * l2n;
    const is_posskip = (hdr11 & 0x600) == 0x600;
    const l3_in: usize = if (is_posskip) l3n + l2n else 2 * l3n + l2n;
    const inputs: usize = INPUTS * kb;
    const threats_n: usize = MAX_FULL_THREAT_INPUTS;
    const pawns_n: usize = MAX_PAWN_INPUTS;
    const tp_rows: usize = threats_n + pawns_n;
    const budget = if (l2_w == 64)
        [8]usize{ 16, 16, 16, 16, 16, 12, 12, 8 }
    else
        [8]usize{ 12, 16, 16, 12, 12, 8, 8, 8 };

    const body = (inputs * h + h) * @sizeOf(i16) +
        nb * (l2n * h) +
        nb * (l2n + l3n * l2_in + l3n + l3_in + 1) * @sizeOf(f32) +
        tp_rows * h +
        (inputs * pb + tp_rows + pb) * @sizeOf(f32);
    const buf = try allocator.alloc(u8, headerB_bytes + body);
    var idx: usize = 0;

    const putU32 = struct {
        fn f(b: []u8, p: *usize, v: u32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI32 = struct {
        fn f(b: []u8, p: *usize, v: i32) void {
            std.mem.writeInt(i32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI16 = struct {
        fn f(b: []u8, p: *usize, v: i16) void {
            std.mem.writeInt(i16, b[p.*..][0..2], v, .little);
            p.* += 2;
        }
    }.f;
    const putF32 = struct {
        fn f(b: []u8, p: *usize, v: f32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], @bitCast(v), .little);
            p.* += 4;
        }
    }.f;

    @memcpy(buf[0..4], MAGIC_B);
    idx += 4;
    for ([_]u32{
        @intCast(inputs), @intCast(h),   @intCast(nb),        @intCast(kb),      1,
        @intCast(l2n),    @intCast(l3n), @intCast(threats_n), @intCast(pawns_n), pawnpairs_mod.LAYOUT_ID,
        hdr11,
    }) |v| putU32(buf, &idx, v);
    for ([_]i32{ 400, 255, 64 }) |v| putI32(buf, &idx, v);
    const layout = [32]u8{
        0,  1,  2,  3,  4,  5,  6,  7,  8,  8,  9,  9,  10, 10, 11, 11,
        12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15,
    };
    const tbl = expandMirrorTable(layout);
    @memcpy(buf[idx .. idx + 64], &tbl);
    idx += 64;
    std.debug.assert(idx == headerB_bytes);

    var rng: u64 = if (l2_w == 64) 0x29bb_1664_5eed else 0x29bb_1632_5eed;
    const nextU = struct {
        fn f(s: *u64) u64 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return s.* >> 33;
        }
    }.f;
    const nextF = struct {
        fn f(s: *u64, amp: f32) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u: i32 = @as(i32, @intCast((s.* >> 48) & 1023)) - 512;
            return (@as(f32, @floatFromInt(u)) / 512.0) * amp;
        }
    }.f;

    for (0..inputs * h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 21)) - 10);
    for (0..h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 120)) + 20);
    for (0..nb) |b| {
        const live_rows = budget[b];
        for (0..l2n) |r| {
            for (0..h) |c| {
                // Force one exact residual lane group on even buckets (b%2==0, row 0,
                // lane 4 -> cols 8,9,40,41) while leaving odd buckets at count==0 so
                // both count==0 and count>0 branches of rows==8/12/16 are tested!
                var q: i8 = 0;
                if (r < live_rows) {
                    if ((b & 1) == 0 and r == 0 and (c == 8 or c == 9 or c == 40 or c == 41)) {
                        q = 70;
                    } else {
                        q = @as(i8, @intCast(nextU(&rng) % 48)) - 24;
                    }
                }
                buf[idx] = @bitCast(q);
                idx += 1;
            }
        }
    }
    for (0..nb) |b| {
        for (0..l2n) |r| putF32(buf, &idx, if (r < budget[b]) nextF(&rng, 0.5) else 0.0);
    }
    for (0..nb * l3n * l2_in) |_| putF32(buf, &idx, nextF(&rng, 0.25));
    for (0..nb * l3n) |_| putF32(buf, &idx, nextF(&rng, 0.4));
    for (0..nb * l3_in) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    for (0..nb) |_| putF32(buf, &idx, nextF(&rng, 0.3));
    for (0..threats_n * h) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5);
        idx += 1;
    }
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..h) |_| {
            buf[idx] = if (live) @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5) else 0;
            idx += 1;
        }
    }
    for (0..inputs * pb) |_| putF32(buf, &idx, nextF(&rng, 0.8));
    for (0..tp_rows) |r| {
        const is_dead_pawn = (r >= threats_n) and !pawnpairs_mod.LIVE[r - threats_n];
        putF32(buf, &idx, if (is_dead_pawn) 0.0 else nextF(&rng, 0.3));
    }
    for (0..pb) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    std.debug.assert(idx == buf.len);
    return buf;
}

/// Synthetic ZQBB SCReLU-head + Hybrid-PSQT test blob (`hdr[11] = 0x308`):
/// exact ZQBA SCReLU head (L1=16, L2=32) + HalfKA PSQT8 (Q12) + Threat/Pawn PSQT1 (Q20).
pub fn buildZqbbScreluHybridTestBlob(allocator: std.mem.Allocator) ![]u8 {
    const kb: usize = 16;
    const h: usize = 128;
    const nb: usize = 8;
    const pb: usize = 8;
    const l2n: usize = 16;
    const l3n: usize = 32;
    const inputs: usize = INPUTS * kb;
    const threats_n: usize = MAX_FULL_THREAT_INPUTS;
    const pawns_n: usize = MAX_PAWN_INPUTS;
    const tp_rows: usize = threats_n + pawns_n;

    const body = (inputs * h + h) * @sizeOf(i16) +
        nb * (l2n * h) +
        nb * (l2n + l3n * l2n + l3n + l3n + 1) * @sizeOf(f32) +
        tp_rows * h +
        (inputs * pb + tp_rows + pb) * @sizeOf(f32);
    const buf = try allocator.alloc(u8, headerB_bytes + body);
    var idx: usize = 0;

    const putU32 = struct {
        fn f(b: []u8, p: *usize, v: u32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI32 = struct {
        fn f(b: []u8, p: *usize, v: i32) void {
            std.mem.writeInt(i32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI16 = struct {
        fn f(b: []u8, p: *usize, v: i16) void {
            std.mem.writeInt(i16, b[p.*..][0..2], v, .little);
            p.* += 2;
        }
    }.f;
    const putF32 = struct {
        fn f(b: []u8, p: *usize, v: f32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], @bitCast(v), .little);
            p.* += 4;
        }
    }.f;

    @memcpy(buf[0..4], MAGIC_B);
    idx += 4;
    for ([_]u32{
        @intCast(inputs),             @intCast(h),   @intCast(nb),        @intCast(kb),      1,
        @intCast(l2n),                @intCast(l3n), @intCast(threats_n), @intCast(pawns_n), pawnpairs_mod.LAYOUT_ID,
        @intCast(0x200 | 0x100 | pb),
    }) |v| putU32(buf, &idx, v);
    for ([_]i32{ 400, 255, 64 }) |v| putI32(buf, &idx, v);
    const layout = [32]u8{
        0,  1,  2,  3,  4,  5,  6,  7,  8,  8,  9,  9,  10, 10, 11, 11,
        12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15,
    };
    const tbl = expandMirrorTable(layout);
    @memcpy(buf[idx .. idx + 64], &tbl);
    idx += 64;
    std.debug.assert(idx == headerB_bytes);

    var rng: u64 = 0x29bb_0308_5eed;
    const nextU = struct {
        fn f(s: *u64) u64 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return s.* >> 33;
        }
    }.f;
    const nextF = struct {
        fn f(s: *u64, amp: f32) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u: i32 = @as(i32, @intCast((s.* >> 48) & 1023)) - 512;
            return (@as(f32, @floatFromInt(u)) / 512.0) * amp;
        }
    }.f;

    for (0..inputs * h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 21)) - 10);
    for (0..h) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 120)) + 20);
    for (0..nb) |b| {
        const live_rows: usize = if (b >= 5) 8 else 12;
        for (0..l2n) |r| {
            for (0..h) |_| {
                buf[idx] = if (r < live_rows) @bitCast(@as(i8, @intCast(nextU(&rng) % 64)) - 32) else 0;
                idx += 1;
            }
        }
    }
    for (0..nb * l2n) |_| putF32(buf, &idx, nextF(&rng, 0.5));
    for (0..nb * l3n * l2n) |_| putF32(buf, &idx, nextF(&rng, 0.25));
    for (0..nb * l3n) |_| putF32(buf, &idx, nextF(&rng, 0.4));
    for (0..nb * l3n) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    for (0..nb) |_| putF32(buf, &idx, nextF(&rng, 0.3));
    for (0..threats_n * h) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5);
        idx += 1;
    }
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..h) |_| {
            buf[idx] = if (live) @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5) else 0;
            idx += 1;
        }
    }
    for (0..inputs * pb) |_| putF32(buf, &idx, nextF(&rng, 0.8));
    for (0..tp_rows) |r| {
        const is_dead_pawn = (r >= threats_n) and !pawnpairs_mod.LIVE[r - threats_n];
        putF32(buf, &idx, if (is_dead_pawn) 0.0 else nextF(&rng, 0.3));
    }
    for (0..pb) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    std.debug.assert(idx == buf.len);
    return buf;
}

test "nnue768 ZQBB hybrid PSQT (HalfKA PSQT8 + Threat/Pawn PSQT1) matches independent scalar reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const blob = try buildZqbbHybridTestBlob(allocator);
    defer allocator.free(blob);
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);

    try std.testing.expect(net.dual_head);
    try std.testing.expect(net.full_threats);
    try std.testing.expect(net.threat_psqt_shared);
    try std.testing.expectEqual(@as(usize, 8), net.psqt_buckets);
    try std.testing.expectEqual(@as(u6, 12), net.psqt_q);
    try std.testing.expectEqual(INPUTS * 16 * 8 + MAX_BUCKETS, net.psqtw16.len);
    try std.testing.expectEqual(MAX_FULL_THREAT_INPUTS + MAX_PAWN_INPUTS + MAX_BUCKETS, net.psqtw.len);

    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        const pc: usize = @popCount(pos.occupancy());
        const bkt = net.bucketIndex(pc);
        const stm = pos.side_to_move;

        const h = net.hidden;
        const half = h / 2;
        var x: [MAX_HIDDEN]u8 = undefined;
        const us = if (stm == .white) &acc.white else &acc.black;
        const them = if (stm == .white) &acc.black else &acc.white;
        for (0..half) |i| {
            const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
            const ub: i32 = std.math.clamp(@as(i32, us[i + half]), 0, net.qa);
            x[i] = @intCast((ua * ub) >> 8);
            const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
            const tb: i32 = std.math.clamp(@as(i32, them[i + half]), 0, net.qa);
            x[half + i] = @intCast((ta * tb) >> 8);
        }
        const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
        const l2n = net.l2_size;
        const l3n = net.l3_size;
        const l2_in = 2 * l2n;
        const l3_in = 2 * l3n + l2n;
        var a1: [64]f32 = undefined;
        for (0..l2n) |r| {
            var dot: i32 = 0;
            const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
            for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
            const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
            const t = std.math.clamp(z1, -1.0, 1.0);
            a1[r] = t;
            a1[l2n + r] = t * t;
        }
        var a2: [96]f32 = undefined;
        for (0..l3n) |r| {
            var z2: f32 = net.l2_bias[bkt * l3n + r];
            const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
            for (0..l2_in) |c| z2 += a1[c] * row[c];
            const u = std.math.clamp(z2, -1.0, 1.0);
            a2[r] = u;
            a2[l3n + r] = u * u;
        }
        @memcpy(a2[2 * l3n ..][0..l2n], a1[0..l2n]);
        const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
        const h_sum = if (stm == .white) acc.psqt_hw[bkt] else acc.psqt_hb[bkt];
        const t_sum = if (stm == .white) acc.psqt_tw[0] else acc.psqt_tb[0];
        const psqt = net.psqtb[bkt] + (h_sum << (PSQT_Q - net.psqt_q)) + t_sum;
        const want = combineOutput(net, z3, psqt, 44);
        const got_ref = evaluate(net, &pos, 44);
        const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
        try std.testing.expectEqual(got_ref, got_inc);
        try std.testing.expect(@abs(want - got_inc) <= 1);
    }
}

test "nnue768 ZQBB single-pass L1=8 dual-head + hybrid PSQT matches independent scalar reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const blob = try buildZqbbDual8TestBlob(allocator);
    defer allocator.free(blob);
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);

    try std.testing.expect(net.dual_head);
    try std.testing.expect(net.full_threats);
    try std.testing.expect(net.threat_psqt_shared);
    try std.testing.expectEqual(@as(usize, 8), net.l2_size);
    try std.testing.expectEqual(@as(usize, 32), net.l3_size);
    try std.testing.expectEqual(@as(usize, 8), net.psqt_buckets);
    if (comptime L1_FUSED_AVX2) {
        try std.testing.expectEqual(net.buckets * 8 * net.hidden, net.l1_fused.len);
        for (0..net.buckets) |b| try std.testing.expect(net.l1_dual_residual[b].ok);
    }

    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        const pc: usize = @popCount(pos.occupancy());
        const bkt = net.bucketIndex(pc);
        const stm = pos.side_to_move;

        const h = net.hidden;
        const half = h / 2;
        var x: [MAX_HIDDEN]u8 = undefined;
        const us = if (stm == .white) &acc.white else &acc.black;
        const them = if (stm == .white) &acc.black else &acc.white;
        for (0..half) |i| {
            const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
            const ub: i32 = std.math.clamp(@as(i32, us[i + half]), 0, net.qa);
            x[i] = @intCast((ua * ub) >> 8);
            const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
            const tb: i32 = std.math.clamp(@as(i32, them[i + half]), 0, net.qa);
            x[half + i] = @intCast((ta * tb) >> 8);
        }
        const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
        const l2n: usize = 8;
        const l3n: usize = 32;
        const l2_in: usize = 2 * l2n;
        const l3_in: usize = 2 * l3n + l2n;
        var a1: [16]f32 = undefined;
        for (0..l2n) |r| {
            var dot: i32 = 0;
            const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
            for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
            const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
            const t = std.math.clamp(z1, -1.0, 1.0);
            a1[r] = t;
            a1[l2n + r] = t * t;
        }
        var a2: [72]f32 = undefined;
        for (0..l3n) |r| {
            var z2: f32 = net.l2_bias[bkt * l3n + r];
            const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
            for (0..l2_in) |c| z2 += a1[c] * row[c];
            const u = std.math.clamp(z2, -1.0, 1.0);
            a2[r] = u;
            a2[l3n + r] = u * u;
        }
        @memcpy(a2[2 * l3n ..][0..l2n], a1[0..l2n]);
        const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
        const h_sum = if (stm == .white) acc.psqt_hw[bkt] else acc.psqt_hb[bkt];
        const t_sum = if (stm == .white) acc.psqt_tw[0] else acc.psqt_tb[0];
        const psqt = net.psqtb[bkt] + (h_sum << (PSQT_Q - net.psqt_q)) + t_sum;
        const want = combineOutput(net, z3, psqt, 44);
        const got_ref = evaluate(net, &pos, 44);
        const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
        try std.testing.expectEqual(got_ref, got_inc);
        try std.testing.expect(@abs(want - got_inc) <= 1);
    }
}

test "nnue768 ZQBB adaptive Dual16 (L2=32 and L2=64, rows 8/12/16) matches independent scalar reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    inline for (.{ @as(usize, 32), @as(usize, 64) }) |l2_w| {
        const blob = try buildZqbbDual16AdaptiveTestBlob(allocator, l2_w);
        defer allocator.free(blob);
        const net = try loadFromBytes(allocator, blob);
        defer net.destroy(allocator);

        try std.testing.expect(net.dual_head);
        try std.testing.expect(net.full_threats);
        try std.testing.expect(net.threat_psqt_shared);
        try std.testing.expectEqual(@as(usize, 16), net.l2_size);
        try std.testing.expectEqual(l2_w, net.l3_size);
        const want_rows = if (l2_w == 64)
            [8]u8{ 16, 16, 16, 16, 16, 12, 12, 8 }
        else
            [8]u8{ 12, 16, 16, 12, 12, 8, 8, 8 };
        for (0..8) |b| try std.testing.expectEqual(want_rows[b], net.l1_dual_residual[b].rows);
        if (comptime L1_FUSED_AVX2) {
            try std.testing.expectEqual(net.buckets * 16 * net.hidden, net.l1_fused.len);
            for (0..net.buckets) |b| {
                try std.testing.expect(net.l1_dual_residual[b].ok);
                if ((b & 1) == 0) try std.testing.expect(net.l1_dual_residual[b].count >= 1);
            }
        }

        for (zqba_test_fens) |f| {
            const pos = try fen.parse(f);
            var acc: Accumulator = undefined;
            acc.refresh(net, &pos);
            const pc: usize = @popCount(pos.occupancy());
            const bkt = net.bucketIndex(pc);
            const stm = pos.side_to_move;

            const h = net.hidden;
            const half = h / 2;
            var x: [MAX_HIDDEN]u8 = undefined;
            const us = if (stm == .white) &acc.white else &acc.black;
            const them = if (stm == .white) &acc.black else &acc.white;
            for (0..half) |i| {
                const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
                const ub: i32 = std.math.clamp(@as(i32, us[i + half]), 0, net.qa);
                x[i] = @intCast((ua * ub) >> 8);
                const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
                const tb: i32 = std.math.clamp(@as(i32, them[i + half]), 0, net.qa);
                x[half + i] = @intCast((ta * tb) >> 8);
            }
            const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
            const l2n: usize = 16;
            const l3n: usize = l2_w;
            const l2_in: usize = 2 * l2n;
            const l3_in: usize = 2 * l3n + l2n;
            var a1: [32]f32 = undefined;
            for (0..l2n) |r| {
                var dot: i32 = 0;
                const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
                for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
                const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
                const t = std.math.clamp(z1, -1.0, 1.0);
                a1[r] = t;
                a1[l2n + r] = t * t;
            }
            var a2: [2 * 64 + 16]f32 = undefined;
            for (0..l3n) |r| {
                var z2: f32 = net.l2_bias[bkt * l3n + r];
                const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
                for (0..l2_in) |c| z2 += a1[c] * row[c];
                const u = std.math.clamp(z2, -1.0, 1.0);
                a2[r] = u;
                a2[l3n + r] = u * u;
            }
            @memcpy(a2[2 * l3n ..][0..l2n], a1[0..l2n]);
            const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
            const h_sum = if (stm == .white) acc.psqt_hw[bkt] else acc.psqt_hb[bkt];
            const t_sum = if (stm == .white) acc.psqt_tw[0] else acc.psqt_tb[0];
            const psqt = net.psqtb[bkt] + (h_sum << (PSQT_Q - net.psqt_q)) + t_sum;
            const want = combineOutput(net, z3, psqt, 44);
            const got_ref = evaluate(net, &pos, 44);
            const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
            try std.testing.expectEqual(got_ref, got_inc);
            try std.testing.expect(@abs(want - got_inc) <= 1);
        }
    }
}

test "nnue768 ZQBB adaptive Dual16 Bipolar SCReLU (0x508, L2=32 and L2=64) matches scalar reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    inline for (.{ @as(usize, 32), @as(usize, 64) }) |l2_w| {
        const blob = try buildZqbbDual16BipolarTestBlob(allocator, l2_w);
        defer allocator.free(blob);
        const net = try loadFromBytes(allocator, blob);
        defer net.destroy(allocator);

        try std.testing.expect(net.dual_head);
        try std.testing.expect(net.bipolar_head);
        try std.testing.expect(net.full_threats);
        try std.testing.expect(net.threat_psqt_shared);
        try std.testing.expectEqual(@as(usize, 16), net.l2_size);
        try std.testing.expectEqual(l2_w, net.l3_size);
        if (comptime L1_FUSED_AVX2) {
            try std.testing.expectEqual(net.buckets * 16 * net.hidden, net.l1_fused.len);
            for (0..net.buckets) |b| try std.testing.expect(net.l1_dual_residual[b].ok);
        }

        for (zqba_test_fens) |f| {
            const pos = try fen.parse(f);
            var acc: Accumulator = undefined;
            acc.refresh(net, &pos);
            const pc: usize = @popCount(pos.occupancy());
            const bkt = net.bucketIndex(pc);
            const stm = pos.side_to_move;

            const h = net.hidden;
            const half = h / 2;
            var x: [MAX_HIDDEN]u8 = undefined;
            const us = if (stm == .white) &acc.white else &acc.black;
            const them = if (stm == .white) &acc.black else &acc.white;
            for (0..half) |i| {
                const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
                const ub: i32 = std.math.clamp(@as(i32, us[i + half]), 0, net.qa);
                x[i] = @intCast((ua * ub) >> 8);
                const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
                const tb: i32 = std.math.clamp(@as(i32, them[i + half]), 0, net.qa);
                x[half + i] = @intCast((ta * tb) >> 8);
            }
            const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
            const l2n: usize = 16;
            const l3n: usize = l2_w;
            const l2_in: usize = 2 * l2n;
            const l3_in: usize = 2 * l3n + l2n;
            var t_skip: [16]f32 = undefined;
            var a1: [32]f32 = undefined;
            for (0..l2n) |r| {
                var dot: i32 = 0;
                const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
                for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
                const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
                const t = std.math.clamp(z1, -1.0, 1.0);
                t_skip[r] = t;
                const p = @max(t, 0.0);
                const n = @min(t, 0.0);
                a1[r] = p * p;
                a1[l2n + r] = n * n;
            }
            var a2: [2 * 64 + 16]f32 = undefined;
            for (0..l3n) |r| {
                var z2: f32 = net.l2_bias[bkt * l3n + r];
                const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
                for (0..l2_in) |c| z2 += a1[c] * row[c];
                const u = std.math.clamp(z2, -1.0, 1.0);
                const p = @max(u, 0.0);
                const n = @min(u, 0.0);
                a2[r] = p * p;
                a2[l3n + r] = n * n;
            }
            @memcpy(a2[2 * l3n ..][0..l2n], t_skip[0..l2n]);
            const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
            const h_sum = if (stm == .white) acc.psqt_hw[bkt] else acc.psqt_hb[bkt];
            const t_sum = if (stm == .white) acc.psqt_tw[0] else acc.psqt_tb[0];
            const psqt = net.psqtb[bkt] + (h_sum << (PSQT_Q - net.psqt_q)) + t_sum;
            const want = combineOutput(net, z3, psqt, 44);
            const got_ref = evaluate(net, &pos, 44);
            const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
            try std.testing.expectEqual(got_ref, got_inc);
            try std.testing.expect(@abs(want - got_inc) <= 1);
        }
    }
}

test "nnue768 ZQBB PosSkip (0x708, L1=16, L2=32) matches scalar reference" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const l2_w: usize = 32;
    const blob = try buildZqbbPosSkipTestBlob(allocator, l2_w);
    defer allocator.free(blob);
    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);

    try std.testing.expect(net.dual_head);
    try std.testing.expect(!net.bipolar_head);
    try std.testing.expect(net.posskip_head);
    try std.testing.expect(net.full_threats);
    try std.testing.expect(net.threat_psqt_shared);
    try std.testing.expectEqual(@as(usize, 16), net.l2_size);
    try std.testing.expectEqual(l2_w, net.l3_size);
    if (comptime L1_FUSED_AVX2) {
        try std.testing.expectEqual(net.buckets * 16 * net.hidden, net.l1_fused.len);
        for (0..net.buckets) |b| try std.testing.expect(net.l1_dual_residual[b].ok);
    }

    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        const pc: usize = @popCount(pos.occupancy());
        const bkt = net.bucketIndex(pc);
        const stm = pos.side_to_move;

        const h = net.hidden;
        const half = h / 2;
        var x: [MAX_HIDDEN]u8 = undefined;
        const us = if (stm == .white) &acc.white else &acc.black;
        const them = if (stm == .white) &acc.black else &acc.white;
        for (0..half) |i| {
            const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
            const ub: i32 = std.math.clamp(@as(i32, us[i + half]), 0, net.qa);
            x[i] = @intCast((ua * ub) >> 8);
            const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
            const tb: i32 = std.math.clamp(@as(i32, them[i + half]), 0, net.qa);
            x[half + i] = @intCast((ta * tb) >> 8);
        }
        const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
        const l2n: usize = 16;
        const l3n: usize = l2_w;
        const l2_in: usize = 2 * l2n;
        const l3_in: usize = l3n + l2n;
        var c1: [16]f32 = undefined;
        var a1: [32]f32 = undefined;
        for (0..l2n) |r| {
            var dot: i32 = 0;
            const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
            for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
            const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
            const c = std.math.clamp(z1, 0.0, 1.0);
            c1[r] = c;
            a1[r] = c;
            a1[l2n + r] = c * c;
        }
        var a2: [32 + 16]f32 = undefined;
        for (0..l3n) |r| {
            var z2: f32 = net.l2_bias[bkt * l3n + r];
            const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
            for (0..l2_in) |c| z2 += a1[c] * row[c];
            const u = std.math.clamp(z2, 0.0, 1.0);
            a2[r] = u * u;
        }
        @memcpy(a2[l3n..][0..l2n], c1[0..l2n]);
        const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
        const h_sum = if (stm == .white) acc.psqt_hw[bkt] else acc.psqt_hb[bkt];
        const t_sum = if (stm == .white) acc.psqt_tw[0] else acc.psqt_tb[0];
        const psqt = net.psqtb[bkt] + (h_sum << (PSQT_Q - net.psqt_q)) + t_sum;
        const want = combineOutput(net, z3, psqt, 44);
        const got_ref = evaluate(net, &pos, 44);
        const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
        try std.testing.expectEqual(got_ref, got_inc);
        try std.testing.expect(@abs(want - got_inc) <= 1);
    }
}

/// Synthetic ZQBC v3 test blob: split-width asymmetric FT (`ft_a=256, ft_b=128 -> h=384`),
/// 32 king buckets, PosSkip head (`L1=16, L2=32`, `QB=128`), rounded pairwise (`0x800`),
/// and hybrid PSQT (8-bucket HalfKA+PP1 Q12/Q11 + 1-bucket shared Threat Q20).
/// Forces 80 overflowing 4-byte lane groups on B0 (exceeding old DUAL_RES_MAX=64),
/// 2 on B6 (`rows=8, count>0`), and 0 on B7 (`rows=8, count=0`).
pub fn buildZqbcTestBlob(allocator: std.mem.Allocator) ![]u8 {
    const ft_a: usize = 256;
    const ft_b: usize = 128;
    const h: usize = ft_a + ft_b;
    const kb: usize = 32;
    const nb: usize = 8;
    const pb: usize = 8;
    const l2n: usize = 16;
    const l3n: usize = 32;
    const l2_in: usize = 2 * l2n;
    const l3_in: usize = l3n + l2n;
    const inputs: usize = INPUTS * kb;
    const threats_n: usize = MAX_FULL_THREAT_INPUTS;
    const pawns_n: usize = MAX_PAWN_INPUTS;
    const hp_rows: usize = inputs + pawns_n;
    const budget = [8]usize{ 16, 16, 12, 12, 16, 12, 8, 8 };

    const body =
        (inputs * h + h) * @sizeOf(i16) +
        pawns_n * h +
        threats_n * ft_a +
        nb * l2n * h +
        nb * (l2n + l3n * l2_in + l3n + l3_in + 1) * @sizeOf(f32) +
        (hp_rows * pb + pb + threats_n) * @sizeOf(f32);
    const buf = try allocator.alloc(u8, headerC_bytes + body);
    var idx: usize = 0;

    const putU32 = struct {
        fn f(b: []u8, p: *usize, v: u32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI32 = struct {
        fn f(b: []u8, p: *usize, v: i32) void {
            std.mem.writeInt(i32, b[p.*..][0..4], v, .little);
            p.* += 4;
        }
    }.f;
    const putI16 = struct {
        fn f(b: []u8, p: *usize, v: i16) void {
            std.mem.writeInt(i16, b[p.*..][0..2], v, .little);
            p.* += 2;
        }
    }.f;
    const putF32 = struct {
        fn f(b: []u8, p: *usize, v: f32) void {
            std.mem.writeInt(u32, b[p.*..][0..4], @bitCast(v), .little);
            p.* += 4;
        }
    }.f;

    @memcpy(buf[0..4], MAGIC_C);
    idx += 4;
    for ([_]u32{
        1,                   @intCast(ft_a),    @intCast(ft_b), @intCast(kb),
        @intCast(threats_n), @intCast(pawns_n), @intCast(nb),   @intCast(l2n),
        @intCast(l3n),       @intCast(pb),      0x0F08,
    }) |v| putU32(buf, &idx, v);
    for ([_]i32{ 400, 255, 128, 0 }) |v| putI32(buf, &idx, v);
    for (0..32) |i| {
        buf[idx] = @intCast(i);
        idx += 1;
    }
    std.debug.assert(idx == headerC_bytes);

    var rng: u64 = 0x29bc_0384_5eed;
    const nextU = struct {
        fn f(s: *u64) u64 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return s.* >> 33;
        }
    }.f;
    const nextF = struct {
        fn f(s: *u64, amp: f32) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u: i32 = @as(i32, @intCast((s.* >> 48) & 1023)) - 512;
            return (@as(f32, @floatFromInt(u)) / 512.0) * amp;
        }
    }.f;

    // hk_a, l0ab, hk_b, l0bb
    for (0..inputs * ft_a) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 21)) - 10);
    for (0..ft_a) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 120)) + 20);
    for (0..inputs * ft_b) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 21)) - 10);
    for (0..ft_b) |_| putI16(buf, &idx, @as(i16, @intCast(nextU(&rng) % 120)) + 20);
    // pawn_a, pawn_b (210 dead PP1 rows zeroed)
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..ft_a) |_| {
            buf[idx] = if (live) @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5) else 0;
            idx += 1;
        }
    }
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..ft_b) |_| {
            buf[idx] = if (live) @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5) else 0;
            idx += 1;
        }
    }
    // l0thw (threat_inputs * ft_a ONLY)
    for (0..threats_n * ft_a) |_| {
        buf[idx] = @bitCast(@as(i8, @intCast(nextU(&rng) % 11)) - 5);
        idx += 1;
    }
    // l1w (QB=128): B0 forces 80 overflowing 4-byte groups (> old cap 64); B6 forces 2; B7 forces 0.
    for (0..nb) |b| {
        const live_rows = budget[b];
        for (0..l2n) |r| {
            for (0..h) |c| {
                var q: i8 = 0;
                if (r < live_rows) {
                    if (b == 0 and r == 0 and c < 320) {
                        q = 70;
                    } else if (b == 6 and r == 0 and (c == 0 or c == 1 or c == 32 or c == 33 or c == 2 or c == 3 or c == 34 or c == 35)) {
                        q = 70;
                    } else {
                        q = @as(i8, @intCast(nextU(&rng) % 48)) - 24;
                    }
                }
                buf[idx] = @bitCast(q);
                idx += 1;
            }
        }
    }
    for (0..nb) |b| {
        for (0..l2n) |r| putF32(buf, &idx, if (r < budget[b]) nextF(&rng, 0.5) else 0.0);
    }
    for (0..nb * l3n * l2_in) |_| putF32(buf, &idx, nextF(&rng, 0.25));
    for (0..nb * l3n) |_| putF32(buf, &idx, nextF(&rng, 0.4));
    for (0..nb * l3_in) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    for (0..nb) |_| putF32(buf, &idx, nextF(&rng, 0.3));
    // psqt_hp (HalfKA + PP1, 8 buckets each; dead PP1 rows zeroed), psqt_hpb[8], psqt_thw[60144]
    for (0..inputs * pb) |_| putF32(buf, &idx, nextF(&rng, 0.8));
    for (0..pawns_n) |p| {
        const live = pawnpairs_mod.LIVE[p];
        for (0..pb) |_| putF32(buf, &idx, if (live) nextF(&rng, 0.4) else 0.0);
    }
    for (0..pb) |_| putF32(buf, &idx, nextF(&rng, 0.2));
    for (0..threats_n) |_| putF32(buf, &idx, nextF(&rng, 0.3));
    std.debug.assert(idx == buf.len);
    return buf;
}

test "nnue768 rounded pairwise vpmulhrsw(a<<7, b) matches ((a*b)+128)>>8 for all 65,536 pairs" {
    if (comptime !L1_FUSED_AVX2) return error.SkipZigTest;
    const qa16: @Vector(16, i16) = @splat(255);
    var acc: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
    // Verify all 256 x 256 in-range pairs + out-of-range clamp boundaries.
    var a_val: usize = 0;
    while (a_val < 256) : (a_val += 1) {
        var b_base: usize = 0;
        while (b_base < 256) : (b_base += 32) {
            for (0..32) |k| {
                acc[k] = @intCast(a_val);
                acc[32 + k] = @intCast(b_base + k);
            }
            const packed_v = act32PackedImpl(true, &acc, 0, 32, qa16);
            const packed_arr: [32]u8 = packed_v;
            for (0..32) |k| {
                const want: u8 = @intCast((a_val * (b_base + k) + 128) >> 8);
                try std.testing.expectEqual(want, packed_arr[perm32Offset(k)]);
            }
        }
    }
    // Clamp edges: negative -> 0, >255 -> 255.
    const edge_a = [_]i16{ -32768, -1, 0, 1, 128, 255, 256, 32767 };
    const edge_b = [_]i16{ 32767, 256, 255, 128, 1, 0, -1, -32768 };
    for (0..32) |k| {
        acc[k] = edge_a[k % edge_a.len];
        acc[32 + k] = edge_b[k % edge_b.len];
    }
    const packed_edge: [32]u8 = act32PackedImpl(true, &acc, 0, 32, qa16);
    for (0..32) |k| {
        const ca: i32 = std.math.clamp(@as(i32, acc[k]), 0, 255);
        const cb: i32 = std.math.clamp(@as(i32, acc[32 + k]), 0, 255);
        const want: u8 = @intCast((ca * cb + 128) >> 8);
        try std.testing.expectEqual(want, packed_edge[perm32Offset(k)]);
    }
}

test "nnue768 ZQBC v3 split-FT (32-KB, PosSkip, QB=128, rounded pairwise, hybrid PSQT) matches scalar and AVX2/VNNI fused" {
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;
    const blob = try buildZqbcTestBlob(allocator);
    defer allocator.free(blob);

    // Reject malformed headers / payloads fail-closed.
    {
        var bad = try allocator.dupe(u8, blob);
        defer allocator.free(bad);
        bad[4] = 2; // version=2
        try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, bad));
        bad[4] = 1;
        bad[44] = 0x00; // bad flags
        try std.testing.expectError(error.UnsupportedShape, loadFromBytes(allocator, bad));
        try std.testing.expectError(error.TruncatedFile, loadFromBytes(allocator, blob[0 .. blob.len - 1]));
    }

    const net = try loadFromBytes(allocator, blob);
    defer net.destroy(allocator);

    try std.testing.expectEqual(@as(usize, 32), net.king_buckets);
    try std.testing.expectEqual(@as(usize, 384), net.hidden);
    try std.testing.expectEqual(@as(usize, 256), net.threat_hidden);
    try std.testing.expect(net.dual_head);
    try std.testing.expect(!net.bipolar_head);
    try std.testing.expect(net.posskip_head);
    try std.testing.expect(net.rounded_pairwise);
    try std.testing.expect(net.full_threats);
    try std.testing.expect(net.threat_psqt_shared);
    try std.testing.expect(net.pawn_psqt_bucketed);
    try std.testing.expectEqual(@as(i32, 128), net.qb);

    // Build a forced pure-AVX2 fused copy (use_vnni=false) to verify >64 residual
    // groups on B0 (80 groups > old cap 64), 2 on B6, and 0 on B7 even on AVX-VNNI CPUs.
    const net_avx2 = try loadFromBytesInner(allocator, blob);
    defer net_avx2.destroy(allocator);
    initL1FusedDualWithVnni(DUAL16_L1, net_avx2, allocator, false);

    if (comptime L1_FUSED_AVX2) {
        try std.testing.expectEqual(net.buckets * 16 * net.hidden, net.l1_fused.len);
        for (0..net.buckets) |b| try std.testing.expect(net.l1_dual_residual[b].ok);
        if (cpuHasAvxVnni()) {
            try std.testing.expect(net.l1_avxvnni);
            try std.testing.expectEqual(@as(usize, 0), net.l1_res_w.len);
            for (0..net.buckets) |b| try std.testing.expectEqual(@as(u16, 0), net.l1_dual_residual[b].count);
        }
        try std.testing.expect(!net_avx2.l1_avxvnni);
        try std.testing.expectEqual(net_avx2.buckets * 16 * net_avx2.hidden, net_avx2.l1_fused.len);
        for (0..net_avx2.buckets) |b| try std.testing.expect(net_avx2.l1_dual_residual[b].ok);
        try std.testing.expect(net_avx2.l1_dual_residual[0].count >= 80);
        try std.testing.expect(net_avx2.l1_dual_residual[6].count >= 2);
        try std.testing.expectEqual(@as(u16, 0), net_avx2.l1_dual_residual[7].count);
    }

    for (zqba_test_fens) |f| {
        const pos = try fen.parse(f);
        var acc: Accumulator = undefined;
        acc.refresh(net, &pos);
        const pc: usize = @popCount(pos.occupancy());
        const bkt = net.bucketIndex(pc);
        const stm = pos.side_to_move;

        // Exact scalar reference for split-width + rounded pairwise + PosSkip + hybrid PSQT.
        const h = net.hidden;
        const ft_a = net.threat_hidden;
        const ft_b = h - ft_a;
        const ha = ft_a / 2;
        const hb = ft_b / 2;
        var x: [MAX_HIDDEN]u8 = undefined;
        const us = if (stm == .white) &acc.white else &acc.black;
        const them = if (stm == .white) &acc.black else &acc.white;
        for (0..ha) |i| {
            const ua: i32 = std.math.clamp(@as(i32, us[i]), 0, net.qa);
            const ub: i32 = std.math.clamp(@as(i32, us[i + ha]), 0, net.qa);
            x[i] = @intCast((ua * ub + 128) >> 8);
            const ta: i32 = std.math.clamp(@as(i32, them[i]), 0, net.qa);
            const tb: i32 = std.math.clamp(@as(i32, them[i + ha]), 0, net.qa);
            x[ha + hb + i] = @intCast((ta * tb + 128) >> 8);
        }
        for (0..hb) |i| {
            const ua: i32 = std.math.clamp(@as(i32, us[ft_a + i]), 0, net.qa);
            const ub: i32 = std.math.clamp(@as(i32, us[ft_a + i + hb]), 0, net.qa);
            x[ha + i] = @intCast((ua * ub + 128) >> 8);
            const ta: i32 = std.math.clamp(@as(i32, them[ft_a + i]), 0, net.qa);
            const tb: i32 = std.math.clamp(@as(i32, them[ft_a + i + hb]), 0, net.qa);
            x[ha + hb + ha + i] = @intCast((ta * tb + 128) >> 8);
        }
        const deq: f32 = 256.0 / (@as(f32, @floatFromInt(net.qb)) * @as(f32, @floatFromInt(net.qa)) * @as(f32, @floatFromInt(net.qa)));
        const l2n: usize = 16;
        const l3n: usize = 32;
        const l2_in: usize = 2 * l2n;
        const l3_in: usize = l3n + l2n;
        var c1: [16]f32 = undefined;
        var a1: [32]f32 = undefined;
        for (0..l2n) |r| {
            var dot: i32 = 0;
            const row = net.l1_weights[(bkt * l2n + r) * h ..][0..h];
            for (0..h) |c| dot += @as(i32, row[c]) * @as(i32, x[c]);
            const z1 = @as(f32, @floatFromInt(dot)) * deq + net.l1_bias[bkt * l2n + r];
            const c = std.math.clamp(z1, 0.0, 1.0);
            c1[r] = c;
            a1[r] = c;
            a1[l2n + r] = c * c;
        }
        var a2: [32 + 16]f32 = undefined;
        for (0..l3n) |r| {
            var z2: f32 = net.l2_bias[bkt * l3n + r];
            const row = net.l2_weights[(bkt * l3n + r) * l2_in ..][0..l2_in];
            for (0..l2_in) |c| z2 += a1[c] * row[c];
            const u = std.math.clamp(z2, 0.0, 1.0);
            a2[r] = u * u;
        }
        @memcpy(a2[l3n..][0..l2n], c1[0..l2n]);
        const z3 = net.l3_bias[bkt] + dotF(net.l3_weights[bkt * l3_in ..][0..l3_in], a2[0..l3_in]);
        const h_sum = if (stm == .white) acc.psqt_hw[bkt] else acc.psqt_hb[bkt];
        const t_vec = if (stm == .white) &acc.psqt_tw else &acc.psqt_tb;
        const psqt = net.psqtb[bkt] + ((h_sum + t_vec[bkt]) << (PSQT_Q - net.psqt_q)) + t_vec[8];
        const want = combineOutput(net, z3, psqt, 44);
        var acc_avx2: Accumulator = undefined;
        acc_avx2.refresh(net_avx2, &pos);
        const got_ref = evaluate(net, &pos, 44);
        const got_inc = evaluateFull9Incremental(net, &acc, &pos, 44);
        const got_avx2 = evaluateFull9Incremental(net_avx2, &acc_avx2, &pos, 44);
        const got_unfused = evaluateFull9Unfused(net, &acc, stm, pc, psqt, 44);
        try std.testing.expectEqual(got_ref, got_inc);
        try std.testing.expectEqual(got_ref, got_avx2);
        try std.testing.expectEqual(got_ref, got_unfused);
        try std.testing.expect(@abs(want - got_inc) <= 1);
    }
}

test "nnue768 AVX-512BW vnniAct64 rounded pairwise vpmulhrsw matches ((a*b)+128)>>8 for all 65,536 pairs" {
    if (comptime !(has_avx512bw_512 and builtin.zig_backend == .stage2_llvm)) return error.SkipZigTest;
    const qa16: @Vector(32, i16) = @splat(255);
    const zero16: @Vector(32, i16) = @splat(0);
    var acc: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
    var a_val: usize = 0;
    while (a_val < 256) : (a_val += 1) {
        var b_base: usize = 0;
        while (b_base < 256) : (b_base += 64) {
            for (0..64) |k| {
                acc[k] = @intCast(a_val);
                acc[64 + k] = @intCast(b_base + k);
            }
            const out: [64]u8 = vnniAct64(true, &acc, 0, 64, qa16, zero16);
            for (0..64) |k| {
                const want: u8 = @intCast((a_val * (b_base + k) + 128) >> 8);
                try std.testing.expectEqual(want, out[k]);
            }
        }
    }
    const edge_a = [_]i16{ -32768, -1, 0, 1, 128, 255, 256, 32767 };
    const edge_b = [_]i16{ 32767, 256, 255, 128, 1, 0, -1, -32768 };
    for (0..64) |k| {
        acc[k] = edge_a[k % edge_a.len];
        acc[64 + k] = edge_b[k % edge_b.len];
    }
    const out_edge: [64]u8 = vnniAct64(true, &acc, 0, 64, qa16, zero16);
    for (0..64) |k| {
        const ca: i32 = std.math.clamp(@as(i32, acc[k]), 0, 255);
        const cb: i32 = std.math.clamp(@as(i32, acc[64 + k]), 0, 255);
        const want: u8 = @intCast((ca * cb + 128) >> 8);
        try std.testing.expectEqual(want, out_edge[k]);
    }
}

test "nnue768 AVX2 act32PackedImpl rounded negative-clamp elimination matches reference across all i16 hi values" {
    if (comptime !(has_avx2 and builtin.zig_backend == .stage2_llvm)) return error.SkipZigTest;
    const qa16: @Vector(16, i16) = @splat(255);
    var acc: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
    // Unpermute vpackuswb lane order: [0..7, 16..23, 8..15, 24..31].
    const inv_perm = [32]usize{
        0,  1,  2,  3,  4,  5,  6,  7,
        16, 17, 18, 19, 20, 21, 22, 23,
        8,  9,  10, 11, 12, 13, 14, 15,
        24, 25, 26, 27, 28, 29, 30, 31,
    };
    const critical_a = [_]i16{ -32768, -1, 0, 1, 2, 127, 128, 181, 254, 255, 256, 32767 };
    for (critical_a) |a_val| {
        var b_i32: i32 = -32768;
        while (b_i32 <= 32767) : (b_i32 += 32) {
            for (0..32) |k| {
                acc[k] = a_val;
                acc[32 + k] = @intCast(b_i32 + @as(i32, @intCast(k)));
            }
            const out: [32]u8 = act32PackedImpl(true, &acc, 0, 32, qa16);
            for (0..32) |k| {
                const ca: i32 = std.math.clamp(@as(i32, acc[k]), 0, 255);
                const cb: i32 = std.math.clamp(@as(i32, acc[32 + k]), 0, 255);
                const want: u8 = @intCast((ca * cb + 128) >> 8);
                try std.testing.expectEqual(want, out[inv_perm[k]]);
            }
        }
    }
}

test "nnue768 ZQBC v3 non-trailing dead L1 row compaction matches uncompacted reference bit-for-bit" {
    const allocator = std.testing.allocator;
    const blob = try buildZqbcTestBlob(allocator);
    defer allocator.free(blob);

    const setupNet = struct {
        fn build(alloc: std.mem.Allocator, raw: []const u8, force_pure_avx2: bool) !*Net {
            const net = try loadFromBytesInner(alloc, raw);
            errdefer net.destroy(alloc);
            const h = net.hidden;
            var rng: u32 = 0x51C0_DEAF;
            // Seed every bucket with 16 live rows first, then carve out non-trailing dead rows.
            for (0..net.buckets) |b| {
                for (0..DUAL16_L1) |r| {
                    const row = net.l1_weights[(b * DUAL16_L1 + r) * h ..][0..h];
                    if (std.mem.allEqual(i8, row, 0)) {
                        for (row) |*v| v.* = @as(i8, @intCast(testRand(&rng) % 41)) - 20;
                    }
                    if (net.l1_bias[b * DUAL16_L1 + r] <= 0.0) net.l1_bias[b * DUAL16_L1 + r] = 0.15;
                }
            }
            // B3: 2 non-trailing dead rows (w==0, negative Adam residual bias) -> live=14, rows=16, compacted=true
            for ([_]usize{ 2, 4 }) |r| {
                @memset(net.l1_weights[(3 * DUAL16_L1 + r) * h ..][0..h], 0);
                net.l1_bias[3 * DUAL16_L1 + r] = -1.5e-18;
            }
            // B5: 4 non-trailing dead rows (matching real v3-sb675 B5; biases <0, -0.0, +0.0) -> live=12, rows=12, compacted=true
            const b5_dead = [_]usize{ 0, 1, 9, 15 };
            const b5_bias = [_]f32{ -1.0e-17, -0.0, 0.0, -5.0e-19 };
            for (b5_dead, b5_bias) |r, bv| {
                @memset(net.l1_weights[(5 * DUAL16_L1 + r) * h ..][0..h], 0);
                net.l1_bias[5 * DUAL16_L1 + r] = bv;
            }
            // B6: 4 zero-weight rows, but row 3 has bias=+0.25 > 0.0 -> MUST stay live! (live=13, rows=16, compacted=true)
            for ([_]usize{ 0, 3, 7, 11 }) |r| {
                @memset(net.l1_weights[(6 * DUAL16_L1 + r) * h ..][0..h], 0);
                net.l1_bias[6 * DUAL16_L1 + r] = if (r == 3) 0.25 else -2.0e-15;
            }
            // B7: 8 non-trailing dead rows (even indices) -> live=8, rows=8, compacted=true
            for ([_]usize{ 0, 2, 4, 6, 8, 10, 12, 14 }) |r| {
                @memset(net.l1_weights[(7 * DUAL16_L1 + r) * h ..][0..h], 0);
                net.l1_bias[7 * DUAL16_L1 + r] = -1.0e-16;
            }
            initDual16RowCompaction(net, alloc);
            initL1Blocked(net, alloc);
            if (force_pure_avx2) {
                initL1FusedDualWithVnni(DUAL16_L1, net, alloc, false);
            } else {
                initL1Fused(net, alloc);
            }
            return net;
        }
    }.build;

    const net = try setupNet(allocator, blob, false);
    defer net.destroy(allocator);
    const net_avx2 = try setupNet(allocator, blob, true);
    defer net_avx2.destroy(allocator);

    // Verify exact live / rows / compacted classification across buckets.
    try std.testing.expectEqual(@as(u8, 16), net.l1_dual_residual[0].live);
    try std.testing.expectEqual(@as(u8, 16), net.l1_dual_residual[0].rows);
    try std.testing.expect(!net.l1_dual_residual[0].compacted);

    try std.testing.expectEqual(@as(u8, 14), net.l1_dual_residual[3].live);
    try std.testing.expectEqual(@as(u8, 14), net.l1_dual_residual[3].rows);
    try std.testing.expect(net.l1_dual_residual[3].compacted);

    try std.testing.expectEqual(@as(u8, 12), net.l1_dual_residual[5].live);
    try std.testing.expectEqual(@as(u8, 12), net.l1_dual_residual[5].rows);
    try std.testing.expect(net.l1_dual_residual[5].compacted);

    // B6 row 3 (w==0, bias=+0.25 > 0) MUST stay live -> 13 live, rows=14!
    try std.testing.expectEqual(@as(u8, 13), net.l1_dual_residual[6].live);
    try std.testing.expectEqual(@as(u8, 14), net.l1_dual_residual[6].rows);
    try std.testing.expect(net.l1_dual_residual[6].compacted);
    try std.testing.expect(net.l1_dual_residual[6].slot[3] < 13);

    try std.testing.expectEqual(@as(u8, 8), net.l1_dual_residual[7].live);
    try std.testing.expectEqual(@as(u8, 8), net.l1_dual_residual[7].rows);
    try std.testing.expect(net.l1_dual_residual[7].compacted);

    // Exhaustive bit-exact comparison across all 8 buckets and edge accumulator inputs.
    const h = net.hidden;
    var rng: u32 = 0xC0DE_5EED;
    var acc: Accumulator = undefined;
    const edge = [_]i16{ -32768, -1, 0, 1, 127, 128, 254, 255, 256, 32767 };
    for (0..160) |trial| {
        for ([_]*[MAX_HIDDEN]i16{ &acc.white, &acc.black }) |hv| {
            for (hv[0..h]) |*v| {
                const r = testRand(&rng);
                v.* = if (r % 7 == 0) edge[(r >> 8) % edge.len] else @intCast(@as(i32, @intCast((r >> 8) % 600)) - 300);
            }
        }
        const pc: usize = 2 + (trial % 8) * 4;
        const stm: types.Color = if (trial % 2 == 0) .white else .black;
        const psqt: i64 = @as(i64, @intCast(testRand(&rng) % 4_000_000)) - 2_000_000;
        const sp: u16 = if (trial % 5 == 0) 44 else 100;
        const want = evaluateFull9Unfused(net, &acc, stm, pc, psqt, sp);
        if (comptime L1_FUSED_AVX2) {
            const us = if (stm == .white) &acc.white else &acc.black;
            const them = if (stm == .white) &acc.black else &acc.white;
            const got_main = evalFusedAvx2(net, us, them, pc, psqt, sp) orelse return error.TestUnexpectedResult;
            const got_avx2 = evalFusedAvx2(net_avx2, us, them, pc, psqt, sp) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqual(want, got_main);
            try std.testing.expectEqual(want, got_avx2);
        }
        if (comptime L1_BLOCK_ROWS == 16 and builtin.zig_backend == .stage2_llvm and has_avx512bw_512) {
            const us = if (stm == .white) &acc.white else &acc.black;
            const them = if (stm == .white) &acc.black else &acc.white;
            const got_v4 = evalFusedVnni(net, us, them, pc, psqt, sp) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqual(want, got_v4);
        }
    }
}

test "nnue768 AVX-512BW vnniAct64Packed and blockL1WeightsPerm64 match reference bit-for-bit" {
    @setEvalBranchQuota(1_000_000);
    if (comptime !(has_avx512bw_512 and builtin.zig_backend == .stage2_llvm)) return error.SkipZigTest;
    const qa16: @Vector(32, i16) = @splat(255);
    const zero16: @Vector(32, i16) = @splat(0);
    var acc: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
    // Map logical index k in [0..64) to its output byte in 512-bit vpackuswb:
    // lane q = (k % 32) / 8, within lane: [0..8) for k < 32, [8..16) for k >= 32.
    const perm64 = comptime blk: {
        var p: [64]usize = undefined;
        for (0..4) |q| {
            for (0..8) |j| {
                p[8 * q + j] = 16 * q + j;
                p[32 + 8 * q + j] = 16 * q + 8 + j;
            }
        }
        break :blk p;
    };

    // 1. Exhaustive all 256 x 256 in-range pairs (both rounded & unrounded).
    var a_val: usize = 0;
    while (a_val < 256) : (a_val += 1) {
        var b_base: usize = 0;
        while (b_base < 256) : (b_base += 64) {
            for (0..64) |k| {
                acc[k] = @intCast(a_val);
                acc[64 + k] = @intCast(b_base + k);
            }
            inline for (.{ false, true }) |rounded| {
                const out: [64]u8 = vnniAct64Packed(rounded, &acc, 0, 64, qa16, zero16);
                for (0..64) |k| {
                    const prod = a_val * (b_base + k);
                    const want: u8 = @intCast(if (rounded) (prod + 128) >> 8 else prod >> 8);
                    try std.testing.expectEqual(want, out[perm64[k]]);
                }
            }
        }
    }

    // 2. Exhaustive all 65,536 i16 hi values across critical lo values (verifies P9-E1
    // negative-clamp elimination on AVX-512 vpmulhrsw + vpackuswb).
    const critical_a = [_]i16{ -32768, -1, 0, 1, 2, 127, 128, 181, 254, 255, 256, 32767 };
    for (critical_a) |av| {
        var b_i32: i32 = -32768;
        while (b_i32 <= 32767) : (b_i32 += 64) {
            for (0..64) |k| {
                acc[k] = av;
                acc[64 + k] = @intCast(b_i32 + @as(i32, @intCast(k)));
            }
            inline for (.{ false, true }) |rounded| {
                const out: [64]u8 = vnniAct64Packed(rounded, &acc, 0, 64, qa16, zero16);
                for (0..64) |k| {
                    const ca: i32 = std.math.clamp(@as(i32, acc[k]), 0, 255);
                    const cb: i32 = std.math.clamp(@as(i32, acc[64 + k]), 0, 255);
                    const want: u8 = @intCast(if (rounded) (ca * cb + 128) >> 8 else (ca * cb) >> 8);
                    try std.testing.expectEqual(want, out[perm64[k]]);
                }
            }
        }
    }

    // 3. blockL1WeightsPerm64 + l1DotsFusedVnni16Impl(..., packed64=true) parity across all row tiers.
    if (comptime has_avx512vnni) {
        const allocator = std.testing.allocator;
        const h: usize = 384;
        const ft_a: usize = 256;
        var rng: u32 = 0xE3A5_1264;
        var w_flat: [16 * h]i8 align(64) = undefined;
        for (&w_flat) |*v| v.* = @intCast(@as(i32, @intCast(testRand(&rng) % 255)) - 127);
        var us: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
        var them: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
        const edge = [_]i16{ -32768, -1, 0, 1, 127, 128, 254, 255, 256, 32767 };
        for (us[0..h]) |*v| {
            const r = testRand(&rng);
            v.* = if (r % 7 == 0) edge[(r >> 8) % edge.len] else @intCast(@as(i32, @intCast((r >> 8) % 600)) - 300);
        }
        for (them[0..h]) |*v| {
            const r = testRand(&rng);
            v.* = if (r % 7 == 0) edge[(r >> 8) % edge.len] else @intCast(@as(i32, @intCast((r >> 8) % 600)) - 300);
        }
        const blk_plain = try allocator.alignedAlloc(i8, .@"64", 16 * h);
        defer allocator.free(blk_plain);
        const blk_perm = try allocator.alignedAlloc(i8, .@"64", 16 * h);
        defer allocator.free(blk_perm);

        inline for (.{ 8, 12, 14, 16 }) |rows| {
            blockL1Weights(rows, blk_plain[0 .. rows * h], w_flat[0 .. rows * h], rows, h);
            blockL1WeightsPerm64(rows, blk_perm[0 .. rows * h], w_flat[0 .. rows * h], rows, h);
            inline for (.{ false, true }) |rounded| {
                inline for (.{ false, true }) |split_ft| {
                    const want: [16]i32 = l1DotsFusedVnni16Impl(rows, rounded, split_ft, false, blk_plain.ptr, &us, &them, ft_a, h, 255);
                    const got: [16]i32 = l1DotsFusedVnni16Impl(rows, rounded, split_ft, true, blk_perm.ptr, &us, &them, ft_a, h, 255);
                    try std.testing.expectEqualSlices(i32, &want, &got);
                }
            }
        }
    }
}

test "nnue768 sp2_1 load-time FT col-pair permutation eliminates Zen 3 64B residuals and is 100% bit-exact" {
    if (comptime !L1_FUSED_AVX2) return error.SkipZigTest;
    if (!std.mem.eql(u8, default_net_bytes[0..4], MAGIC_C)) return error.SkipZigTest;
    const fen = @import("../core/fen.zig");
    const allocator = std.testing.allocator;

    // Baseline unpermuted net forced to non-VNNI AVX2 (Zen 3 path).
    const base_net = try loadFromBytesInner(allocator, default_net_bytes);
    defer base_net.destroy(allocator);
    initHalfkaI8(base_net, allocator);
    initL1FusedDualWithVnni(DUAL16_L1, base_net, allocator, false);

    // Permuted net forced to non-VNNI AVX2 (Zen 3 path).
    const perm_net = try loadFromBytesInner(allocator, default_net_bytes);
    defer perm_net.destroy(allocator);
    permuteFtColumnsForAvx2L1(perm_net, allocator);
    initHalfkaI8(perm_net, allocator);
    initL1FusedDualWithVnni(DUAL16_L1, perm_net, allocator, false);

    var base_ops: usize = 0;
    var perm_ops: usize = 0;
    for (0..base_net.buckets) |b| {
        const bi = &base_net.l1_dual_residual[b];
        const pi = &perm_net.l1_dual_residual[b];
        try std.testing.expect(bi.ok and pi.ok);
        try std.testing.expect(perm_net.eval_v3_fn[b] != null);
        base_ops += 2 * @as(usize, bi.n_both) + bi.n_p0 + bi.n_p1;
        perm_ops += 2 * @as(usize, pi.n_both) + pi.n_p0 + pi.n_p1;
    }
    try std.testing.expect(base_ops >= 400);
    try std.testing.expect(perm_ops <= 2);

    // Bit-exactness across all 8 buckets (B7..B0), castling, en passant, promotions, EG.
    const test_fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // B7 (32)
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // B7 (32)
        "2r2rk1/pp2qppp/2n1pn2/3p4/3P4/1QN1PN2/PP3PPP/2R2RK1 w - - 0 15", // B6 (26)
        "r3k2r/pppq1ppp/2n2n2/3p4/3P4/2N2N2/PPPQ1PPP/R3K2R b KQkq - 0 12", // B6 (26)
        "2r2rk1/1p2qppp/p1n1p3/3p4/3P4/1Q2PN2/PP3PPP/2R2RK1 b - - 0 18", // B5 (24)
        "2r3k1/pp3ppp/2n1p3/3pP3/3P4/2N2N2/PP3PPP/2R3K1 w - d6 0 20", // B4 (21)
        "6k1/pp3ppp/4p3/3p4/3P4/4PN2/PP3PPP/3R2K1 w - - 0 25", // B4 (18)
        "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50", // B3 (14)
        "6k1/p4ppp/4p3/8/8/4P3/P4PPP/4R1K1 b - - 0 30", // B2 (13)
        "8/1P4k1/5p2/6p1/8/5P2/1p4K1/8 w - - 0 50", // B1 (7)
        "8/2P3k1/8/8/8/8/5p2/4K3 w - - 0 60", // B0 (4)
        "4k3/8/8/8/8/8/4P3/4K2Q w - - 0 70", // B0 (4)
    };
    var seen_buckets = [_]bool{false} ** 8;
    for (test_fens) |f| {
        const pos = try fen.parse(f);
        const pc: usize = @popCount(pos.occupancy());
        seen_buckets[base_net.bucketOf(pc)] = true;
        var acc_b: Accumulator = undefined;
        var acc_p: Accumulator = undefined;
        acc_b.refresh(base_net, &pos);
        acc_p.refresh(perm_net, &pos);
        const want = evaluateFull9Incremental(base_net, &acc_b, &pos, 44);
        const got_p = evaluateFull9Incremental(perm_net, &acc_p, &pos, 44);
        const got_ref_p = evaluate(perm_net, &pos, 44);
        const stm = pos.side_to_move;
        const pbkt = perm_net.bucketOf(pc);
        const h_sum = if (stm == .white) acc_p.psqt_hw[pbkt] else acc_p.psqt_hb[pbkt];
        const t_vec = if (stm == .white) &acc_p.psqt_tw else &acc_p.psqt_tb;
        const psqt = perm_net.psqtb[pbkt] + ((h_sum + t_vec[pbkt]) << (PSQT_Q - perm_net.psqt_q)) + t_vec[8];
        const got_unfused_p = evaluateFull9Unfused(perm_net, &acc_p, stm, pc, psqt, 44);
        try std.testing.expectEqual(want, got_p);
        try std.testing.expectEqual(want, got_ref_p);
        try std.testing.expectEqual(want, got_unfused_p);
    }
    for (seen_buckets) |s| try std.testing.expect(s);
}

test "nnue768 sp2_2 bit-31 tail[15] HalfKA outlier counts 0..25 and hoisted finnySyncI8 PSQT are 100% bit-exact" {
    const allocator = std.testing.allocator;
    const blob = try buildZqbcTestBlob(allocator);
    defer allocator.free(blob);

    // Build two identical ZQBC nets: keep `ref_net` with dense i16 feature_weights
    // and inject exact outlier counts {0, 1, 6, 7, 8, 9, 14, 15, 16, 17, 25}
    // into rows 0..10 before running `initHalfkaI8` on `i8_net`.
    const ref_net = try loadFromBytesInner(allocator, blob);
    defer ref_net.destroy(allocator);
    const i8_net = try loadFromBytesInner(allocator, blob);
    defer i8_net.destroy(allocator);

    const h = ref_net.hidden;
    const counts = [_]usize{ 0, 1, 6, 7, 8, 9, 14, 15, 16, 17, 25 };
    for (counts, 0..) |cnt, f| {
        const ref_row = ref_net.feature_weights[f * h ..][0..h];
        const dst_row = i8_net.feature_weights[f * h ..][0..h];
        for (0..h) |c| {
            const base_v: i16 = @as(i16, @intCast((c * 7 + f * 13) % 200)) - 100;
            ref_row[c] = base_v;
            dst_row[c] = base_v;
        }
        for (0..cnt) |k| {
            const col = (k * 13 + f * 3) % h;
            const big: i16 = if ((k & 1) == 0)
                @intCast(128 + @as(i32, @intCast(k * 97 + f * 11)))
            else
                -@as(i16, @intCast(129 + @as(i32, @intCast(k * 83 + f * 7))));
            ref_row[col] = big;
            dst_row[col] = big;
        }
    }

    initHalfkaI8(i8_net, allocator);
    try std.testing.expect(i8_net.feature_weights_i8.len != 0);
    const stride = i8_net.halfka_row_stride;
    const ovf_ptr = i8_net.halfka_out_packed.ptr;

    for (counts, 0..) |cnt, f| {
        const row8 = i8_net.feature_weights_i8.ptr + f * stride;
        const tail: [*]const u32 = @ptrCast(@alignCast(row8 + h));
        const desc = tail[HALFKA_INLINE_OUTLIERS];
        if (cnt <= HALFKA_FAST_SLOTS) {
            try std.testing.expectEqual(@as(u32, 0), desc);
        } else if (cnt <= HALFKA_INLINE_OUTLIERS) {
            try std.testing.expectEqual(HALFKA_HI_FLAG, desc);
        } else {
            try std.testing.expect((desc & HALFKA_HI_FLAG) != 0);
            try std.testing.expectEqual(@as(u32, @intCast(cnt - HALFKA_INLINE_OUTLIERS)), (desc & ~HALFKA_HI_FLAG) & 0x3FF);
        }

        const ref_row = ref_net.feature_weights[f * h ..][0..h];
        // Verify fast7, all15, tail, and pairTail (all 4 add/sub combos) against exact i16 row.
        inline for (.{ true, false }) |add_a| {
            var want_a: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
            var got_fast7: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
            var got_all15: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
            var got_tail: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
            for (0..h) |c| {
                const seed: i16 = @as(i16, @intCast((c * 29 + f * 5) % 401)) - 200;
                want_a[c] = if (add_a) seed +% ref_row[c] else seed -% ref_row[c];
                const base_q = if (add_a) seed +% @as(i16, row8[c]) else seed -% @as(i16, row8[c]);
                got_fast7[c] = base_q;
                got_all15[c] = base_q;
                got_tail[c] = base_q;
            }
            applyHalfkaOutliersFast7(&got_fast7, row8, h, ovf_ptr, add_a);
            applyHalfkaOutliersAll15(&got_all15, row8, h, ovf_ptr, add_a);
            applyHalfkaOutliersTail(&got_tail, row8, h, ovf_ptr, add_a);
            try std.testing.expectEqualSlices(i16, want_a[0..h], got_fast7[0..h]);
            try std.testing.expectEqualSlices(i16, want_a[0..h], got_all15[0..h]);
            try std.testing.expectEqualSlices(i16, want_a[0..h], got_tail[0..h]);

            inline for (.{ true, false }) |add_b| {
                var want_b: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
                var pair_a: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
                var pair_b: [MAX_HIDDEN]i16 align(64) = [_]i16{0} ** MAX_HIDDEN;
                for (0..h) |c| {
                    const sa: i16 = @as(i16, @intCast((c * 29 + f * 5) % 401)) - 200;
                    const sb: i16 = @as(i16, @intCast((c * 17 + f * 19) % 401)) - 200;
                    want_b[c] = if (add_b) sb +% ref_row[c] else sb -% ref_row[c];
                    pair_a[c] = if (add_a) sa +% @as(i16, row8[c]) else sa -% @as(i16, row8[c]);
                    pair_b[c] = if (add_b) sb +% @as(i16, row8[c]) else sb -% @as(i16, row8[c]);
                }
                applyHalfkaOutliersPairTail(&pair_a, add_a, &pair_b, add_b, row8, h, ovf_ptr);
                try std.testing.expectEqualSlices(i16, want_a[0..h], pair_a[0..h]);
                try std.testing.expectEqualSlices(i16, want_b[0..h], pair_b[0..h]);
            }
        }
    }

    // Verify hoisted finnySyncI8 PSQT matches reference finnySync bit-for-bit across transitions.
    const fen = @import("../core/fen.zig");
    var finny_ref = try allocator.create(FinnyTable);
    defer allocator.destroy(finny_ref);
    var finny_i8 = try allocator.create(FinnyTable);
    defer allocator.destroy(finny_i8);
    finny_ref.reset();
    finny_i8.reset();
    const sync_fens = [_][]const u8{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/1P4k1/5p2/6p1/8/5P2/1p4K1/8 w - - 0 50",
    };
    const ctx = PerspCtx{ .bucket = 0, .flip = 0 };
    for (sync_fens) |f| {
        const pos = try fen.parse(f);
        var p16: PendingThreatRowsT(i16) = undefined;
        var p8: PendingThreatRowsT(i8) = undefined;
        p16.initEmpty();
        p8.initEmpty();
        const e_ref = finnySync(finny_ref, ref_net, .white, ctx, &pos.mailbox, &p16);
        const e_i8 = finnySyncI8(finny_i8, i8_net, .white, ctx, &pos.mailbox, &p8);
        try std.testing.expectEqual(p16.na, p8.na);
        try std.testing.expectEqual(p16.ns, p8.ns);
        try std.testing.expectEqualSlices(i64, e_ref.psqt_h[0..8], e_i8.psqt_h[0..8]);
    }
}
