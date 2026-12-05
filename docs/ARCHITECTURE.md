# zigqueen architecture

zigqueen is a UCI chess engine in Zig: a bitboard position model with
make/unmake, a pure NNUE evaluation with incrementally updated accumulators,
and a PVS search with iterative deepening on 1 to 32 threads (Lazy SMP).

## Module map

```
src/
  main.zig        UCI loop and diagnostic subcommands (bench, perft, stability, ...)
  core/           bitboards, squares, pieces, moves, Position/StateInfo, FEN, zobrist
  movegen/        magic attack tables, legal move generation, make/unmake, perft
  eval/           NNUE inference (nnue768.zig), threat features (fullthreats.zig),
                  pawn pairs (pawnpairs.zig), shared weights, embedded network
  search/         engine and search context, TT, eval cache, negamax and root,
                  quiescence, pruning and reductions, ordering, histories,
                  correction history, SEE, repetition, fifty-move rule, Syzygy
                  root policy, time management, tunables (-Dtuning builds only)
  tb/             Syzygy WDL/DTZ prober, written from docs/SYZYGY_FORMAT.md
  uci/            protocol, options, search workers
  tools/          offline diagnostics and data tools
  util/           huge-page allocation, Linux 2 MiB .text remapping, shared blobs
  tb_oracle.zig   test tool: checks src/tb against Fathom
deps/fathom/      Fathom (C, MIT), linked only into the test tool
```

Structural rules:

- No global mutable search state. Shared long-lived state (options, TT,
  network) lives in `Engine`; per-thread search state (stack, accumulators,
  histories, caches, PV) lives in `SearchContext`.
- No heap allocation in search, move generation, make/unmake or evaluation:
  all hot structures are fixed-capacity arrays.

## NNUE evaluation

![Network dataflow](diagrams/net-architecture-annotated.svg)

The embedded network is `ZQBC` (140.7 MB in `src/eval/default_net.zqb`);
`EvalFile` loads external `ZQBC`, `ZQBA` or `ZQB9` networks. Layout and
training details are in [NETWORK.md](NETWORK.md).

- **Inputs.** Mirrored HalfKA with 32 king buckets (every half-board king
  square has its own bucket), 60,144 full threat features (attacker → victim
  under current occupancy), and 1,488 pawn-pair features (1,278 live).
- **Split-width accumulator.** 1536 `i16` lanes per perspective: Block A
  (`1024`) accumulates HalfKA, pawn pairs and threats; Block B (`512`)
  accumulates HalfKA and pawn pairs only, avoiding threat work on the extra
  width.
- **Readout.** Rounded pairwise activation `((a × b) + 128) >> 8` feeds eight
  material-bucketed `PosSkip` heads (`1536 → 16 → 32 → 1` with dual `[c1, c1²]`
  activation and an `L1 → L3` linear skip) plus a hybrid PSQT head (8 buckets
  for HalfKA and pawn pairs, 1 shared bucket for threats). Default
  `NNUE Scale Percent` is 41.
- **Bit-exact SIMD.** Portable `@Vector` kernels lower to AVX-512, AVX-VNNI,
  AVX2 or NEON with a scalar fallback. Every target computes identical
  evaluations.

Incremental updates:

- **Fused row edits.** A move applies HalfKA, pawn-pair and threat deltas in
  fused passes; Block B skips threat updates completely.
- **Ray-space threat deltas.** Sliders are tracked in ray space so discovered
  attacks around changed squares are found by vector byte arithmetic.
- **Lazy materialization and refresh caches.** Accumulator updates defer until
  a node actually evaluates; king-bucket crossings sync from a 64-slot finny
  cache, and horizontal mirror flips use a threat flip cache.
- **Compact memory layout.** At load, `i16` HalfKA weights are compacted
  bit-exactly into `i8` plus an inline 64-byte outlier tail (~100 MB live
  weight RAM), and AVX2 builds permute column pairs to reduce 16-bit
  saturation residuals.

## Search

![Search pipeline](diagrams/search-pipeline.png)

Iterative deepening with aspiration windows around a PVS/negamax core.

- **Threads (Lazy SMP).** Workers run independent iterative deepening sharing
  only the transposition table; histories, eval cache and accumulators are
  private per thread. Thread 0 owns the clock, root tablebase ranking and UCI
  output.
- **Transposition table.** 64-byte clusters of five 12-byte entries,
  depth-preferred with generations, prefetched at make time. Multi-threaded
  access uses lock-free sequence words (concurrent reads treat in-flight writes
  as misses). `Hash` bounds TT plus eval caches together.
- **Eval cache.** Per-thread 8-way cache of raw static evals evicted from the
  TT (up to a quarter of `Hash`, capped at 64 MB).
- **Pruning and reductions.** Fractional-depth LMR, eval-aware dynamic
  null-move pruning with verification, probcut, reverse futility, razoring,
  futility, late-move, history and SEE pruning. Where a shallow TT score
  contradicts the static eval, pruning reads the TT score. Heavily reduced
  shallow quiets can trigger an exact-bound revisit verification.
- **Correction history.** Tables for pawn structure, non-pawn pieces (per
  side), minor pieces, major pieces and continuation moves learn static-eval
  errors and adjust static eval in both main search and quiescence stand-pat.
  The correction magnitude also modulates pruning margins and LMR.
- **Extensions.** Singular extensions from depth 6 (+1/+2 ply, negative
  extension and multi-cut) plus check extensions.
- **Move ordering.** TT move, captures ordered by incremental pin-aware SEE,
  then quiets scored from a balanced 5-table blend (threat-conditioned main
  history, 512-bucket pawn-structure history, 1/2/4-ply continuation
  histories) plus countermove and killers. Root moves are ordered by prior
  iteration node counts.
- **Quiescence.** Captures, promotions, safe check evasions, SEE/delta
  pruning, corrected stand-pat, and first-ply quiet checks.
- **Draws and winning progress.** Search draws score ±1 cp by node parity
  (claimable and tablebase draws score 0). Once the engine reaches +3.00 in a
  game, scores above +3.00 damp as the fifty-move clock climbs so it prefers
  progress.

## Tablebases

`src/tb` is zigqueen's own Syzygy 3–6 piece prober: DTZ at the root, WDL in
main search and at the quiescence horizon (when the root is outside tablebase
coverage). Tables are memory-mapped with positioned-read fallback and accessed
lock-free via immutable snapshots.

## Time management

An anytime root tracks soft and hard bounds from an increment-blended horizon
and reserve, spending excess standing clock in the late middlegame while
protecting `Move Overhead` and low-clock floors. Continuous stop checks react
to fail-lows, best-move changes and score drops. `go movetime` targets
movetime minus `Move Overhead`.

## Performance

- **Huge pages.** Automatic 2 MiB huge pages for TT, caches, histories,
  weights and search context on Linux (`MAP_HUGETLB` / THP) and Windows
  (`MEM_LARGE_PAGES` when permitted), plus startup remapping of 2 MiB-aligned
  `.text` onto anonymous THP on Linux x86-64 (`util/huge_text.zig`).
- **Cache-friendly hot paths.** Single-pass in-check evasion generation,
  incremental SEE, prefetching for TT, HalfKA/finny rows and history planes,
  and 64-byte aligned hot structures and functions.
- **PGO.** x86-64 release builds relink Zig's LTO bitcode with LLVM
  context-sensitive PGO (`scripts/pgo-build.sh`), including dual AVX-VNNI +
  AVX2 coverage for the `avx2` variants.
- **Exact output.** Performance work must keep single-thread fixed-depth node
  counts and PVs bit-identical.

## Validation

- `zig build test`: perft, make/unmake, incremental vs full-refresh NNUE,
  TT/cache invariants, Syzygy oracle checks, UCI parsing.
- `zigqueen stability 5` and `zigqueen bench`: fixed-depth determinism.
- Match testing: self-play SPRT and anchored external gauntlets
  ([TUNING.md](TUNING.md), [QUALITY_GATES.md](QUALITY_GATES.md)).
