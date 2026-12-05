# zigqueen 6.7.0

## Strength

3757 (95%: 3753–3760) at one thread, from 3,256 games against 22 engines
centred on 3747 on the CCRL Blitz single-CPU list (2026-11-22); our own
estimate, not a CCRL rating. Score: 191 wins, 2,966 draws, 99 losses
(51.4%), with zero zigqueen forfeits. Because the opponent field moved up
from 6.6.0's 3700-centred roster, the two gauntlet numbers are not directly
subtractable ([STRENGTH.md](STRENGTH.md)).

## What's new

### Network (`ZQBC`)

- New 140.7 MB embedded network trained from scratch on the same 42-component
  BT4-relabelled dataset, finished with full-network QAT ([NETWORK.md](NETWORK.md)).
- 32 mirrored king buckets (one per half-board square, up from 16).
- Split-width 1536 feature transformer: a 1024-wide block taking HalfKA, pawn
  pairs and full threats, plus a 512-wide block taking HalfKA and pawn pairs
  only so the extra width adds no threat-update work.
- Rounded pairwise activation, a dual-activation + skip readout head (`PosSkip`,
  `1536 → 16 → 32 → 1`), and a hybrid PSQT head (8 material buckets for HalfKA
  and pawn pairs, 1 shared bucket for threats).
- Default `NNUE Scale Percent` changed from 44 to 41 for `ZQBC` (external
  `ZQBA`/`ZQB9` networks still default to 44 via `EvalFile`).

### Search and time management

- Quiet move ordering adds 4-ply continuation history and a 512-bucket
  pawn-structure history, combined in a balanced 5-table blend.
- Eval-aware dynamic null-move reductions, retuned aspiration windows, and
  retuned pruning/LMR margins for the new network.
- Correction history now also adjusts the quiescence stand-pat; quiescence
  check evasions and capture pruning were reworked.
- Syzygy WDL tables are probed at the quiescence horizon when the root lies
  outside tablebase coverage.
- Countermove exemption in forward quiet futility is guarded by move legality,
  and heavily reduced shallow quiets can trigger an exact-bound revisit check.
- Time management blends its horizon and reserve smoothly with the increment
  and spends excess standing clock in the late middlegame.

### Speed (exact output)

- Load-time `i8` HalfKA weight compaction with an inline outlier tail (~100 MB
  in RAM instead of ~140 MB) and load-time column-pair permutation for AVX2.
- Single-pass in-check evasion generation, incremental SEE, and history /
  accumulator prefetching.
- Linux x86-64 builds align `.text` to 2 MiB and remap it onto anonymous
  Transparent Huge Pages at startup.
- AVX2 PGO profiles now train both AVX-VNNI and pure-AVX2 kernel paths.

## Downloads

- `avx512` for CPUs with AVX-512 (AMD Zen 4 and newer, Intel Ice Lake or newer
  with AVX-512), otherwise `avx2`; Windows and Linux zips.
- Android: OEX APKs for chess GUIs, raw binaries in the android zips;
  `armv8-dotprod` needs both dotprod and i8mm extensions, otherwise take
  `armv8`. Signed with the same key as 6.4.0–6.6.0 (installs over them;
  uninstall 6.3.0 or older first).
- The eight UCI options are unchanged; `NNUE Scale Percent` defaults to 41.
- The `r2` training-data offer is attached unchanged
  ([data-r2/README.md](data-r2/README.md)). `SHA256SUMS` lists all checksums.
