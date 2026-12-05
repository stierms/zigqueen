# The network

zigqueen ships one network, embedded in the binary. It was trained from random
weights on public, relabelled Stockfish and LCZero training data and finished
with full-network quantization-aware training (QAT).

![ZQBC network architecture](diagrams/net-architecture-annotated.svg)

| | |
|---|---|
| File | `nn-1923c97a880b.zqb` (fetched into `src/eval/default_net.zqb` by `scripts/fetch-net.sh`), format `ZQBC`, 140,680,800 bytes, SHA-256 `1923c97a880bb887602bf276d01f11e53a37ce5a0008313b004f53d6ffa322f5` |
| Inputs | mirrored HalfKA with 32 king buckets; 60,144 threat features; 1,488 pawn-pair features (1,278 live) |
| Feature transformer | split-width 1536 (`Block A = 1024` HalfKA + pawn pairs + threats; `Block B = 512` HalfKA + pawn pairs only) |
| Readout | rounded pairwise activation; 8 material buckets, each `PosSkip` `1536 → 16 → 32 → 1` (`L3` takes `32 + 16` skip); hybrid PSQT |
| Quantization | HalfKA i16 on disk (compacted bit-exactly to i8 + outlier tail at load); threat and pawn-pair rows i8; `L1` i8 (`QB = 128`) |
| Data | 42 published relabelled components, 131,124,072,315 admitted positions (`data-r2`, same corpus as 6.3.0–6.6.0) |
| Trainer | [bullet](https://github.com/jw1912/bullet) with our extensions ([trainer/](trainer/README.md)) |
| Default scale | `NNUE Scale Percent` 41 |

## Inputs

**King buckets (HalfKA-32).** Each perspective mirrors files e–h onto a–d and
flips Black's rank frame, giving 32 half-board king squares. Unlike earlier
16-bucket networks, every mirrored king square gets its own bucket (buckets
0–31, 768 piece-square inputs each = 24,576 HalfKA rows per perspective).

**Threats.** A feature is `(attacker, attacker square, victim, victim square)`
under the current board occupancy. Attackers are pawns through queens, kings
are never victims, and the redundant pairs pawn→bishop, pawn→queen,
bishop→queen and rook→queen are omitted. Both directions of a mutual attack
activate. The index layout is our own ([PROVENANCE.md](PROVENANCE.md) §3).

**Pawn pairs (PP1).** Unordered pairs of pawns of either colour on ranks 2–7
on the same or adjacent files (480 same-file + 1,008 adjacent-file = 1,488
rows). The 210 rows that duplicate a pawn-on-pawn threat feature stay zero,
leaving 1,278 live rows. Rows depend on the horizontal mirror, not on the king
bucket.

## Architecture (`ZQBC`)

**Split-width feature transformer.** The accumulator is 1536 `i16` lanes per
perspective, split into two asymmetric blocks:
- **Block A (`1024` lanes):** receives HalfKA, pawn pairs and all 60,144 threat
  features.
- **Block B (`512` lanes):** receives HalfKA and pawn pairs only.

Because threat rows are the dominant cost of incremental updates, keeping
Block B threat-free expands representational width by 50% without adding
threat-table bandwidth.

**Rounded pairwise activation.** Within each perspective, clamped `i16`
accumulator halves are multiplied pairwise inside Block A (`512` outputs) and
Block B (`256` outputs) with rounded scaling `((a × b) + 128) >> 8`, giving
`768` `u8` values per perspective (`1536` concatenated `stm | ntm`).

**PosSkip readout head.** Eight material buckets (by piece count) each run a
three-layer MLP with a dual activation on `L1` and a linear skip to `L3`:
- `L1` (`1536 → 16`, `i8`, `QB = 128`): `c1 = clamp(z1, 0, 1)`, passed to `L2`
  as `[c1, c1²]` (`32` values).
- `L2` (`32 → 32`, `f32`): `c2 = clamp(z2, 0, 1)²`.
- `L3` (`32 + 16 → 1`, `f32`): takes `c2` concatenated with the linear skip
  `c1`.

**Hybrid PSQT head.** HalfKA and pawn-pair linear weights are split across all
8 material buckets (packed `i16` in RAM), while threat PSQT uses 1 shared
bucket (`i32`). Final evaluation is `(L3 + PSQT) × scale`, scaled by
`NNUE Scale Percent` (default 41).

**Load-time layout optimizations (bit-exact).** At startup, HalfKA `i16` rows
are split into dense clamped `i8` plus an inline 64-byte outlier tail per row,
freeing the 75.5 MB `i16` block (total live weight RAM is ~100 MB). On
non-VNNI AVX2 CPUs, a deterministic column-pair permutation minimizes 16-bit
saturation residuals in `L1`. Dead `L1` rows are compacted out at load. Earlier
`ZQBA` and `ZQB9` networks remain loadable through `EvalFile`.

## Training

| | |
|---|---|
| Initialization | random weights; nothing taken from any other network |
| Float run | 5,902 superbatches of 100,007,936 samples (~4.5 epochs) on the `r2` stream |
| QAT | 330 superbatches continuing the float weights through deployed integer arithmetic with straight-through gradients |
| Scale | 41 (confirmed by SPSA tuning; search margins retuned alongside) |
| Compute | one RTX 5080 (~421,000 s float run + QAT stage) |

## Training data

The 6.7.0 network uses the exact same 42-component BT4-relabelled corpus
(`data-r2`, 131,124,072,315 admitted positions) as 6.3.0–6.6.0:

- [`vondele/from_kaggle_1_relabel`](https://huggingface.co/datasets/vondele/from_kaggle_1_relabel): `leela96-filt-v2`, splits 0–4
- [`vondele/from_kaggle_2_relabel`](https://huggingface.co/datasets/vondele/from_kaggle_2_relabel): `T60T70wIsRightFarseerT60T74T75T76` blend, splits 0–4
- [`vondele/linrock_relabel_1`](https://huggingface.co/datasets/vondele/linrock_relabel_1): `test60` 2021-11/12, `test77` 2021-12, `test78` 2022-01..09, `test79` 2022-04/05, `test80` 2022-06..11
- [`vondele/linrock_relabel_2`](https://huggingface.co/datasets/vondele/linrock_relabel_2): `test80` 2023-01..12
- [`vondele/master-binpacks_relabel`](https://huggingface.co/datasets/vondele/master-binpacks_relabel): `wrongIsRight_nodes5000pv2`, `dfrc_n5000`, `fishpack32`, `multinet_pv-2_diff-100_nodes-5000`, `nodes5000pv2_UHO`
- [`xushawn/test80-bt4-relabel`](https://huggingface.co/datasets/xushawn/test80-bt4-relabel): `test80` 2024-01 and 2024-02 (ODbL-1.0)

No self-play positions went into the network. We credit the LCZero
contributors, Linmiao Xu (linrock), Joost VandeVondele (vondele), the
Stockfish data contributors, xushawn and the community BT4 relabelling effort.

**ODbL notice.** Parts of these data are made available by Stockfish and
LCZero under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), with
LCZero contents under [DBCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
We relabelled nothing; our file selection, score reconstruction, filtering,
holdout, quotas and target conversion are documented in
[data-r2/README.md](data-r2/README.md) and distributed free of charge in
`zigqueen-training-data-r2-alterations.tar.xz` under ODbL-1.0 (individual
contents DbCL-1.0). The `data-r1` offer ([data-r1/README.md](data-r1/README.md))
covers the 6.0.0–6.2.0 network.

## Trainer

Trained in our [bullet](https://github.com/jw1912/bullet) fork extended for
the `ZQBC` split-width feature transformer, `PosSkip` readout head, hybrid
PSQT and deployed-arithmetic QAT, reading from the `zq-bt4-loader` crate
published in `data-r2`. Earlier trainer patches (`v2`, `bt4`, `fullthreats`)
are in [trainer/](trainer/README.md); the `ZQBC` trainer patch will be added
there once archived from the training machine.

## Clean-room boundary

Every zigqueen network lineage started from random weights; QAT stages
continued our own runs. None was initialized from, fine-tuned from or
distilled from Stockfish's or any other engine's network. The contribution of
Stockfish, LCZero and the relabellers is the published training data; the
architecture, feature mappings, quantization, weights and Zig inference are
zigqueen's ([ORIGINALITY.md](../ORIGINALITY.md), [PROVENANCE.md](PROVENANCE.md)).

## Earlier networks

| Versions | Format | Architecture | Data | SHA-256 | Details |
|---|---|---|---|---|---|
| 6.7.0 | `ZQBC`, 140,680,800 bytes | 32 king buckets, split-FT `1024+512`, 60,144 threats, PP1, PosSkip, hybrid PSQT, full QAT | 42 components (`r2`) | `1923c97a…` | this page |
| 6.4.0–6.6.0 | `ZQBA`, 88,724,892 bytes | 16 king buckets, width 1024, 60,144 threats, PP1, full QAT | 42 components (`r2`) | `1342ac46…` | [v6.6.0 NETWORK.md](https://github.com/stierms/zigqueen/blob/v6.6.0/docs/NETWORK.md) |
| 6.3.0 | `ZQB9`, 74,587,732 bytes | 8 king buckets, width 1024, 60,144 threats, head-only QAT | 42 components (`r2`) | `a6373209…` | [v6.3.0 NETWORK.md](https://github.com/stierms/zigqueen/blob/v6.3.0/docs/NETWORK.md) |
| 6.0.0–6.2.0 | `ZQB9`, 74,587,732 bytes | as 6.3.0 | 27 components (`r1` for 6.2.0 head) | 6.0.0 `c23ef305…`, 6.2.0 `94da6682…` | [v6.2.0 NETWORK.md](https://github.com/stierms/zigqueen/blob/v6.2.0/docs/NETWORK.md) |
