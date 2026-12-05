# Strength

## Method

Our gauntlet: zigqueen at one thread plays a field of engines from the CCRL
Blitz single-CPU list, every opening with both colours. The rating is the
value at which the expected score against the opponents' CCRL ratings, held
fixed, equals the actual score; the 95% interval comes from the
reversed-opening pairs and ignores the uncertainty of those ratings. These are
our own estimates, not CCRL ratings.

Since 6.3.0 the clock is CCRL's 120s+1s scaled to our machine with a
Stockfish 10 benchmark: 86.349s+0.720s on a Ryzen 9 5950X with 16 games at a
time, Hash 256 MB and 3–6 piece Syzygy tables for every engine that supports
them. Opponent forfeits count as their losses. The field changes between
versions, so ratings from different fields cannot be subtracted.

## 6.7.0

**3757 (95%: 3753–3760)** from 3,256 games against 22 engines centred on 3747.
Score: 191 wins, 2,966 draws, 99 losses = 1,674/3,256 (51.4%), including six
opponent time forfeits (all Hobbes 3.0; counting them as draws gives 3756).
Zero zigqueen forfeits. Build `c58a93ec2` (our private history), PGO build of
the AVX2 binary, built-in `ZQBC` network, December 4, 2026.

- Field and anchors: CCRL Blitz single-CPU list of 2026-11-22, 22 engines from
  3709 to 3790 (mean 3747.05), exact listed versions.
- Openings: 74 balanced eight-move openings per opponent, each played with
  both colours (148 games per opponent).

The implied rating is the rating at which the expected score against that one
opponent equals the actual score.

| Opponent | Anchor | W–D–L | Points / 148 | Implied rating |
|---|---:|---:|---:|---:|
| Stockfish 19 | 3790 | 2–137–9 | 70.5 | 3774 |
| Triumviratus 8.0 | 3786 | 0–135–13 | 67.5 | 3755 |
| PlentyChess 8.0.0 | 3773 | 3–138–7 | 72 | 3764 |
| Coda 0.9.4 | 3770 | 3–142–3 | 74 | 3770 |
| Reckless 0.9.0 | 3767 | 3–137–8 | 71.5 | 3755 |
| Gaia 4.4.1 | 3765 | 3–137–8 | 71.5 | 3753 |
| Cinder 0.6.1 | 3761 | 2–143–3 | 73.5 | 3759 |
| pawnocchio 2.0 | 3756 | 4–139–5 | 73.5 | 3754 |
| Integral 8 | 3752 | 3–138–7 | 72 | 3743 |
| Viridithas 20.0.0 | 3749 | 8–133–7 | 74.5 | 3751 |
| Obsidian 16.0 | 3747 | 8–134–6 | 75 | 3752 |
| Hobbes 3.0 | 3745 | 8–138–2 | 77 | 3759 |
| Stormphrax 8.0.0 | 3745 | 12–129–7 | 76.5 | 3757 |
| Incipit 0.6.0 | 3741 | 9–138–1 | 78 | 3760 |
| Berserk 14 | 3740 | 13–133–2 | 79.5 | 3766 |
| Ravager 3 | 3734 | 9–136–3 | 77 | 3748 |
| Raphael 4.2.0 | 3730 | 12–133–3 | 78.5 | 3751 |
| Alexandria 8.0.0 | 3722 | 16–131–1 | 81.5 | 3757 |
| Halogen 16.0.0 | 3721 | 19–127–2 | 82.5 | 3761 |
| Quanticade Cronus 3.0 | 3717 | 15–132–1 | 81 | 3750 |
| Caissa 1.22 | 3715 | 22–125–1 | 84.5 | 3765 |
| Horsie 1.1.0 | 3709 | 17–131–0 | 82.5 | 3749 |

## Earlier versions

| Version | Date | Field | Games | Rating | Details |
|---|---|---|---:|---|---|
| 6.6.0 | 2026-11-18 | 22 engines around 3700, CCRL Blitz of 2026-10-03; paired +21 [+15, +26] over 6.5.0 | 3,256 | 3738 (95%: 3734–3742) | [6.6.0 STRENGTH.md](https://github.com/stierms/zigqueen/blob/v6.6.0/docs/STRENGTH.md) |
| 6.5.0 | 2026-10-21 | the same field and openings | 3,256 | 3717 (95%: 3713–3721) | [6.5.0 STRENGTH.md](https://github.com/stierms/zigqueen/blob/v6.5.0/docs/STRENGTH.md) |
| 6.4.0 | 2026-10-09 | 22 engines around 3667, CCRL Blitz of 2026-09-21 | 1,628 | 3701 (95%: 3694–3707) | [6.4.0 STRENGTH.md](https://github.com/stierms/zigqueen/blob/v6.4.0/docs/STRENGTH.md) |
| 6.3.0 | 2026-09-25 | the same field | 1,628 | 3676 (95%: 3670–3683) | [6.3.0 STRENGTH.md](https://github.com/stierms/zigqueen/blob/v6.3.0/docs/STRENGTH.md) |
| 6.2.0 | 2026-09-09 | 27-engine roster, CCRL Blitz of 2026-07-19, 180s+1s | 1,620 | 3672 (1σ: 3661–3683) | [6.2.0 STRENGTH.md](https://github.com/stierms/zigqueen/blob/v6.2.0/docs/STRENGTH.md) |
| 6.1.0, 6.1.1 | 2026-08-31 | 27-engine roster | 1,620 | ~3644 | [STRENGTH_6.1.1.md](STRENGTH_6.1.1.md) |
| 6.0.0 | 2026-08-19 | 27-engine roster | 1,620 | ~3602 | [STRENGTH_6.1.1.md](STRENGTH_6.1.1.md) |
| 5.8.3 | 2026-07-26 | 27-engine roster | 1,620 | ~3590 | [STRENGTH_6.1.1.md](STRENGTH_6.1.1.md) |

The 6.2.0 rating is a one-standard-error fit on a different roster and clock;
the rows below it are means of per-opponent implied ratings. Neither can be
subtracted from the rows above.

## External lists

As of 2026-12-04 (CCRL Blitz list of 2026-11-28, CCRL 40/15 list of 2026-12-04):

| Version | [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) | [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/) |
|---|---|---|
| 6.6.0 | — | 3606 ±27 (240 games), rank 16–17 single-CPU / 33 complete |
| 6.5.0 | 3711 ±14 (1,152 games), rank 29 single-CPU / 35 complete | — |
| 6.4.0 | — | 3565 ±19 (498 games) |
| 6.2.0 | 3649 ±15 (1,112 games) | — |
| 6.0.0 | — | 3496 ±18 (582 games) |
| 5.8.3 | 3559 ±13 (1,327 games) | — |

The [Computer Chess Index](https://github.com/computer-chess-index/cci/blob/main/engines/Zigqueen.md)
rates at three time controls (STC 8s+0.08s, LTC 60s+0.6s, VLTC 2m24s+1.12s)
on three machines: E1 and P1 are the efficiency and performance cores of an
Intel Core Ultra 7 265T, T1 is an Intel Core i5-7500T. Machines are not
comparable with each other, and CCI's scale is not comparable with CCRL's.

| Version | E1: STC / LTC / VLTC | P1: STC / LTC / VLTC | T1: STC / LTC / VLTC |
|---|---|---|---|
| 6.6.0 | 3360 / 3610 / 3646 | 3409 / 3511 / 3617 | — |
| 6.5.0 | 3321 / 3548 / 3611 | 3399 / 3575 / 3600 | — |
| 6.4.0 | 3249 / 3502 / 3591 | 3325 / 3495 / 3549 | — |
| 6.3.0 | 3224 / 3484 / 3590 | 3195 / 3449 / 3579 | 3258 / 3487 / 3525 |
| 6.1.1 | 3033 / 3407 / 3451 | 3150 / 3413 / 3472 | 3173 / 3432 / 3478 |
| 6.1.0 | — | — | 3200 / 3351 / 3491 |
| 6.0.0 | — | — | 3125 / 3363 / 3403 |
| 5.8.3 | — | — | 3009 / 3326 / 3386 |
