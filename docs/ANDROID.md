# zigqueen on Android

zigqueen runs on 64-bit Android as a native UCI engine. The NNUE evaluation
uses portable integer SIMD, so the ARM build is **bit-identical** to the x86
builds by design. Release checks compare fixed-depth node counts and
evaluations. For 6.3.0 to 6.7.0 we ran both ARM builds under QEMU user-mode
emulation: they answer `uci` with the documented options and reproduce the
x86 builds' bench and fixed-depth results. That is an emulated check, not a
test on a physical device, and ARM speed was not measured.

## Just want the engine?

Each release ships ready-made artifacts:

- **`zigqueen-<version>-oex-*.apk`** — install like any app; OEX-compatible
  chess GUIs (Chess for Android, DroidFish, Acid Ape Chess, ...) discover the
  engine automatically. This is the recommended route: modern Android blocks
  most GUIs from importing raw binaries from storage.
- **`zigqueen-<version>-android-armv8[-dotprod].zip`** — the raw static
  binaries, for Termux or GUIs that can still execute imported files.

The `dotprod` build requires both ARM dot-product and i8mm instruction
extensions (`udot`/`usdot`); dot-product support alone is insufficient.
Choose `armv8` when those CPU features are unknown. An illegal-instruction
error means the selected binary requires unsupported CPU instructions.

Expect very roughly a third of a modern desktop core's speed on a current
flagship, with thermal throttling in long sessions.

## Verifying an APK is really ours

Official zigqueen APKs are published **only** on this repository's GitHub
releases. Third-party mirror sites sometimes repackage APKs with unwanted
extras; a repackaged APK cannot carry our signature. To verify:

```sh
apksigner verify --print-certs zigqueen-*.apk
```

From 6.4.0 on, the signer certificate must be
`CN=Matthias Stier, OU=zigqueen, O=stierms, C=DE` with SHA-256 digest:

```
e1fa51aabd36d488edeae3b00d632dedfceb2dd19978b2f1b0c475355798592d
```

Anything else claiming to be zigqueen is not from us.

6.4.0 changed the signing key; APKs up to 6.3.0 carry the certificate
`c919e613db93d244216fe02288dfb1ab9af47ef43035d71b8676b6dc7cfa987e`. Android
won't install an APK over an app signed with a different key, so uninstall a
zigqueen app from 6.3.0 or earlier before installing 6.4.0 or later. 6.5.0 to
6.7.0 are signed with the same key as 6.4.0 and install over them.

## Building it yourself

The cross-compile needs no Android NDK — Zig carries everything:

```sh
zig build -Doptimize=ReleaseFast -Dcpu-baseline=armv8 -Dtarget=aarch64-linux-musl
zig build -Doptimize=ReleaseFast -Dcpu-baseline=armv8-dotprod -Dtarget=aarch64-linux-musl
```

The result (`zig-out/bin/zigqueen-aarch64-*`) is a fully static executable
with the network embedded: copy it to a device and run it. That single
command is the entire Android port.

To package the binaries as installable OEX engine APKs, see
[`android/oex/`](../android/oex/README.md) (needs an Android SDK for the APK
step only).
