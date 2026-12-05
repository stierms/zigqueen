#!/usr/bin/env bash
# Fetch the pinned default NNUE network for zigqueen 6.7.0 into
# src/eval/default_net.zqb and verify its SHA-256 checksum.
set -euo pipefail

NET_NAME="nn-1923c97a880b.zqb"
NET_SHA256="1923c97a880bb887602bf276d01f11e53a37ce5a0008313b004f53d6ffa322f5"
NET_URL="${ZQ_NET_URL:-https://github.com/stierms/zigqueen/releases/download/nets/${NET_NAME}}"

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
DEST="$ROOT/src/eval/default_net.zqb"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "ERROR: need sha256sum or shasum to verify $NET_NAME" >&2
    exit 1
  fi
}

if [[ -f "$DEST" ]]; then
  HAVE=$(sha256_of "$DEST")
  if [[ "$HAVE" == "$NET_SHA256" ]]; then
    echo "ok: $DEST already matches $NET_NAME ($NET_SHA256)"
    exit 0
  fi
  echo "updating $DEST (checksum mismatch: $HAVE != $NET_SHA256)"
fi

mkdir -p "$(dirname -- "$DEST")"
TMP="${DEST}.part.$$"
trap 'rm -f "$TMP"' EXIT

echo "downloading $NET_URL ..."
if command -v curl >/dev/null 2>&1; then
  curl -fSL --retry 3 --retry-delay 2 -o "$TMP" "$NET_URL"
elif command -v wget >/dev/null 2>&1; then
  wget -q -O "$TMP" "$NET_URL"
else
  echo "ERROR: need curl or wget to download $NET_URL" >&2
  exit 1
fi

GOT=$(sha256_of "$TMP")
if [[ "$GOT" != "$NET_SHA256" ]]; then
  echo "ERROR: SHA-256 mismatch for $NET_NAME (got $GOT, expected $NET_SHA256)" >&2
  exit 1
fi

mv -f "$TMP" "$DEST"
trap - EXIT
echo "ok: $DEST verified ($NET_SHA256)"
