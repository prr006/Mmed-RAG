#!/usr/bin/env bash
# Vendor the upstream implementation at the pinned commit (S0 declaration).
#
# Not executed in this phase: the workspace snapshot did not persist the earlier
# read-only clone, and vendoring writes into the tree, so the pin is *declared*
# here and *verified* when S1 opens. The clone is shallow and read-only in spirit:
# we never edit anything under vendor/upstream/ (condition 4).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pin_file="$root/vendor/PIN"
dest="$root/vendor/upstream"

[ -f "$pin_file" ] || { echo "vendor/PIN missing"; exit 1; }
pin="$(cut -f1 "$pin_file")"
url="$(cut -f2 "$pin_file")"

if [ -d "$dest/.git" ]; then
  echo "vendor/upstream already present — verifying pin only"
else
  echo "cloning $url (depth 1) into vendor/upstream"
  git clone --depth 1 "$url" "$dest"
fi

head="$(git -C "$dest" rev-parse HEAD)"
if [ "$head" != "$pin" ]; then
  echo "PIN MISMATCH: expected $pin, found $head" >&2
  echo "upstream moved or a different ref was cloned — do not proceed silently" >&2
  exit 1
fi

echo "vendored upstream OK at $pin"
echo "modification guard:  git -C vendor/upstream diff --stat   (must be empty)"
