#!/bin/sh
set -eu

binary=$1
test -x "$binary"

headers=$(readelf --program-headers --wide "$binary")
dynamic=$(readelf --dynamic --wide "$binary")

if printf '%s\n' "$headers" | grep -q 'INTERP'; then
    echo "not standalone: ELF requires a dynamic interpreter" >&2
    exit 1
fi

if printf '%s\n' "$dynamic" | grep -q '(NEEDED)'; then
    echo "not standalone: ELF requires shared libraries" >&2
    exit 1
fi
