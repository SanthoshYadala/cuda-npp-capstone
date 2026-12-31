#!/usr/bin/env bash
set -e

BIN_PATH="bin/npp_capstone"
if [ ! -x "$BIN_PATH" ]; then
    echo "Binary not found. Building with make..."
    make
fi

echo "Running $BIN_PATH..."
./"$BIN_PATH" "$@"
