#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
model="${COMILLA_EVAL_MLX_MODEL:-$HOME/Library/Application Support/Comilla/Models/english-v1/en}"
mkdir -p "$root/models" "$root/bin"
ln -sf "$model.safetensors" "$root/models/en.safetensors"
ln -sf "$model.txt" "$root/models/en.txt"

lipread="${COMILLA_EVAL_LIPREAD:-}"
if [ -z "$lipread" ]; then
    for candidate in \
        "$root/../../../.build/lipread" \
        /Volumes/Sandisk/agents/tmp/comilla-m14/lipread \
        /Volumes/external/agents/tmp/comilla-m14/lipread
    do
        if [ -x "$candidate" ]; then
            lipread="$candidate"
            break
        fi
    done
fi
if [ -z "$lipread" ] || [ ! -x "$lipread" ]; then
    echo "lipread helper not found; set COMILLA_EVAL_LIPREAD" >&2
    exit 1
fi
ln -sf "$lipread" "$root/bin/lipread"
