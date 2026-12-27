#!/bin/bash
# Download the face models that the crate embeds. Run once before building.
set -euo pipefail
dir="$(cd "$(dirname "$0")/../models" && pwd)"
base="https://huggingface.co/espetro/comilla-vsr-face/resolve/main"
sums="d22cc3db85502e116aaea68e1f208079f564768873e33e8c04f545bcc3b36a28  face_detector.onnx
4a6bb2d20345c2a80d827d723ef1b7029dfc2ee152a479b7f86d58dccbad016a  face_landmarks_detector.onnx"
for name in face_detector.onnx face_landmarks_detector.onnx; do
    [ -f "$dir/$name" ] || curl -fsSL -o "$dir/$name" "$base/$name"
done
cd "$dir"
if command -v sha256sum >/dev/null; then echo "$sums" | sha256sum -c -; else echo "$sums" | shasum -a 256 -c -; fi
