#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: bash %s gst-nvarguscamera_src.tbz2 NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
archive=$(realpath "$1")
output=$(realpath -m "$2")
source_dir=$(dirname "$(realpath "$0")")
expected=ac56c291c63ee13b8d56359737281d1b826324bb562fc4bbc0b07752ef074e65
printf '%s  %s\n' "$expected" "$archive" | sha256sum --check
mkdir "$output"
tar -xjf "$archive" -C "$output"
cd "$output/gst-nvarguscamera"
patch -p1 < "$source_dir/capture-metadata.patch"
sdk=/usr/src/jetson_multimedia_api
make -j2 SO_NAME=libgstrescuenvarguscamerasrc.so LIB_INSTALL_DIR=/usr/lib/aarch64-linux-gnu/nvidia \
    INCLUDES="-I. -I$sdk/include -I$sdk/argus/include -I$sdk/argus/samples/utils"
sha256sum "$archive" "$source_dir/capture-metadata.patch" libgstrescuenvarguscamerasrc.so > "$output/sha256.txt"
