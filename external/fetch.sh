#!/usr/bin/env bash
# Check out the three repositories the GPU code uses, at the commits of the paper, next to this script.
set -eu
cd "$(dirname "$0")"

fetch() {   # name, url, commit
    if [ -e "$1" ]; then echo "$1 is already there"; return; fi
    rm -rf "$1.partial"                                     # of an interrupted run
    git init -q "$1.partial"
    git -C "$1.partial" fetch -q --depth 1 "$2" "$3"
    git -C "$1.partial" checkout -q FETCH_HEAD
    mv "$1.partial" "$1"
    echo "$1 at $3"
}

fetch cosmos-framework https://github.com/NVIDIA/cosmos-framework.git 560fbdd369d053687deb401553506122be669d49
fetch r3m https://github.com/facebookresearch/r3m.git b2334e726887fa0206962d7984c69c5fb09cceab
fetch tips https://github.com/google-deepmind/tips.git bf10a73765b048edfbfcdf1f7e6ca8292542baae
