#!/usr/bin/env sh
set -eu

kernel="$1"
tag="$2"
kaggle kernels push -p "kaggle/$kernel"
printf 'Pushed kaggle/%s for tag %s\n' "$kernel" "$tag"
