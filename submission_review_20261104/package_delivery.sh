#!/usr/bin/env bash
# File archiving only. No Python, model, training, inference or scientific checks.
# The assistant may run this only if the user explicitly exempts file packaging
# from the preceding prohibition on all shell commands.
set -euo pipefail
readonly delivery_root='/home/ubuntu/PycharmProjects/SSCBM-D-CGFS'
readonly delivery_zip='deliverables/D_CGFS_FINAL_SUBMISSION_REVIEW_20261104.zip'
cd "$delivery_root"
[[ ! -e "$delivery_zip" ]] || { printf 'Refuse overwrite: %s/%s\n' "$delivery_root" "$delivery_zip" >&2; exit 1; }
mapfile -t delivery_files < submission_review_20261104/package_files.txt
for delivery_file in "${delivery_files[@]}"; do
  [[ -f "$delivery_file" ]] || { printf 'Missing file: %s\n' "$delivery_file" >&2; exit 1; }
done
mkdir -p deliverables
zip -q -6 "$delivery_zip" "${delivery_files[@]}"
printf 'Archive created at:\n%s/%s\n' "$delivery_root" "$delivery_zip"
ls -lh -- "$delivery_zip"
