#!/bin/bash
# usage: fetch_ref.sh <dest> [streams]
# Download the Marlinks-NS DAS HDF5 file (Zenodo 15611778, 14.1 GB) with
# plain curl in <streams> parallel byte ranges (default 16; one Zenodo stream
# gives ~4 MB/s), then check its md5 against the Zenodo record.
set -e
dest=$1; n=${2:-16}
F=dataset_sensor_range_1440_1690_0.h5
U="https://zenodo.org/records/15611778/files/$F?download=1"
SIZE=14116019082; MD5=407ad62bb8eb02f472cda329d0f31750
mkdir -p "$dest"; part=$(( (SIZE + n - 1) / n ))
seq 0 $((n-1)) | xargs -P "$n" -I{} sh -c '
  s=$(( {} * '$part' )); e=$(( s + '$part' - 1 )); [ $e -ge '$SIZE' ] && e=$(('$SIZE'-1))
  curl -s -f -L --retry 8 --retry-all-errors -r $s-$e -o "'"$dest/$F"'.part{}" "'"$U"'"'
for i in $(seq 0 $((n-1))); do cat "$dest/$F.part$i"; done > "$dest/$F"
rm -f "$dest/$F".part*
[ "$(stat -c %s "$dest/$F")" = $SIZE ] || { echo "size mismatch" >&2; exit 1; }
[ "${CHECK_MD5:-1}" = 0 ] || { echo "$MD5  $dest/$F" | md5sum -c --quiet; }
