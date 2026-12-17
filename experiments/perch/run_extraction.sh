#!/bin/zsh
# Full Perch extraction, kept awake. Safe to rerun: it carries on after the last finished chunk.
# Exit 3 means it stopped itself for tracking past 12 hours, so that is never retried.
cd "${0:A:h}/../.." || exit 1
for try in 1 2 3 4 5; do
  caffeinate -ims ~/.venvs/chirpkit-perch/bin/python experiments/perch/extract_perch.py --batch 8 --max-hours 12
  code=$?
  (( code == 0 || code == 3 )) && exit $code
  echo "$(date '+%F %T')  exited with code $code (try $try), resuming in 30 s" | tee -a data/embeddings/combined_perch/extract.log
  sleep 30
done
exit 1
