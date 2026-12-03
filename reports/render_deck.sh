#!/bin/bash
# Render a deck to PDF with headless Chrome.
# Usage: reports/render_deck.sh reports/supply_dilution
# Run it after the REPORT FIGURES section of the notebook, so that the
# figures and key_numbers.js exist: missing ones show as placeholders.
set -e
deck_dir="$(cd "$1" && pwd)"
name="$(basename "$deck_dir")"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
"$chrome" --headless --disable-gpu --no-pdf-header-footer \
  --allow-file-access-from-files --virtual-time-budget=5000 \
  --print-to-pdf="$deck_dir/${name}_crypto_alpha.pdf" \
  "file://$deck_dir/deck.html" 2>/dev/null
echo "$deck_dir/${name}_crypto_alpha.pdf"
