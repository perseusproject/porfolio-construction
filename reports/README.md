# Reports

Each signal deck lives in its own folder (`deck.html`), in the format of the
Google Trends deck: 4 slides, data / alpha / results / limitations.

1. Run the notebook up to its **REPORT FIGURES** section: it writes
   `figures/*.png` and `key_numbers.js` next to `deck.html`.
2. Render the PDF:

   ```bash
   reports/render_deck.sh reports/supply_dilution
   ```

   It needs Google Chrome (set `CHROME=/path/to/chrome` elsewhere than macOS),
   or open `deck.html` in Chrome and print it to PDF, without margins.

Figures and numbers not produced yet show as labelled placeholders. Text still
to write is in teal italics between brackets: edit it in `deck.html`.
