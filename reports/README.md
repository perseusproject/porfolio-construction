# Reports

**Quickest:** open `<signal>/<signal>_crypto_alpha.pptx` in Google Slides
(File > Import, or upload it to Drive), then drag in the figures the notebook
saves in `figures/` (or straight from its outputs) onto the dashed boxes, each
named after its file. Type the key numbers printed by the notebook over
`[value]`, and replace the teal text between brackets.

**Or, the HTML deck, filled automatically:**

Each signal deck lives in its own folder (`deck.html`), in the format of the
Google Trends deck: 4 slides, data / alpha / results / limitations.

1. Run the notebook to the end. Its **REPORT FIGURES** section writes
   `figures/*.png` and `key_numbers.js` next to `deck.html`, then packs it all
   into one self-contained file, `<signal>_crypto_alpha.html` (with
   `bundle_deck` from `signal_analytics.py`), and shows a link to it.
2. Download that file (right click > Download in JupyterLab) and open it in
   Chrome on your computer.
3. Print it (Ctrl/Cmd + P): destination **Save as PDF**, margins **None**,
   **Background graphics** ticked. Each slide prints as one 16:9 page.

Figures and numbers not produced yet show as labelled placeholders. Text still
to write is in teal italics between brackets: edit it in `deck.html` before
running the last cell, so that the packed file carries it.

On a Mac with Chrome, `reports/render_deck.sh reports/supply_dilution` renders
the PDF directly instead.
