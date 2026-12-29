# B19 blind review

Compare 48 pairs and record which rendition you would keep for each image. Each pair shows the same crop at the same size. The order and the A/B assignments are shuffled. Leave the `reveal` folder closed until you have scored all 48.

## Viewing

1. Use a color-managed SDR display. Turn off night mode and adaptive brightness. Keep ambient lighting and display settings consistent.
2. Open `index.html` in a desktop browser. Keep `pairs/` beside it. The viewer works offline and displays the same sRGB JPEGs as the folder. No extra gamma adjustment is needed.
3. Start at **Fit** for the overall impression. At **100%**, one image pixel corresponds to one screen pixel. Check fine texture, hue shifts, abrupt transitions and areas that look flat or washed out. Scroll to zoom and drag either image to pan both.
4. Press **X** repeatedly to alternate A and B in place. **S** shows both, **F** fits the image and **Z** selects 100%.

## Scoring

| Key | CSV choice | When to use it |
| --- | --- | --- |
| 1 | A | You prefer A. |
| 2 | B | You prefer B. |
| 3 | Same | There is no meaningful difference in preference. |
| 4 | Neither | Both renditions are unacceptable. |

Choose based on the result you would use. A more saturated rendition need not be better. Add an optional note if a detail influenced your choice. Move between pairs with the arrow buttons or the left and right arrow keys. Use **Undo** to restore your last score during the current session. You can also revisit any pair and change your decision.

The viewer attempts to save progress in this browser. Local file storage varies across browsers and can disappear when you move the directory. **Export CSV** before taking a break and after finishing. Use **Import CSV** to restore the scores. JSON export includes the study identifier.

## Using a separate image viewer

Open the files in `pairs/` in filename order. Compare `001-A.jpg` with `001-B.jpg`, then continue through `048-B.jpg`. Save a copy of `scores.csv` outside this directory. Fill in one row per pair using the exact choice labels above. Keep the header and all 48 rows. Leave unscored choices empty. Save as UTF-8 CSV.

## After scoring

Keep your exported scores. If you used a separate viewer, import your completed CSV into `index.html`. Click **Reveal results** and select `reveal/key.json` from this directory to match each decision with its settings. The manifest records how the images were made.
