# __B20_LABEL__ blind review

**Number of pairs**  __B20_COUNT__

Choose which rendition you would keep in each pair. Each case shows two versions of the same full frame. Keep the `reveal/` folder closed until you finish all rounds of the study. The photographs are for private evaluation.

Open `index.html` in a desktop browser with `pairs/` beside it. The viewer works offline. Use a color-managed SDR display, disable night mode and adaptive brightness, and keep your lighting consistent. The JPEGs carry an sRGB profile and need no extra gamma adjustment.

## Compare

Each case opens on a randomly chosen side, A or B, fitted to the screen. The starting side stays the same when you revisit that case. Check both versions before choosing.

| Key | Action |
| --- | --- |
| **1** | Show A |
| **2** | Show B |
| **3** | Show both |
| **←** / **→** | Visit the previous or next case without scoring |
| **F** | Fit to the screen |
| **Z** | View at 100%, one image pixel per screen pixel |

Alternate **1** and **2** to compare the same area in place. Scroll to zoom and drag to pan both images together. Start with the full frame, then inspect skin, fine texture, bright colors and transitions at 100%.

## Score

**Each choice saves your score and advances automatically.** Add optional notes before scoring. Shortcuts pause while you type. Press Escape to leave the notes field.

| Key | Choice | Meaning |
| --- | --- | --- |
| **A** | A | You prefer A. |
| **B** | B | You prefer B. |
__B23_BEGIN__
| **S** | Same | The images look identical. |
| **T** | Tie | You see a difference but have no preference. |
__B23_ELSE__
| **S** | Same | You have no meaningful preference. |
__B23_END__
| **N** | Neither | Both versions are unacceptable. |

Use **Undo** to return to the last decision and restore its previous score during the current session. You can also revisit any case and change your choice. Use **Next unscored** to find skipped cases. After the final pair the viewer returns to the first unscored case if any remain.

## Take a break and resume

Each progress segment represents up to __B20_BLOCK__ scores. Take breaks as needed. The viewer attempts to save progress in this browser, but local file storage varies by browser and may disappear if you move the directory. **Export CSV** before closing the viewer. Restore progress with **Import CSV**, which replaces the current scores and notes and opens the first unscored case.

__B20_IMPORT_NOTE__

To use a separate image viewer, save a copy of `scores.csv` outside this directory. Follow the rows in order. For each three-digit pair number, compare the matching `-A.jpg` and `-B.jpg` files. Enter the exact choice labels above and optional notes. Leave unscored choices empty. Keep the header and one row per pair, save as UTF-8 CSV and import the file into the viewer.

## Finish

Export the completed `__B20_LABEL__-scores.csv` and `__B20_LABEL__-scores.json`. The JSON file includes the study identifier. If more rounds are planned, return the JSON and leave the key unopened.

After the final round, click **Reveal results** and select `reveal/key.json` from this directory to match each choice with its settings. The manifest records the rendering details.
