# Scrub nurse practice

A 3D practice game for scrub nurses, played in the browser. First surgery: total knee replacement.
It is separate from the rest of Sankalpa: nothing here is imported by, or imports, the tracker.

> **Draft.** The script, calls, counts, lengths and emergency responses were written without Dr Kushal's SOP and are
> not approved. Most instruments are still stand-ins. Do not train nurses on it until `approved_by` is filled in.

## Run

```bash
npm install
npm run dev      # play locally
npm test         # checks the script, catalogue and scoring
npm run test:play  # plays six whole games in Chrome on the built site, about 80 seconds
npm run build    # writes dist/, which can be served from any address
```

Both tests run on GitHub on every push.

The live page is the built `dist/`, pushed to the `gh-pages` branch.

## Change the content, not the code

| File | Holds |
| :--- | :--- |
| `src/data/total_knee.json` | The surgery: packs, Mayo stand, table rows, every call in order, count points, emergencies |
| `src/data/catalogue.json` | The instruments. Same field names as Sankalpa's `state/instruments/index.json`, plus `model`, `use`, `look_alikes`, `orient` (must be turned handle first), `sharp`, `implant` |

- `form_row` on a step is the row number in Dr Kushal's form (linked in the script's `form`), so corrections can be matched.
  Rows not in the game yet are listed in `form_rows_not_in_game`.
- A step with `"audio": "audio/knife.mp3"` plays that recording instead of the browser's voice. Put files in `public/audio/`.
- An instrument with `"model_file": "models/kocher_clamp.glb"` uses that model instead of the stand-in. Put files in
  `public/models/`. Export from Blender in metres, lying flat, handle toward +Z, tip toward -Z (glTF axes, Y up).
- Models made from photos: `tools/trace_outline.py` traces the outline from a top-down photo, and `tools/build_models.py`
  builds the instruments in Blender from `tools/outlines.json` and writes the `.glb` files. Their lengths are estimates
  (`length_source` in the catalogue) until someone measures the instruments.

This repository is public: do not commit hospital SOPs, patient details or photos without permission.

## Code

`models.js` instruments · `theatre.js` room and people · `stage.js` camera, picking, movement · `game.js` the flow ·
`score.js` levels and scoring · `ui.js` panels · `learn.js` the instrument viewer · `sound.js` voice and monitor
