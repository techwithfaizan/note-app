# नोट पहचान (Indian currency note reader, beta)

PWA for blind users: camera shows a note, the phone says the value in Hindi.
Live: https://techwithfaizan.github.io/note-app/ . Owner: techwithfaizan (GitHub). Hosting: GitHub Pages from `main`.

## State (as of Dec 10, 2026, evening, cache v12)
- Files: index.html, app.js, sw.js (cache `note-app-v12`), manifest.json, privacy.html, model/ (TF.js), vendor/tf.min.js.
- **Fail closed.** Only a note the trained model confirms is announced or counted. The old colour/brightness rule that named a denomination is gone: colour is used only to *veto* (skin-tone share of the centre), never to answer.
- Every check must pass before anything is spoken:
  1. full frame and a centre 60% crop must agree on the same class,
  2. model confidence >= 0.90 on the frame and >= 0.85 on the centre crop,
  3. p(not_note) <= 0.04,
  4. centre must carry print-like fine detail (edge share >= 0.055) - blocks smooth surfaces such as skin and teeth,
  5. skin-coloured share of the centre <= 0.55,
  6. the same answer on 6 consecutive checks (~1 s).
  Any failure = silence or "पक्का नहीं". If the model cannot load at all, the app says so and announces nothing.
- Features: single-note announce; sum mode with one count per showing (a note is added once until it leaves the frame); spoken total with denomination breakdown ("1 नोट पाँच सौ के, 3 नोट सौ के, कुल 800 रुपये, 4 नोट"); "फिर बताओ" repeat; "पिछला हटाओ" undo; "शून्य" reset; per-denomination vibration; torch button; voice modes TalkBack / app / vibration.
- Beta warning is still spoken at start.

## Untested (needs his phone and a real note)
- Real-note accuracy of the model on phone photos (public lab-style training data only; see model/meta.json, approved=false).
- The print-detail and skin vetoes on real notes in dim light (they may reject genuine notes; then the app says "पक्का नहीं" rather than guessing).
- TalkBack + app voice interplay on his device, torch availability, vibration pattern.

## Next steps
- Collect real-note photos (sighted helper) and retrain with them; add hands/skin hard negatives.
- Then flip `approved` in model/meta.json and, only if real-note tests pass, relax thresholds.
- Play Store: developer account ($25, his ID) + Google's 12-tester / 14-day closed testing rule. Icons: PNG icon-192/512/maskable are still missing from the repo (manifest references them).
