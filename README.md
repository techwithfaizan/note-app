# नोट पहचान (Indian currency note reader, beta)

PWA for blind users: camera shows a note, the phone says the value in Hindi.
Live: https://techwithfaizan.github.io/note-app/ . Owner: techwithfaizan (GitHub). Hosting: GitHub Pages from `main`.

## State (as of Dec 10, 2026, 10:25 PM, cache v17)
- Files: index.html, app.js (`app.js?v=17`), sw.js (`note-app-v17`), manifest.json, privacy.html, model/ (TF.js), vendor/tf.min.js.
- **Fail closed.** Only a note the trained model confirms is announced or counted. Colour/brightness can never name a denomination; colour is used only to veto (skin-tone share of the centre).
- Gate per check (app.js constants at the top):
  - model confidence >= 0.72 (no centre-crop agreement needed),
  - p(not_note) <= 0.12,
  - skin-coloured share of the centre <= 0.80 (skin tones only: hue 5-38, sat 0.20-0.65),
  - print-like detail >= 0.030 edge share, only when confidence is below 0.92,
  - the same answer 3 checks in a row (~0.6 s).
  Failing any check = silence, or "पक्का नहीं" when something note-like is in view. If the model cannot load, the app says so loudly and announces nothing.
- Output: the app always speaks (aria-live is off, so TalkBack does not double-talk); the आवाज़ button cycles app voice / TalkBack / vibration. If speech synthesis errors, the text falls back to the live region so TalkBack still reads it.
- Daily collection total (localStorage, per calendar day, read back with the date), auto torch in low light, "गलत बताओ" that undoes the last wrong note and keeps a correction log.
- Features: single-note announce; जोड़ मोड (one count per showing - a note is added once until it leaves the frame); कुल सुनें (total + breakdown, e.g. "1 नोट पाँच सौ के, 3 नोट सौ के, कुल 800 रुपये, 4 नोट"); फिर बताओ (repeat); पिछला हटाओ (undo); शून्य (reset); जाँच (diagnose: model loaded?, camera?, last class and confidence, not_note, print detail, skin, streak, why the last attempt was rejected, voice mode); per-note vibration; torch; beta warning at start.

## Verified Dec 10 (in a browser on the live page: the real model + the real gate, fed real note photos)
- v16: ₹100 photo -> confirmed 100 (conf 100%, skin 43%, print detail 0.269). Skin patch -> rejected (not_note 94%). Earlier build: ₹200 -> confirmed 200, ₹100 on a skin background -> confirmed 100 (skin 69%).
- Fixed a bug in v16: the centre-region stats loop read past the pixel buffer, so the skin and print-detail vetoes were NaN and never fired in v13-v15.
- Flat skin-colour patch -> rejected (not_note 94%). White/teeth-like blob -> rejected (not_note 99%).
- Not verified: a real note held in a real hand, in real light, through the phone camera.

## Untested (needs his phone and a real note)
- Real-camera accuracy on his device (training data is lab-style; approved=false in model/meta.json).
- Whether speech synthesis has a Hindi voice on his phone - जाँच reports it.
- Torch availability and the vibration pattern on his device.

## Not built yet: coins (₹1, ₹2, ₹5, ₹10)
The trained model has only note classes. Coins need their own class set and training images; nothing in the current model can tell a ₹1 from a ₹2. Plan: photograph a spread of real coins (both faces, worn ones, in hand, dim light), add them as classes in train/train.py, retrain on GitHub Actions, then enable. Do not fake this with a shape/colour guess.

## Next steps
- Get his जाँच readout first: it says whether the model loaded, what the camera sees and which check rejected the read.
- Real-note photos from a sighted helper -> retrain (train/train.py, GitHub Actions) with hands/skin as hard negatives.
- Play Store: developer account ($25, his ID) + Google's 12-tester / 14-day closed testing rule. PNG icons icon-192/512/maskable are still missing from the repo.
