# नोट पहचान (Indian currency note reader, beta)

PWA for blind users: camera shows a note, the phone says the value in Hindi. Live: https://techwithfaizan.github.io/note-app/ . Owner: techwithfaizan (GitHub). Hosting: GitHub Pages from `main`.

## State (as of Dec 10, 2026)
- App: index.html, app.js, sw.js (cache v11), manifest.json, privacy.html. Network-first service worker, works offline after one online load.
- Model: `model/` (TF.js, MobileNetV2 alpha 0.5, 8 classes: not_note, n10..n2000). `model/meta.json` has `approved:false` = BETA: the app uses it with lower thresholds and prefixes every answer with "अनुमान". Set `approved:true` only after real-note testing.
- Colour logic in app.js is the fallback if the model cannot load.
- Features: spoken Hindi beta warning at start, torch button, running total ("जोड़ मोड"; only model-confirmed notes add, 6 s repeat guard), vibration per value, hold guidance, output modes (TalkBack live region / app voice / vibration only; auto-picked from how Start was activated).
- Training: GitHub Actions `train-note-model` (train/train.py), runs on push to train/** or manually, writes model/ with approved=false. `vendor-tfjs` workflow bundles vendor/tf.min.js.
- Data: CaptainNemo18/IndianCurrencyDataset on Hugging Face (CC BY 4.0, credit Veeramsetty, Singal, Badal, Mendeley DOI 10.17632/48ympv8jjf.1) + flowers + synthetic not-note images. The credit must appear in the app/store listing before public release. Check the original Mendeley licence line.

## Numbers (public lab-style photos only, NOT real life)
Run 2: clean val 94.3% correct, 1.1% wrong when it speaks, silent on 17% of notes. Stress B (unseen degradations): 75.9% correct, 6.9% wrong when speaking, silent on 41%. Real-world accuracy is unknown.

## Untested
- Nothing was tested end to end on a phone by an agent (no camera/TalkBack in the build sandbox). The user's own tests found the early version silent on real notes; later fixes (beta model, relaxed thresholds, TalkBack mode) are unconfirmed.
- Offline use, total mode, vibration patterns, auto TalkBack detection, model loading on a real phone.
- Missing: icon-192.png, icon-512.png, icon-maskable-512.png (GitHub web upload of binary files failed with HTTP 400). Needed for install icon and Play Store.

## Next steps
1. Get the user's feedback from the latest version. Fix what he reports.
2. Collect real note photos/video (hand, folded, dim, torch, several phones, front/back, old and new series), plus not-note images; add to training (e.g. as a GitHub Release or repo folder the workflow can read), retrain, check per-class confusion (10/20/100 old series, 200 vs 2000).
3. Real-note test with TalkBack, compare against Google Lookout and RBI MANI. Only then set approved=true.
4. Play Store (not started): US$25 one-time developer fee, personal account needs closed test with 12 testers for 14 days, wrap PWA with PWABuilder/Bubblewrap (assetlinks.json), target API 36, privacy policy (privacy.html exists), data safety form, credit dataset authors.
5. Not planned: fake-note detection. Do not claim it.

## Rules
- The user is blind and uses Hindi voice notes: messages to him must be short, simple Hindi. No passwords in chat (vault links).
- Do not publish to Play Store before real-note testing.
- Editing via GitHub web editor: pick the editor textbox whose text starts with "Editing" (not "File name"); binary uploads fail.
