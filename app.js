/* नोट पहचान — beta.
 * Fail-closed recognizer: only a note the trained model confirms is ever
 * announced or counted. There is NO colour/brightness rule that can name a
 * denomination on its own, so skin, teeth, cloth or background can never be
 * read out as a note. Anything unconfirmed is spoken as "पक्का नहीं". */
'use strict';

const VALUES = [10, 20, 50, 100, 200, 500, 2000];
const HI = { 10: 'दस रुपये', 20: 'बीस रुपये', 50: 'पचास रुपये', 100: 'सौ रुपये',
             200: 'दो सौ रुपये', 500: 'पाँच सौ रुपये', 2000: 'दो हज़ार रुपये' };
const HI_KA = { 10: 'दस के', 20: 'बीस के', 50: 'पचास के', 100: 'सौ के',
                200: 'दो सौ के', 500: 'पाँच सौ के', 2000: 'दो हज़ार के' };

// ---- strict gate: every one of these must hold before anything is spoken
const CONF_MIN = 0.90;      // model's own confidence on the whole frame
const CROP_CONF_MIN = 0.85; // and on a centre crop (note must be in the middle)
const NOTNOTE_MAX = 0.04;   // model's "not a note" probability
const STABLE_NEEDED = 6;    // consecutive agreeing checks (~1 second)
const EDGE_MIN = 0.055;     // centre must carry print-like fine detail
const SKIN_MAX = 0.55;      // skin-coloured share of centre that vetoes a read
const IMG = 224, SAMPLE = 64;

const video = document.getElementById('cam');
const status_ = document.getElementById('status');
const startBtn = document.getElementById('start');
const bar = document.getElementById('bar');

let hindiVoice = null;
function pickVoice() {
  const vs = speechSynthesis.getVoices();
  hindiVoice = vs.find(v => v.lang && v.lang.toLowerCase().startsWith('hi')) || null;
}
speechSynthesis.onvoiceschanged = pickVoice;

// Output modes: 'sr' = text into an aria-live region so TalkBack reads it (no
// second voice), 'app' = the app speaks itself, 'vib' = vibration only.
let outMode = 'app';
function applyMode() {
  status_.setAttribute('aria-live', outMode === 'sr' ? 'assertive' : 'off');
  if (outMode !== 'app') speechSynthesis.cancel();
}
function say(text, force) {
  if (outMode === 'sr') {
    status_.textContent = '';
    setTimeout(() => { status_.textContent = text; }, 40);
  } else {
    status_.textContent = text;
  }
  if (outMode === 'app' || force) {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'hi-IN';
    if (hindiVoice) u.voice = hindiVoice;
    u.rate = 0.95;
    speechSynthesis.speak(u);
  }
  if (navigator.vibrate) navigator.vibrate(120);
}
let lastSaid = '', lastSaidAt = 0;
function sayOnce(text, gapMs) {
  const now = Date.now();
  if (text === lastSaid && now - lastSaidAt < (gapMs || 5000)) return;
  lastSaid = text; lastSaidAt = now; say(text);
}

// ---- frame sampling (canvas work only; no recognition decisions here)
const fullCv = document.createElement('canvas'); fullCv.width = IMG; fullCv.height = IMG;
const cropCv = document.createElement('canvas'); cropCv.width = IMG; cropCv.height = IMG;
const smallCv = document.createElement('canvas'); smallCv.width = SAMPLE; smallCv.height = SAMPLE;
const fullCtx = fullCv.getContext('2d', { willReadFrequently: true });
const cropCtx = cropCv.getContext('2d', { willReadFrequently: true });
const smallCtx = smallCv.getContext('2d', { willReadFrequently: true });

function drawFull() {
  fullCtx.drawImage(video, 0, 0, IMG, IMG);
}
function drawCrop() {                       // centre 60% of the frame, scaled up
  const w = video.videoWidth, h = video.videoHeight;
  const cw = w * 0.6, ch = h * 0.6;
  cropCtx.drawImage(video, (w - cw) / 2, (h - ch) / 2, cw, ch, 0, 0, IMG, IMG);
  smallCtx.drawImage(cropCv, 0, 0, SAMPLE, SAMPLE);
}
function rgbToHsv(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d) {
    if (mx === r) h = ((g - b) / d) % 6;
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60; if (h < 0) h += 360;
  }
  return [h, mx ? d / mx : 0, mx];
}
// Structure of the centre region. Used ONLY to block a reading, never to make one.
function centreStats() {
  const d = smallCtx.getImageData(0, 0, SAMPLE, SAMPLE).data;
  const n = SAMPLE * SAMPLE;
  const gray = new Float32Array(n);
  let bright = 0, skin = 0;
  for (let i = 0, p = 0; p < d.length; i += 4, p++) {
    const r = d[i], g = d[i + 1], b = d[i + 2];
    gray[p] = 0.3 * r + 0.59 * g + 0.11 * b;
    bright += gray[p];
    const [h, s, v] = rgbToHsv(r, g, b);
    if (h >= 4 && h <= 50 && s >= 0.15 && s <= 0.70 && v >= 0.20 && v <= 0.98) skin++;
  }
  let edges = 0;
  for (let y = 1; y < SAMPLE - 1; y++) {
    for (let x = 1; x < SAMPLE - 1; x++) {
      const p = y * SAMPLE + x;
      if (Math.abs(gray[p + 1] - gray[p - 1]) + Math.abs(gray[p + SAMPLE] - gray[p - SAMPLE]) > 40) edges++;
    }
  }
  return { bright: bright / n, skinShare: skin / n, edgeShare: edges / n };
}

// ---- trained model (model/ in the repo, bundled TF.js in vendor/)
let mlReady = false, mlFailed = false, mlModel = null, mlLabels = null;
let mlStreak = 0, mlCand = null, mlNote = null, mlWeak = false, lastGateLog = '';
let modelApproved = false;

async function loadModel() {
  try {
    const r = await fetch('model/meta.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error('no meta');
    const meta = await r.json();
    modelApproved = meta.approved === true;
    mlLabels = meta.classes;
    await new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = 'vendor/tf.min.js';
      s.onload = ok;
      s.onerror = () => {
        const c = document.createElement('script');
        c.src = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
        c.onload = ok; c.onerror = bad;
        document.head.appendChild(c);
      };
      document.head.appendChild(s);
    });
    mlModel = await tf.loadLayersModel('model/model.json');
    tf.tidy(() => mlModel.predict(tf.zeros([1, IMG, IMG, 3])));
    mlReady = true;
    mlTick();
    say('पहचान तैयार है।');
  } catch (e) {
    mlReady = false; mlFailed = true;
    say('पहचान मॉडल लोड नहीं हुआ, इसलिए अभी कुछ नहीं बताया जाएगा। इंटरनेट चालू करके ऐप को एक बार बंद करके फिर खोलें।');
  }
}

// ---- one recognition check. Fail closed: every gate must pass, else no note.
async function mlTick() {
  if (!mlReady) return;
  try {
    if (running && video.videoWidth) {
      drawFull(); drawCrop();
      const st = centreStats();
      const probs = tf.tidy(() => {
        const a = tf.browser.fromPixels(fullCv);
        const b = tf.browser.fromPixels(cropCv);
        return mlModel.predict(tf.stack([a, b]));
      });
      const p = await probs.data(); probs.dispose();
      const n = mlLabels.length;
      let ai = 0, bi = 0;
      for (let i = 1; i < n; i++) if (p[i] > p[ai]) ai = i;
      for (let i = 1; i < n; i++) if (p[n + i] > p[n + bi]) bi = i;
      const conf = p[ai], cropConf = p[n + bi];
      const notNote = Math.max(p[0], p[n]);
      const label = mlLabels[ai];
      let cand = null, why = '';
      if (st.bright < 18) why = 'too dark';
      else if (label === 'not_note') why = 'model says not a note';
      else if (ai !== bi) why = 'frame and centre disagree';
      else if (conf < CONF_MIN) why = 'low confidence';
      else if (cropConf < CROP_CONF_MIN) why = 'centre not clear';
      else if (notNote > NOTNOTE_MAX) why = 'not-note score too high';
      else if (st.edgeShare < EDGE_MIN) why = 'no print detail (skin or flat surface)';
      else if (st.skinShare > SKIN_MAX) why = 'skin in view';
      else {
        const val = parseInt(label.slice(1), 10);
        if (VALUES.indexOf(val) >= 0) cand = { value: val, conf: conf };
        else why = 'unknown class';
      }
      lastGateLog = why || 'pass';
      if (cand && mlCand && cand.value === mlCand.value) mlStreak++; else mlStreak = cand ? 1 : 0;
      mlCand = cand;
      mlNote = (cand && mlStreak >= STABLE_NEEDED) ? cand : null;
      mlWeak = (label !== 'not_note' && conf >= 0.35) || (1 - notNote) > 0.5;
      lastStats = st;
    }
  } catch (e) { mlNote = null; }
  setTimeout(mlTick, 150);
}

// ---- presentation tracking: a note counts once per showing
let running = false, lastConfirmedAt = 0, showing = false, showingDone = false;
let lastAnswer = '', total = 0, count = 0, stack = [];
let sumMode = false, lastStats = null;
const counts = {};

function loop() {
  if (!running) return;
  const now = Date.now();
  if (mlNote) {
    lastConfirmedAt = now;
    if (!showing) { showing = true; showingDone = false; }
    if (!showingDone) {
      if (sumMode) { addNote(mlNote.value); }
      else { announce(mlNote.value); }
      showingDone = true;
    }
  } else if (now - lastConfirmedAt > 1100) {
    showing = false; showingDone = false;
  }
  guidanceTick();
  requestAnimationFrame(loop);
}

function announce(value) {
  lastAnswer = HI[value];
  say(HI[value] + '।');
  buzz(value);
}
function addNote(value) {
  total += value; count++; stack.push(value);
  counts[value] = (counts[value] || 0) + 1;
  lastAnswer = HI[value] + ' जोड़ा। कुल ' + total + ' रुपये, ' + count + ' नोट।';
  say(lastAnswer);
  buzz(value);
}
function breakdown() {
  if (!count) return '';
  const parts = [];
  VALUES.slice().sort((a, b) => b - a).forEach(v => {
    if (counts[v]) parts.push(counts[v] + ' नोट ' + HI_KA[v]);
  });
  return parts.join(', ');
}
function totalText() {
  if (!count) return 'अभी कुछ नहीं जुड़ा। जोड़ मोड चालू करके नोट दिखाइए।';
  return 'कुल ' + total + ' रुपये, ' + count + ' नोट। ' + breakdown() + '।';
}
const PULSES = { 10: 1, 20: 2, 50: 3, 100: 4, 200: 5, 500: 6, 2000: 7 };
function buzz(value) {
  if (!navigator.vibrate) return;
  const n = PULSES[value] || 1, p = [];
  for (let i = 0; i < n; i++) p.push(160, 120);
  navigator.vibrate(p);
}

// ---- hold / light guidance. Speaks only when no answer came for a while.
let lastGuideAt = 0, darkFrames = 0, weakFrames = 0;
function guidanceTick() {
  const now = Date.now();
  if (mlNote) { darkFrames = 0; weakFrames = 0; return; }
  const bright = lastStats ? lastStats.bright : 128;
  darkFrames = bright < 45 ? darkFrames + 1 : 0;
  weakFrames = mlWeak ? weakFrames + 1 : 0;
  if (now - lastSaidAt < 3500) return;
  if (darkFrames > 40 && !torchOn && now - lastGuideAt > 15000) {
    say('रोशनी कम है। ऊपर वाला बटन दबाकर टॉर्च चालू करें।'); lastGuideAt = now; return;
  }
  if (weakFrames > 25 && now - lastGuideAt > 9000) {
    say('पक्का नहीं है। नोट सीधा, थोड़ा पास और स्थिर रखिए।'); lastGuideAt = now;
  }
}

// ---- start (one tap; Chrome will not open the camera or speak without it)
let lastPointerDown = 0;
document.addEventListener('pointerdown', () => { lastPointerDown = Date.now(); }, true);
startBtn.addEventListener('click', async () => {
  pickVoice();
  outMode = (Date.now() - lastPointerDown > 700) ? 'sr' : 'app';
  applyMode(); showMode();
  say('सावधान। यह अभी बीटा है। यह सिर्फ़ पक्का पहचानने पर बोलेगा, और जब पक्का न हो तो "पक्का नहीं" कहेगा। पैसे के फ़ैसले के लिए इसे अकेला भरोसा न बनाएँ। कैमरा खुल रहा है। नोट को पीछे वाले कैमरे के सामने सीधा रखें।');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 } }, audio: false });
    video.srcObject = stream;
    startBtn.style.display = 'none';
    setupTorch(stream);
    bar.style.display = 'flex';
    running = true;
    loop();
    loadModel();
  } catch (e) {
    say('कैमरा नहीं खुल पाया। कैमरा की अनुमति दें।');
  }
});

// ---- torch
const torchBtn = document.getElementById('torch');
let torchOn = false, torchTrack = null;
function setupTorch(stream) {
  torchTrack = stream.getVideoTracks()[0];
  const caps = torchTrack.getCapabilities ? torchTrack.getCapabilities() : {};
  if (caps.torch) torchBtn.style.display = 'block';
  else setTimeout(() => sayOnce('इस फ़ोन पर टॉर्च नहीं चल सकती।', 60000), 6000);
}
torchBtn.addEventListener('click', async () => {
  try {
    await torchTrack.applyConstraints({ advanced: [{ torch: !torchOn }] });
    torchOn = !torchOn;
    torchBtn.textContent = torchOn ? 'टॉर्च बंद करें' : 'टॉर्च चालू करें';
    torchBtn.setAttribute('aria-label', torchBtn.textContent);
    say(torchOn ? 'टॉर्च चालू है' : 'टॉर्च बंद है');
  } catch (e) { say('टॉर्च नहीं चल पाई।'); }
});

// ---- buttons
const sumBtn = document.getElementById('sumBtn'), totBtn = document.getElementById('totBtn');
const repBtn = document.getElementById('repBtn'), undoBtn = document.getElementById('undoBtn');
const rstBtn = document.getElementById('rstBtn'), vcBtn = document.getElementById('vcBtn');

sumBtn.addEventListener('click', () => {
  sumMode = !sumMode;
  sumBtn.setAttribute('aria-pressed', String(sumMode));
  sumBtn.setAttribute('aria-label', sumMode ? 'जोड़ मोड चालू है, बंद करने के लिए दबाएँ' : 'जोड़ मोड चालू करें');
  total = 0; count = 0; stack = [];
  VALUES.forEach(v => { counts[v] = 0; });
  showing = false; showingDone = false;
  say(sumMode ? 'जोड़ मोड चालू। एक नोट दिखाइए, हटाइए, फिर अगला। हर पक्का नोट जुड़ेगा।' : 'जोड़ मोड बंद। अब एक-एक नोट बताऊँगा।', true);
});
totBtn.addEventListener('click', () => say(totalText(), true));
repBtn.addEventListener('click', () => {
  if (lastAnswer) say('फिर से: ' + lastAnswer, true);
  else say('अभी कोई नोट नहीं पहचाना। नोट कैमरे के सामने सीधा रखिए।', true);
});
undoBtn.addEventListener('click', () => {
  if (!stack.length) { say('हटाने के लिए कुछ नहीं है।', true); return; }
  const v = stack.pop();
  total -= v; count--; counts[v] = Math.max(0, (counts[v] || 1) - 1);
  say('पिछला नोट हटाया। ' + totalText(), true);
});
rstBtn.addEventListener('click', () => {
  total = 0; count = 0; stack = []; VALUES.forEach(v => { counts[v] = 0; });
  say('कुल शून्य किया।', true);
});
const MODE_NEXT = { sr: 'app', app: 'vib', vib: 'sr' };
const MODE_TXT = { sr: 'TalkBack पढ़ेगा', app: 'ऐप खुद बोलेगा', vib: 'सिर्फ़ कंपन' };
function showMode() {
  vcBtn.textContent = 'आवाज़: ' + (outMode === 'sr' ? 'TalkBack' : outMode === 'app' ? 'ऐप' : 'कंपन');
  vcBtn.setAttribute('aria-label', 'आवाज़ का तरीका: ' + MODE_TXT[outMode] + '। बदलने के लिए दबाएँ');
}
vcBtn.addEventListener('click', () => {
  outMode = MODE_NEXT[outMode];
  applyMode(); showMode();
  say('आवाज़ का तरीका: ' + MODE_TXT[outMode], true);
});
showMode();
VALUES.forEach(v => { counts[v] = 0; });
