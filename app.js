/* नोट पहचान — PROTOTYPE.
 * Recognizer here is a color-profile heuristic (placeholder), NOT a trained
 * model. Real accuracy needs an on-device ML model trained on thousands of
 * note photos (RBI MANI used 150,000+ images). This file is the working
 * skeleton: camera -> frame analysis -> stable guess -> Hindi voice. */

// Reference dominant colors of Mahatma Gandhi (New) series notes, as HSV.
// hue 0-360, sat 0-1, val 0-1. Ranges are wide on purpose; the confidence
// gate below decides whether we speak at all.
const NOTES = [
  { value: 10,   hi: 'दस रुपये',     hue: [20, 34],   satMin: 0.25 },
  { value: 20,   hi: 'बीस रुपये',    hue: [10, 30],   satMin: 0.35 },
  { value: 50,   hi: 'पचास रुपये',   hue: [185, 210], satMin: 0.15 },
  { value: 100,  hi: 'सौ रुपये',     hue: [260, 300], satMin: 0.12 },
  { value: 200,  hi: 'दो सौ रुपये',  hue: [35, 55],   satMin: 0.35 },
  { value: 500,  hi: 'पाँच सौ रुपये', hue: [80, 160], satMin: 0.05 },
  { value: 2000, hi: 'दो हज़ार रुपये', hue: [300, 340], satMin: 0.20 },
];
let STABLE_FRAMES = 12;      // consecutive matching frames before speaking
const COVERAGE_MIN  = 0.70;    // share of frame pixels that must match a note color
const SAMPLE_W = 96, SAMPLE_H = 54;
const EDGE_MIN = 0.10, EDGE_MAX = 0.55;  // printed notes have fine detail; plain surfaces do not
const STEADY_MAX = 10;                    // max average change between frames (hand must be steady)
let prevGray = null, lastDiff = 255;

const video   = document.getElementById('cam');
const status_ = document.getElementById('status');
const startBtn= document.getElementById('start');
const canvas  = document.createElement('canvas');
canvas.width = SAMPLE_W; canvas.height = SAMPLE_H;
const ctx = canvas.getContext('2d', { willReadFrequently: true });

let hindiVoice = null;
function pickVoice() {
  const vs = speechSynthesis.getVoices();
  hindiVoice = vs.find(v => v.lang && v.lang.toLowerCase().startsWith('hi')) || null;
}
speechSynthesis.onvoiceschanged = pickVoice;

function say(text) {
  status_.textContent = text;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'hi-IN';
  if (hindiVoice) u.voice = hindiVoice;
  u.rate = 0.95;
  speechSynthesis.speak(u);
  if (navigator.vibrate) navigator.vibrate(120);
}

function rgbToHsv(r, g, b) {
  r/=255; g/=255; b/=255;
  const mx = Math.max(r,g,b), mn = Math.min(r,g,b), d = mx-mn;
  let h = 0;
  if (d) {
    if (mx===r) h = ((g-b)/d) % 6;
    else if (mx===g) h = (b-r)/d + 2;
    else h = (r-g)/d + 4;
    h *= 60; if (h<0) h += 360;
  }
  return [h, mx ? d/mx : 0, mx];
}

function classifyFrame() {
  ctx.drawImage(video, 0, 0, SAMPLE_W, SAMPLE_H);
  const data = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data;
  const hits = new Array(NOTES.length).fill(0);
  const gray = new Float32Array(SAMPLE_W * SAMPLE_H);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) gray[p] = 0.3*data[i] + 0.59*data[i+1] + 0.11*data[i+2];
  // steadiness: average change from previous frame
  if (prevGray) { let s = 0; for (let p = 0; p < gray.length; p++) s += Math.abs(gray[p]-prevGray[p]); lastDiff = s/gray.length; }
  prevGray = gray;
  // texture: share of pixels with strong local edges
  let edges = 0;
  for (let y = 1; y < SAMPLE_H-1; y++) for (let x = 1; x < SAMPLE_W-1; x++) {
    const p = y*SAMPLE_W + x;
    if (Math.abs(gray[p+1]-gray[p-1]) + Math.abs(gray[p+SAMPLE_W]-gray[p-SAMPLE_W]) > 40) edges++;
  }
  const edgeShare = edges / (SAMPLE_W*SAMPLE_H);
  if (edgeShare < EDGE_MIN || edgeShare > EDGE_MAX || lastDiff > STEADY_MAX) return null;
  const total = SAMPLE_W * SAMPLE_H;
  for (let i = 0; i < data.length; i += 4) {
    const [h, s, v] = rgbToHsv(data[i], data[i+1], data[i+2]);
    if (v < 0.15) continue; // too dark to judge
    for (let n = 0; n < NOTES.length; n++) {
      const note = NOTES[n];
      if (s >= note.satMin && h >= note.hue[0] && h <= note.hue[1]) { hits[n]++; break; }
    }
  }
  let best = -1, bestHits = 0;
  for (let n = 0; n < NOTES.length; n++) {
    if (hits[n] > bestHits) { bestHits = hits[n]; best = n; }
  }
  if (best >= 0 && bestHits / total >= COVERAGE_MIN) return NOTES[best];
  return null;
}

let announced = null, lastSeen = 0, streakNote = null, streak = 0, lastSpoken = 0, running = false;

function loop() {
  if (!running) return;
  const note = mlReady ? mlNote : classifyFrame();
  if (note && streakNote && note.value === streakNote.value) streak++;
  else { streakNote = note; streak = note ? 1 : 0; }
  const now = Date.now();
  if (note) lastSeen = now;
  if (streak >= STABLE_FRAMES && (announced !== streakNote.value || now - lastSpoken > 8000)) {
    say(streakNote.hi);
    announced = streakNote.value;
    lastSpoken = now;
    streak = 0;
  } else if (!note && now - lastSeen > 1500) {
    announced = null; // note went away; announce again when the next one shows
  }
  requestAnimationFrame(loop);
}

startBtn.addEventListener('click', async () => {
  pickVoice();
  const warn = 'सावधान। यह सिर्फ़ प्रोटोटाइप है। यह रंग देखकर अंदाज़ा लगाता है और गलत भी बोल सकता है। पैसे के फ़ैसले के लिए इस पर भरोसा न करें। कैमरा खुल रहा है। नोट को पीछे वाले कैमरे के सामने रखें।';
  say(warn);
  status_.textContent = 'प्रोटोटाइप: जवाब गलत हो सकता है। पैसे के फ़ैसले के लिए भरोसा न करें।';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 } }, audio: false });
    video.srcObject = stream;
    startBtn.style.display = 'none';
    setupTorch(stream);
    loadModel();
    running = true;
    loop();
  } catch (e) {
    say('कैमरा नहीं खुल पाया। कैमरा की अनुमति दें।');
  }
});

// Torch (flashlight) control. Works on Android Chrome phones whose camera supports it.
const torchBtn = document.getElementById('torch');
let torchOn = false, torchTrack = null;
function setupTorch(stream) {
  torchTrack = stream.getVideoTracks()[0];
  const caps = torchTrack.getCapabilities ? torchTrack.getCapabilities() : {};
  if (caps.torch) {
    torchBtn.style.display = 'block';
  } else {
    setTimeout(() => say('इस फ़ोन पर टॉर्च नहीं चल सकती।'), 6000);
  }
}
torchBtn.addEventListener('click', async () => {
  try {
    await torchTrack.applyConstraints({ advanced: [{ torch: !torchOn }] });
    torchOn = !torchOn;
    const t = torchOn ? 'टॉर्च चालू है' : 'टॉर्च बंद है';
    torchBtn.textContent = torchOn ? 'टॉर्च बंद करें' : 'टॉर्च चालू करें';
    torchBtn.setAttribute('aria-label', torchBtn.textContent);
    say(t);
  } catch (e) { say('टॉर्च नहीं चल पाई।'); }
});

// ---- Trained model (optional). If model/model.json is missing or fails, the colour logic above stays in use.
const ML_CONF = 0.92, ML_NOTNOTE_MAX = 0.05, ML_STABLE = 5;
let mlReady = false, mlNote = null, mlModel = null, mlLabels = null;
async function loadModel() {
  try {
    const r = await fetch('model/meta.json', { cache: 'no-cache' });
    if (!r.ok) return;                       // no model yet: stay on colour logic
    const meta = await r.json();
    if (meta.approved !== true) return;      // model exists but has not passed real-note testing
    mlLabels = meta.classes;
    await new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
      s.onload = ok; s.onerror = bad; document.head.appendChild(s);
    });
    mlModel = await tf.loadLayersModel('model/model.json');
    tf.tidy(() => mlModel.predict(tf.zeros([1, 224, 224, 3])));   // warm up
    STABLE_FRAMES = ML_STABLE;
    mlReady = true;
    mlTick();
  } catch (e) { mlReady = false; }          // any failure: colour fallback
}
async function mlTick() {
  if (!mlReady) return;
  try {
    if (running && video.videoWidth) {
      const probs = tf.tidy(() => {
        const x = tf.image.resizeBilinear(tf.browser.fromPixels(video), [224, 224]).expandDims(0);
        return mlModel.predict(x);
      });
      const p = await probs.data(); probs.dispose();
      let best = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
      const label = mlLabels[best], notNote = p[mlLabels.indexOf('not_note')];
      if (label !== 'not_note' && p[best] >= ML_CONF && notNote <= ML_NOTNOTE_MAX) {
        const val = parseInt(label.slice(1), 10);
        mlNote = NOTES.find(n => n.value === val) || null;
      } else mlNote = null;
    }
  } catch (e) { mlNote = null; }
  setTimeout(mlTick, 120);
}
