/* नोट पहचान — beta.
 * Fail-closed recognizer: only a note the trained model confirms is ever
 * announced or counted. There is NO colour/brightness rule that can name a
 * denomination on its own, so skin, teeth, cloth or background can never be
 * read out as a note. An unconfirmed attempt is silent: one short vibration,
 * no speech. Speech is kept for a confirmed note and for the buttons. */
'use strict';

const VALUES = [10, 20, 50, 100, 200, 500, 2000];
const HI = { 10: 'दस रुपये', 20: 'बीस रुपये', 50: 'पचास रुपये', 100: 'सौ रुपये',
             200: 'दो सौ रुपये', 500: 'पाँच सौ रुपये', 2000: 'दो हज़ार रुपये' };
const HI_KA = { 10: 'दस के', 20: 'बीस के', 50: 'पचास के', 100: 'सौ के',
                200: 'दो सौ के', 500: 'पाँच सौ के', 2000: 'दो हज़ार के' };

// ---- gate. Loose enough to work on a real note in the hand, strict enough
// that an unconfirmed read is never spoken as a value.
const CONF_MIN = 0.60;      // model's own confidence on the whole frame
const HIGH_CONF = 0.85;     // at or above this the print-detail check is skipped
const NOTNOTE_MAX = 0.12;   // model's "not a note" probability
const STABLE_NEEDED = 2;    // consecutive agreeing checks (~0.4 second)
const EDGE_MIN = 0.020;     // print-like fine detail, only checked below HIGH_CONF
const SKIN_MAX = 0.80;      // skin-coloured share of centre that vetoes a read
const IMG = 224, SAMPLE = 64;
const BASE = '../';   // app files live in /note-app/v18/, model and vendor in /note-app/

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
    // If the phone cannot speak it, let TalkBack read it instead of going silent.
    u.onerror = () => {
      status_.setAttribute('aria-live', 'assertive');
      status_.textContent = '';
      setTimeout(() => { status_.textContent = text; }, 40);
    };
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
  for (let i = 0; i < d.length; i += 4) {
    const p = i >> 2;
    const r = d[i], g = d[i + 1], b = d[i + 2];
    gray[p] = 0.3 * r + 0.59 * g + 0.11 * b;
    bright += gray[p];
    const [h, s, v] = rgbToHsv(r, g, b);
    if (h >= 5 && h <= 38 && s >= 0.20 && s <= 0.65 && v >= 0.25 && v <= 0.95) skin++;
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
    const r = await fetch(BASE + 'model/meta.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error('no meta');
    const meta = await r.json();
    modelApproved = meta.approved === true;
    mlLabels = meta.classes;
    await new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = BASE + 'vendor/tf.min.js';
      s.onload = ok;
      s.onerror = () => {
        const c = document.createElement('script');
        c.src = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
        c.onload = ok; c.onerror = bad;
        document.head.appendChild(c);
      };
      document.head.appendChild(s);
    });
    mlModel = await tf.loadLayersModel(BASE + 'model/model.json');
    tf.tidy(() => mlModel.predict(tf.zeros([1, IMG, IMG, 3])));
    mlReady = true;
    mlTick();
    say('पहचान तैयार है। नोट सामने रखिए।', true);
  } catch (e) {
    mlReady = false; mlFailed = true;
    modelError = String((e && e.message) || e).slice(0, 140);
    say('ध्यान दें। पहचान मॉडल लोड नहीं हुआ, इसलिए अभी कोई नोट नहीं बताया जाएगा। इंटरनेट चालू करके ऐप को बंद करके फिर खोलें, या जाँच का बटन दबाकर सुनें।', true);
  }
}

// ---- one recognition check. One confident frame is enough; the checks that
// remain are the ones that stop skin, teeth and background from being read.
let lastDiag = { label: '-', conf: 0, notNote: 1, edge: 0, skin: 0, bright: 0, streak: 0, why: 'अभी जाँच नहीं हुई' };
let modelError = '', lastTickAt = 0;

async function mlTick() {
  if (!mlReady) return;
  try {
    if (running && video.videoWidth) {
      drawFull(); drawCrop();
      const st = centreStats();
      const probs = tf.tidy(() => mlModel.predict(tf.browser.fromPixels(fullCv).toFloat().expandDims(0)));
      const p = await probs.data(); probs.dispose();
      let bi = 0;
      for (let i = 1; i < p.length; i++) if (p[i] > p[bi]) bi = i;
      const label = mlLabels[bi], conf = p[bi];
      const notNote = p[mlLabels.indexOf('not_note')];
      let cand = null, why = 'सब ठीक';
      if (st.bright < 15) why = 'बहुत अंधेरा है';
      else if (label === 'not_note') why = 'मॉडल कहता है नोट नहीं है';
      else if (conf < CONF_MIN) why = 'भरोसा कम है';
      else if (notNote > NOTNOTE_MAX) why = 'नोट नहीं होने की संभावना ज़्यादा है';
      else if (st.skinShare > SKIN_MAX) why = 'हाथ या त्वचा ज़्यादा दिख रही है';
      else if (conf < HIGH_CONF && st.edgeShare < EDGE_MIN) why = 'छपाई की बारीकी नहीं दिख रही';
      else {
        const val = parseInt(label.slice(1), 10);
        if (VALUES.indexOf(val) >= 0) cand = { value: val, conf: conf };
        else why = 'अनजाना वर्ग';
      }
      if (cand && mlCand && cand.value === mlCand.value) mlStreak++; else mlStreak = cand ? 1 : 0;
      mlCand = cand;
      lastDiag = { label: label, conf: conf, notNote: notNote, edge: st.edgeShare,
                   skin: st.skinShare, bright: st.bright, streak: mlStreak, why: why };
      mlNote = (cand && mlStreak >= STABLE_NEEDED) ? cand : null;
      mlWeak = (label !== 'not_note' && conf >= 0.40);
      lastStats = st;
      lastTickAt = Date.now();
    }
  } catch (e) {
    mlNote = null;
    modelError = String((e && e.message) || e).slice(0, 140);
  }
  setTimeout(mlTick, 200);
}

// ---- presentation tracking: a note counts once per showing
let running = false, lastConfirmedAt = 0, showing = false, showingDone = false;
let lastAnswer = '', lastAnnouncedValue = null, total = 0, count = 0, stack = [];
let sumMode = (function () { try { return localStorage.getItem('note-app-sum') === '1'; } catch (e) { return false; } })(), lastStats = null;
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
  if (mlReady && lastTickAt && now - lastTickAt > 6000) {
    sayOnce('पहचान रुक गई है। जाँच का बटन दबाइए।', 20000);
  }
  requestAnimationFrame(loop);
}

const MONTHS = ['जनवरी','फ़रवरी','मार्च','अप्रैल','मई','जून','जुलाई','अगस्त','सितंबर','अक्टूबर','नवंबर','दिसंबर'];
const DAILY_KEY = 'note-app-daily', CORR_KEY = 'note-app-corrections';
function todayKey() {
  const d = new Date();
  return d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0');
}
function loadDaily() {
  try {
    const j = JSON.parse(localStorage.getItem(DAILY_KEY) || '{}');
    if (j && j.date === todayKey()) { j.byValue = j.byValue || {}; return j; }
  } catch (e) {}
  return { date: todayKey(), total: 0, count: 0, byValue: {} };
}
let daily = loadDaily();
const HIST_KEY = 'note-app-history';
function loadHist() { try { return JSON.parse(localStorage.getItem(HIST_KEY) || '[]'); } catch (e) { return []; } }
let hist = loadHist();
function saveDaily() {
  try { localStorage.setItem(DAILY_KEY, JSON.stringify(daily)); } catch (e) {}
  try {
    hist = hist.filter(function (h) { return h.date !== daily.date; });
    hist.push({ date: daily.date, total: daily.total, count: daily.count, byValue: daily.byValue });
    hist.sort(function (x, y) { return x.date < y.date ? -1 : 1; });
    localStorage.setItem(HIST_KEY, JSON.stringify(hist.slice(-30)));
  } catch (e) {}
}
function dayText(h, idx) {
  if (!h || !h.count) return (idx === 0 ? 'आज' : idx === 1 ? 'कल' : h.date) + ' कुछ नहीं जुड़ा।';
  const parts = h.date.split('-');
  const label = idx === 0 ? 'आज ' : idx === 1 ? 'कल ' : '';
  return label + Number(parts[2]) + ' ' + MONTHS[Number(parts[1]) - 1] + ' का कुल ' + h.total + ' रुपये, ' + h.count + ' नोट। ' + breakdownOf(h.byValue) + '।';
}
function loadCorr() { try { return JSON.parse(localStorage.getItem(CORR_KEY) || '[]'); } catch (e) { return []; } }
let corrections = loadCorr();
function saveCorr() { try { localStorage.setItem(CORR_KEY, JSON.stringify(corrections.slice(-200))); } catch (e) {} }
function breakdownOf(by) {
  const parts = [];
  VALUES.slice().sort((x, y) => y - x).forEach(v => { if (by[v]) parts.push(by[v] + ' नोट ' + HI_KA[v]); });
  return parts.join(', ');
}
function dailyText() {
  if (!daily.count) return 'आज अभी कुछ नहीं जुड़ा।';
  const d = new Date();
  return 'आज ' + d.getDate() + ' ' + MONTHS[d.getMonth()] + ' का कुल ' + daily.total + ' रुपये, ' + daily.count + ' नोट। ' + breakdownOf(daily.byValue) + '।';
}
function announce(value) {
  lastAnswer = HI[value];
  lastAnnouncedValue = value;
  say(HI[value] + '।');
  buzz(value);
}
function addNote(value) {
  total += value; count++; stack.push(value);
  counts[value] = (counts[value] || 0) + 1;
  lastAnnouncedValue = value;
  if (daily.date !== todayKey()) daily = { date: todayKey(), total: 0, count: 0, byValue: {} };
  daily.total += value; daily.count++; daily.byValue[value] = (daily.byValue[value] || 0) + 1; saveDaily();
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

// ---- guidance. A failed attempt is silent: one short buzz, no speech at all.
// Speech is reserved for a confirmed note and for the buttons.
let darkFrames = 0, weakFrames = 0, buzzGiven = false;
function guidanceTick() {
  if (mlNote) { darkFrames = 0; weakFrames = 0; buzzGiven = false; return; }
  if (mlWeak) weakFrames++; else { weakFrames = 0; buzzGiven = false; }
  const bright = lastStats ? lastStats.bright : 128;
  darkFrames = bright < 45 ? darkFrames + 1 : 0;
  if (darkFrames === 10) autoTorch();
  if (weakFrames === 10 && !buzzGiven) {
    buzzGiven = true;
    if (navigator.vibrate) navigator.vibrate(60);   // "not sure" = one short buzz
  }
}

// ---- जाँच: speak what the camera sees and why the last attempt failed
const janchBtn = document.getElementById('janchBtn');
function pct(x) { return Math.round((x || 0) * 100); }
function diagnose() {
  const parts = [];
  parts.push(mlReady ? 'मॉडल चालू है' : (modelError ? 'मॉडल लोड नहीं हुआ, गड़बड़ी: ' + modelError : 'मॉडल अभी लोड नहीं हुआ'));
  if (!video.srcObject) parts.push('कैमरा बंद है');
  else if (!video.videoWidth) parts.push('कैमरा से तस्वीर नहीं आ रही');
  else parts.push('कैमरा चालू है');
  if (mlReady) {
    const d = lastDiag;
    parts.push('सबसे ज़्यादा संभावना ' + d.label + ', ' + pct(d.conf) + ' प्रतिशत');
    parts.push('नोट नहीं ' + pct(d.notNote) + ' प्रतिशत, छपाई की बारीकी ' + pct(d.edge) + ', हाथ ' + pct(d.skin) + ', रोशनी ' + pct(d.bright / 255));
    parts.push('लगातार ' + d.streak + ' बार मिला');
    parts.push('अंतिम कारण: ' + d.why);
  }
  parts.push('आज सुधारे ' + corrections.filter(function(c){return Date.now()-c.t<86400000}).length + ' बार');
  parts.push('आवाज़ का तरीका: ' + MODE_TXT[outMode]);
  const vs = speechSynthesis.getVoices ? speechSynthesis.getVoices() : [];
  parts.push(vs.length ? ('हिंदी आवाज़ ' + (hindiVoice ? 'मिल गई' : 'नहीं मिली') + ', कुल ' + vs.length + ' आवाज़ें') : 'फ़ोन में कोई आवाज़ नहीं मिली');
  say(parts.join('। ') + '।', true);
}
janchBtn.addEventListener('click', diagnose);

// ---- start (one tap; Chrome will not open the camera or speak without it)
let lastPointerDown = 0;
document.addEventListener('pointerdown', () => { lastPointerDown = Date.now(); }, true);
startBtn.addEventListener('click', async () => {
  pickVoice();
  outMode = 'app';                 // always speak: silence is worse than a second voice
  applyMode(); showMode();
  say('सावधान। यह अभी बीटा है। यह सिर्फ़ पक्का पहचानने पर बोलेगा। जब पक्का न हो तो चुप रहेगा, सिर्फ़ एक छोटी कंपन होगी। पैसे के फ़ैसले के लिए इसे अकेला भरोसा न बनाएँ। कैमरा खुल रहा है। नोट को पीछे वाले कैमरे के सामने सीधा रखें।', true);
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
    setTimeout(() => {
      if (!video.videoWidth) say('कैमरा चालू नहीं हो पाया। कैमरा की अनुमति दें या पेज को बंद करके फिर खोलें।', true);
    }, 6000);
  } catch (e) {
    say('कैमरा नहीं खुल पाया। कैमरा की अनुमति दें।', true);
  }
});

// ---- torch
const torchBtn = document.getElementById('torch');
let torchOn = false, torchTrack = null;
function setupTorch(stream) {
  torchTrack = stream.getVideoTracks()[0];
  const caps = torchTrack.getCapabilities ? torchTrack.getCapabilities() : {};
  if (caps.torch) { torchAvailable = true; torchBtn.style.display = 'block'; }
  else setTimeout(() => sayOnce('इस फ़ोन पर टॉर्च नहीं चल सकती।', 60000), 6000);
}
let torchAvailable = false, autoTorchDone = false;
async function setTorch(on, msg) {
  if (!torchTrack) return;
  try {
    await torchTrack.applyConstraints({ advanced: [{ torch: on }] });
    torchOn = on;
    torchBtn.textContent = on ? 'टॉर्च बंद करें' : 'टॉर्च चालू करें';
    torchBtn.setAttribute('aria-label', torchBtn.textContent);
    if (msg) say(msg);
  } catch (e) { if (msg) say('टॉर्च नहीं चल पाई।'); }
}
function autoTorch() {
  if (!torchAvailable || torchOn || autoTorchDone) return;
  autoTorchDone = true;
  setTorch(true, 'रोशनी कम थी, टॉर्च चालू कर दी।');
}
torchBtn.addEventListener('click', () => setTorch(!torchOn, torchOn ? 'टॉर्च बंद है' : 'टॉर्च चालू है'));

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
  try { localStorage.setItem('note-app-sum', sumMode ? '1' : '0'); } catch (e) {}
  say(sumMode ? 'जोड़ मोड चालू। एक नोट दिखाइए, हटाइए, फिर अगला। हर पक्का नोट जुड़ेगा।' : 'जोड़ मोड बंद। अब एक-एक नोट बताऊँगा।', true);
});
totBtn.addEventListener('click', () => say(totalText(), true));
repBtn.addEventListener('click', () => {
  if (lastAnswer) say('फिर से: ' + lastAnswer, true);
  else say('अभी कोई नोट नहीं पहचाना। नोट कैमरे के सामने सीधा रखिए।', true);
});
undoBtn.addEventListener('click', () => {
  if (!stack.length) {
    if (lastAnnouncedValue) {
      corrections.push({ v: lastAnnouncedValue, t: Date.now() }); saveCorr();
      say('ठीक है, ' + HI[lastAnnouncedValue] + ' गलत मान लिया। जाँच में दर्ज कर दिया।', true);
    } else {
      say('अभी कुछ जोड़ा नहीं है, हटाने के लिए कुछ नहीं।', true);
    }
    return;
  }
  const v = stack.pop();
  total -= v; count--; counts[v] = Math.max(0, (counts[v] || 1) - 1);
  if (daily.date !== todayKey()) daily = { date: todayKey(), total: 0, count: 0, byValue: {} };
  if (daily.byValue[v]) { daily.byValue[v] = Math.max(0, daily.byValue[v] - 1); daily.total = Math.max(0, daily.total - v); daily.count = Math.max(0, daily.count - 1); saveDaily(); }
  corrections.push({ v: v, t: Date.now() }); saveCorr();
  say('गलत बताया, हटा दिया। ' + totalText(), true);
});
const dailyBtn = document.getElementById('dailyBtn');
let dayIdx = 0, dayIdxAt = 0;
dailyBtn.addEventListener('click', () => {
  const now = Date.now();
  if (now - dayIdxAt > 7000) dayIdx = 0; else dayIdx++;
  dayIdxAt = now;
  if (dayIdx === 0) { say(dailyText(), true); return; }
  const days = hist.slice().sort(function (x, y) { return x.date < y.date ? 1 : -1; }).filter(function (h) { return h.date !== todayKey(); });
  const h = days[dayIdx - 1];
  if (!h) { say('इससे पहले का कोई हिसाब नहीं है।', true); dayIdx = 0; return; }
  say(dayText(h, dayIdx), true);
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
