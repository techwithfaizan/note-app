"""Train an Indian-note classifier on public CC BY 4.0 data and export TF.js.
Runs in GitHub Actions (CPU). Writes model/ (model.json, shards, labels via meta.json).
Data: CaptainNemo18/IndianCurrencyDataset (re-upload of Mendeley DOI 10.17632/48ympv8jjf.1,
Veeramsetty, Singal, Badal, CC BY 4.0). not_note: flowers (tf_flowers) + synthetic colour images
+ tiny zoomed crops of notes (so plain colour or a fragment is NOT a note)."""
import os, re, glob, random, json, subprocess, sys
import numpy as np
from PIL import Image
import tensorflow as tf
from huggingface_hub import snapshot_download

random.seed(0); np.random.seed(0); tf.random.set_seed(0)
CLASSES = ['not_note','n10','n20','n50','n100','n200','n500','n2000']
FOLDER = {'Rs.10':'n10','Rs.20':'n20','Rs.50':'n50','Rs.100':'n100','Rs.200':'n200','Rs.500':'n500','Rs.2000':'n2000'}
IMG = 224
CAP = int(os.environ.get('CAP', '650'))   # images per note class
OUT = 'model'

def load(p, crop=None):
    im = Image.open(p); im.draft('RGB', (IMG*2, IMG*2)); im = im.convert('RGB')
    if crop:
        w, h = im.size; s = random.uniform(*crop)
        cw, ch = int(w*s), int(h*s); x = random.randint(0, w-cw); y = random.randint(0, h-ch)
        im = im.crop((x, y, x+cw, y+ch))
    return np.asarray(im.resize((IMG, IMG), Image.BILINEAR), dtype=np.uint8)

root = snapshot_download('CaptainNemo18/IndianCurrencyDataset', repo_type='dataset',
                         allow_patterns=['Rs.*/*'])
X, Y, G, SRC = [], [], [], []
for folder, lab in FOLDER.items():
    files = glob.glob(f'{root}/{folder}/*')
    random.shuffle(files)
    for p in files[:CAP]:
        m = re.match(r'(.+?\.jpg)_', os.path.basename(p))
        try: X.append(load(p))
        except Exception as e: print('skip', p, e); continue
        Y.append(CLASSES.index(lab)); G.append(lab + '/' + (m.group(1) if m else os.path.basename(p))); SRC.append('note')
print('note images', len(X), flush=True)

# not_note part 1: flowers (CC BY 2.0 images, general photos)
fl = tf.keras.utils.get_file('flowers.tgz',
    'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz', untar=True)
fp = glob.glob(os.path.join(fl, '*', '*.jpg')); random.shuffle(fp)
for i, p in enumerate(fp[:900]):
    X.append(load(p)); Y.append(0); G.append(f'fl/{i}'); SRC.append('flower')
# part 2: tiny zoomed fragments of notes (colour of a note without being a note)
note_idx = [i for i, s in enumerate(SRC) if s == 'note']
rawfiles = glob.glob(f'{root}/Rs.*/*'); random.shuffle(rawfiles)
for i, p in enumerate(rawfiles[:500]):
    try: X.append(load(p, crop=(0.08, 0.2))); Y.append(0); G.append(f'frag/{i}'); SRC.append('frag')
    except Exception: pass
# part 3: plain colours / gradients / noise
for i in range(300):
    c0 = np.random.randint(0, 256, 3); c1 = np.random.randint(0, 256, 3)
    t = np.linspace(0, 1, IMG)[None, :, None] if i % 2 else np.linspace(0, 1, IMG)[:, None, None]
    img = (c0 * (1 - t) + c1 * t) * np.ones((IMG, IMG, 1))
    img = img + np.random.randn(IMG, IMG, 3) * np.random.choice([0, 6, 20])
    X.append(np.clip(img, 0, 255).astype(np.uint8)); Y.append(0); G.append(f'col/{i}'); SRC.append('colour')
X = np.stack(X); Y = np.array(Y); SRC = np.array(SRC)
print('total', X.shape, np.bincount(Y), flush=True)

groups = sorted(set(G)); random.shuffle(groups)
val_g = set(groups[:int(0.2 * len(groups))])
is_val = np.array([g in val_g for g in G])
Xtr, Ytr, Xva, Yva, Sva = X[~is_val], Y[~is_val], X[is_val], Y[is_val], SRC[is_val]
print('train', len(Xtr), 'val', len(Xva), flush=True)

from PIL import ImageFilter, ImageEnhance
def degrade(im_arr, rng):
    i = Image.fromarray(im_arr)
    k = rng.choice(['dark', 'bright', 'blur', 'small', 'smallblur', 'noisy', 'darkblur'])
    if k in ('small', 'smallblur'):
        s = rng.uniform(0.3, 0.8); n = int(IMG * s)
        bg = Image.new('RGB', (IMG, IMG), tuple(int(v) for v in rng.integers(40, 200, 3)))
        bg.paste(i.resize((n, n)), (int(rng.integers(0, IMG - n + 1)), int(rng.integers(0, IMG - n + 1)))); i = bg
    if k in ('blur', 'smallblur', 'darkblur'): i = i.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 5)))
    if k in ('dark', 'darkblur'): i = ImageEnhance.Brightness(i).enhance(rng.uniform(0.2, 0.6))
    if k == 'bright': i = ImageEnhance.Brightness(i).enhance(rng.uniform(1.4, 2.0))
    a = np.asarray(i).astype(np.float32)
    if k == 'noisy': a = a + rng.normal(0, rng.uniform(10, 35), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)
rng = np.random.default_rng(1)
Xd = np.stack([degrade(x, rng) for x in Xtr]); Yd = Ytr.copy()
Xtr = np.concatenate([Xtr, Xd]); Ytr = np.concatenate([Ytr, Yd])
print('train with degraded copies', len(Xtr), flush=True)

aug = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08), tf.keras.layers.RandomZoom((-0.3, 0.15)),
    tf.keras.layers.RandomTranslation(0.1, 0.1), tf.keras.layers.RandomContrast(0.35),
    tf.keras.layers.RandomBrightness(0.4, value_range=(0, 255))])
def mk(x, y, train):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if train:
        ds = ds.shuffle(len(x)).batch(32).map(lambda a, b: (tf.clip_by_value(aug(tf.cast(a, tf.float32), training=True), 0, 255), b))
    else:
        ds = ds.batch(32).map(lambda a, b: (tf.cast(a, tf.float32), b))
    return ds.prefetch(2)

base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), alpha=0.5, include_top=False, weights='imagenet')
base.trainable = False
inp = tf.keras.Input((IMG, IMG, 3))                      # raw 0-255 pixels
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(len(CLASSES), activation='softmax')(x)
model = tf.keras.Model(inp, out)
model.compile('adam', 'sparse_categorical_crossentropy', ['accuracy'])
model.fit(mk(Xtr, Ytr, True), validation_data=mk(Xva, Yva, False), epochs=6, verbose=2)
base.trainable = True
for l in base.layers[:-40]: l.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-4), 'sparse_categorical_crossentropy', ['accuracy'])
model.fit(mk(Xtr, Ytr, True), validation_data=mk(Xva, Yva, False), epochs=10, verbose=2)

def report(x, y, tag):
    pr = model.predict(mk(x, y, False), verbose=0)
    pred = pr.argmax(1); conf = pr.max(1)
    acc = float((pred == y).mean())
    # strict rule used by the app: top>=0.92 and p(not_note)<=0.05
    spoken = (pred != 0) & (conf >= 0.92) & (pr[:, 0] <= 0.05)
    note = y != 0
    wrong_spoken = float((spoken & (pred != y)).sum() / max(1, spoken.sum()))
    miss = float((~spoken & note).sum() / max(1, note.sum()))
    false_alarm = float((spoken & ~note).sum() / max(1, (~note).sum()))
    print(f'[{tag}] acc={acc:.3f} wrong_when_spoken={wrong_spoken:.3f} notes_not_announced={miss:.3f} false_alarm_on_notnote={false_alarm:.3f}')
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(y, pred): cm[a, b] += 1
    print(CLASSES); print(cm)
    return dict(acc=acc, wrong_when_spoken=wrong_spoken, notes_not_announced=miss, false_alarm=false_alarm)
r1 = report(Xva, Yva, 'val (same photo sessions: optimistic)')
# stress test: heavy blur / dark / bright on validation notes
def stress(x):
    out = []
    for im in x:
        i = Image.fromarray(im)
        k = random.choice(['dark', 'bright', 'blur', 'small'])
        if k == 'dark': i = Image.eval(i, lambda v: int(v * 0.35))
        elif k == 'bright': i = Image.eval(i, lambda v: min(255, int(v * 1.6 + 30)))
        elif k == 'blur':
            from PIL import ImageFilter; i = i.filter(ImageFilter.GaussianBlur(4))
        else:
            s = Image.new('RGB', (IMG, IMG), (90, 90, 90)); t = i.resize((120, 120)); s.paste(t, (50, 50)); i = s
        out.append(np.asarray(i))
    return np.stack(out)
r2 = report(stress(Xva), Yva, 'stress A (blur/dark/bright/small; similar to training degradations)')
import io
def stressB(x):
    out = []
    for im in x:
        i = Image.fromarray(im); k = random.choice(['lowres', 'jpeg', 'cast', 'rot'])
        if k == 'lowres': i = i.resize((32, 32)).resize((IMG, IMG))
        elif k == 'jpeg':
            b = io.BytesIO(); i.save(b, 'JPEG', quality=8); i = Image.open(io.BytesIO(b.getvalue())).convert('RGB')
        elif k == 'cast':
            a = np.asarray(i).astype(np.float32) * np.random.uniform(0.7, 1.3, 3) + np.random.uniform(-25, 25, 3); i = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        else: i = i.rotate(random.choice([-35, 35, 90]), fillcolor=(100, 100, 100))
        out.append(np.asarray(i))
    return np.stack(out)
r3 = report(stressB(Xva), Yva, 'stress B (low-res/jpeg/colour cast/rotation; NOT used in training)')

os.makedirs('/tmp/x', exist_ok=True)
model.save('/tmp/x/note.h5')
os.makedirs(OUT, exist_ok=True)
subprocess.check_call([sys.executable, '-m', 'tensorflowjs.converters.converter', '--input_format=keras', '/tmp/x/note.h5', OUT])
json.dump(dict(approved=False, classes=CLASSES, val=r1, stress_A=r2, stress_B=r3, note='public lab-style data only; NOT tested on real-world notes',
               data='CaptainNemo18/IndianCurrencyDataset CC BY 4.0 (Veeramsetty, Singal, Badal, 10.17632/48ympv8jjf.1)'),
          open(f'{OUT}/meta.json', 'w'), indent=1)
print('exported', os.listdir(OUT))
