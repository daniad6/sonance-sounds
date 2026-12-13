# Cuts the University of Iowa MIS recordings into trimmed, looped FLAC samples and writes SFZ programs.
# Usage: python3 -I iowa.py <unzipped folder> <viola 2012 folder> <out folder>
import subprocess, sys, os, re, json, numpy as np

SR = 44100
NOTE = {'C': 0, 'Db': 1, 'D': 2, 'Eb': 3, 'E': 4, 'F': 5, 'Gb': 6, 'G': 7, 'Ab': 8, 'A': 9, 'Bb': 10, 'B': 11}
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def midi(name):
    m = re.fullmatch(r'([A-G]b?)(\d)', name)
    return 12 * (int(m.group(2)) + 1) + NOTE[m.group(1)]

def nname(k): return f'{NAMES[k % 12]}{k // 12 - 1}'

def load(path, true_rate=None):
    # The 2012 viola files say 44.1 kHz in their headers but hold 96 kHz audio (the page says 96k;
    # read at 44.1 kHz every note sounds 13.5 semitones low).
    af = ['-af', f'asetrate={true_rate},aresample={SR}:resampler=soxr'] if true_rate else ['-ar', str(SR)]
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '2'] + af + ['-'], capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype='<f4').reshape(-1, 2).astype(np.float64)

def save(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-c:a', 'flac',
                    '-sample_fmt', 's32', '-bits_per_raw_sample', '24', '-compression_level', '8', path],
                   input=np.clip(x, -1, 1).astype('<f4').tobytes(), check=True)

def env(x, hop=441):
    m = np.abs(x).max(axis=1)
    n = len(m) // hop
    return np.sqrt((m[:n * hop].reshape(n, hop) ** 2).mean(axis=1)), hop

def f0(x, lo=25.0, hi=4500.0):
    """Pitch of a mono segment by normalized autocorrelation (first strong peak)."""
    x = x - x.mean()
    n = len(x)
    s = np.fft.rfft(x * np.hanning(n), 2 * n)
    ac = np.fft.irfft(np.abs(s) ** 2)[:n]
    ac /= ac[0] + 1e-12
    a, b = int(SR / hi), min(int(SR / lo), n - 2)
    seg = ac[a:b]
    if not len(seg): return None
    top = seg.max()
    for i in range(1, len(seg) - 1):
        if seg[i] > 0.85 * top and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]:
            y0, y1, y2 = seg[i - 1], seg[i], seg[i + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
            return SR / (a + i + d)
    return None

def hps(m, lo=50.0, hi=2500.0):
    """Fundamental by harmonic product spectrum over a steady stretch (ignores hum under `lo`)."""
    n = len(m)
    sp = np.abs(np.fft.rfft((m - m.mean()) * np.hanning(n), 8 * n))
    fr = np.fft.rfftfreq(8 * n, 1 / SR)
    sp[fr < lo * 0.9] = 0
    prod = np.log(sp + 1e-9)
    acc = prod.copy()
    for h in (2, 3, 4):
        d = prod[::h]
        acc[:len(d)] += d
    band = (fr >= lo) & (fr <= hi)
    i = np.argmax(np.where(band, acc, -np.inf))
    # refine on the strongest of the first harmonics near i
    return fr[i]

def yin(m, klo, khi):
    """Fundamental searched only between keys klo-1 and khi+1 (so no octave errors), by YIN."""
    m = m - m.mean()
    tmin = int(SR / (440 * 2 ** ((khi + 1 - 69) / 12))) - 1
    tmax = int(SR / (440 * 2 ** ((klo - 1 - 69) / 12))) + 2
    W = min(len(m) - tmax - 1, 8192)
    if W < 1024: return None
    x0 = m[:W]
    d = np.array([np.sum((x0 - m[t:t + W]) ** 2) for t in range(tmin, tmax + 1)])
    i = int(np.argmin(d))
    if 0 < i < len(d) - 1:
        y0, y1, y2 = d[i - 1], d[i], d[i + 1]
        i = i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    return SR / (tmin + i)

def cents_off(f, k): return 1200 * np.log2(f / (440 * 2 ** ((k - 69) / 12)))

def trim(x, floor_db=-60):
    e, hop = env(x)
    pk = e.max()
    noise = np.percentile(e, 10)
    on_t = max(pk * 10 ** (-40 / 20), noise * 10 ** (12 / 20))
    end_t = max(pk * 10 ** (floor_db / 20), noise * 10 ** (6 / 20))
    on = int(np.argmax(e > on_t))
    back = 0
    while on > 0 and back < 5 and e[on - 1] > noise * 2 and e[on - 1] < e[on]: on -= 1; back += 1
    loud = np.nonzero(e > end_t)[0]
    end = loud[-1] + 5 if len(loud) else len(e)
    a = max(0, on * hop - 220)
    b = min(len(x), end * hop)
    y = x[a:b].copy()
    f = min(len(y), int(0.05 * SR))
    y[-f:] *= np.linspace(1, 0, f)[:, None] ** 2
    fi = min(len(y), 64)
    y[:fi] *= np.linspace(0, 1, fi)[:, None]
    return y

def loop(y, period):
    """Loop points over the sustain, with the loop's end crossfaded from before its start, so the jump
    from end to start is seamless. Returns (y, start, end) or None when there is no steady part."""
    e, hop = env(y, 2205)
    pk = e.max()
    ipk = int(np.argmax(e > pk * 0.6))
    s0 = max(ipk + 3, int(0.3 * SR / hop))
    # the sustain ends where the level falls 6 dB under its median (the release starts)
    if s0 >= len(e) - 10: return None
    med = np.median(e[s0:])
    tail = np.nonzero(e[s0:] > med * 0.5)[0]
    s1 = s0 + tail[-1] if len(tail) else len(e)
    b = s1 * hop - int(0.08 * SR)
    a_lo = s0 * hop + int(0.08 * SR)
    if b - a_lo < int(0.35 * SR): return None
    m = y.mean(axis=1)
    W = 2048
    ref = m[b - W:b]
    cands = range(a_lo, b - int(0.3 * SR))
    # correlation of the window ending at b with every window ending at a
    seg = m[a_lo - W:b - int(0.3 * SR)]
    num = np.correlate(seg, ref, mode='valid')
    c2 = np.cumsum(np.concatenate([[0], seg ** 2]))
    den = np.sqrt((c2[W:] - c2[:-W]) * (ref ** 2).sum()) + 1e-12
    score = num / den
    # prefer long loops: a small bonus for an earlier start
    score = score - 0.05 * np.arange(len(score)) / len(score)
    i = int(np.argmax(score))
    a = a_lo + i
    if score[i] < 0.3: return None
    F = min(int(0.12 * SR), a - s0 * hop, (b - a) // 2)
    z = y.copy()
    w = np.sin(np.linspace(0, np.pi / 2, F)) ** 2
    z[b - F:b] = y[b - F:b] * (1 - w)[:, None] + y[a - F:a] * w[:, None]
    return z, a, b

def notes_of_file(x, count, gap=0.5):
    """Splits a several-notes recording on its silences; returns `count` (start, end) frames."""
    e, hop = env(x, 4410)
    loud = np.sort(e)[int(len(e) * 0.97)]
    for db in (-12, -10, -15, -8, -18, -20, -6, -22):
        act = e > loud * 10 ** (db / 20)
        segs, i = [], 0
        while i < len(act):
            if act[i]:
                j, quiet = i, 0
                while j < len(act) and quiet < gap * SR / hop:
                    quiet = quiet + 1 if not act[j] else 0
                    j += 1
                segs.append((i, j - quiet))
                i = j
            else:
                i += 1
        segs = [s for s in segs if (s[1] - s[0]) * hop >= 0.8 * SR]
        if len(segs) == count or (count is None and db == -15):
            return [(max(0, s * hop - int(0.5 * SR)), min(len(x), t * hop + int(1.0 * SR))) for s, t in segs]
    return None

def sample(x, name, out, sustained, report, expect=None):
    """Trims, measures and loops one note; writes `out`. Returns (midi key, tune cents, loop) or None."""
    y = trim(x)
    if sustained:
        e, hop = env(y, 2205)
        held = np.nonzero(e > e.max() * 10 ** (-12 / 20))[0]
        st = e[int(0.3 * SR / hop):held[-1] - 1] if len(held) else e[:0]
        if len(st) > 5 and 20 * np.log10(st.max() / (st.min() + 1e-9)) > 18:
            report.append(f'{out}: unsteady ({20 * np.log10(st.max() / (st.min() + 1e-9)):.0f} dB), left out')
            return None
    m = y.mean(axis=1)
    a = int(0.25 * SR)
    seg = m[a:a + int(0.4 * SR)] if len(m) > a + int(0.4 * SR) else m[len(m) // 4:]
    key = midi(name) if expect is None else expect
    name = name or nname(key)
    f = yin(m[int(0.3 * SR):], key, key) if len(m) > int(0.6 * SR) else None
    tune = 0.0
    if f:
        c = cents_off(f, key)
        if abs(c) <= 60: tune = -c
        else:
            # how far off; octave errors of the detector are ignored, real mislabels reported
            k2 = int(round(69 + 12 * np.log2(f / 440)))
            report.append(f'{out}: named {nname(key)} measures {f:.1f} Hz ({nname(k2)} {cents_off(f, k2):+.0f}c)')
    lp = None
    if sustained:
        r = loop(y, None)
        if r: y, la, lb = r; lp = (la, lb)
        else: report.append(f'{out}: no loop')
    save(out, y)
    return key, round(tune, 1), lp, len(y)

def region(path, key, lo, hi, tune, lp, extra=''):
    s = f'<region> sample={path} pitch_keycenter={key} lokey={lo} hikey={hi}'
    if abs(tune) >= 1: s += f' tune={tune:.0f}'
    if lp: s += f' loop_mode=loop_continuous loop_start={lp[0]} loop_end={lp[1] - 1}'
    return s + extra + '\n'

def spans(keys, lo_limit=None, hi_limit=None):
    """Key ranges that split the gaps between sampled keys."""
    ks = sorted(keys)
    out = {}
    for i, k in enumerate(ks):
        lo = ks[i - 1] + (k - ks[i - 1]) // 2 + 1 if i else (lo_limit if lo_limit is not None else k)
        hi = k + (ks[i + 1] - k) // 2 if i + 1 < len(ks) else (hi_limit if hi_limit is not None else k)
        out[k] = (lo, hi)
    return out

HEADER = """// {title}
// From the University of Iowa Musical Instrument Samples (theremin.music.uiowa.edu), which "may be
// downloaded and used for any projects, without restrictions". Cut into one trimmed sample per note,
// tuned and, for held notes, looped over the steady part (the loop's end is crossfaded from before
// its start in the file) by Sonance's iowa.py; the recordings are otherwise unchanged.
"""

WINDS = {  # folder: (out id, title, [(articulation switch or None, label, file prefix)])
    'alto-flute': ('alto-flute', 'Alto Flute', [(None, '', 'AltoFlute.vib.ff')]),
    'bass-flute': ('bass-flute', 'Bass Flute', [(None, '', 'BassFlute.ff')]),
    'bass-clarinet': ('bass-clarinet', 'Bass Clarinet', [(None, '', 'BassClarinet.ff')]),
    'eb-clarinet': ('eb-clarinet', 'E-flat Clarinet', [(None, '', 'EbClarinet.ff')]),
    'bass-trombone': ('bass-trombone', 'Bass Trombone', [(None, '', 'BassTrombone.ff')]),
    'soprano-saxophone': ('soprano-saxophone', 'Soprano Saxophone', [(24, 'Vibrato', 'SopSax.vib.ff'), (25, 'Straight', 'SopSax.nonvib.ff')]),
    'crotales': ('crotales', 'Crotales', [(None, '', 'Crotale.ff')]),
}

def winds(src, out, only=None):
    report, summary = [], {}
    for folder, (oid, title, arts) in WINDS.items():
        if only and oid not in only: continue
        perc = oid == 'crotales'
        text = [HEADER.format(title=title + ', played fortissimo' + ('' if perc else '; softer velocities close a low-pass filter'))]
        text.append('<global>\n' + ('loop_mode=one_shot ampeg_release=2\n' if perc else
                    'ampeg_attack=0.005 ampeg_release=0.15\nfil_type=lpf_2p cutoff=1200 fil_veltrack=4800\n'))
        if len(arts) > 1:
            text.append(f'<control>\n' + ''.join(f'label_key{s}={l}\n' for s, l, _ in arts))
        for sw, label, prefix in arts:
            files = sorted(f for f in os.listdir(os.path.join(src, folder)) if f.startswith(prefix + '.') and f.endswith('.aif'))
            notes = {}
            for f in files:
                name = f[len(prefix) + 1:].split('.')[0]
                x = load(os.path.join(src, folder, f))
                tag = (label.lower() + '-') if label else ''
                rel = f'samples/{tag}{name}.flac'
                got = sample(x, name, os.path.join(out, oid, rel), not perc, report)
                if got: notes[got[0]] = (rel, got[1], got[2])
            sp = spans(notes)
            if sw is not None:
                text.append(f'<group> sw_lokey={arts[0][0]} sw_hikey={arts[-1][0]} sw_last={sw} sw_default={arts[0][0]} sw_label={label}\n')
            else:
                text.append('<group>\n')
            for k in sorted(notes):
                rel, tune, lp = notes[k]
                if perc: tune = 0  # inharmonic: the detector locks on a partial, keep the recorded pitch
                text.append(region(rel, k, sp[k][0], sp[k][1], tune, lp))
            summary[oid] = (min(notes), max(notes), len(notes))
        open(os.path.join(out, oid, oid + '.sfz'), 'w').write(''.join(text))
    return report, summary

def viola(src, out):
    """The 2012 viola: several notes per file at pp, mf and ff, cut on the silences between them."""
    report = []
    got = {}  # (string, dyn, key) -> (rel, tune, loop)
    for f in sorted(os.listdir(src)):
        m = re.fullmatch(r'Viola\.arco\.sul([A-G])\.(pp|mf|ff)\.([A-G]b?\d)([A-G]b?\d)\.stereo\.aif', f)
        if not m: report.append(f'skip {f}'); continue
        string, dyn, a, b = m.groups()
        keys = list(range(midi(a), midi(b) + 1))
        x = load(os.path.join(src, f), 96000)
        cuts = notes_of_file(x, len(keys))
        if cuts is not None:
            labelled = list(zip(keys, cuts))
        else:
            # some notes are missing: name each one by its pitch, searched within the file's range
            labelled = []
            for c in notes_of_file(x, None):
                y = trim(x[c[0]:c[1]]).mean(axis=1)
                fr = yin(y[int(0.3 * SR):], keys[0], keys[-1])
                k = int(round(69 + 12 * np.log2(fr / 440))) if fr else None
                if k in keys and k not in [l[0] for l in labelled]: labelled.append((k, c))
            report.append(f'{f}: {len(labelled)} of {len(keys)} notes, by pitch: {" ".join(nname(k) for k, _ in labelled)}')
        for k, (s, t) in labelled:
            rel = f'samples/{dyn}-sul{string}-{nname(k).replace("#", "s")}.flac'
            r = sample(x[s:t], None, os.path.join(out, 'viola', rel), True, report, expect=k)
            if r: got[(string, dyn, k)] = (rel, r[1], r[2])
    # each key from the lowest string that plays it comfortably: C to F#3, G to C#4, D above
    def strings_for(k):
        if k < midi('G3'): return ['C']
        if k < midi('D4'): return ['G', 'C']
        if k < midi('C5'): return ['D', 'G']
        return ['D', 'G']
    vel = {'pp': (1, 52), 'mf': (53, 96), 'ff': (97, 127)}
    text = [HEADER.format(title='Viola, arco, at pp, mf and ff (velocity layers), from the 2012 recordings'),
            '<global>\nampeg_attack=0.01 ampeg_release=0.25 amp_veltrack=40\n']
    per_dyn = {}
    for dyn in ('pp', 'mf', 'ff'):
        chosen = {}
        for k in range(midi('C3'), midi('D6') + 1):
            for st in strings_for(k):
                if (st, dyn, k) in got: chosen[k] = got[(st, dyn, k)]; break
        per_dyn[dyn] = chosen
    for dyn, (lo, hi) in vel.items():
        chosen = per_dyn[dyn]
        # a key missing at this dynamic takes the nearest dynamic's sample
        order = {'pp': ['mf', 'ff'], 'mf': ['ff', 'pp'], 'ff': ['mf', 'pp']}[dyn]
        text.append(f'<group> lovel={lo} hivel={hi}\n')
        for k in range(midi('C3'), midi('D6') + 1):
            s = chosen.get(k) or next((per_dyn[o][k] for o in order if k in per_dyn[o]), None)
            if s is None: report.append(f'viola: no sample for {nname(k)}'); continue
            text.append(region(s[0], k, k, k, s[1], s[2]))
    open(os.path.join(out, 'viola', 'viola.sfz'), 'w').write(''.join(text))
    return report

if __name__ == '__main__':
    src, viola_src, out = sys.argv[1:4]
    only = sys.argv[4].split(',') if len(sys.argv) > 4 else None
    if only == ['viola']:
        print('\n'.join(viola(viola_src, out)))
    else:
        rep, summ = winds(src, out, only)
        print('\n'.join(rep)); print(json.dumps(summ))
