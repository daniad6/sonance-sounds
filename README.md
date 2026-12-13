# Sonance sounds

Sample sets that Sonance's Library downloads on first use and that are not on GitHub elsewhere.
Each folder keeps its source's own README and license files. Where and when every set was fetched is
in [SOURCES.md](SOURCES.md); the untouched downloads are on the `raw` branch.

| Folder | Source | License |
|---|---|---|
| `freepats/*` | [FreePats](https://freepats.zenvoid.org/) (21 sets, as published) | CC0 1.0 |
| `bigcat-cello` | [Karoryfer x bigcat cello](https://shop.karoryfer.com/pages/free-karoryfer-x-bigcat-cello) | CC0 1.0 |
| `iowa/*` | [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html) | "may be downloaded and used for any projects, without restrictions" ([iowa/TERMS.txt](iowa/TERMS.txt)) |

Changes made here:

* `bigcat-cello/Programs/sonance.sfz` and its `sonance_*.sfz` maps: the bowed (velocity layer) program's
  sustain, marcato and staccato maps and the plucked map, chosen by key switches (A#0 pizzicato,
  B0 staccato, C1 marcato, C#1 sustain) instead of the Voices control, and moved up an octave so the
  notes sound where they are played. The original programs are unchanged.
* `iowa/*`: cut from the recordings by [tools/iowa.py](tools/iowa.py) into one trimmed FLAC per note,
  tuned, and looped over the steady part for held notes (the loop's end is crossfaded from before its
  start in the file). Notes whose recording is not steady are left out and their neighbours stretch over
  them. The 2012 viola files hold 96 kHz audio under a 44.1 kHz header and are read at 96 kHz. The
  viola plays pp, mf and ff as velocity layers; the other Iowa sets were published at ff only, so softer
  velocities close a low-pass filter. Our cutting, tuning and SFZ programs are CC0.
