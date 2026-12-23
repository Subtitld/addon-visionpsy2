# VisionPsy2 OCR add-on for Subtitld

Offline **OCR of picture subtitles** for [Subtitld](https://subtitld.org) with
[VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M), a small
vision-language model by Tether AI Research.

DVD subtitles (VobSub), Blu-ray subtitles (PGS), DVB subtitles and others are
drawn as pictures, not written as text. With this add-on installed, Subtitld
opens them, reads every subtitle as text and keeps their times and places.

## Which OCR add-on to use

Subtitld has three. For most subtitles
[PP-OCRv5](https://github.com/Subtitld/addon-ppocr) is the practical choice:
about 25 ms a line, where VisionPsy2 takes seconds a subtitle. VisionPsy2 is
for what it lacks:

- one model reads 19 languages, **Hebrew and Vietnamese** among them, which
  PP-OCRv5 has no model for (Thai is left out: it misreads a quarter of it);
- it misread fewer letters in our test, most of all in Arabic, Polish and Czech.

Letters misread on made-up DVD and Blu-ray subtitle pictures, the same ones for
all (mean character error rate; every picture has one of 20 fixed sentences or
so, so take it as a comparison, not as what a film will give):

| | 124 pictures, 17 languages | with Hebrew and Vietnamese, 128 |
|---|---|---|
| VisionPsy2, *Careful* | 0.5 % | 0.6 % |
| VisionPsy2, one look (*Fast*) | 1.1 % | 1.3 % |
| PP-OCRv5 | 2.0 % | no model |

*Fast* was measured before Chinese punctuation was put right, which it now is.
*Balanced*, the default, combines the two and was not measured on the whole set.

One look took about 2 seconds a subtitle on a busy Core i7-13700T, an enlarged
one 3 to 8. A film has a thousand subtitles or more: expect the better part of
an hour, or more.

What to look out for: a language model bends unusual spellings toward the
words it knows (it read "Subtitld" as "Subtitled"), so check names.

## What it needs

- **Disk:** about 700 MB. The model (577 MB) downloads once, the first time it
  is needed, from Hugging Face at a pinned revision, checked by sha256.
- **Memory:** 2 GB free.
- **Processor:** any 64-bit one; on Windows and Linux much faster with AVX2.
  No graphics card is used.

## Settings

| Setting | Default | |
|---|---|---|
| Reading | Balanced | *Balanced* looks a second time, enlarged, when the model is unsure of a letter or a line is missing; *Fast* never does; *Careful* enlarges every picture |
| CPU threads | 0 | 0 picks half the logical processors, at most 8 |

## How it works

The model runs in [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
`tools/build_native.py` builds llama.cpp's server, `llama-server`, from source
at a pinned release, for the CPU only, without its chat UI and without HTTPS.
The add-on starts it on 127.0.0.1 with the first picture and asks it for the
text of each picture, enlarged so that a line is about 56 pixels high, or 80
for a second look. The
subtitles' language, when Subtitld knows it, goes into the question as a hint.
The confidence it reports is the geometric mean of the answer's token
probabilities; Subtitld reads a doubtful picture again the other way round.

The server stops with the add-on; on Linux it also dies with it (the
parent-death signal), and on Windows with the job object it is assigned to.
The add-on itself needs nothing but Python's standard library.

`$VISIONPSY2_MODEL_DIR` names a folder that already holds the model's two
files; `$HF_ENDPOINT` a Hugging Face mirror.

## The protocol

```
request:  {"id", "type": "ocr.recognize",
           "params": {"images": [{"id", "path"}], "language": "pt-br", "options": {}}}
partial:  {"index", "text", "confidence"}       one per picture, in order
progress: {"value": 0..1, "message"}
result:   {"texts": [...], "confidences": [...], "model", "engine"}
```

Each picture is an 8-bit grayscale PGM (P5), dark text on a light background.

## Building

Linux, in the AlmaLinux 8 container, so the archive runs on glibc 2.28 and
newer (needs Docker):

```bash
tools/build_linux.sh                      # llama.cpp, tests, the bundle, the archive
tools/test_archive.sh almalinux:8         # the archive, installed as Subtitld does, on AlmaLinux 8
```

From source:

```bash
python tools/build_native.py              # Linux: tools/build_native_linux.sh
pip install -e '.[build,dev]'
pytest
pyinstaller pyinstaller.spec --noconfirm
dist/visionpsy2-addon/visionpsy2-addon --self-test
```

The release workflow builds, proves and publishes all four platforms on a tag `v<version>` matching `manifest.json`; a manual run can build only some
platforms (`targets`).

## Haiku

llama-server is built on Haiku: the release workflow does it in a virtual
machine with a stock R1/beta6, and tests the archive in a second one. A system
with updated GCC packages will not do: its programs do not start on a stock
one. Haiku has no PyInstaller: the add-on runs on HaikuPorts' Python 3.14.

```bash
python3.14 tools/build_native.py
python3.14 tools/build_haiku.py
```

## Licence

The add-on is Apache-2.0, and so are VisionPsy2's weights and Qwen3.5-0.8B,
which it was fine-tuned from. llama.cpp and ggml are MIT, with cpp-httplib and
nlohmann/json (MIT), miniaudio (MIT-0 or public domain), Wuffs (MIT or
Apache-2.0) and subprocess.h (Unlicense) compiled in. Each archive carries
`THIRD_PARTY_LICENSES/` with the licence of everything frozen into it.
