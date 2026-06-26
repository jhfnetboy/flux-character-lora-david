# David — a character LoRA for local FLUX, + the hybrid-panel pipeline

Train a **consistent cartoon character** that a local image model can redraw in any new
pose — and pair it with a pipeline that puts **pixel-perfect text** on the result.
All on a single Apple Silicon Mac. **Zero cloud cost. Your data never leaves the machine.**

> **The problem this solves:** ask a general image model to draw "the same character" ten
> times and you get ten different faces — it has no character memory. We fix that with a
> **LoRA** (a few-MB trainable patch that teaches the model one specific character), and we
> fix diffusion's other weakness — garbled on-image text — with **hybrid-panel** (generate
> art with no text, then overlay exact labels/diagrams with code).

Full write-up (plain-language): https://blog.mushroom.cv/blog/train-character-lora-local-flux-mac/

---

## 1. What we trained

A character we call **David**: a loose hand-drawn **comic** man — wide-brim bucket hat,
mirrored aviator sunglasses, khaki multi-pocket utility vest, light stubble.

| | |
|---|---|
| Base model | FLUX.2-klein-4B (4-bit MLX, local, ~4.3GB) |
| Trainer | [`mflux`](https://github.com/filipstrand/mflux) `mflux-train` (MLX, Apple Silicon) |
| Dataset | 8 **clean, isolated** comic Davids on plain white (trigger word `dvdcto`) |
| Config | rank-16 LoRA, **25 epochs** × 8 imgs = 200 iterations |
| Hardware | Apple M1 Max / 64GB · ~2.7 hours |
| Result | `lora/david-comic-lora.safetensors` (92MB, round-2 clean version) |

> **This took two rounds — and the failure is the most useful lesson here.** See §3.5.

---

## 2. The training process, in pictures

Training is a "fill-in-the-blank" loop: take a sample → splash random **noise** on it →
ask the model to restore it → measure how far off → nudge the model's **weights** a little.
Repeat thousands of times and the model commits "what David looks like" to memory. We never
change the prompt; we change the model's weights. Every 20 epochs it renders a preview so we
can watch it learn:

| Stage | Preview |
|---|---|
| **Training sample** (what we feed it) | ![sample](progression/sample-input-01.png) |
| **Epoch 0** — base model improvises *a* person, not our David | ![e0](progression/epoch-000.png) |
| **Epoch 40** — mid-training chaos (normal! don't panic) | ![e40](progression/epoch-040.png) |
| **Epoch 80** — the outline emerges, elements stabilize | ![e80](progression/epoch-080.png) |
| **Epoch 140** — recognizes David, new pose | ![e140](progression/epoch-140.png) |
| **Epoch 360** — converged | ![e360](progression/epoch-360.png) |

> The wobbly "text" in previews is diffusion's chronic weakness (it can't spell). That's
> exactly what **hybrid-panel** (below) fixes.

---

## 3. The result — same David, brand-new poses

Generated with the round-2 LoRA + trigger word `dvdcto` (at `--lora-scales 0.8`), in
**poses that were not in the training set** — proving cross-image character consistency:

| "sitting at a laptop" | "thumbs up" | "waving, walking" |
|---|---|---|
| ![r1](results/result-laptop.png) | ![r2](results/result-thumbsup.png) | ![r3](results/result-waving.png) |

Clean, isolated, and unmistakably the same David every time — bucket hat, mirrored
sunglasses, multi-pocket vest, light stubble. **Character consistency achieved.**

## 3.5 The failure that taught us everything (round 1 → round 2)

Our **first** attempt produced a **monster**: a distorted David surrounded by floating
boxes and gibberish speech bubbles.

![round 1 monster vs round 2 clean](results/round1-monster-vs-round2-clean.png)
*Left: round-1 (epoch 360) — overfit + dirty data. Right: round-2 (epoch 200) — clean.*

Two root causes, two fixes — **all the optimizations that matter for a small character LoRA**:

| Problem (round 1) | Why it broke | Fix (round 2) |
|---|---|---|
| **Dirty dataset** — training crops still had diagram boxes, arrows, text and speech bubbles next to David | The LoRA learned the *clutter* as part of "David" → scattered boxes everywhere | **Clean, isolated data**: 8 Davids alone on plain white, no boxes/text. (We generated these from the round-1 LoRA at low `--lora-scales 0.7` with an "isolated, no boxes" prompt, then hand-picked the cleanest — self-distillation to clean up.) |
| **Overfitting** — 60 epochs on 6 images; the final checkpoint memorized noise | More epochs ≠ better; loss plateaued at ~0.20 and quality *degraded* | **Fewer epochs (25), checkpoint every 10**, then **pick the best checkpoint by eye** — not blindly the last one |

Plus: captions emphasize `isolated on plain white background, no text`; inference at
`--lora-scales 0.8` (not 1.0) to avoid dragging in residual style.

**Takeaways for any small character LoRA:** (1) data cleanliness beats everything — one
stray box in the crops poisons the result; (2) don't over-train a few-image LoRA; (3) save
intermediate checkpoints and pick the best, the last is often overfit; (4) it still can't
render text — that's by design, handled by **hybrid-panel** below.

---

## 4. hybrid-panel — what it is, and why

`hybrid-panel/` is a tiny pipeline that produces comic/explainer panels by **splitting the
job between the two tools that are each good at one half**:

| Layer | Tool | Why |
|---|---|---|
| **Art** | local FLUX (+ this LoRA), generated **textless** | diffusion is clean when it isn't forced to write |
| **Text + diagram** | SVG (hand-font) → `rsvg-convert` | exact labels, boxes, arrows — pixel-perfect |
| **Composite** | ImageMagick | overlay + compress to <90KB |

This fixes the two things diffusion is worst at — **garbled on-image text** and **broken
diagrams** — while the LoRA fixes the third — **character drift**. Net result: a
**character-consistent, text-accurate, zero-cost** local comic line.

**Use it:**
```bash
source ~/venvs/ml/bin/activate
python3 hybrid-panel/panel_gen.py spec.json out.png
```
You write a small JSON spec (a textless art prompt + label coords/colors + boxes/arrows);
it generates the art, draws exact text/diagram as SVG, and composites. See
`hybrid-panel/SKILL.md` and `hybrid-panel/example-spec.json`. To use David specifically, add
`--lora-paths lora/david-comic-lora.safetensors --lora-scales 0.9` to the generate call and
put `dvdcto` in the art prompt.

A standalone test (man + crossed-out "password" box + "Face ID" arrow + "no password, no
seed" underline) renders **every label perfectly** where raw FLUX would garble them.

---

## 5. Reproduce it yourself (quick)

```bash
# 0. deps
brew install imagemagick librsvg
python3 -m venv ~/venvs/ml && source ~/venvs/ml/bin/activate
pip install mflux

# 1. base model (~4.3GB, one-time)
hf download Runpod/FLUX.2-klein-4B-mflux-4bit \
  --local-dir ~/.omlx/models/FLUX.2-klein-4B-mflux-4bit

# 2. data: each image gets a same-named .txt (trigger word + style + pose); add a preview.txt
#    (see data/ in this repo for the exact 6 images + captions)

# 3. train (config.json in this repo; fix model/model_path per the gotcha below)
mflux-train --config config.json --dry-run     # ✅ Training config validated.
mflux-train --config config.json | tee train.log

# 4. generate
mflux-generate-flux2 \
  --model ~/.omlx/models/FLUX.2-klein-4B-mflux-4bit --base-model flux2-klein-4b \
  --lora-paths lora/david-comic-lora.safetensors --lora-scales 1.0 \
  --steps 8 --guidance 1.0 --width 1024 --height 1024 \
  --prompt "dvdcto, comic cartoon man, bucket hat, sunglasses, khaki vest, thumbs up, white background, no text" \
  --output david.png
```

> **Two must-hit gotchas**
> 1. `mflux-train` reads **only the config** and ignores CLI model args. In `config.json`,
>    `model` must be the **name** `flux2-klein-4b` (used to detect the architecture); give
>    the local weights via **`model_path`**. A local path in `model` errors with
>    `Flux1 training is no longer supported`.
> 2. `data/preview*.txt` is **required** or training errors.

Full step-by-step (Chinese): [`docs/TRAINING-zh.md`](docs/TRAINING-zh.md).

---

## 6. Repo layout

```
.
├── README.md                          # this file
├── config.json                        # the exact training config used
├── data/                              # 8 clean training images + captions + preview.txt (round-2)
├── progression/                       # preview images: round-1 epochs 0→360 + round-2 epoch 200
├── results/                           # new-pose generations made with the trained LoRA
├── lora/david-comic-lora.safetensors  # the trained LoRA (the result, 92MB, via Git LFS)
├── train-loss.json                    # per-step loss
├── hybrid-panel/                      # the textless-art + SVG-overlay pipeline (skill)
└── docs/TRAINING-zh.md                # full Chinese write-up incl. reproducible commands
```

---

## Why this matters

This is what **digital public goods** look like in practice: an ordinary person, on their
own computer, can reliably produce their own character content — beholden to no platform,
paying nothing, handing over no data. Part of the
[Mycelium Protocol](https://blog.mushroom.cv) ecosystem.

© 2026 Mycelium Protocol. Code & docs under MIT; see model/tool upstreams for their licenses.
