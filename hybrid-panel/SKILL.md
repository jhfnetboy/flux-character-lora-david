# hybrid-panel — local comic panels with PERFECT text & diagrams

Generate comic/explainer panels **locally and cheaply** by splitting the job:

| Layer | Tool | Why |
|---|---|---|
| **Art** | FLUX.2 Klein (mflux, local MLX) — generated **textless** | diffusion is clean when it doesn't have to write |
| **Text + diagram** | SVG (hand-font) → `rsvg-convert` | exact labels, boxes, arrows — pixel-perfect |
| **Composite** | ImageMagick | overlay + compress <90KB |

This fixes diffusion's 3 weaknesses: garbled on-image text, broken diagrams, and (optionally, via `ref_image`) character drift. Zero cloud cost.

## When to activate
- User wants comic/explainer panels with **exact labels** (e.g. "AirAccount", "Tier 1", "no password") or **diagram structure** (boxes/arrows/stacks) — where gpt-image cost or text garbling is a problem.
- User says "用本地流水线出图", "hybrid panel", "无文字模式 + 叠字".

## Usage
```bash
source ~/venvs/ml/bin/activate
python3 ~/.claude/skills/hybrid-panel/panel_gen.py spec.json out.png
# debug helpers:
python3 .../panel_gen.py --art-only spec.json art.png         # just the FLUX art
python3 .../panel_gen.py --overlay-only art.png spec.json out.png  # re-draw labels on existing art
```

## Spec (JSON) — coords are final-image pixels
```json
{
  "art_prompt": "loose hand-drawn cartoon, white bg, <scene>, no text",
  "width": 1280, "height": 720, "steps": 8, "seed": 42,
  "ref_image": null,
  "font": "Bradley Hand, Marker Felt, Comic Sans MS, sans-serif",
  "labels": [{"text":"AirAccount","x":900,"y":120,"size":44,"color":"#1a1a1a","rotate":-3,"anchor":"start","underline":false}],
  "boxes":  [{"x":820,"y":80,"w":360,"h":90,"stroke":"#1a1a1a","rx":14,"width":3}],
  "arrows": [{"x1":600,"y1":200,"x2":800,"y2":200,"color":"#f08a24","width":4}],
  "lines":  [{"x1":820,"y1":80,"x2":1180,"y2":170,"color":"#e23b2e","width":6}]
}
```
Tips: keep the right/empty area of the art clear for labels (say "empty white space on the right" in the prompt). `anchor`: start|middle|end. `rotate` degrees for a hand-drawn tilt.

## Consistency (phase 2)
- `seed` fixed + same prompt template ⇒ similar character.
- `ref_image`: pass a canonical character PNG (uses FLUX.2 reference input / Kontext if the local build supports `--image-path`). For strong identity across many panels, train a per-IP **LoRA** in Draw Things and add `--lora` to `generate_art` (TODO hook).

## Palette (matches the Mycelium/tour style)
ink `#1a1a1a` · red `#e23b2e` · orange `#f08a24` · blue `#2f6df0` · soft `#faf7f2`

## Limits
- FLUX still owns the character/face quality; this skill does not fix anatomy — pick a good seed.
- Local FLUX.2 Klein is lighter than cloud; for hero portraits gpt-image may still look richer. Use hybrid for **label/diagram-heavy** panels where text correctness matters most.
