#!/usr/bin/env python3
"""
hybrid-panel — local, cheap comic/illustration pipeline.

Splits the job by what each tool is good at:
  1. ART   : FLUX.2 Klein (mflux, local MLX) generates the illustration with NO text.
  2. TEXT+DIAGRAM : exact labels, boxes, arrows, underlines are drawn deterministically
                    as an SVG and rasterized (rsvg-convert) — pixel-perfect, hand-font.
  3. COMPOSITE : ImageMagick overlays the text/diagram layer on the art, then compresses.

This fixes the three weaknesses of diffusion-only generation:
  - garbled on-image text   -> labels are real fonts, 100% correct
  - broken diagrams         -> boxes/arrows are exact geometry
  - (consistency)           -> optional --ref reference image (FLUX Kontext, if installed)

Usage:
  python3 panel_gen.py spec.json out.png
  python3 panel_gen.py --art-only spec.json out.png      # skip overlay (debug)
  python3 panel_gen.py --overlay-only art.png spec.json out.png  # re-draw text on existing art

Spec JSON schema (all coords in final-image pixels):
{
  "art_prompt": "loose hand-drawn cartoon ... NO text, NO letters, NO words",
  "width": 1280, "height": 720,
  "steps": 8, "seed": 42,
  "ref_image": null,
  "font": "Bradley Hand, Marker Felt, Comic Sans MS, sans-serif",
  "labels":  [{"text":"AirAccount","x":900,"y":120,"size":44,"color":"#1a1a1a","rotate":-3,"anchor":"start","underline":false}],
  "boxes":   [{"x":820,"y":80,"w":360,"h":90,"stroke":"#1a1a1a","rx":14,"width":3}],
  "arrows":  [{"x1":600,"y1":200,"x2":800,"y2":200,"color":"#f08a24","width":4}],
  "lines":   [{"x1":..,"y1":..,"x2":..,"y2":..,"color":"#e23b2e","width":5}]   # e.g. cross-out
}
"""
import json, os, subprocess, sys, tempfile, html, shutil

MODEL = os.path.expanduser("~/.omlx/models/FLUX.2-klein-4B-mflux-4bit")
DEFAULT_FONT = "Bradley Hand, Marker Felt, Chalkboard SE, Comic Sans MS, sans-serif"
TARGET_BYTES = 92160  # <90KB


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write(f"\n[panel_gen] command failed: {' '.join(cmd[:4])}...\n{r.stderr[-800:]}\n")
        raise SystemExit(r.returncode)
    return r


def round16(n):
    return max(16, int(round(n / 16.0)) * 16)


def generate_art(spec, out):
    w, h = round16(spec["width"]), round16(spec["height"])
    prompt = spec["art_prompt"]
    # belt-and-suspenders: force textless art (diffusion is far cleaner without lettering)
    if "no text" not in prompt.lower():
        prompt += ", no text, no letters, no words, no captions"
    cmd = [
        "mflux-generate-flux2", "--model", MODEL, "--base-model", "flux2-klein-4b",
        "--prompt", prompt, "--steps", str(spec.get("steps", 8)),
        "--seed", str(spec.get("seed", 42)), "--width", str(w), "--height", str(h),
        "--low-ram", "--output", out,
    ]
    ref = spec.get("ref_image")
    if ref:  # FLUX.2 reference-image consistency (if the local build supports it)
        cmd += ["--image-path", os.path.expanduser(ref)]
    run(cmd)


def esc(s):
    return html.escape(str(s), quote=True)


def build_svg(spec):
    w, h = spec["width"], spec["height"]
    font = spec.get("font", DEFAULT_FONT)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    # arrowhead markers (one per distinct color)
    arrows = spec.get("lines_arrow") or spec.get("arrows", [])
    colors = sorted({a.get("color", "#1a1a1a") for a in arrows})
    parts.append("<defs>")
    for i, c in enumerate(colors):
        parts.append(
            f'<marker id="ah{i}" markerWidth="9" markerHeight="9" refX="6" refY="3" '
            f'orient="auto" markerUnits="strokeWidth">'
            f'<path d="M0,0 L7,3 L0,6 z" fill="{esc(c)}"/></marker>'
        )
    parts.append("</defs>")
    # boxes
    for b in spec.get("boxes", []):
        parts.append(
            f'<rect x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" '
            f'rx="{b.get("rx",12)}" fill="none" stroke="{esc(b.get("stroke","#1a1a1a"))}" '
            f'stroke-width="{b.get("width",3)}"/>'
        )
    # plain lines (cross-outs, dividers)
    for l in spec.get("lines", []):
        parts.append(
            f'<line x1="{l["x1"]}" y1="{l["y1"]}" x2="{l["x2"]}" y2="{l["y2"]}" '
            f'stroke="{esc(l.get("color","#1a1a1a"))}" stroke-width="{l.get("width",4)}" '
            f'stroke-linecap="round"/>'
        )
    # arrows (line + arrowhead)
    for a in arrows:
        ci = colors.index(a.get("color", "#1a1a1a"))
        parts.append(
            f'<line x1="{a["x1"]}" y1="{a["y1"]}" x2="{a["x2"]}" y2="{a["y2"]}" '
            f'stroke="{esc(a.get("color","#1a1a1a"))}" stroke-width="{a.get("width",4)}" '
            f'stroke-linecap="round" marker-end="url(#ah{ci})"/>'
        )
    # labels (hand-font text, optional rotation + underline)
    margin = 16
    for t in spec.get("labels", []):
        x, y = t["x"], t["y"]
        size = t.get("size", 40)
        anchor = t.get("anchor", "start")
        # auto-shrink so the label never runs off-canvas (rough glyph-width estimate)
        if not t.get("rotate"):
            avail = (w - margin - x) if anchor == "start" else (
                2 * min(x - margin, w - margin - x) if anchor == "middle" else (x - margin))
            est = len(t["text"]) * size * 0.55
            if est > avail > 0:
                size = max(14, int(size * avail / est))
        color = t.get("color", "#1a1a1a")
        rot = t.get("rotate", 0)
        tf = f' transform="rotate({rot} {x} {y})"' if rot else ""
        parts.append(
            f'<text x="{x}" y="{y}" font-family="{esc(font)}" font-size="{size}" '
            f'fill="{esc(color)}" text-anchor="{anchor}"{tf}>{esc(t["text"])}</text>'
        )
        if t.get("underline"):
            # rough hand underline slightly below baseline
            wapprox = int(len(t["text"]) * size * 0.52)
            x0 = x if anchor == "start" else (x - wapprox // 2 if anchor == "middle" else x - wapprox)
            uy = y + max(6, size * 0.18)
            parts.append(
                f'<path d="M{x0} {uy} Q{x0+wapprox*0.5} {uy+6} {x0+wapprox} {uy}" '
                f'fill="none" stroke="{esc(t.get("underline_color", color))}" stroke-width="{max(2,size//16)}" stroke-linecap="round"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def rasterize(svg, w, h, out):
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as f:
        f.write(svg); svgpath = f.name
    try:
        run(["rsvg-convert", "-w", str(w), "-h", str(h), "-o", out, svgpath])
    finally:
        os.unlink(svgpath)


def composite(art, overlay, out):
    run(["magick", art, overlay, "-composite", out])


def compress(path):
    if os.path.getsize(path) <= TARGET_BYTES:
        run(["magick", path, "-strip", "-colors", "64", path])
    for args in (["-strip", "-colors", "64"], ["-resize", "1200x", "-strip", "-colors", "48"],
                 ["-resize", "1080x", "-strip", "-dither", "None", "-colors", "32"],
                 ["-resize", "960x", "-strip", "-dither", "None", "-colors", "24"]):
        if os.path.getsize(path) <= TARGET_BYTES:
            break
        run(["magick", path] + args + [path])


def main(argv):
    mode = "full"
    if argv and argv[0] == "--art-only":
        mode, argv = "art", argv[1:]
    elif argv and argv[0] == "--overlay-only":
        mode, argv = "overlay", argv[1:]
    if mode == "overlay":
        art, spec_path, out = argv
        spec = json.load(open(spec_path))
    else:
        spec_path, out = argv
        spec = json.load(open(spec_path))
        art = None
    spec.setdefault("width", 1280); spec.setdefault("height", 720)
    w, h = spec["width"], spec["height"]

    tmp = tempfile.mkdtemp(prefix="panelgen_")
    try:
        if mode != "overlay":
            art = os.path.join(tmp, "art.png")
            print(f"[1/3] FLUX art ({w}x{h}, textless)…", flush=True)
            generate_art(spec, art)
            # FLUX may emit rounded dims; normalize to spec size for exact overlay alignment
            run(["magick", art, "-resize", f"{w}x{h}!", art])
        if mode == "art":
            shutil.copy(art, out); compress(out)
            print(f"[done] art-only -> {out} ({os.path.getsize(out)//1024}KB)"); return
        print("[2/3] SVG text+diagram overlay…", flush=True)
        overlay = os.path.join(tmp, "overlay.png")
        rasterize(build_svg(spec), w, h, overlay)
        print("[3/3] composite + compress…", flush=True)
        composite(art, overlay, out)
        compress(out)
        print(f"[done] -> {out} ({os.path.getsize(out)//1024}KB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); raise SystemExit(2)
    main(sys.argv[1:])
