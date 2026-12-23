#!/usr/bin/env python3
"""Render a 1280x720 30fps animated Kikuyu storybook MP4 with smooth Ken Burns camera motion,
crossfade transitions, bilingual Kikuyu/English subtitles (full ĩ/ũ Unicode support),
and synced studio audio narration.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import textwrap
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
if not Path(FONT_REG).exists():
    FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize/crop image to cleanly fill target_w x target_h preserving aspect ratio."""
    iw, ih = img.size
    scale = max(target_w / iw, target_h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def ken_burns_frame(hi_img: Image.Image, t: float, mode: int, out_w: int, out_h: int) -> Image.Image:
    """Return a smooth Ken Burns crop from an oversampled hi_img (t in [0, 1])."""
    # Ease-in-out curve for cinematic smoothness
    ease = 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))
    hw, hh = hi_img.size  # e.g. 1536 x 864 (1.2x oversampled)
    # 4 alternating motion patterns
    m = mode % 4
    if m == 0:  # slow zoom in toward center
        zoom = 1.0 + 0.10 * ease
        cx, cy = 0.50, 0.48
    elif m == 1:  # slow zoom out from center
        zoom = 1.10 - 0.10 * ease
        cx, cy = 0.50, 0.48
    elif m == 2:  # gentle pan left -> right at slight zoom
        zoom = 1.08
        cx = 0.46 + 0.08 * ease
        cy = 0.48
    else:  # gentle pan right -> left at slight zoom
        zoom = 1.08
        cx = 0.54 - 0.08 * ease
        cy = 0.48

    cw = hw / zoom
    ch = hh / zoom
    x0 = np.clip(cx * hw - cw / 2.0, 0.0, hw - cw)
    y0 = np.clip(cy * hh - ch / 2.0, 0.0, hh - ch)
    crop = hi_img.crop((x0, y0, x0 + cw, y0 + ch))
    return crop.resize((out_w, out_h), Image.Resampling.BILINEAR)


def split_two_halves(text: str) -> list[str]:
    """Split long subtitle text into 2 balanced sentence chunks if > 115 chars."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= 115:
        return [text]
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    if len(sents) >= 2:
        # Balance character count across 2 halves
        best_i = 1
        best_diff = 10**9
        for i in range(1, len(sents)):
            a = " ".join(sents[:i])
            b = " ".join(sents[i:])
            if abs(len(a) - len(b)) < best_diff:
                best_diff = abs(len(a) - len(b))
                best_i = i
        return [" ".join(sents[:best_i]), " ".join(sents[best_i:])]
    # Fallback split at midpoint comma/space
    mid = len(text) // 2
    idx = text.find(" ", mid)
    return [text[:idx].strip(), text[idx:].strip()] if idx > 0 else [text]


def make_subtitle_overlay(
    w: int,
    h: int,
    speaker: str,
    kik_text: str,
    en_text: str,
    font_spk: ImageFont.FreeTypeFont,
    font_kik: ImageFont.FreeTypeFont,
    font_en: ImageFont.FreeTypeFont,
) -> Image.Image:
    """Create RGBA lower-third gradient + crisp bilingual subtitle overlay."""
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    kik_lines = textwrap.wrap(kik_text, width=62)[:3]
    en_lines = textwrap.wrap(en_text, width=78)[:2]

    bar_h = 46 + len(kik_lines) * 32 + len(en_lines) * 24 + 26
    y_top = h - bar_h - 14
    # Smooth gradient backdrop
    for y in range(max(0, y_top - 40), h):
        frac = np.clip((y - (y_top - 40)) / float(h - (y_top - 40)), 0.0, 1.0)
        alpha = int(205 * (frac ** 0.75))
        draw.line([(0, y), (w, y)], fill=(10, 14, 22, alpha))

    spk_map = {
        "NARRATOR": ("MŨGANI · NARRATOR", (130, 195, 255, 255)),
        "HARE": ("MBŨKŨ · HARE", (255, 178, 92, 255)),
        "TORTOISE": ("NGŨRŨ · TORTOISE", (110, 231, 150, 255)),
        "LION": ("MŨRŨTHI · LION", (255, 192, 90, 255)),
        "MOUSE": ("MBĨA · MOUSE", (118, 235, 172, 255)),
        "CROW": ("IHURU · CROW", (168, 210, 255, 255)),
        "BOY": ("KĨHĨĨ · BOY", (255, 188, 102, 255)),
        "VILLAGERS": ("ANDŨ A ITŨŨRA · VILLAGERS", (134, 239, 172, 255)),
        "FOX": ("MBWE · FOX", (255, 158, 94, 255)),
        "MACBETH": ("MACBETH", (255, 196, 86, 255)),
        "LADY MACBETH": ("LADY MACBETH", (222, 165, 255, 255)),
        "WITCHES": ("AROOGI · WITCHES", (147, 197, 253, 255)),
        "MACDUFF": ("MACDUFF", (134, 239, 172, 255)),
    }
    label, col = spk_map.get(speaker, (speaker, (180, 210, 255, 255)))

    y_cur = y_top + 6
    # Centered speaker badge
    tb = draw.textbbox((0, 0), label, font=font_spk)
    tw = tb[2] - tb[0]
    draw.text(((w - tw) // 2, y_cur), label, font=font_spk, fill=col)
    y_cur += 28

    # Kikuyu bold white with subtle drop shadow
    for line in kik_lines:
        tb = draw.textbbox((0, 0), line, font=font_kik)
        lw = tb[2] - tb[0]
        x = (w - lw) // 2
        draw.text((x + 2, y_cur + 2), line, font=font_kik, fill=(0, 0, 0, 210))
        draw.text((x, y_cur), line, font=font_kik, fill=(248, 251, 255, 255))
        y_cur += 32

    y_cur += 4
    # English soft warm gray translation
    for line in en_lines:
        tb = draw.textbbox((0, 0), line, font=font_en)
        lw = tb[2] - tb[0]
        x = (w - lw) // 2
        draw.text((x + 1, y_cur + 1), line, font=font_en, fill=(0, 0, 0, 190))
        draw.text((x, y_cur), line, font=font_en, fill=(210, 220, 232, 235))
        y_cur += 24

    return ov


def make_title_card(base_img: Image.Image, title: str, subtitle: str, kicker: str) -> Image.Image:
    w, h = base_img.size
    bg = base_img.filter(ImageFilter.GaussianBlur(radius=3)).convert("RGBA")
    shade = Image.new("RGBA", (w, h), (8, 12, 20, 145))
    card = Image.alpha_composite(bg, shade)
    draw = ImageDraw.Draw(card)

    for text, font_path, base_size, y_off, color in [
        (kicker, FONT_BOLD, 20, h // 2 - 86, (255, 198, 108, 255)),
        (title, FONT_BOLD, 62, h // 2 - 48, (250, 252, 255, 255)),
        (subtitle, FONT_REG, 28, h // 2 + 34, (208, 222, 238, 245)),
    ]:
        size = base_size
        font = ImageFont.truetype(font_path, size)
        tb = draw.textbbox((0, 0), text, font=font)
        tw = tb[2] - tb[0]
        while tw > w - 80 and size > 14:
            size -= 2
            font = ImageFont.truetype(font_path, size)
            tb = draw.textbbox((0, 0), text, font=font)
            tw = tb[2] - tb[0]
        x = (w - tw) // 2
        draw.text((x + 2, y_off + 2), text, font=font, fill=(0, 0, 0, 210))
        draw.text((x, y_off), text, font=font, fill=color)

    return card.convert("RGB")


def make_watermark_overlay(w: int, h: int, text: str, icon_path: Path | None = None) -> Image.Image:
    """Create a sleek translucent broadcast corner watermark (top-right, clear of subtitles & YT UI)."""
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if not text.strip():
        return ov
    draw = ImageDraw.Draw(ov)
    font = ImageFont.truetype(FONT_BOLD, 17)
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]

    icon_sz = 28 if (icon_path and icon_path.is_file()) else 0
    gap = 9 if icon_sz else 0
    pad_x, pad_y = 14, 8
    pill_w = pad_x * 2 + icon_sz + gap + tw
    pill_h = max(icon_sz, th) + pad_y * 2
    x1 = w - 22
    x0 = x1 - pill_w
    y0 = 20
    y1 = y0 + pill_h

    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=pill_h // 2,
        fill=(10, 14, 22, 125),
        outline=(244, 183, 64, 105),
        width=1,
    )

    if icon_sz and icon_path is not None:
        ic = Image.open(icon_path).convert("RGBA").resize((icon_sz, icon_sz), Image.Resampling.LANCZOS)
        mask = Image.new("L", (icon_sz, icon_sz), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, icon_sz - 1, icon_sz - 1], fill=235)
        ov.paste(ic, (x0 + pad_x, y0 + (pill_h - icon_sz) // 2), mask)

    tx = x0 + pad_x + icon_sz + gap
    ty = y0 + (pill_h - th) // 2 - tb[1]
    draw.text((tx + 1, ty + 1), text, font=font, fill=(0, 0, 0, 140))
    draw.text((tx, ty), text, font=font, fill=(248, 250, 255, 205))
    return ov


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storybook-json", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--base-dir", default="artifacts/tts_eval/local_v2_comparison")
    parser.add_argument("--output-mp4", required=True)
    parser.add_argument("--output-html", required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--title", default="Ngũrũ na Mbũkũ")
    parser.add_argument("--title-audio", default="", help="Optional spoken Kikuyu title WAV (auto-detects title_intro.wav beside scene clips)")
    parser.add_argument("--subtitle", default="The Tortoise and the Hare  ·  Kikuyu Audio Storybook")
    parser.add_argument("--kicker", default="AESOP'S FABLE IN GĨKŨYŨ")
    parser.add_argument("--outro-title", default="Mũthia wa Rũgano")
    parser.add_argument(
        "--outro-subtitle",
        default="Gũthiĩ kahora na ũkirĩrĩria nĩkuo kũhootanaga  ·  Slow and steady wins the race",
    )
    parser.add_argument("--outro-kicker", default="@MUGUMOSTORIES  ·  MŨGUMO STORIES")
    parser.add_argument("--watermark", default="@mugumostories", help="Corner watermark text (empty string to disable)")
    parser.add_argument("--watermark-icon", default="", help="Optional circular avatar icon beside watermark text")
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    frames_dir = Path(args.frames_dir).resolve()
    items = json.loads(Path(args.storybook_json).read_text(encoding="utf-8"))

    # Locate all 14 scene images (sorted by scene_01 .. scene_14)
    scene_imgs: list[Image.Image] = []
    hi_w, hi_h = int(args.width * 1.18), int(args.height * 1.18)
    for it in items:
        sid = int(it["id"])
        matches = sorted(frames_dir.glob(f"scene_{sid:02d}*"))
        if not matches:
            raise FileNotFoundError(f"Missing scene_{sid:02d}* in {frames_dir}")
        img = Image.open(matches[0]).convert("RGB")
        scene_imgs.append(fit_cover(img, hi_w, hi_h))
        it["img_rel"] = f"{frames_dir.name}/{matches[0].name}"

    # Build synced master audio matching exact intro (with spoken Kikuyu title!) + scene durations + outro
    sr = 24000
    title_wav_path: Path | None = None
    if args.title_audio:
        cand = Path(args.title_audio)
        title_wav_path = cand if cand.is_file() else (base_dir / cand)
    elif items and "wav_rel" in items[0]:
        auto_title = (base_dir / items[0]["wav_rel"]).parent / "title_intro.wav"
        if auto_title.is_file():
            title_wav_path = auto_title

    if title_wav_path is not None and title_wav_path.is_file():
        tw, sr = sf.read(title_wav_path)
        tw = tw.astype(np.float32)
        lead_in = np.zeros(int(sr * 0.50), dtype=np.float32)
        trail_out = np.zeros(int(sr * 0.75), dtype=np.float32)
        intro_audio = np.concatenate([lead_in, tw, trail_out])
        if len(intro_audio) / float(sr) < 3.0:
            pad = np.zeros(int(sr * 3.0) - len(intro_audio), dtype=np.float32)
            intro_audio = np.concatenate([intro_audio, pad])
        intro_sec = len(intro_audio) / float(sr)
        audio_parts: list[np.ndarray] = [intro_audio]
        print(f"Using spoken title audio: {title_wav_path.name} -> intro_sec={intro_sec:.2f}s", flush=True)
    else:
        intro_sec = 3.0
        audio_parts = [np.zeros(int(sr * intro_sec), dtype=np.float32)]

    outro_sec = 3.6
    scene_durs: list[float] = []
    for idx, it in enumerate(items):
        w, s = sf.read(base_dir / it["wav_rel"])
        sr = s
        w = w.astype(np.float32)
        gap = 0.0
        if idx < len(items) - 1:
            gap = 0.65 if items[idx + 1]["speaker"] != it["speaker"] else 0.40
        audio_parts.append(w)
        if gap > 0:
            audio_parts.append(np.zeros(int(sr * gap), dtype=np.float32))
        scene_durs.append(len(w) / float(sr) + gap)
    audio_parts.append(np.zeros(int(sr * outro_sec), dtype=np.float32))

    master_wav = Path(args.output_mp4).resolve().with_suffix(".tmp_master.wav")
    master_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(master_wav, np.concatenate(audio_parts), sr)
    total_sec = intro_sec + sum(scene_durs) + outro_sec
    print(f"Master audio: {total_sec:.2f}s ({total_sec/60:.2f} min) across {len(items)} scenes", flush=True)

    font_spk = ImageFont.truetype(FONT_BOLD, 16)
    font_kik = ImageFont.truetype(FONT_BOLD, 24)
    font_en = ImageFont.truetype(FONT_REG, 18)

    # Build top-right corner watermark overlay (auto-detects Mũgumo avatar if present)
    wm_icon: Path | None = None
    if args.watermark_icon:
        wm_icon = Path(args.watermark_icon)
    else:
        auto_icon = base_dir / "youtube_kit" / "mugumo_stories_avatar_800x800.png"
        if auto_icon.is_file():
            wm_icon = auto_icon
    wm_overlay = make_watermark_overlay(args.width, args.height, args.watermark, wm_icon)

    # Pre-render subtitle overlays (1 or 2 pages per scene) with watermark baked in
    sub_overlays: list[list[Image.Image]] = []
    for it in items:
        k_halves = split_two_halves(it["kik"])
        e_halves = split_two_halves(it["en"])
        n_pages = max(len(k_halves), len(e_halves))
        if len(k_halves) < n_pages:
            k_halves = k_halves * n_pages
        if len(e_halves) < n_pages:
            e_halves = e_halves * n_pages
        pages = [
            Image.alpha_composite(
                make_subtitle_overlay(args.width, args.height, it["speaker"], k_halves[p], e_halves[p], font_spk, font_kik, font_en),
                wm_overlay,
            )
            for p in range(n_pages)
        ]
        sub_overlays.append(pages)

    title_img = make_title_card(
        fit_cover(scene_imgs[0], args.width, args.height),
        args.title,
        args.subtitle,
        args.kicker,
    )
    outro_img = make_title_card(
        fit_cover(scene_imgs[-1], args.width, args.height),
        args.outro_title,
        args.outro_subtitle,
        args.outro_kicker,
    )
    if args.watermark.strip():
        title_img = Image.alpha_composite(title_img.convert("RGBA"), wm_overlay).convert("RGB")
        outro_img = Image.alpha_composite(outro_img.convert("RGBA"), wm_overlay).convert("RGB")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4 = Path(args.output_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}",
        "-r", str(args.fps),
        "-i", "-",
        "-i", str(master_wav),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ac", "2",
        "-movflags", "+faststart",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    fps = args.fps
    xfade_frames = int(round(0.45 * fps))
    prev_tail: list[Image.Image] = []

    def write_frame(im: Image.Image) -> None:
        proc.stdin.write(im.tobytes())

    # 1. Opening title card (fade in from black + hold + fade into scene 1)
    intro_n = int(round(intro_sec * fps))
    black = Image.new("RGB", (args.width, args.height), (0, 0, 0))
    for f in range(intro_n):
        if f < 15:
            frame = Image.blend(black, title_img, f / 15.0)
        elif f >= intro_n - xfade_frames:
            frac = (f - (intro_n - xfade_frames)) / float(xfade_frames)
            s0 = ken_burns_frame(scene_imgs[0], 0.0, 0, args.width, args.height)
            frame = Image.blend(title_img, s0, frac)
        else:
            frame = title_img
        write_frame(frame)

    # 2. All 14 scenes with smooth Ken Burns, bilingual subtitles, and crossfades
    for idx, (it, dur) in enumerate(zip(items, scene_durs)):
        n_frames = max(1, int(round(dur * fps)))
        pages = sub_overlays[idx]
        hi_img = scene_imgs[idx]
        next_hi = scene_imgs[idx + 1] if idx + 1 < len(items) else None
        print(f"Rendering scene {idx+1:02d}/{len(items)} ({dur:.2f}s, {n_frames} frames)...", flush=True)

        for f in range(n_frames):
            t = f / float(max(1, n_frames - 1))
            base = ken_burns_frame(hi_img, t, idx, args.width, args.height)

            # Crossfade out on final xfade_frames into next scene (or outro)
            if f >= n_frames - xfade_frames:
                frac = (f - (n_frames - xfade_frames)) / float(xfade_frames)
                nxt = ken_burns_frame(next_hi, 0.0, idx + 1, args.width, args.height) if next_hi is not None else outro_img
                base = Image.blend(base, nxt, frac)
                if args.watermark.strip():
                    base = Image.alpha_composite(base.convert("RGBA"), wm_overlay).convert("RGB")
                write_frame(base)
            else:
                page_idx = min(len(pages) - 1, int(t * len(pages)))
                comp = Image.alpha_composite(base.convert("RGBA"), pages[page_idx]).convert("RGB")
                write_frame(comp)

    # 3. Outro moral card + fade to black
    outro_n = int(round(outro_sec * fps))
    for f in range(outro_n):
        if f >= outro_n - 20:
            frac = (f - (outro_n - 20)) / 20.0
            frame = Image.blend(outro_img, black, frac)
        else:
            frame = outro_img
        write_frame(frame)

    proc.stdin.close()
    ret = proc.wait()
    master_wav.unlink(missing_ok=True)
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")
    print(f"Wrote animated MP4 -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Build dark-mode video theater + illustrated storyboard page
    thumbs = []
    for it in items:
        thumbs.append(f"""
        <article class="scene">
          <img src="{html.escape(it['img_rel'])}" alt="Scene {it['id']:02d}" loading="lazy">
          <div class="cap">
            <div class="meta"><span>#{it['id']:02d} &middot; {html.escape(it['speaker'])}</span><span>{it['duration_sec']:.2f}s</span></div>
            <p class="kik">{html.escape(it['kik'])}</p>
            <p class="en">{html.escape(it['en'])}</p>
          </div>
        </article>""")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(args.title)} — Animated Kikuyu Storybook</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:#0d1117; color:#e6edf3; }}
  main {{ max-width:1100px; margin:0 auto; padding:26px 20px 64px; }}
  h1 {{ margin:0 0 6px; font-size:28px; color:#f0f6fc; }}
  .sub {{ color:#8b949e; margin:0 0 18px; font-size:14px; }}
  .player {{ background:#161b22; border:1px solid #30363d; border-radius:12px; padding:16px; margin-bottom:28px; }}
  video {{ width:100%; border-radius:8px; background:#000; display:block; }}
  .dl {{ display:inline-block; margin-top:12px; color:#58a6ff; text-decoration:none; font-size:13px; border:1px solid #30363d; padding:6px 12px; border-radius:8px; background:#0d1117; }}
  .dl:hover {{ border-color:#58a6ff; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(310px, 1fr)); gap:16px; }}
  .scene {{ background:#161b22; border:1px solid #30363d; border-radius:10px; overflow:hidden; }}
  .scene img {{ width:100%; aspect-ratio:16/9; object-fit:cover; display:block; }}
  .cap {{ padding:12px 14px; }}
  .meta {{ display:flex; justify-content:space-between; font-size:12px; color:#58a6ff; font-weight:700; margin-bottom:6px; }}
  .kik {{ margin:0 0 6px; font-size:14px; line-height:1.45; color:#f0f6fc; }}
  .en {{ margin:0; font-size:12.5px; line-height:1.4; color:#8b949e; }}
</style></head><body><main>
  <h1>{html.escape(args.title)} &mdash; Animated Kikuyu Storybook</h1>
  <p class="sub">1280&times;720 HD &middot; Solo Storyteller (<strong>waxal_Male_1_clean</strong> &middot; Qwen3-TTS-1.7B) &middot; {len(items)} Scene-Matched Paintings &middot; Bilingual Subtitles &middot; {total_sec/60:.2f} min</p>
  <section class="player">
    <video controls preload="metadata" src="{html.escape(out_mp4.name)}"></video>
    <a class="dl" href="{html.escape(out_mp4.name)}" download>Download MP4 ({out_mp4.stat().st_size / 1e6:.1f} MB)</a>
  </section>
  <section class="grid">{"".join(thumbs)}</section>
</main></body></html>"""
    out_html = Path(args.output_html).resolve()
    out_html.write_text(page, encoding="utf-8")
    print(f"Wrote interactive video theater -> {out_html}", flush=True)


if __name__ == "__main__":
    main()
