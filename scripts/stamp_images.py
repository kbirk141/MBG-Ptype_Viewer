import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from PIL import Image, ImageDraw, ImageFont


def load_stamp_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def get_modified_pngs() -> list[Path]:
    """Returns newly generated/updated individual model PNGs (skips Combined panels and already-stamped/restored files)."""
    root = Path("public/PlanViewFiles")
    if not root.exists():
        return []

    png_paths = []
    for p in root.rglob("*.png"):
        if "Combined" in str(p):
            continue
        # mtime == 0 means restored/uploaded; mtime == 1 means already stamped in this run
        if p.stat().st_mtime <= 1:
            continue
        png_paths.append(p)
    return png_paths


def stamp_png(png_path: Path, label_text: str) -> None:
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        w, h = rgb.size

        header_h = int(h * 0.038)
        font_size = max(40, int(w * 0.014))
        font = load_stamp_font(font_size)

        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        x = max(0, w - text_w - 20)
        y = max(2, (header_h - text_h) // 2)

        pad = 8
        draw.rectangle(
            [
                max(0, x - pad),
                max(0, y - pad),
                min(w - 1, x + text_w + pad),
                min(h - 1, y + text_h + pad),
            ],
            fill=(255, 255, 255),
        )
        draw.text((x, y), label_text, fill=(0, 0, 0), font=font)
        rgb.save(png_path, format="PNG")
    # Mark mtime=1 (stamped, awaiting upload) so stamp_images.py skips it (<= 1)
    # while /tmp/upload_new_assets.py still uploads it (only skips mtime == 0), then sets mtime=0.
    os.utime(png_path, (1, 1))


def main() -> None:
    now_utc = datetime.now(timezone.utc)
    now_chi = now_utc.astimezone(ZoneInfo("America/Chicago"))
    stamp_text = (
        f"Updated: {now_utc.strftime('%m/%d %H:%M UTC')} "
        f"({now_chi.strftime('%I:%M %p %Z')})"
    )

    modified_pngs = get_modified_pngs()
    if not modified_pngs:
        print("No individual model PNGs to stamp.")
        return

    for png in modified_pngs:
        stamp_png(png, stamp_text)
    print(f"Stamped {len(modified_pngs)} PNG(s) with: {stamp_text}")


if __name__ == "__main__":
    main()
