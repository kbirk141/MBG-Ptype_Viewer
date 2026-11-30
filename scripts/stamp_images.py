import subprocess
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def get_modified_pngs():
    """Returns modified/new individual model PNGs (skips Combined panels which stamp their own header)."""
    cmd = ["git", "status", "--porcelain", "public/PlanViewFiles/"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    png_paths = []
    for line in result.stdout.splitlines():
        path_str = line[3:].strip().strip('"')
        if path_str.lower().endswith(".png") and "Combined" not in path_str:
            p = Path(path_str)
            if p.exists():
                png_paths.append(p)
    return png_paths

def stamp_png(png_path, label_text):
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        w, h = rgb.size

        # Fit cleanly inside the top blank header strip (top 3.8% of image height)
        header_h = int(h * 0.038)
        font_size = max(22, int(header_h * 0.72))
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        x = max(0, w - text_w - 16)
        y = max(2, (header_h - text_h) // 2)

        draw.text((x, y), label_text, fill=(10, 10, 10), font=font)
        rgb.save(png_path, format="PNG")

def main():
    now_utc = datetime.now(timezone.utc)
    now_chi = now_utc.astimezone(ZoneInfo("America/Chicago"))
    stamp_text = f"Updated: {now_utc.strftime('%m/%d %H:%M UTC')} ({now_chi.strftime('%I:%M %p %Z')})"

    modified_pngs = get_modified_pngs()
    if not modified_pngs:
        print("No individual model PNGs to stamp.")
        return

    for png in modified_pngs:
        stamp_png(png, stamp_text)
    print(f"Stamped {len(modified_pngs)} PNG(s) with: {stamp_text}")

if __name__ == "__main__":
    main()
2. Larger Text in *GlobalsMerged.py & *MesosMerged.py (Combined Panels)
In your combined panel scripts (12ZGlobalsMerged.py, 00ZGlobalsMerged.py, 00ZMesosMerged.py, etc.), increase the font size from 22 to 34 (or dynamically scale it to int(total_header_h * 0.68) so it fills the top header strip height):

Python
    # Stamp creation time in the blank right-hand header area of the top row
    canvas_draw = ImageDraw.Draw(final_img)
    stamp_font_size = max(32, int(total_header_h * 0.68))
    try:
        stamp_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", stamp_font_size)
    except Exception:
        stamp_font = ImageFont.load_default()

    bbox = canvas_draw.textbbox((0, 0), CREATED_STAMP, font=stamp_font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    stamp_x = canvas_w - text_w - 20
    stamp_y = max(4, (total_header_h - text_h) // 2)
    canvas_draw.text((stamp_x, stamp_y), CREATED_STAMP, fill=(10, 10, 10), font=stamp_font)
