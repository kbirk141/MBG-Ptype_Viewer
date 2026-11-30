import subprocess
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def get_modified_pngs():
    """Returns only PNGs in public/PlanViewFiles/ that were created or modified in this run."""
    cmd = ["git", "status", "--porcelain", "public/PlanViewFiles/"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    png_paths = []
    for line in result.stdout.splitlines():
        # git status --porcelain format: "XY path/to/file.png"
        path_str = line[3:].strip().strip('"')
        if path_str.lower().endswith(".png"):
            p = Path(path_str)
            if p.exists():
                png_paths.append(p)
    return png_paths

def stamp_png(png_path, label_text):
    with Image.open(png_path) as im:
        rgba = im.convert("RGBA")
        overlay = Image.new("RGBA", rgba.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)

        font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        pad_x, pad_y = 6, 4
        margin = 8
        w, h = rgba.size

        box_x0 = max(0, w - text_w - (pad_x * 2) - margin)
        box_y0 = max(0, h - text_h - (pad_y * 2) - margin)
        box_x1 = w - margin
        box_y1 = h - margin

        # Semi-transparent white badge in bottom-right corner
        draw.rectangle([box_x0, box_y0, box_x1, box_y1], fill=(255, 255, 255, 215), outline=(180, 180, 180, 255))
        draw.text((box_x0 + pad_x, box_y0 + pad_y), label_text, fill=(15, 15, 15, 255), font=font)

        combined = Image.alpha_composite(rgba, overlay).convert("RGB")
        combined.save(png_path, format="PNG")

def main():
    now_utc = datetime.now(timezone.utc)
    now_chi = now_utc.astimezone(ZoneInfo("America/Chicago"))
    stamp_text = f"Created: {now_utc.strftime('%Y-%m-%d %H:%M UTC')} ({now_chi.strftime('%I:%M %p %Z')})"

    modified_pngs = get_modified_pngs()
    if not modified_pngs:
        print("No new or modified PNGs to stamp.")
        return

    for png in modified_pngs:
        stamp_png(png, stamp_text)
    print(f"Stamped {len(modified_pngs)} PNG(s) with: {stamp_text}")

if __name__ == "__main__":
    main()
