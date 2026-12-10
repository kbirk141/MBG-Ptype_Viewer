import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from PIL import Image, ImageDraw, ImageFont

# 1. Configure your input/output folders
REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = str(REPO_ROOT / "public" / "PlanViewFiles")
OUTPUT_DIR = str(REPO_ROOT / "public" / "PlanViewFiles" / "00Z_GEFS_Ensemble_Combined")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define models, filename templates, and forecast hour offsets
MODELS = [
    {"name": "GEFS_ENS_P25",  "pattern": "GEFS_ENS_P25_00Z_WinterPrecipAmounts/GEFS_ENS_P25_PtypeAmounts_FCSTHour_{hr}.png",   "offset": 0},
    {"name": "GEFS_ENS_MEAN", "pattern": "GEFS_ENS_MEAN_00Z_WinterPrecipAmounts/GEFS_ENS_MEAN_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
    {"name": "GEFS_ENS_P75",  "pattern": "GEFS_ENS_P75_00Z_WinterPrecipAmounts/GEFS_ENS_P75_PtypeAmounts_FCSTHour_{hr}.png",   "offset": 0},
]

# Base timesteps: 0, 3, 6, ..., 84
TIMESTEPS = range(0, 85, 3)

# Source image proportions
HEADER_SCAN_RATIO = 0.085  # Top region containing both the Model/Run label and FCST Hour/Valid text
SRC_COLS = 5

# Output grid dimensions: 3 rows x 6 columns (1 model per row, 3 models stacked vertically)
OUT_ROWS = 3
OUT_COLS = 6
PANELS_PER_MODEL = 6
ROW_HEADER_H = 135


def crop_tight_text(img, x1, y1, x2, y2, pad=4):
    """Crops a region and trims surrounding white space tightly around dark text pixels."""
    region = img.crop((x1, y1, x2, y2))
    bbox = region.convert("L").point(lambda p: 255 if p < 200 else 0).getbbox()
    if not bbox:
        return None
    bx0, by0, bx1, by1 = bbox
    return region.crop((
        max(0, bx0 - pad),
        max(0, by0 - pad),
        min(region.width, bx1 + pad),
        min(region.height, by1 + pad),
    ))


def find_map_box_y(gray_img, x_left, x_right, y_start, y_end):
    """Detects the top and bottom black border lines of a map box inside a column slice."""
    col_w = x_right - x_left
    scan_x1 = x_left + int(col_w * 0.25)
    scan_x2 = x_left + int(col_w * 0.75)
    scan_w = scan_x2 - scan_x1

    border_ys = []
    for y in range(max(0, y_start), min(gray_img.height, y_end)):
        dark_pixels = 0
        for x in range(scan_x1, scan_x2):
            if gray_img.getpixel((x, y)) < 95:
                dark_pixels += 1
        if dark_pixels / scan_w > 0.65:
            border_ys.append(y)

    if len(border_ys) >= 2:
        return border_ys[0], border_ys[-1]
    return y_start, y_end


def find_legend_bbox_y(gray_img, x_left, x_right, y_start, y_end):
    """Finds the exact top and bottom Y coordinates of non-white legend pixels."""
    col_w = x_right - x_left
    scan_x1 = x_left + int(col_w * 0.06)
    scan_x2 = x_left + int(col_w * 0.94)

    active_ys = []
    for y in range(max(0, y_start), min(gray_img.height, y_end)):
        for x in range(scan_x1, scan_x2):
            if gray_img.getpixel((x, y)) < 245:
                active_ys.append(y)
                break

    if active_ys:
        return active_ys[0], active_ys[-1] + 4
    return y_start, y_end


def crop_standard_panel(img, x_left, x_right, map_top, title_pad, target_panel_h):
    """Crops a standard colorbar panel with uniform title clearance and bottom padding."""
    top_crop = max(0, map_top - title_pad)
    raw = img.crop((x_left, top_crop, x_right, min(img.height, top_crop + target_panel_h)))
    panel = Image.new("RGB", (raw.width, target_panel_h), (255, 255, 255))
    panel.paste(raw, (0, 0))
    return panel


def load_stamp_font(size):
    """Loads a bold TrueType font across Linux/macOS/Windows with safe fallback."""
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


# Compute run timestamp once so every forecast hour in this cycle shares the exact same stamp
now_utc = datetime.now(timezone.utc)
now_chi = now_utc.astimezone(ZoneInfo("America/Chicago"))
STAMP_TEXT = (
    f"Updated: {now_utc.strftime('%m/%d %H:%M UTC')} "
    f"({now_chi.strftime('%I:%M %p %Z')})"
)
STAMP_FONT = load_stamp_font(44)

for hr in TIMESTEPS:
    model_blocks = []
    block_header_heights = []

    for model in MODELS:
        target_hr = hr + model.get("offset", 0)
        filepath = os.path.join(INPUT_DIR, model["pattern"].format(hr=target_hr))

        if not os.path.exists(filepath):
            print(f"[Warning] Missing file for {model['name']} at target hour {target_hr}: {filepath}")
            model_blocks.append(None)
            block_header_heights.append(None)
            continue

        with Image.open(filepath) as img:
            w, h = img.size
            gray = img.convert("L")
            hdr_scan_h = int(h * HEADER_SCAN_RATIO)

            # 1. Stop at 0.78*w so we capture "FCST Hour X | Valid: ..." without grabbing the top-right stamp
            hdr_left = crop_tight_text(img, 0, 0, int(w * 0.45), hdr_scan_h)
            hdr_mid  = crop_tight_text(img, int(w * 0.45), 0, int(w * 0.78), hdr_scan_h)

            # 2. Column X-bounds (+12px on col1_left prevents any col0 colorbar pixel bleed)
            panel_w = w / SRC_COLS
            col0_left, col0_right = int(0 * panel_w), int(1 * panel_w)
            col1_left, col1_right = int(1 * panel_w) + 12, int(2 * panel_w)
            col4_left, col4_right = int(4 * panel_w), int(5 * panel_w)

            # 3. Auto-detect exact top & bottom map border lines for all 6 panels
            row1_scan_top = int(h * 0.04)
            row1_scan_bot = int(h * 0.48)
            row2_scan_top = int(h * 0.50)
            row2_scan_bot = int(h * 0.96)

            p1_map_top, p1_map_bot = find_map_box_y(gray, col0_left, col0_right, row1_scan_top, row1_scan_bot)
            p2_map_top, p2_map_bot = find_map_box_y(gray, col1_left, col1_right, row1_scan_top, row1_scan_bot)
            p5_map_top, _          = find_map_box_y(gray, col4_left, col4_right, row1_scan_top, row1_scan_bot)

            p6_map_top, _          = find_map_box_y(gray, col0_left, col0_right, row2_scan_top, row2_scan_bot)
            p7_map_top, _          = find_map_box_y(gray, col1_left, col1_right, row2_scan_top, row2_scan_bot)
            p10_map_top, _         = find_map_box_y(gray, col4_left, col4_right, row2_scan_top, row2_scan_bot)

            # 4. Tighter title_pad (0.021) + generous bottom_pad (0.098) so all 4 rows of Panel 2's key fit
            title_pad = int(h * 0.021)
            bottom_pad = int(h * 0.098)
            map_h = p1_map_bot - p1_map_top
            target_panel_h = title_pad + map_h + bottom_pad

            # --- Build Panel 2 (MBG Ptypes and MSLP) capturing all 4 color key rows ---
            p2_top_crop = max(0, p2_map_top - title_pad)
            p2_map_part = img.crop((col1_left, p2_top_crop, col1_right, p2_map_bot + 2))

            leg_scan_end = max(p2_map_bot + 10, p7_map_top - title_pad + 8)
            leg_y1, leg_y2 = find_legend_bbox_y(
                gray, col1_left, col1_right, p2_map_bot + 3, leg_scan_end
            )
            p2_leg_part = img.crop((col1_left, leg_y1, col1_right, leg_y2))

            avail_leg_h = target_panel_h - p2_map_part.height - 4
            if avail_
