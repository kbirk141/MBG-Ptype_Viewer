import os
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from PIL import Image, ImageDraw, ImageFont

# 1. Configure your input/output folders
REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = str(REPO_ROOT / "public" / "PlanViewFiles")
OUTPUT_DIR = str(REPO_ROOT / "public" / "PlanViewFiles" / "00Z_RRFS_Ensemble_Combined")
os.makedirs(OUTPUT_DIR, exist_ok=True)

now_utc = datetime.now(timezone.utc)
now_chi = now_utc.astimezone(ZoneInfo("America/Chicago"))
CREATED_STAMP = f"Updated: {now_utc.strftime('%m/%d %H:%M UTC')} ({now_chi.strftime('%I:%M %p %Z')})"

# Define models, filename templates, and forecast hour offsets
MODELS = [
    {"name": "RRFS_ENS_P25",  "pattern": "RRFS_ENS_P25/rrfs/RRFS_ENS_P25_00Z_WinterPrecipAmounts/RRFS_ENS_P25_PtypeAmounts_FCSTHour_{hr}.png",   "offset": 0},
    {"name": "RRFS_ENS_MEAN", "pattern": "RRFS_ENS_MEAN/rrfs/RRFS_ENS_MEAN_00Z_WinterPrecipAmounts/RRFS_ENS_MEAN_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
    {"name": "RRFS_ENS_P75",  "pattern": "RRFS_ENS_P75/rrfs/RRFS_ENS_P75_00Z_WinterPrecipAmounts/RRFS_ENS_P75_PtypeAmounts_FCSTHour_{hr}.png",   "offset": 0},
]

# Base timesteps: 0, 1, 2, ..., 60
TIMESTEPS = range(0, 5, 1)

# Source image proportions
HEADER_SCAN_RATIO = 0.085  # Top region containing both the Model/Run label and FCST Hour/Valid text
SRC_COLS = 5

# Output grid dimensions: 3 rows x 6 columns (1 model per row, 3 models stacked vertically)
OUT_ROWS = 3
OUT_COLS = 6
PANELS_PER_MODEL = 6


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
        return active_ys[0], active_ys[-1] + 2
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

            # 1. Separately crop the left label ("RRFS Ensemble...") and center label ("FCST Hour ... | Valid ...")
            hdr_left = crop_tight_text(img, 0, 0, int(w * 0.48), hdr_scan_h)
            hdr_mid  = crop_tight_text(img, int(w * 0.48), 0, int(w * 0.88), hdr_scan_h)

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

            # 4. Generous bottom_pad (0.092) ensures all 4 rows of Panel 2's ptype color key fit unclipped
            title_pad = int(h * 0.025)
            bottom_pad = int(h * 0.092)
            map_h = p1_map_bot - p1_map_top
            target_panel_h = title_pad + map_h + bottom_pad

            # --- Build Panel 2 (MBG Ptypes and MSLP) capturing all color key rows above Panel 7's title ---
            p2_top_crop = max(0, p2_map_top - title_pad)
            p2_map_part = img.crop((col1_left, p2_top_crop, col1_right, p2_map_bot + 2))

            leg_scan_end = max(p2_map_bot + 10, p7_map_top - title_pad - 2)
            leg_y1, leg_y2 = find_legend_bbox_y(
                gray, col1_left, col1_right, p2_map_bot + 3, leg_scan_end
            )
            p2_leg_part = img.crop((col1_left, leg_y1, col1_right, leg_y2))

            avail_leg_h = target_panel_h - p2_map_part.height - 4
            if avail_leg_h > 0 and p2_leg_part.height > avail_leg_h:
                ratio = avail_leg_h / p2_leg_part.height
                new_w = max(1, int(p2_leg_part.width * ratio))
                p2_leg_part = p2_leg_part.resize((new_w, avail_leg_h), Image.Resampling.LANCZOS)

            p2 = Image.new("RGB", (p2_map_part.width, target_panel_h), (255, 255, 255))
            p2.paste(p2_map_part, (0, 0))
            leg_x_offset = (p2.width - p2_leg_part.width) // 2
            p2.paste(p2_leg_part, (leg_x_offset, p2_map_part.height + 2))

            # --- Build Standard Colorbar Panels ---
            p5  = crop_standard_panel(img, col4_left, col4_right, p5_map_top,  title_pad, target_panel_h)
            p10 = crop_standard_panel(img, col4_left, col4_right, p10_map_top, title_pad, target_panel_h)
            p6  = crop_standard_panel(img, col0_left, col0_right, p6_map_top,  title_pad, target_panel_h)
            p7  = crop_standard_panel(img, col1_left, col1_right, p7_map_top,  title_pad, target_panel_h)
            p1  = crop_standard_panel(img, col0_left, col0_right, p1_map_top,  title_pad, target_panel_h)

            # Arrange panels in order: P2 -> P5 -> P10 -> P6 -> P7 -> P1
            ordered_panels = [p2, p5, p10, p6, p7, p1]
            panels_w = sum(p.width for p in ordered_panels)

            # Larger, sharper header text (76px tall inside a 104px header bar)
            target_text_h = 76
            row_header_h = 104

            block = Image.new("RGB", (panels_w, row_header_h + target_panel_h), (255, 255, 255))
            cursor_x = 20

            for part in (hdr_left, hdr_mid):
                if part is not None and part.height > 0:
                    scale = target_text_h / part.height
                    new_w = max(1, int(part.width * scale))
                    part_resized = part.resize((new_w, target_text_h), Image.Resampling.LANCZOS)
                    paste_y = (row_header_h - target_text_h) // 2
                    block.paste(part_resized, (cursor_x, paste_y))
                    cursor_x += new_w + 56

            curr_x = 0
            for p in ordered_panels:
                block.paste(p, (curr_x, row_header_h))
                curr_x += p.width

            # Draw a subtle border around each model's block
            draw = ImageDraw.Draw(block)
            draw.rectangle([(0, 0), (block.width - 1, block.height - 1)], outline=(180, 180, 180), width=2)

            model_blocks.append(block)
            block_header_heights.append(row_header_h)

    valid_pairs = [(b, hh) for b, hh in zip(model_blocks, block_header_heights) if b is not None]
    if not valid_pairs:
        print(f"Skipping Mesoscale at base hour {hr:03d}: No images found.")
        continue

    # Standardize all 6-panel blocks to the exact same dimensions
    block_w, block_h = valid_pairs[0][0].size
    top_header_h = valid_pairs[0][1]

    standardized_blocks = []
    for idx, b in enumerate(model_blocks):
        if b is None:
            placeholder = Image.new("RGB", (block_w, block_h), (255, 255, 255))
            draw = ImageDraw.Draw(placeholder)
            draw.rectangle([(0, 0), (block_w - 1, block_h - 1)], outline=(180, 180, 180), width=2)
            msg_font = load_stamp_font(36)
            draw.text(
                (20, 20),
                f"{MODELS[idx]['name']} - Data Not Available for FCST Hour {hr}",
                fill=(100, 100, 100),
                font=msg_font,
            )
            standardized_blocks.append(placeholder)
        elif b.size != (block_w, block_h):
            standardized_blocks.append(b.resize((block_w, block_h), Image.Resampling.LANCZOS))
        else:
            standardized_blocks.append(b)

    # Create the canvas
    blocks_per_row = OUT_COLS // PANELS_PER_MODEL
    canvas_w = block_w * blocks_per_row
    canvas_h = block_h * OUT_ROWS

    final_img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    for idx, block in enumerate(standardized_blocks):
        if idx >= OUT_ROWS * blocks_per_row:
            break
        row_idx = idx // blocks_per_row
        col_idx = idx % blocks_per_row

        x_pos = col_idx * block_w
        y_pos = row_idx * block_h
        final_img.paste(block, (x_pos, y_pos))

    # Draw top-right timestamp aligned to the first row's header height
    canvas_draw = ImageDraw.Draw(final_img)
    stamp_font_size = max(64, int(canvas_w * 0.014))
    stamp_font = load_stamp_font(stamp_font_size)

    bbox = canvas_draw.textbbox((0, 0), CREATED_STAMP, font=stamp_font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    stamp_x = canvas_w - text_w - 24
    stamp_y = max(4, (top_header_h - text_h) // 2)
    canvas_draw.text((stamp_x, stamp_y), CREATED_STAMP, fill=(0, 0, 0), font=stamp_font)

    out_path = os.path.join(OUTPUT_DIR, f"00Z_RRFS_Ensemble_FCSTHour_{hr}.png")
    final_img.save(out_path)
    print(f"Saved: {out_path}")
