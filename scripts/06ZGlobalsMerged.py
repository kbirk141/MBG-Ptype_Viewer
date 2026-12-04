import os
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from PIL import Image, ImageDraw, ImageFont

# 1. Configure your input/output folders
REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = str(REPO_ROOT / "public" / "PlanViewFiles")
OUTPUT_DIR = str(REPO_ROOT / "public" / "PlanViewFiles" / "06Z_Global_Combined")
os.makedirs(OUTPUT_DIR, exist_ok=True)

now_utc = datetime.now(timezone.utc)
now_chi = now_utc.astimezone(ZoneInfo("America/Chicago"))
CREATED_STAMP = f"Updated: {now_utc.strftime('%m/%d %H:%M UTC')} ({now_chi.strftime('%I:%M %p %Z')})"

current_utc_hour = datetime.now(timezone.utc).hour


# 2. Define Global models, filename templates, and forecast hour offsets
# Note: GEM Global (GDPS) only runs at 00Z and 12Z, so use 00Z with a +6h offset
if current_utc_hour >= 13:
    MODELS = [
        {"name": "GFS",   "pattern": "GFS_06Z_WinterPrecipAmounts/GFS_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
        {"name": "GEM",   "pattern": "GEM_00Z_WinterPrecipAmounts/GEM_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
        {"name": "ECMWF", "pattern": "ECMWF_06Z_WinterPrecipAmounts/ECMWF_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
    ]
else:
    MODELS = [
        {"name": "GFS",   "pattern": "GFS_06Z_WinterPrecipAmounts/GFS_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
        {"name": "GEM",   "pattern": "GEM_00Z_WinterPrecipAmounts/GEM_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
        {"name": "ECMWF", "pattern": "ECMWF_00Z_WinterPrecipAmounts/ECMWF_PtypeAmounts_FCSTHour_{hr}.png", "offset": 6},
    ]


#MODELS = [
#    {"name": "GFS",   "pattern": "GFS_06Z_WinterPrecipAmounts/GFS_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
#    {"name": "GEM",   "pattern": "GEM_00Z_WinterPrecipAmounts/GEM_PtypeAmounts_FCSTHour_{hr}.png", "offset": 6},
#    {"name": "ECMWF", "pattern": "ECMWF_06Z_WinterPrecipAmounts/ECMWF_PtypeAmounts_FCSTHour_{hr}.png", "offset": 0},
#]

# Base timesteps: 0, 3, 6, 9, 12, 15, 18, 21, 24
TIMESTEPS = range(0, 85, 3)

# Source image proportions
HEADER_RATIO = 0.038
HEADER_END_X = 0.72    # Right edge of the text (trims blank space on far right)
HEADER_SCALE = 0.65    # Scale factor for header font size (0.65 = 65% of full width, placed side-by-side)
SRC_COLS = 5

# Output grid dimensions: 3 rows x 6 columns (1 model per row, 3 models stacked vertically)
OUT_ROWS = 3
OUT_COLS = 6
PANELS_PER_MODEL = 6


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
    scan_x1 = x_left + int(col_w * 0.05)
    scan_x2 = x_left + int(col_w * 0.95)

    active_ys = []
    for y in range(max(0, y_start), min(gray_img.height, y_end)):
        for x in range(scan_x1, scan_x2):
            if gray_img.getpixel((x, y)) < 245:
                active_ys.append(y)
                break

    if active_ys:
        return active_ys[0], active_ys[-1] + 1
    return y_start, y_end


def crop_standard_panel(img, x_left, x_right, map_top, title_pad, target_panel_h):
    """Crops a standard colorbar panel with uniform title clearance and bottom padding."""
    top_crop = max(0, map_top - title_pad)
    raw = img.crop((x_left, top_crop, x_right, min(img.height, top_crop + target_panel_h)))
    panel = Image.new("RGB", (raw.width, target_panel_h), (255, 255, 255))
    panel.paste(raw, (0, 0))
    return panel


for hr in TIMESTEPS:
    model_blocks = []
    total_header_h = 72

    for model in MODELS:
        target_hr = hr + model.get("offset", 0)
        filepath = os.path.join(INPUT_DIR, model["pattern"].format(hr=target_hr))

        if not os.path.exists(filepath):
            print(f"[Warning] Missing file for {model['name']} at target hour {target_hr}: {filepath}")
            model_blocks.append(None)
            continue

        with Image.open(filepath) as img:
            w, h = img.size
            gray = img.convert("L")
            header_px = int(h * HEADER_RATIO)

            # 1. Crop the combined header text ("Valid: ..." + "Run Cycle: ...")
            end_px = int(w * HEADER_END_X)
            header_full = img.crop((0, 0, end_px, header_px))

            # 2. Column X-bounds:
            # Col 0: Panels 1 & 6 | Col 1: Panels 2 & 7 | Col 4: Panels 5 & 10
            panel_w = w / SRC_COLS
            col0_left, col0_right = int(0 * panel_w), int(1 * panel_w)
            col1_left, col1_right = int(1 * panel_w), int(2 * panel_w)
            col4_left, col4_right = int(4 * panel_w), int(5 * panel_w)

            # 3. Auto-detect the exact top & bottom map border lines for all 6 panels
            row1_scan_top = int(h * 0.03)
            row1_scan_bot = int(h * 0.48)
            row2_scan_top = int(h * 0.50)
            row2_scan_bot = int(h * 0.96)

            p1_map_top, p1_map_bot = find_map_box_y(gray, col0_left, col0_right, row1_scan_top, row1_scan_bot)
            p2_map_top, p2_map_bot = find_map_box_y(gray, col1_left, col1_right, row1_scan_top, row1_scan_bot)
            p5_map_top, _          = find_map_box_y(gray, col4_left, col4_right, row1_scan_top, row1_scan_bot)

            p6_map_top, _          = find_map_box_y(gray, col0_left, col0_right, row2_scan_top, row2_scan_bot)
            p7_map_top, _          = find_map_box_y(gray, col1_left, col1_right, row2_scan_top, row2_scan_bot)
            p10_map_top, _         = find_map_box_y(gray, col4_left, col4_right, row2_scan_top, row2_scan_bot)

            # 4. Standardize title clearance above the map and colorbar/legend space below the map
            title_pad = int(h * 0.034)
            bottom_pad = int(h * 0.072)
            map_h = p1_map_bot - p1_map_top
            target_panel_h = title_pad + map_h + bottom_pad

            # --- Build Panel 2 (MBG Ptypes and MSLP) with auto-trimmed legend ---
            p2_top_crop = max(0, p2_map_top - title_pad)
            p2_map_part = img.crop((col1_left, p2_top_crop, col1_right, p2_map_bot + 2))

            leg_y1, leg_y2 = find_legend_bbox_y(
                gray, col1_left, col1_right, p2_map_bot + 4, int(h * 0.60)
            )
            p2_leg_part = img.crop((col1_left, leg_y1, col1_right, leg_y2))

            avail_leg_h = target_panel_h - p2_map_part.height - 6
            if avail_leg_h > 0 and p2_leg_part.height > avail_leg_h:
                p2_leg_part = p2_leg_part.resize(
                    (p2_leg_part.width, avail_leg_h), Image.Resampling.LANCZOS
                )

            p2 = Image.new("RGB", (p2_map_part.width, target_panel_h), (255, 255, 255))
            p2.paste(p2_map_part, (0, 0))
            p2.paste(p2_leg_part, (0, p2_map_part.height + 2))

            # --- Build Standard Colorbar Panels ---
            p5  = crop_standard_panel(img, col4_left, col4_right, p5_map_top,  title_pad, target_panel_h)
            p10 = crop_standard_panel(img, col4_left, col4_right, p10_map_top, title_pad, target_panel_h)
            p6  = crop_standard_panel(img, col0_left, col0_right, p6_map_top,  title_pad, target_panel_h)
            p7  = crop_standard_panel(img, col1_left, col1_right, p7_map_top,  title_pad, target_panel_h)
            p1  = crop_standard_panel(img, col0_left, col0_right, p1_map_top,  title_pad, target_panel_h)

            # Arrange panels in order: P2 -> P5 -> P10 -> P6 -> P7 -> P1
            ordered_panels = [p2, p5, p10, p6, p7, p1]
            panels_w = sum(p.width for p in ordered_panels)

            # Scale the single-row header to HEADER_SCALE (65%) of the 6-panel width
            target_header_w = int(panels_w * HEADER_SCALE)
            scale = target_header_w / header_full.width
            header_resized = header_full.resize(
                (target_header_w, int(header_full.height * scale)),
                Image.Resampling.LANCZOS
            )

            # Ensure at least 72px height so the larger 54px+ timestamp fits without clipping
            total_header_h = max(header_resized.height + 4, 72)

            block = Image.new("RGB", (panels_w, total_header_h + target_panel_h), (255, 255, 255))
            header_y = max(2, (total_header_h - header_resized.height) // 2)
            block.paste(header_resized, (6, header_y))        

            curr_x = 0
            for p in ordered_panels:
                block.paste(p, (curr_x, total_header_h))
                curr_x += p.width

            # Draw a subtle border around each model's block
            draw = ImageDraw.Draw(block)
            draw.rectangle([(0, 0), (block.width - 1, block.height - 1)], outline=(180, 180, 180), width=2)

            model_blocks.append(block)

    valid_blocks = [b for b in model_blocks if b is not None]
    if not valid_blocks:
        print(f"Skipping Global at base hour {hr:03d}: No images found.")
        continue

    # Standardize all 6-panel blocks to the exact same dimensions
    block_w, block_h = valid_blocks[0].size
    standardized_blocks = []
    for idx, b in enumerate(model_blocks):
        if b is None:
            placeholder = Image.new("RGB", (block_w, block_h), (255, 255, 255))
            draw = ImageDraw.Draw(placeholder)
            draw.rectangle([(0, 0), (block_w - 1, block_h - 1)], outline=(180, 180, 180), width=2)
            draw.text((20, 20), f"{MODELS[idx]['name']} - Data Not Available for FCST Hour {hr}", fill=(100, 100, 100))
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

    # Stamp creation time in the blank right-hand header area of the top row
    canvas_draw = ImageDraw.Draw(final_img)
    stamp_font_size = max(54, int(canvas_w * 0.012))
    try:
        stamp_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", stamp_font_size)
    except Exception:
        stamp_font = ImageFont.load_default()

    bbox = canvas_draw.textbbox((0, 0), CREATED_STAMP, font=stamp_font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    stamp_x = canvas_w - text_w - 24
    stamp_y = max(4, (total_header_h - text_h) // 2)
    canvas_draw.text((stamp_x, stamp_y), CREATED_STAMP, fill=(0, 0, 0), font=stamp_font)
    

    out_path = os.path.join(OUTPUT_DIR, f"06Z_Global_Energy_FCSTHour_{hr}.png")
    final_img.save(out_path)
    print(f"Saved: {out_path}")


  #  out_path = os.path.join(OUTPUT_DIR, f"06Z_Multimodel_Energy_FCSTHour_{hr:03d}.png")
   # final_img.save(out_path)
    #print(f"Saved: {out_path}")
