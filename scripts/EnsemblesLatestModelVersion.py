import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

# Ensure both scripts/ and the repository root are on sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
REPO_ROOT = SCRIPTS_DIR.parent
for _p in (str(SCRIPTS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Raise open-file limit on Linux/macOS runners if permitted
if os.name != "nt":
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(4096, hard), hard))
    except Exception:
        pass
else:
    import ctypes
    try:
        ctypes.cdll.msvcrt._setmaxstdio(2048)
    except Exception:
        pass

from herbie import Herbie, HerbieLatest
import time
import math
import re
import shutil
import glob
import tempfile
from datetime import timedelta, datetime, timezone
import urllib
import gc
import threading
import warnings
warnings.filterwarnings("ignore")

from matplotlib.patches import Patch
import cfgrib
import numpy as np
import xarray as xr
import pandas as pd
from scipy.ndimage import zoom
import metpy.calc as mpcalc
from metpy.plots import USCOUNTIES
from shapely.geometry import box as shapely_box

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Custom meteorology framework imports (must reside in the repo root)
from wetbulb import wetbulb
from layerEnergy import layerEnergy
from ProbIceStuff import ProbIceStuff
from MBG_Ptypes import MBG_Ptypes

# ==============================================================================
# CONFIGURABLE OUTPUT & WORKSPACE DIRECTORIES (ENV-OVERRIDABLE FOR GITHUB)
# ==============================================================================
BASE_OUTPUT_DIR = Path(os.environ.get("MBG_OUTPUT_DIR", str(REPO_ROOT / "output")))
SHARED_SYNC_DIR = os.environ.get("MBG_SHARED_SYNC_DIR", "").strip()
WORK_TMP_DIR = Path(os.environ.get("MBG_WORK_DIR", str(REPO_ROOT / "work_grib")))

# Upsample factor for coarse global models (0.25 - 0.5 deg) to eliminate blocky contours
COARSE_UPSAMPLE_FACTOR = 2

# Minimum P-Type Potential (%) threshold required to plot Potentials and Dominant/Mixed P-Types
MIN_POT_PLOT_THRESHOLD = 10.0

# Instantaneous precipitation rate thresholds (inches/hour) for P-type plotting & FZRA suppression
# - MIN_PRATE_IN_HR: filters out trace/ending virga/drizzle when diagnosing active P-types
# - MIN_FZRA_DRY_COLUMN_RATE: suppresses false trailing-edge FZRA when the column dries aloft (low ProbIce)
# Instantaneous precipitation rate thresholds (inches/hour)
MIN_PRATE_IN_HR = 0.002             # Captures FZDZ (~0.002-0.010 in/hr) while filtering numerical zero/virga
MIN_FZRA_DRY_COLUMN_RATE = 0.012    # Above this rate, treat as steady FZRA regardless of surface RH
MIN_FZRA_DRY_COLUMN_RATE_FALLBACK = 0.025 # 3-hr bucket avg fallback (0.075 in / 3 hr) for GEPS/GDPS
DRY_COLUMN_PROBICE_THRESH = 35.0
FZDZ_MIN_SFC_RH = 90.0              # Require near-surface saturation to keep light, low-ProbIce FZDZ

# ==============================================================================
# GLOBAL GEOGRAPHIC FEATURE, PROJECTION, AND COLORMAP CACHES
# ==============================================================================
PROJ_PC = ccrs.PlateCarree()
_REGION_CLIP_BOX = shapely_box(-96.0, 34.0, -83.0, 47.0)


def _clip_geoms_to_region(geom_iter):
    clipped = []
    for g in geom_iter:
        if g.intersects(_REGION_CLIP_BOX):
            cg = g.intersection(_REGION_CLIP_BOX)
            if not cg.is_empty:
                clipped.append(cg)
    return clipped


COASTLINE = cfeature.ShapelyFeature(_clip_geoms_to_region(cfeature.COASTLINE.geometries()), PROJ_PC, facecolor='none')
BORDERS = cfeature.ShapelyFeature(_clip_geoms_to_region(cfeature.BORDERS.with_scale('50m').geometries()), PROJ_PC, facecolor='none')
STATES = cfeature.ShapelyFeature(_clip_geoms_to_region(cfeature.STATES.with_scale('50m').geometries()), PROJ_PC, facecolor='none')
COUNTIES_LAYER = cfeature.ShapelyFeature(_clip_geoms_to_region(USCOUNTIES.with_scale('20m').geometries()), PROJ_PC, facecolor='none')

_PROJ_CACHE = {}
_SLICE_CACHE = {}
_ECMWF_CACHE = {"z": None}
_GEM_CACHE = {"orog": None}
_GEPS_CACHE = {"orog": None}
_GEFS_CACHE = {"orog": None}
_HRDPS_CACHE = {"orog": None, "y_slice": None, "x_slice": None, "lat_sub": None, "lon_sub": None}
_MSC_DIR_CACHE = {}
_CACHE_LOCK = threading.Lock()

RRFS_ENSEMBLE_MEMBERS = {
    "RRFS_MEM01": 1,
    "RRFS_MEM02": 2,
    "RRFS_MEM03": 3,
    "RRFS_MEM04": 4,
    "RRFS_MEM05": 5,
}

RRFS_ENS_AGG_MODELS = ("RRFS", "RRFS_ENS_MEAN", "RRFS_ENS_P25", "RRFS_ENS_P50", "RRFS_ENS_P75")
ECMWF_ENS_AGG_MODELS = ("ECMWF_ENS", "ECMWF_ENS_MEAN", "ECMWF_ENS_P25", "ECMWF_ENS_P50", "ECMWF_ENS_P75")

# Canadian GEPS (21 members: 0 = control, 1..20 = perturbed)
GEPS_ENSEMBLE_MEMBERS = {f"GEPS_MEM{i:02d}": i for i in range(0, 21)}
GEPS_ENS_AGG_MODELS = ("GEPS_ENS", "GEPS_ENS_MEAN", "GEPS_ENS_P25", "GEPS_ENS_P50", "GEPS_ENS_P75")

GEFS_ENSEMBLE_MEMBERS = {
    "GEFS_MEM00": "c00",
    **{f"GEFS_MEM{i:02d}": f"p{i:02d}" for i in range(1, 31)},
}
GEFS_ENS_AGG_MODELS = ("GEFS_ENS", "GEFS_ENS_MEAN", "GEFS_ENS_P25", "GEFS_ENS_P50", "GEFS_ENS_P75")


def _parse_gefs_member(model_upper):
    """Returns (is_gefs_ens, herbie_member_str) for GEFS_ENSEMBLE, GEFS_MEM00..30, and GEFS_ENS_* outputs."""
    if model_upper in GEFS_ENS_AGG_MODELS:
        return True, None
    if model_upper in GEFS_ENSEMBLE_MEMBERS:
        return True, GEFS_ENSEMBLE_MEMBERS[model_upper]
    return False, None


def _parse_geps_member(model_upper):
    """Returns (is_geps_ens, member_int) for GEPS_ENSEMBLE, GEPS_MEM00..20, and GEPS_ENS_* outputs."""
    if model_upper in GEPS_ENS_AGG_MODELS:
        return True, None
    if model_upper in GEPS_ENSEMBLE_MEMBERS:
        return True, GEPS_ENSEMBLE_MEMBERS[model_upper]
    return False, None


PTYPE_MASK_KEYS = (
    "FZRAType", "PLType", "SNType", "RAType",
    "FZRAPLMixType", "SNFZRAPLMixType", "SNPLMixType", "SNFZRAMixType",
    "RASNMixType", "RASNPLMixType", "RAPLMixType",
    "RAFZRAMixType", "RASNFZRAMixType", "RAPLFZRAMixType", "RASNPLFZRAMixType",
)


def _parse_rrfs_member(model_upper):
    """Returns (is_rrfs, herbie_member_int) for deterministic RRFS, RRFS_MEM01..05, and RRFS_ENS_* outputs."""
    if model_upper in RRFS_ENS_AGG_MODELS:
        return True, None
    if model_upper in RRFS_ENSEMBLE_MEMBERS:
        return True, RRFS_ENSEMBLE_MEMBERS[model_upper]
    return False, None


# Pre-compile custom colormaps once at startup
CMAP_SNOW_TOTAL = LinearSegmentedColormap.from_list(
    'SnowTotal',
    [(0.74, 0.84, 0.91), (0.42, 0.68, 0.84), (0.19, 0.51, 0.74), (0.03, 0.32, 0.61),
     (0.03, 0.15, 0.58), (0.03, 0.15, 0.58), (1, 1, 0.59), (1, 1, 0.59),
     (1, 0.77, 0), (1, 0.77, 0), (1, 0.77, 0), (1, 0.77, 0),
     (1, 0.53, 0), (1, 0.53, 0), (1, 0.53, 0), (1, 0.53, 0),
     (1, 0.53, 0), (1, 0.53, 0), (0.86, 0.08, 0), (0.86, 0.08, 0)],
    N=20
)
CMAP_SNOW = LinearSegmentedColormap.from_list(
    'Snow',
    [(0.74, 0.84, 0.91), (0.42, 0.68, 0.84), (0.19, 0.51, 0.74), (0.03, 0.32, 0.61),
     (0.03, 0.15, 0.58), (1, 1, 0.59), (1, 0.77, 0), (1, 0.77, 0),
     (1, 0.53, 0), (1, 0.53, 0), (0.86, 0.08, 0), (0.86, 0.08, 0)],
    N=12
)
CMAP_ICE_TOTAL = LinearSegmentedColormap.from_list(
    'IceTotal',
    [(1, 0.9, 1), (1, 0.62, 1), (1, 0, 1), (0.53, 0, 1), (0, 0.62, 1), (0, 1, 1),
     (0, 1, 0.65), (0.49, 1, 0), (0.93, 1, 0), (0.81, 0.81, 0.39),
     (0.67, 0.48, 0.48), (0.67, 0.48, 0.48), (0.78, 0.41, 0.41), (0.78, 0.41, 0.41),
     (1, 0.22, 0.22), (1, 0.22, 0.22), (0.64, 0, 0), (0.64, 0, 0), (0.64, 0, 0), (0.64, 0, 0)],
    N=20
)
CMAP_ICE = LinearSegmentedColormap.from_list(
    'Ice',
    [(1, 0.9, 1), (1, 0.62, 1), (0.53, 0, 1), (0, 0.62, 1), (0, 1, 1),
     (0.75, 0.98, 0), (0.93, 1, 0), (0.78, 0.41, 0.41), (1, 0.22, 0.22), (1, 0.22, 0.22)],
    N=10
)
CMAP_PL = LinearSegmentedColormap.from_list(
    'PL',
    [(0.99, 0.87, 0.99), (0.89, 0.64, 1), (0.72, 0.55, 0.95), (0.69, 0, 0.94),
     (0.51, 0, 0.8), (0.51, 0, 0.8), (0.37, 0.09, 0.87), (0.37, 0.09, 0.87),
     (0.28, 0.22, 0.51), (0.28, 0.22, 0.51)],
    N=10
)
CMAP_RED = LinearSegmentedColormap.from_list(
    'Red', [(1, 0.77, 0.77), (1, 0.56, 0.56), (1, 0.36, 0.36), (1, 0.07, 0.07), (0.8, 0, 0), (0.49, 0, 0)], N=6
)
CMAP_PURPLE = LinearSegmentedColormap.from_list(
    'Purple', [(0.83, 0.46, 1), (0.76, 0.22, 1), (0.64, 0, 0.93), (0.48, 0, 0.69), (0.32, 0, 0.46), (0.2, 0, 0.28)], N=6
)
CMAP_SNFZRAPL = LinearSegmentedColormap.from_list('SNFZRAPL', [(0.75, 0.24, 0.39)] * 6, N=6)
CMAP_RASNPL = LinearSegmentedColormap.from_list(
    'RASNPL', [(0.73, 0.88, 0.85), (0.55, 0.82, 0.73), (0.32, 0.74, 0.59), (0.39, 0.36, 0.6), (0, 0.31, 0.42), (0, 0.25, 0.05)], N=6
)
CMAP_SNFZRA = LinearSegmentedColormap.from_list('SNFZRA', [(1, 0.39, 1)] * 6, N=6)
CMAP_SNPL = LinearSegmentedColormap.from_list('SNPL', [(0.43, 0.50, 1)] * 6, N=6)
CMAP_FZRAPL = LinearSegmentedColormap.from_list('FZRAPL', [(0.82, 0, 0.82)] * 6, N=6)
CMAP_RASN = LinearSegmentedColormap.from_list('RASN', [(0, 1, 1)] * 6, N=6)

LEGEND_ELEMENTS = [
    Patch(facecolor=(0.8, 0, 0), edgecolor='none', label='FZRA'),
    Patch(facecolor=(0.48, 0, 0.69), edgecolor='none', label='PL'),
    Patch(facecolor=(0.0, 0.5, 0.0), edgecolor='none', label='Rain'),
    Patch(facecolor=(0, 0.31, 1.0), edgecolor='none', label='Snow'),
    Patch(facecolor=(0.82, 0, 0.82), edgecolor='none', label='FZRA/PL Mix'),
    Patch(facecolor=(0.75, 0.24, 0.39), edgecolor='none', label='SN/FZRA/PL Mix'),
    Patch(facecolor=(0.43, 0.50, 1.0), edgecolor='none', label='SN/PL Mix'),
    Patch(facecolor=(1.0, 0.39, 1.0), edgecolor='none', label='SN/FZRA Mix'),
    Patch(facecolor=(0.0, 1.0, 1.0), edgecolor='none', label='RA/SN Mix'),
    Patch(facecolor=(0.39, 0.36, 0.6), edgecolor='none', label='RA/SN/PL Mix')
]


def _cleanup_herbie_files(herbie_objs):
    """Safely removes local GRIB2 and index files created by Herbie instances."""
    for h_obj in herbie_objs:
        if h_obj is None:
            continue
        try:
            local_path = h_obj.get_localFilePath()
            if local_path and os.path.exists(local_path):
                os.remove(local_path)
            idx_path = f"{local_path}.idx"
            if os.path.exists(idx_path):
                os.remove(idx_path)
        except Exception:
            pass


def _fast_subset_2d(ds, cache_key, min_lat, max_lat, min_lon, max_lon, stride=1):
    """Caches 2D curvilinear (y, x) bounding box + stride slices while keeping latitude/longitude."""
    keep_coords = {'latitude', 'longitude'}
    full_cache_key = (cache_key, stride)
    if 'y' in ds.dims and 'x' in ds.dims:
        if full_cache_key not in _SLICE_CACHE:
            lat_vals = ds.latitude.values
            lon_vals = ds.longitude.values
            if min_lon < 0 and lon_vals.max() > 180:
                lon_vals = ((lon_vals + 180) % 360) - 180
            elif min_lon >= 0 and lon_vals.min() < 0:
                lon_vals = lon_vals % 360

            valid_y, valid_x = np.where(
                (lat_vals >= min_lat) & (lat_vals <= max_lat) &
                (lon_vals >= min_lon) & (lon_vals <= max_lon)
            )
            _SLICE_CACHE[full_cache_key] = (
                slice(int(valid_y.min()), int(valid_y.max()) + 1, stride),
                slice(int(valid_x.min()), int(valid_x.max()) + 1, stride),
            )
        y_sl, x_sl = _SLICE_CACHE[full_cache_key]
        ds_sub = ds.isel(y=y_sl, x=x_sl)
        extra_coords = [c for c in ds_sub.coords if c not in ds_sub.dims and c not in keep_coords]
        return ds_sub.drop_vars(extra_coords)

    lat_slice = slice(max_lat, min_lat) if float(ds.latitude.values.item(0)) > float(ds.latitude.values.item(-1)) else slice(min_lat, max_lat)
    ds_sub = ds.sel(latitude=lat_slice, longitude=slice(min_lon, max_lon))
    extra_coords = [c for c in ds_sub.coords if c not in ds_sub.dims and c not in keep_coords]
    return ds_sub.drop_vars(extra_coords)


def _prep_plot_grid(arr_2d, upsample_factor=1):
    """Optionally upsamples coarse 2D arrays with bilinear interpolation to reduce blocky contours."""
    clean_arr = np.nan_to_num(np.asarray(arr_2d, dtype=np.float32), nan=0.0)
    if upsample_factor > 1:
        return zoom(clean_arr, upsample_factor, order=1).astype(np.float32)
    return clean_arr


def AddMapData_Optimized(ax, extents, draw_counties=False):
    """Speeds up geo-axes bounding properties allocation using pre-clipped ShapelyFeatures."""
    ax.add_feature(COASTLINE, linewidth=0.8)
    ax.add_feature(BORDERS, linestyle=':', linewidth=0.8)
    ax.add_feature(STATES, linestyle='-', linewidth=0.8)
    if draw_counties:
        ax.add_feature(COUNTIES_LAYER, linewidth=0.3, edgecolor='gray')
    ax.set_extent(extents, crs=PROJ_PC)


def RenderGenericContourSubplot(ax, x_p, y_p, extents, var, levels, cmap, title, cbar_ticks, var2=None, levels2=20, fmt='%1.0f', clabel_sz=25, facecolor='whitesmoke', alpha=1.0, draw_counties=False):
    """Consolidated canvas rendering driver utilizing pre-projected spatial arrays."""
    c1 = ax.contourf(x_p, y_p, var, levels=levels, cmap=cmap, alpha=alpha, antialiased=True, extend='max')

    if cbar_ticks is not None:
        valid_ticks = [t for t in cbar_ticks if levels[0] <= t <= levels[-1]]
        cbar = plt.colorbar(c1, ax=ax, location='bottom', pad=0.05)
        cbar.set_ticks(valid_ticks)
        cbar.set_ticklabels(valid_ticks)
        cbar.ax.set_xlim(levels[0], levels[-1])
        cbar.ax.tick_params(labelsize=20)

    if var2 is not None and np.nanmax(var2) >= np.min(levels2):
        CS1 = ax.contour(x_p, y_p, var2, levels=levels2, colors=('k',), linewidths=1.5)
        plt.clabel(CS1, inline='true', fmt=fmt, fontsize=clabel_sz)

    ax.set_title(title, fontsize=35)
    ax.set_facecolor(facecolor)
    AddMapData_Optimized(ax, extents, draw_counties=draw_counties)


def _plot_layer_if_present(ax, x_p, y_p, arr, levels, cmap):
    """Skips expensive contourf triangulation when an array has no values above threshold."""
    if np.nanmax(arr) > levels[0]:
        ax.contourf(x_p, y_p, arr, levels=levels, cmap=cmap, antialiased=True, extend='max')


def _get_projected_grid_and_extents(model_upper, is_rrfs, lons, lats, pre_strided=False):
    """Returns (x_projected, y_projected, extents, stride, upsample_factor) using cached coordinate transforms."""
    n_extent, s_extent, w_extent, e_extent = (44, 38, -92, -86) if (model_upper in ("HRRR", "HRDPS") or is_rrfs) else (45, 36, -94, -85)
    extents = [w_extent, e_extent, s_extent, n_extent]

    is_regular_latlon = (
        model_upper in ("GFS", "ECMWF_HRES", "ECMWF", "ECMWF_ENS", "GEM", "GDPS", "GEPS_ENS", "GEFS_MEAN")
        or model_upper.startswith(("ECMWF_ENS", "ECMWF_MEM", "GEFS_ENS", "GEFS_MEM", "GEPS_ENS", "GEPS_MEM"))
        or lons.ndim == 1
    )

    if pre_strided or is_regular_latlon:
        stride = 1
    else:
        stride = 3 if (model_upper in ("HRRR", "HRDPS") or is_rrfs) else 2

    up_factor = COARSE_UPSAMPLE_FACTOR if is_regular_latlon else 1

    if is_rrfs:
        proj_key_name = "RRFS"
    elif model_upper.startswith("ECMWF"):
        proj_key_name = "ECMWF"
    elif model_upper.startswith("GEFS"):
        proj_key_name = "GEFS"
    elif model_upper.startswith("GEPS"):
        proj_key_name = "GEPS"
    else:
        proj_key_name = model_upper

    proj_cache_key = (proj_key_name, pre_strided, up_factor)
    if proj_cache_key not in _PROJ_CACHE:
        if is_regular_latlon:
            lon_mesh, lat_mesh = np.meshgrid(lons[::stride], lats[::stride])
            if up_factor > 1:
                lon_mesh = zoom(lon_mesh, up_factor, order=1)
                lat_mesh = zoom(lat_mesh, up_factor, order=1)
        else:
            lon_mesh, lat_mesh = lons[::stride, ::stride], lats[::stride, ::stride]
        transformed_coords = PROJ_PC.transform_points(ccrs.PlateCarree(), lon_mesh, lat_mesh)
        _PROJ_CACHE[proj_cache_key] = (transformed_coords[..., 0], transformed_coords[..., 1])

    x_projected, y_projected = _PROJ_CACHE[proj_cache_key]
    return x_projected, y_projected, extents, stride, up_factor


def _save_figure_safe(fig, filepath_str):
    """Saves a Matplotlib figure to disk without a double-pass tight bbox calculation."""
    try:
        fig.savefig(filepath_str, format='png', dpi=120)
        print(f" -> Successfully exported visualization canvas figure to: {filepath_str}")
    except OSError as e:
        if e.errno == 22:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                temp_path = temp_file.name
            try:
                fig.savefig(temp_path, format='png', dpi=120)
                shutil.move(temp_path, filepath_str)
                print(f" -> Successfully exported visualization canvas figure to: {filepath_str}")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        else:
            raise e


def _pack_plot_payload(fields, x_projected, y_projected, extents, stride=1, up_factor=1):
    """Extracts lightweight, pre-strided (and optionally upsampled) NumPy arrays for ProcessPoolExecutor pickling."""
    arr_keys = (
        "totalEnergyFull", "totalEnergyAloft", "totalNegativeEnergy",
        "FZRAType", "PLType", "RAType", "SNType",
        "FZRAPLMixType", "SNFZRAPLMixType", "SNPLMixType", "SNFZRAMixType",
        "RASNMixType", "RASNPLMixType", "RAPLMixType",
        "RAFZRAMixType", "RASNFZRAMixType", "RAPLFZRAMixType", "RASNPLFZRAMixType",
        "SLP", "RA_amounts", "SN_amounts", "SN_AmountTotal",
        "ProbIcePresent", "PL_amounts", "FZRA_amounts", "FZRA_AmountTotal",
        "ProbSN", "ProbPL", "ProbFZRA", "ProbRA", "PrateInHr",
    )
    payload = {
        "x_projected": x_projected,
        "y_projected": y_projected,
        "extents": extents,
        "tw_SFCc": _prep_plot_grid((fields["tw_SFC"].values - 273.15)[::stride, ::stride], up_factor),
    }
    if "title_label" in fields:
        payload["title_label"] = fields["title_label"]
    for k in arr_keys:
        if k in fields:
            payload[k] = _prep_plot_grid(fields[k].values[::stride, ::stride], up_factor)
    return payload


def _worker_render_10panel(Model, Modelb, payload, date_for_filename, FCST_period):
    """Process-pool worker that renders and saves a 10-panel PNG from pre-strided NumPy arrays."""
    t1 = time.perf_counter()
    x_projected = payload["x_projected"]
    y_projected = payload["y_projected"]
    extents = payload["extents"]
    tw_SFCc = payload["tw_SFCc"]

    totalEnergyFull_s = payload["totalEnergyFull"]
    totalEnergyAloft_s = payload["totalEnergyAloft"]
    totalEnergyFullPlot = np.clip(totalEnergyFull_s, 0, 20)
    totalNegativeEnergyPlot = payload["totalNegativeEnergy"] * -1

    test = plt.figure(figsize=(56, 30))
    test.subplots_adjust(left=0.03, right=0.97, bottom=0.08, top=0.88, wspace=0.12, hspace=0.22)
    try:
        # Panel 1: Melting Energy
        ax = test.add_subplot(2, 5, 1, projection=PROJ_PC)
        RenderGenericContourSubplot(ax, x_projected, y_projected, extents, totalEnergyFullPlot, np.linspace(0.001, 20, 11), plt.cm.winter, 'Total Melting Energy', [1, 5, 10, 15, 20], var2=totalEnergyFull_s, levels2=[0, 5, 10, 20, 50, 100, 250, 500], facecolor='aliceblue', draw_counties=True)

        # Panel 2: Matrix Type Composition (rate-gated)
        ax2 = test.add_subplot(2, 5, 2, projection=PROJ_PC)
        ptype_layers = [
            (payload["FZRAType"], np.linspace(0.001, 1.0, 15), CMAP_RED),
            (payload["PLType"], np.linspace(0.001, 1.0, 7), CMAP_PURPLE),
            (payload["RAType"], np.linspace(0.001, 1.0, 7), plt.cm.Greens),
            (payload["SNType"], np.linspace(0.001, 1.0, 7), plt.cm.cool),
            (payload["FZRAPLMixType"], np.linspace(0.001, 1.0, 7), CMAP_FZRAPL),
            (payload["SNFZRAPLMixType"], np.linspace(0.001, 1.0, 7), CMAP_SNFZRAPL),
            (payload["SNPLMixType"], np.linspace(0.001, 1.0, 7), CMAP_SNPL),
            (payload["SNFZRAMixType"], np.linspace(0.001, 1.0, 7), CMAP_SNFZRA),
            (payload["RASNMixType"], np.linspace(0.001, 1.0, 7), CMAP_RASN),
            (payload["RASNPLMixType"], np.linspace(0.001, 1.0, 7), CMAP_RASNPL),
            (payload["RAPLMixType"], np.linspace(0.001, 1.0, 7), CMAP_RASNPL),
            (payload["RAFZRAMixType"], np.linspace(0.001, 1.0, 7), CMAP_RED),
            (payload["RASNFZRAMixType"], np.linspace(0.001, 1.0, 7), CMAP_RED),
            (payload["RAPLFZRAMixType"], np.linspace(0.001, 1.0, 7), CMAP_RED),
            (payload["RASNPLFZRAMixType"], np.linspace(0.001, 1.0, 7), CMAP_RED),
        ]
        for arr_layer, lvls, cm in ptype_layers:
            _plot_layer_if_present(ax2, x_projected, y_projected, arr_layer, lvls, cm)

        CS_SLP = ax2.contour(x_projected, y_projected, payload["SLP"], colors=('r',), linewidths=3)
        plt.clabel(CS_SLP, inline='true', fmt='%1.0f', fontsize=25)
        ax2.set_title('MBG Ptypes (Rate-Gated, Pot >= 10%) & MSLP', fontsize=32)
        AddMapData_Optimized(ax2, extents, draw_counties=True)
        ax2.legend(
            handles=LEGEND_ELEMENTS, loc='upper center', bbox_to_anchor=(0.5, -0.06),
            ncol=3, fontsize=20, frameon=True, facecolor='white', edgecolor='gray'
        )

        # Panels 3 to 5
        ax = test.add_subplot(2, 5, 3, projection=PROJ_PC)
        RenderGenericContourSubplot(
            ax, x_projected, y_projected, extents, payload["RA_amounts"],
            np.linspace(0.005, 1, 21), plt.cm.gist_ncar, 'Rain Amounts (SFC Tw Contoured)',
            [0.01, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00],
            var2=tw_SFCc, levels2=[-10, -5, -3, -1, 0, 1, 3, 5, 10], draw_counties=False
        )

        ax = test.add_subplot(2, 5, 4, projection=PROJ_PC)
        RenderGenericContourSubplot(
            ax, x_projected, y_projected, extents, payload["SN_amounts"],
            np.linspace(0.005, 6, 13), CMAP_SNOW, 'Snow Amounts (10:1)',
            [0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            var2=payload["SN_amounts"], levels2=np.linspace(0, 6.0, 7), draw_counties=True
        )

        ax = test.add_subplot(2, 5, 5, projection=PROJ_PC)
        RenderGenericContourSubplot(
            ax, x_projected, y_projected, extents, payload["SN_AmountTotal"],
            np.linspace(0.005, 10, 21), CMAP_SNOW_TOTAL, 'Snow Total Amounts (10:1 Ratio)',
            [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            var2=payload["SN_AmountTotal"], levels2=np.concatenate([np.arange(0, 7, 1), np.arange(8, 16, 2)]), draw_counties=True
        )

        # Panels 6 to 10
        ax = test.add_subplot(2, 5, 6, projection=PROJ_PC)
        RenderGenericContourSubplot(ax, x_projected, y_projected, extents, payload["ProbIcePresent"], np.linspace(0, 100, 21), plt.cm.gist_rainbow, 'Prob Ice (SFC Tw Contoured)', [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], var2=tw_SFCc, levels2=[-10, -5, -3, -1, 0, 1, 3, 5, 10], draw_counties=True)

        ax = test.add_subplot(2, 5, 7, projection=PROJ_PC)
        RenderGenericContourSubplot(ax, x_projected, y_projected, extents, totalNegativeEnergyPlot, np.linspace(0.001, 300, 13), plt.cm.cool, 'Refreeze Energy (ME Aloft Contoured)', [25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300], var2=totalEnergyAloft_s, levels2=[0, 5, 10, 20, 50, 100, 250, 500], draw_counties=True)

        ax = test.add_subplot(2, 5, 8, projection=PROJ_PC)
        RenderGenericContourSubplot(
            ax, x_projected, y_projected, extents, payload["PL_amounts"],
            np.linspace(0.01, 1, 11), CMAP_PL, 'PL Amounts (2:1 ratio)',
            [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            var2=payload["PL_amounts"], levels2=np.linspace(0.2, 1, 5),
            fmt='%.1f', clabel_sz=20, alpha=0.9, draw_counties=False
        )

        ax = test.add_subplot(2, 5, 9, projection=PROJ_PC)
        RenderGenericContourSubplot(
            ax, x_projected, y_projected, extents, payload["FZRA_amounts"],
            np.linspace(0.005, 0.5, 11), CMAP_ICE, 'FZRA Amounts (FRAM)',
            [0.01, 0.1, 0.2, 0.3, 0.4, 0.5],
            var2=payload["FZRA_amounts"], levels2=np.linspace(0.05, 0.5, 11),
            fmt='%.2f', draw_counties=True
        )

        ax = test.add_subplot(2, 5, 10, projection=PROJ_PC)
        RenderGenericContourSubplot(
            ax, x_projected, y_projected, extents, payload["FZRA_AmountTotal"],
            np.linspace(0.005, 1.0, 21), CMAP_ICE_TOTAL, 'Total FZRA Amounts (FRAM)',
            [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            var2=payload["FZRA_AmountTotal"], levels2=np.linspace(0.05, 1.0, 11),
            fmt='%.2f', draw_counties=True
        )

        run_dt = datetime.strptime(date_for_filename, '%Y%m%d_%H')
        valid_dt = run_dt + timedelta(hours=FCST_period)
        valid_str = valid_dt.strftime('%a %Y-%m-%d %H:00 UTC')
        run_hour_str = run_dt.strftime('%H')

        title_label = payload.get("title_label", f"{Model} Model")
        plt.figtext(0.03, 0.93, f"{title_label} {date_for_filename} Run", ha="left", fontsize=36, bbox={"facecolor": "white", "alpha": 0.5, "pad": 5})
        plt.figtext(0.97, 0.93, f"FCST Hour {FCST_period} | Valid: {valid_str}", ha="right", fontsize=34)

        folder_name = f"{Model}_{run_hour_str}Z_WinterPrecipAmounts"
        output_dir = BASE_OUTPUT_DIR / folder_name
        output_dir.mkdir(parents=True, exist_ok=True)
        filename_png = f"{Model}_PtypeAmounts_FCSTHour_{FCST_period}.png"
        filepath_str = str(output_dir / filename_png)

        _save_figure_safe(test, filepath_str)
        return f"[{Model} F{FCST_period:03d}] 10-Panel: {time.perf_counter() - t1:.2f}s"
    finally:
        test.clf()
        plt.close(test)
        plt.close('all')


def _worker_render_4panel(Model, Modelb, payload, date_for_filename, FCST_period):
    """Process-pool worker that renders and saves the 4-panel P-Type Potentials PNG (only when active precip & Pot >= 10%)."""
    t1 = time.perf_counter()
    if FCST_period < 1:
        return f"[{Model} F{FCST_period:03d}] 4-Panel skipped (F000 analysis)"

    # Only generate the 4-panel output if active precipitation rate >= MIN_PRATE_IN_HR exists in the domain
    if "PrateInHr" in payload and np.nanmax(payload["PrateInHr"]) < MIN_PRATE_IN_HR:
        return f"[{Model} F{FCST_period:03d}] 4-Panel skipped (no active precip >= {MIN_PRATE_IN_HR} in/hr)"

    max_any_pot = max(
        float(np.nanmax(payload[k])) for k in ("ProbSN", "ProbPL", "ProbFZRA", "ProbRA")
    )
    if max_any_pot < MIN_POT_PLOT_THRESHOLD:
        return f"[{Model} F{FCST_period:03d}] 4-Panel skipped (all P-type potentials < {MIN_POT_PLOT_THRESHOLD:.0f}%)"

    x_projected = payload["x_projected"]
    y_projected = payload["y_projected"]
    extents = payload["extents"]

    prob_levels = np.linspace(MIN_POT_PLOT_THRESHOLD, 100.0, 19)
    prob_ticks = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    contour_levels = [25, 50, 75]

    panels = [
        ("ProbSN", "PotSN (Snow Potential >= 10%)", plt.cm.Blues),
        ("ProbPL", "PotPL (Sleet Potential >= 10%)", CMAP_PL),
        ("ProbFZRA", "PotFZRA (Freezing Rain Potential >= 10%)", CMAP_RED),
        ("ProbRA", "PotRA (Rain Potential >= 10%)", plt.cm.Greens),
    ]

    fig = plt.figure(figsize=(28, 24))
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.06, top=0.87, wspace=0.12, hspace=0.22)
    try:
        for panel_idx, (var_key, panel_title, cmap) in enumerate(panels, start=1):
            ax = fig.add_subplot(2, 2, panel_idx, projection=PROJ_PC)
            arr_2d = np.clip(payload[var_key], 0.0, 100.0)
            arr_2d = np.where(arr_2d >= MIN_POT_PLOT_THRESHOLD, arr_2d, 0.0)
            RenderGenericContourSubplot(
                ax, x_projected, y_projected, extents, arr_2d,
                prob_levels, cmap, panel_title, prob_ticks,
                var2=arr_2d, levels2=contour_levels, fmt='%1.0f%%',
                clabel_sz=22, facecolor='whitesmoke', draw_counties=True
            )

        run_dt = datetime.strptime(date_for_filename, '%Y%m%d_%H')
        valid_dt = run_dt + timedelta(hours=FCST_period)
        valid_str = valid_dt.strftime('%a %Y-%m-%d %H:00 UTC')
        run_hour_str = run_dt.strftime('%H')

        title_label = payload.get("title_label", f"{Model} Model")
        plt.figtext(0.50, 0.95, f"{title_label} — P-Type Potentials ({date_for_filename} Run)", ha="center", fontsize=32, bbox={"facecolor": "white", "alpha": 0.6, "pad": 5})
        plt.figtext(0.50, 0.905, f"FCST Hour {FCST_period} | Valid: {valid_str}", ha="center", fontsize=28)

        folder_name = f"{Model}_{run_hour_str}Z_WinterPrecipAmounts"
        output_dir = BASE_OUTPUT_DIR / folder_name
        output_dir.mkdir(parents=True, exist_ok=True)
        filename_png = f"{Model}_PtypePotentials_FCSTHour_{FCST_period}.png"
        filepath_str = str(output_dir / filename_png)

        _save_figure_safe(fig, filepath_str)
        return f"[{Model} F{FCST_period:03d}] 4-Panel: {time.perf_counter() - t1:.2f}s"
    finally:
        fig.clf()
        plt.close(fig)
        plt.close('all')


def render_10panel_figure(Model, Modelb, fields, date_for_filename, FCST_period, also_render_4panel=True):
    """Single-process convenience wrapper for non-ensemble models."""
    model_upper = Model.upper()
    is_rrfs, _ = _parse_rrfs_member(model_upper)
    x_p, y_p, extents, stride, up_factor = _get_projected_grid_and_extents(
        model_upper, is_rrfs, fields["longitude"].values, fields["latitude"].values
    )
    payload = _pack_plot_payload(fields, x_p, y_p, extents, stride, up_factor=up_factor)
    msg = _worker_render_10panel(Model, Modelb, payload, date_for_filename, FCST_period)
    print(f" {msg}")
    if also_render_4panel:
        msg4 = _worker_render_4panel(Model, Modelb, payload, date_for_filename, FCST_period)
        print(f" {msg4}")


def _build_ptype_category_gates(ProbSN, ProbRA, ProbFZRA, ProbPL, min_pot=MIN_POT_PLOT_THRESHOLD):
    """Returns boolean DataArray masks requiring each constituent P-type potential to be >= min_pot."""
    sn_ok = ProbSN >= min_pot
    ra_ok = ProbRA >= min_pot
    fzra_ok = ProbFZRA >= min_pot
    pl_ok = ProbPL >= min_pot

    return {
        "SNType": sn_ok,
        "RAType": ra_ok,
        "FZRAType": fzra_ok,
        "PLType": pl_ok,
        "FZRAPLMixType": fzra_ok & pl_ok,
        "SNPLMixType": sn_ok & pl_ok,
        "SNFZRAMixType": sn_ok & fzra_ok,
        "SNFZRAPLMixType": sn_ok & fzra_ok & pl_ok,
        "RASNMixType": ra_ok & sn_ok,
        "RAPLMixType": ra_ok & pl_ok,
        "RASNPLMixType": ra_ok & sn_ok & pl_ok,
        "RAFZRAMixType": ra_ok & fzra_ok,
        "RASNFZRAMixType": ra_ok & sn_ok & fzra_ok,
        "RAPLFZRAMixType": ra_ok & pl_ok & fzra_ok,
        "RASNPLFZRAMixType": ra_ok & sn_ok & pl_ok & fzra_ok,
    }


def compute_dominant_ptype_layers(ProbSN, ProbRA, ProbFZRA, ProbPL, PtypePrecipGate, min_pot=MIN_POT_PLOT_THRESHOLD):
    """
    Computes all 15 dominant & mixed P-type masks, gated by instantaneous precipitation rate
    (via PtypePrecipGate) and strictly restricting every single and mixed category to cells
    where each constituent Pot >= min_pot (10%).
    """
    ProbSN_g = xr.where(ProbSN >= min_pot, ProbSN, 0.0)
    ProbRA_g = xr.where(ProbRA >= min_pot, ProbRA, 0.0)
    ProbFZRA_g = xr.where(ProbFZRA >= min_pot, ProbFZRA, 0.0)
    ProbPL_g = xr.where(ProbPL >= min_pot, ProbPL, 0.0)

    raw_masks = {
        "RAType": MBG_Ptypes.executeDominantRAPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "SNType": MBG_Ptypes.executeDominantSNPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "FZRAType": MBG_Ptypes.executeDominantFZRAPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "PLType": MBG_Ptypes.executeDominantPLPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "FZRAPLMixType": MBG_Ptypes.executeDominantFZRAPLMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "SNPLMixType": MBG_Ptypes.executeDominantSNPLMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "SNFZRAMixType": MBG_Ptypes.executeDominantSNFZRAMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "SNFZRAPLMixType": MBG_Ptypes.executeDominantSNFZRAPLMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RASNMixType": MBG_Ptypes.executeDominantRASNMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RAPLMixType": MBG_Ptypes.executeDominantRAPLMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RASNPLMixType": MBG_Ptypes.executeDominantRASNPLMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RAFZRAMixType": MBG_Ptypes.executeDominantRAFZRAMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RASNFZRAMixType": MBG_Ptypes.executeDominantRASNFZRAMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RAPLFZRAMixType": MBG_Ptypes.executeDominantRAPLFZRAMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
        "RASNPLFZRAMixType": MBG_Ptypes.executeDominantRASNPLFZRAMixPtype(ProbSN_g, ProbRA_g, ProbFZRA_g, ProbPL_g, PtypePrecipGate),
    }

    category_gates = _build_ptype_category_gates(ProbSN, ProbRA, ProbFZRA, ProbPL, min_pot=min_pot)
    return {k: xr.where(category_gates[k], raw_masks[k], 0.0) for k in raw_masks}


def compute_modal_ptype_layers(member_fields_list):
    """
    Finds the most frequent (modal) dominant/mixed P-type category across ensemble
    members at each grid cell, assigning the mean intensity of the members that
    predicted that winning category (and 0 everywhere else).
    """
    ref = member_fields_list[0]

    cat_stack = np.stack(
        [
            np.stack([np.nan_to_num(m[k].values) for m in member_fields_list], axis=0)
            for k in PTYPE_MASK_KEYS
        ],
        axis=0,
    )

    active = cat_stack > 0.0
    counts = np.sum(active, axis=1)

    intensity_sum = np.sum(np.where(active, cat_stack, 0.0), axis=1)
    mean_active_intensity = np.divide(
        intensity_sum,
        counts,
        out=np.zeros_like(intensity_sum, dtype=np.float32),
        where=counts > 0,
    )

    winning_cat_idx = np.argmax(counts, axis=0)
    any_precip = np.max(counts, axis=0) > 0

    modal_masks = {}
    for c_idx, key in enumerate(PTYPE_MASK_KEYS):
        win_mask = (winning_cat_idx == c_idx) & any_precip
        out_arr = np.where(win_mask, mean_active_intensity[c_idx], 0.0)
        modal_masks[key] = xr.DataArray(out_arr, coords=ref[key].coords, dims=ref[key].dims)

    return modal_masks


def _compute_thermo_and_ptypes_core(
    model_upper, is_rrfs, is_gefs, is_geps, is_ecmwf,
    surface_temp, surface_rh, surface_press, temperature_levels, rh_levels,
    geopotential_levels, pressure1, topo, Wind, SLP, TP1, PrateInHr_raw,
    FCST_period, Multiplier3, Multiplier6, Multiplier12,
    TPTimePrior, SN_AmountTotal, FZRA_AmountTotal, ProbIceTimePrior
):
    """
    Core vectorized thermodynamics + MBG P-types engine.
    Works seamlessly on 2D (lat, lon) deterministic arrays AND 3D (member, lat, lon) ensemble arrays!
    Uses instantaneous precipitation rate (PrateInHr) to gate P-type classification & suppress
    trailing-edge freezing rain when precipitation is ending and the column is drying aloft.
    """
    tw_SFC = wetbulb.WetBulb(surface_temp, surface_rh, surface_press)
    if hasattr(tw_SFC, "transpose"):
        tw_SFC = tw_SFC.transpose(*surface_temp.dims)

    tw_levels = wetbulb.WetBulb(temperature_levels, rh_levels, pressure1)
    if hasattr(tw_levels, "transpose"):
        tw_levels = tw_levels.transpose(*geopotential_levels.dims)

    tw_SFC_np = np.asarray(tw_SFC)
    topo_np = np.asarray(topo)
    tw_c_np = np.asarray(tw_levels)
    height_np = np.asarray(geopotential_levels)
    rh_c_np = np.asarray(rh_levels)
    tmp_c_np = np.asarray(temperature_levels)

    # Identify vertical level axis (-3 for 4D ensemble [member, level, lat, lon], 0 for 3D deterministic [level, lat, lon])
    lvl_axis = -3 if height_np.ndim == 4 else 0
    num_levels = height_np.shape[lvl_axis]

    def _lvl(arr, idx):
        return arr[:, idx] if lvl_axis == -3 else arr[idx]

    aboveTop_np = np.zeros_like(tw_SFC_np, dtype=bool)
    warmLayerTop_np = np.zeros_like(tw_SFC_np, dtype=bool)
    wasBelowWarmLayer_np = np.ones_like(tw_SFC_np, dtype=bool)
    LayerAloft_np = np.zeros_like(tw_SFC_np)
    bottomGH_np = np.zeros_like(tw_SFC_np)
    totalAllowedLayers_np = np.zeros_like(tw_SFC_np)
    totalEnergyAloft_np = np.zeros_like(tw_SFC_np)
    totalEnergyFull_np = np.zeros_like(tw_SFC_np)
    totalNegativeEnergy_np = np.zeros_like(tw_SFC_np)
    sfcEnergy_np = np.zeros_like(tw_SFC_np)

    for p_idx in range(num_levels - 1):
        h_curr = _lvl(height_np, p_idx)
        h_next = _lvl(height_np, p_idx + 1)
        tw_curr = _lvl(tw_c_np, p_idx)
        tw_next = _lvl(tw_c_np, p_idx + 1)

        wasBelowGround_np = ~aboveTop_np
        aboveBottom_np = (h_curr > topo_np) & wasBelowGround_np
        computed_sfc = layerEnergy.computeLayerEnergy(h_curr, topo_np, tw_curr, tw_SFC_np)
        sfcEnergy_np = np.where(aboveBottom_np, computed_sfc, sfcEnergy_np)
        layerEnergy1_np = layerEnergy.computeLayerEnergy(h_next, h_curr, tw_next, tw_curr)
        percentUsed_np = np.clip((h_next - 610. - topo_np) / (h_next - h_curr), 0, 1)
        aboveTop_np |= aboveBottom_np
        layerEnergyAloft_np = layerEnergy1_np * percentUsed_np

        totalEnergyAloft_np += layerEnergy.calcPositiveEnergy(layerEnergyAloft_np, h_curr, topo_np)
        totalEnergyFull_np += layerEnergy.calcPositiveEnergy(layerEnergy1_np, h_curr, topo_np)

        wasBelowWarmLayer_np = ~warmLayerTop_np
        warmLayerBottom_np = (layerEnergy1_np > 0) & wasBelowWarmLayer_np & (h_curr > topo_np + 610)
        LayerAloft_np = np.where(wasBelowWarmLayer_np, layerEnergy1_np, LayerAloft_np)
        layerEnergy2_np = np.where(h_curr <= topo_np, 0, LayerAloft_np)
        totalNegativeEnergy_np += layerEnergy.calcNegativeEnergy(layerEnergy2_np, h_curr, topo_np)
        warmLayerTop_np |= warmLayerBottom_np

    sfcEnergyPos_np = np.where(sfcEnergy_np < 0, 0, sfcEnergy_np)
    sfcEnergyNeg_np = np.where(sfcEnergy_np > 0, 0, sfcEnergy_np)
    totalEnergyFull_np += sfcEnergyPos_np
    totalNegativeEnergy_np += sfcEnergyNeg_np
    totalNegativeEnergy_np = np.where(wasBelowWarmLayer_np, 0, totalNegativeEnergy_np)

    dry_rh_thresh = 70.0 if (model_upper in ("GEFS_MEAN", "GEM", "GDPS") or is_gefs or is_geps or is_ecmwf) else 75.0

    temperatureListAboveZero = (8, 9, 10, 11, 12, 13, 14, 15)
    rhGrid_np = [np.zeros_like(tw_SFC_np) for _ in range(16)]
    ProbIcePresent_np = np.zeros_like(tw_SFC_np)
    allowableMaxGH_np = np.copy(_lvl(height_np, num_levels - 1))
    bottomGHrhDry_np = _lvl(rh_c_np, 0) < dry_rh_thresh
    layerRH_np = np.zeros_like(tw_SFC_np)

    for i in range(num_levels - 1):
        currentLevelGH_np = _lvl(height_np, i)
        rh_i = _lvl(rh_c_np, i)
        currentLevelGHrhDry_np = rh_i < dry_rh_thresh
        for back in (1, 2):
            if i >= back:
                within_750m = (currentLevelGH_np - _lvl(height_np, i - back)) <= 750.0
                currentLevelGHrhDry_np |= ((_lvl(rh_c_np, i - back) < dry_rh_thresh) & within_750m)

        Mask_np = (currentLevelGHrhDry_np & bottomGHrhDry_np & ((currentLevelGH_np - bottomGH_np) > 1500) & (bottomGH_np < allowableMaxGH_np))
        allowableMaxGH_np = np.where(Mask_np, bottomGH_np, allowableMaxGH_np)
        bottomGH_np = np.where(~currentLevelGHrhDry_np, currentLevelGH_np, bottomGH_np)
        bottomGHrhDry_np = np.where(bottomGH_np > 0, currentLevelGHrhDry_np, bottomGHrhDry_np)

        mask_topo = ((currentLevelGH_np - topo_np) > 0) & ((currentLevelGH_np - topo_np) <= 1000)
        totalAllowedLayers_np[mask_topo] += 1
        layerRH_np = np.where(mask_topo, (layerRH_np + rh_i), layerRH_np)

    for requestedTemp in temperatureListAboveZero:
        prevRH_np = None
        prevTemp_np = None
        neg_req_temp = -requestedTemp
        for i in range(num_levels - 1):
            h_i = _lvl(height_np, i)
            rh_i = _lvl(rh_c_np, i)
            maskAboveGround_np = h_i > topo_np
            temp_np = _lvl(tmp_c_np, i) - 273.15
            prevMaskAboveGround_np = (_lvl(height_np, i - 1) > topo_np) if i > 0 else maskAboveGround_np
            MaskHeightBelowMax_np = h_i <= allowableMaxGH_np

            if prevRH_np is not None:
                diff_t = temp_np - prevTemp_np
                div_barrier = np.where(diff_t == 0, 1e-5, diff_t)
                slope_np = (rh_i - prevRH_np) / div_barrier
                intercept_np = rh_i - slope_np * temp_np
                rhRequestedTemp_np = slope_np * neg_req_temp + intercept_np
                MaskRHHigher_np = rhRequestedTemp_np > rhGrid_np[requestedTemp]

                base_mask = MaskHeightBelowMax_np & maskAboveGround_np & prevMaskAboveGround_np & MaskRHHigher_np
                Mask_a = base_mask & (prevTemp_np < neg_req_temp) & (temp_np > neg_req_temp)
                Mask_b = base_mask & (prevTemp_np > neg_req_temp) & (temp_np < neg_req_temp)
                rhGrid_np[requestedTemp] = np.where(Mask_a | Mask_b, rhRequestedTemp_np, rhGrid_np[requestedTemp])
            else:
                Mask_init = (MaskHeightBelowMax_np & maskAboveGround_np & (temp_np == neg_req_temp) & (rh_i > rhGrid_np[requestedTemp]))
                rhGrid_np[requestedTemp] = np.where(Mask_init, rh_i, rhGrid_np[requestedTemp])
            prevTemp_np = temp_np
            prevRH_np = rh_i

        rhGrid_np[requestedTemp] = ProbIceStuff.rhWaterToIce(rhGrid_np[requestedTemp], neg_req_temp)
        probIceForTemp_np = (rhGrid_np[requestedTemp] / 100 * ProbIceStuff.probIceForTemp(requestedTemp) / 100) * 100
        ProbIcePresent_np = np.where(probIceForTemp_np > ProbIcePresent_np, probIceForTemp_np, ProbIcePresent_np)

    totalEnergyFull = xr.DataArray(totalEnergyFull_np, coords=surface_temp.coords, dims=surface_temp.dims)
    totalEnergyAloft = xr.DataArray(totalEnergyAloft_np, coords=surface_temp.coords, dims=surface_temp.dims)
    totalNegativeEnergy = xr.DataArray(totalNegativeEnergy_np, coords=surface_temp.coords, dims=surface_temp.dims)
    ProbIcePresent = xr.DataArray(ProbIcePresent_np, coords=surface_temp.coords, dims=surface_temp.dims)
    layerRH = xr.DataArray(layerRH_np, coords=surface_temp.coords, dims=surface_temp.dims)
    totalAllowedLayers = xr.DataArray(totalAllowedLayers_np, coords=surface_temp.coords, dims=surface_temp.dims)

    if lvl_axis == -3:
        max_t_list = [
            ProbIceStuff.BI_calcMaxTAloft(tmp_c_np[m], height_np[m], topo_np[m] if topo_np.ndim == 3 else topo_np, 609.6)
            for m in range(tmp_c_np.shape[0])
        ]
        MaxTAloft1 = np.stack(max_t_list, axis=0)
    else:
        MaxTAloft1 = ProbIceStuff.BI_calcMaxTAloft(tmp_c_np, height_np, topo_np, 609.6)

    ProbIcePresent = xr.where(MaxTAloft1 < -14, 100, ProbIcePresent)
    ProbIcePresent = xr.where((layerRH / totalAllowedLayers) < 85, 100, ProbIcePresent)

    if model_upper in ("GEFS_MEAN", "GEM", "GDPS") or is_gefs or is_geps or is_ecmwf:
        ProbIcePresent = xr.where(surface_rh <= 60, 100, ProbIcePresent)
        if lvl_axis == -3:
            max_t2_list = [
                ProbIceStuff.BI_calcMaxTAloft(
                    tmp_c_np[m], height_np[m],
                    topo_np[m] if topo_np.ndim == 3 else topo_np, 915
                )
                for m in range(tmp_c_np.shape[0])
            ]
            MaxTAloft2 = np.stack(max_t2_list, axis=0)
        else:
            MaxTAloft2 = ProbIceStuff.BI_calcMaxTAloft(tmp_c_np, height_np, topo_np, 915)
        ProbIcePresent = xr.where(MaxTAloft2 < -10, 100, ProbIcePresent)

    ProbIcePresent = ProbIcePresent.clip(0, 100)

    is_hourly_model = (model_upper in ("RAP", "HRRR", "NAM_NEST", "HRDPS") or is_rrfs)
    step_hours = 1.0 if is_hourly_model else 3.0

    if model_upper == "NAM_NEST":
        if FCST_period <= 1 or Multiplier3 % 1 == 0 or TPTimePrior is None:
            TPTimeNOW = TP1
            ProbIceTimePrior = ProbIcePresent
        else:
            TPTimeNOW = np.maximum(TP1 - TPTimePrior, 0.0)
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
    elif is_rrfs:
        TPTimeNOW = np.maximum(TP1, 0.0)
        if FCST_period <= 1 or TPTimePrior is None:
            ProbIceTimePrior = ProbIcePresent
        else:
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
    elif model_upper in ("RAP", "HRRR", "HRDPS"):
        if FCST_period <= 1 or TPTimePrior is None:
            TPTimeNOW = TP1
            ProbIceTimePrior = ProbIcePresent
        else:
            TPTimeNOW = np.maximum(TP1 - TPTimePrior, 0.0)
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
    elif model_upper == "NAM":
        if FCST_period <= 3 or Multiplier12 % 1 == 0 or TPTimePrior is None:
            TPTimeNOW = TP1
            ProbIceTimePrior = ProbIcePresent
        else:
            TPTimeNOW = np.maximum(TP1 - TPTimePrior, 0.0)
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
    elif model_upper in ("GFS", "GEFS_MEAN") or is_gefs:
        if FCST_period == 0:
            TPTimeNOW = TP1
            ProbIceTimePrior = ProbIcePresent
        elif FCST_period % 6 == 3 or TPTimePrior is None:
            TPTimeNOW = TP1
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
        elif FCST_period % 6 == 0:
            TPTimeNOW = np.maximum(TP1 - TPTimePrior, 0.0)
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
    elif is_ecmwf or model_upper in ("GEM", "GDPS") or is_geps:
        if FCST_period <= 3 or TPTimePrior is None:
            TPTimeNOW = TP1
            ProbIceTimePrior = ProbIcePresent
        else:
            TPTimeNOW = np.maximum(TP1 - TPTimePrior, 0.0)
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)
    else:
        if FCST_period <= 3 or TPTimePrior is None:
            TPTimeNOW = TP1
            ProbIceTimePrior = ProbIcePresent
        else:
            TPTimeNOW = np.maximum(TP1 - TPTimePrior, 0.0)
            mask = (ProbIceTimePrior >= 90) & (TPTimeNOW > 0.01)
            ProbIceTimePrior = np.where(mask, ProbIceTimePrior, ProbIcePresent)

    # Filter out sub-0.005" GRIB packing / numerical drizzle noise for accumulation math
    TPTimeNOW = xr.where(TPTimeNOW >= 0.005, TPTimeNOW, 0.0)

    # Instantaneous precipitation rate in inches/hour (fallback to step QPF / step_hours for GEM/GEPS/HRDPS)
    if FCST_period < 1:
        PrateInHr = xr.zeros_like(surface_temp)
    elif PrateInHr_raw is not None:
        PrateInHr = xr.where(PrateInHr_raw >= 0.0, PrateInHr_raw, 0.0)
    else:
        PrateInHr = TPTimeNOW / step_hours

    ProbRA = MBG_Ptypes.executeProbRA(totalEnergyFull, totalEnergyAloft, totalNegativeEnergy, ProbIceTimePrior, TPTimeNOW, tw_SFC, surface_temp)
    ProbFZRA = MBG_Ptypes.executeProbFZRA(totalEnergyFull, totalEnergyAloft, totalNegativeEnergy, ProbIceTimePrior, TPTimeNOW, tw_SFC, surface_temp)
    ProbSN = MBG_Ptypes.executeProbSN(totalEnergyFull, totalEnergyAloft, ProbIceTimePrior, TPTimeNOW, tw_SFC)
    ProbPL = MBG_Ptypes.executeProbPL(totalEnergyAloft, totalNegativeEnergy, ProbIceTimePrior, TPTimeNOW, tw_SFC)

    FZRA_amounts = MBG_Ptypes.executeFZRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TPTimeNOW, Wind, tw_SFC)
    PL_amounts = MBG_Ptypes.executePLAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TPTimeNOW)
    SN_amounts = MBG_Ptypes.executeSNAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TPTimeNOW, tw_SFC)
    RA_amounts = MBG_Ptypes.executeRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TPTimeNOW, tw_SFC)

    if hasattr(SN_AmountTotal, "values"):
        SN_AmountTotal = SN_AmountTotal.values
    if hasattr(FZRA_AmountTotal, "values"):
        FZRA_AmountTotal = FZRA_AmountTotal.values

    if isinstance(SN_AmountTotal, (int, float)) or SN_AmountTotal is None:
        SN_AmountTotal = np.zeros_like(surface_temp.values)
    if isinstance(FZRA_AmountTotal, (int, float)) or FZRA_AmountTotal is None:
        FZRA_AmountTotal = np.zeros_like(surface_temp.values)

    sn_step_values = np.nan_to_num(np.asarray(SN_amounts))
    fzra_step_values = np.nan_to_num(np.asarray(FZRA_amounts))

    if sn_step_values.shape != SN_AmountTotal.shape:
        if sn_step_values.ndim == SN_AmountTotal.ndim + 1 and sn_step_values.shape[0] == 1:
            sn_step_values = np.squeeze(sn_step_values, axis=0)
        else:
            sn_step_values = np.resize(sn_step_values, SN_AmountTotal.shape)

    if fzra_step_values.shape != FZRA_AmountTotal.shape:
        if fzra_step_values.ndim == FZRA_AmountTotal.ndim + 1 and fzra_step_values.shape[0] == 1:
            fzra_step_values = np.squeeze(fzra_step_values, axis=0)
        else:
            fzra_step_values = np.resize(fzra_step_values, FZRA_AmountTotal.shape)

    if is_hourly_model:
        if FCST_period <= 1:
            SN_AmountTotal = sn_step_values.copy()
            FZRA_AmountTotal = fzra_step_values.copy()
        else:
            SN_AmountTotal = SN_AmountTotal + sn_step_values
            FZRA_AmountTotal = FZRA_AmountTotal + fzra_step_values
    else:
        if FCST_period <= 3:
            SN_AmountTotal = sn_step_values.copy()
            FZRA_AmountTotal = fzra_step_values.copy()
        else:
            SN_AmountTotal = SN_AmountTotal + sn_step_values
            FZRA_AmountTotal = FZRA_AmountTotal + fzra_step_values

    SN_AmountTotal_da = xr.DataArray(SN_AmountTotal, coords=surface_temp.coords, dims=surface_temp.dims)
    FZRA_AmountTotal_da = xr.DataArray(FZRA_AmountTotal, coords=surface_temp.coords, dims=surface_temp.dims)

    # Gate P-Type Potentials and Dominant/Mixed P-Types using instantaneous precipitation rate:
    # 1. Require active precip rate >= MIN_PRATE_IN_HR so ending/virga areas aren't plotted
    # 2. Suppress FZRA when the column is drying aloft (ProbIcePresent < 35%) and rate < MIN_FZRA_DRY_COLUMN_RATE
    active_precip_mask = PrateInHr >= MIN_PRATE_IN_HR

    # Use a stricter rate bar when PrateInHr is a 3-hr bucket average (no instantaneous PRATE, e.g., GEPS/GDPS)
    dry_col_rate_thresh = (
        MIN_FZRA_DRY_COLUMN_RATE
        if PrateInHr_raw is not None
        else MIN_FZRA_DRY_COLUMN_RATE_FALLBACK
    )

    # Suppress light low-ProbIce FZRA ONLY if the near-surface layer is unsaturated (ending/evaporating precip),
    # preserving true saturated boundary-layer FZDZ (surface_rh >= 90%).
    drying_column_fzra_suppress = (
        (ProbIcePresent < DRY_COLUMN_PROBICE_THRESH)
        & (PrateInHr < dry_col_rate_thresh)
        & (surface_rh < FZDZ_MIN_SFC_RH)
    )
    PtypeRateGate = xr.where(active_precip_mask, PrateInHr, 0.0)
    

#    # Suppress light low-ProbIce FZRA ONLY if the near-surface layer is unsaturated (ending/evaporating precip),
#    # preserving true saturated boundary-layer FZDZ (surface_rh >= 90%).
#    drying_column_fzra_suppress = (
 #       (ProbIcePresent < DRY_COLUMN_PROBICE_THRESH)
  #      & (PrateInHr < MIN_FZRA_DRY_COLUMN_RATE)
   #     & (surface_rh < FZDZ_MIN_SFC_RH)
   # )
   # PtypeRateGate = xr.where(active_precip_mask, PrateInHr, 0.0)

    ProbRA_da = xr.DataArray(np.nan_to_num(np.asarray(ProbRA)), coords=surface_temp.coords, dims=surface_temp.dims)
    ProbFZRA_da = xr.DataArray(np.nan_to_num(np.asarray(ProbFZRA)), coords=surface_temp.coords, dims=surface_temp.dims)
    ProbSN_da = xr.DataArray(np.nan_to_num(np.asarray(ProbSN)), coords=surface_temp.coords, dims=surface_temp.dims)
    ProbPL_da = xr.DataArray(np.nan_to_num(np.asarray(ProbPL)), coords=surface_temp.coords, dims=surface_temp.dims)

    ProbRA_da = xr.where(active_precip_mask, ProbRA_da, 0.0)
    ProbSN_da = xr.where(active_precip_mask, ProbSN_da, 0.0)
    ProbPL_da = xr.where(active_precip_mask, ProbPL_da, 0.0)
    ProbFZRA_da = xr.where(active_precip_mask & (~drying_column_fzra_suppress), ProbFZRA_da, 0.0)

    TPTimeNOW_da = xr.DataArray(np.nan_to_num(np.asarray(TPTimeNOW)), coords=surface_temp.coords, dims=surface_temp.dims)
    PrateInHr_da = xr.DataArray(np.nan_to_num(np.asarray(PrateInHr)), coords=surface_temp.coords, dims=surface_temp.dims)

    RA_amounts_da = xr.DataArray(np.nan_to_num(np.asarray(RA_amounts)), coords=surface_temp.coords, dims=surface_temp.dims)
    SN_amounts_da = xr.DataArray(sn_step_values, coords=surface_temp.coords, dims=surface_temp.dims)
    PL_amounts_da = xr.DataArray(np.nan_to_num(np.asarray(PL_amounts)), coords=surface_temp.coords, dims=surface_temp.dims)
    FZRA_amounts_da = xr.DataArray(fzra_step_values, coords=surface_temp.coords, dims=surface_temp.dims)

    ptype_masks = compute_dominant_ptype_layers(ProbSN_da, ProbRA_da, ProbFZRA_da, ProbPL_da, PtypeRateGate)

    fields = {
        "totalEnergyFull": totalEnergyFull,
        "totalEnergyAloft": totalEnergyAloft,
        "totalNegativeEnergy": totalNegativeEnergy,
        "ProbIcePresent": ProbIcePresent,
        "ProbRA": ProbRA_da,
        "ProbFZRA": ProbFZRA_da,
        "ProbSN": ProbSN_da,
        "ProbPL": ProbPL_da,
        "TPTimeNOW": TPTimeNOW_da,
        "PrateInHr": PrateInHr_da,
        "RA_amounts": RA_amounts_da,
        "SN_amounts": SN_amounts_da,
        "SN_AmountTotal": SN_AmountTotal_da,
        "PL_amounts": PL_amounts_da,
        "FZRA_amounts": FZRA_amounts_da,
        "FZRA_AmountTotal": FZRA_AmountTotal_da,
        "tw_SFC": tw_SFC,
        "SLP": SLP,
        "longitude": surface_temp.longitude,
        "latitude": surface_temp.latitude,
        **ptype_masks,
    }

    return {
        "fields": fields,
        "TP1": TP1,
        "SN_AmountTotal": SN_AmountTotal_da,
        "FZRA_AmountTotal": FZRA_AmountTotal_da,
        "ProbIcePresent": ProbIcePresent,
    }


def _extract_model_inputs(Model, ds, FCST_period):
    """Extracts standardized meteorological input DataArrays from a deterministic or ensemble Dataset."""
    model_upper = Model.upper()
    is_rrfs, _ = _parse_rrfs_member(model_upper)
    is_gefs, _ = _parse_gefs_member(model_upper)
    is_geps, _ = _parse_geps_member(model_upper)
    is_canadian = model_upper in ("GEM", "GDPS", "HRDPS") or is_geps
    is_ecmwf = model_upper in ("ECMWF_HRES", "ECMWF", "ECMWF_ENS") or model_upper.startswith("ECMWF_MEM")

    pressure1 = ds['isobaricInhPa']
    if is_canadian:
        surface_press = (ds['PS'] if 'PS' in ds else ds['sp']) / 100
        temperature_levels = ds['AirTemp'] if 'AirTemp' in ds else ds['t']
        surface_Uwind = ds['UGRD'] if 'UGRD' in ds else ds['u10']
        surface_Vwind = ds['VGRD'] if 'VGRD' in ds else ds['v10']
    else:
        surface_press = ds['sp'] / 100
        temperature_levels = ds['t']
        surface_Uwind = ds['u10']
        surface_Vwind = ds['v10']

    rh_levels = ds['r']
    if model_upper in ("RAP", "HRRR"):
        SLP = ds['mslma'] / 100
    elif model_upper == "GEFS_MEAN" or is_gefs:
        SLP = ds['prmsl'] / 100
    elif is_ecmwf:
        SLP = ds['msl'] / 100
    elif is_canadian:
        SLP = (ds['PRMSL'] if 'PRMSL' in ds else ds['prmsl']) / 100
    else:
        SLP = ds['mslet'] / 100
    Wind = np.sqrt(surface_Uwind**2 + surface_Vwind**2)

    surface_temp = ds['t2m']
    if is_ecmwf:
        surface_Td = ds['d2m'] if 'd2m' in ds else ds['2d']
        surface_rh = mpcalc.relative_humidity_from_dewpoint(surface_temp, surface_Td).metpy.dequantify() * 100.0
    else:
        surface_rh = ds['r2']

    if FCST_period < 1:
        TP1 = xr.zeros_like(surface_temp)
    else:
        TP = ds['tp']
        if is_ecmwf:
            TP1 = (TP * 1000.0) / 25.4
        else:
            TP1 = TP / 25.4

    # Instantaneous precipitation rate in inches/hour (kg m^-2 s^-1 == mm s^-1 -> * 3600 / 25.4)
    if FCST_period < 1:
        PrateInHr_raw = xr.zeros_like(surface_temp)
    elif 'prate' in ds:
        PrateInHr_raw = (ds['prate'] * 3600.0) / 25.4
    elif 'tprate' in ds:
        PrateInHr_raw = (ds['tprate'] * 3600.0) / 25.4
    else:
        PrateInHr_raw = None

    geopotential_levels = ds['gh']
    if is_ecmwf:
        topo = ds['z'] / 9.80665
    else:
        topo = ds['orog']

    # Broadcast 2D static topography to match (number, lat, lon) if needed
    if "number" in surface_temp.dims and "number" not in topo.dims:
        topo = topo.expand_dims(number=surface_temp["number"])

    return (
        is_rrfs, is_gefs, is_geps, is_ecmwf,
        surface_temp, surface_rh, surface_press, temperature_levels, rh_levels,
        geopotential_levels, pressure1, topo, Wind, SLP, TP1, PrateInHr_raw
    )


def compute_member_step(Model, ds, FCST_period, Multiplier3, Multiplier6, Multiplier12, TPTimePrior, SN_AmountTotal, FZRA_AmountTotal, ProbIceTimePrior, quiet=False):
    """Computes thermodynamics, P-type potentials, dominant P-types, and step/total amounts for one deterministic model/member."""
    model_upper = Model.upper()
    if not quiet:
        print(f"-> Computing Physics & MBG P-Types for: {Model} F{FCST_period:03d}")
    try:
        (
            is_rrfs, is_gefs, is_geps, is_ecmwf,
            surface_temp, surface_rh, surface_press, temperature_levels, rh_levels,
            geopotential_levels, pressure1, topo, Wind, SLP, TP1, PrateInHr_raw
        ) = _extract_model_inputs(Model, ds, FCST_period)
    except KeyError as e:
        print(f"Error: Variable {e} not found in the dataset for {Model}. Available: {list(ds.data_vars)}")
        return None

    return _compute_thermo_and_ptypes_core(
        model_upper, is_rrfs, is_gefs, is_geps, is_ecmwf,
        surface_temp, surface_rh, surface_press, temperature_levels, rh_levels,
        geopotential_levels, pressure1, topo, Wind, SLP, TP1, PrateInHr_raw,
        FCST_period, Multiplier3, Multiplier6, Multiplier12,
        TPTimePrior, SN_AmountTotal, FZRA_AmountTotal, ProbIceTimePrior
    )


def compute_ensemble_step_vectorized(Model, ds_ens, FCST_period, ens_state):
    """
    Computes thermodynamics, P-types, and accumulations across ALL available ensemble members
    simultaneously along the 'number' dimension in a single vectorized NumPy pass.
    Safely aligns member state arrays even if a member drops out at a given forecast hour.
    """
    model_upper = Model.upper()
    try:
        (
            is_rrfs, is_gefs, is_geps, is_ecmwf,
            surface_temp, surface_rh, surface_press, temperature_levels, rh_levels,
            geopotential_levels, pressure1, topo, Wind, SLP, TP1, PrateInHr_raw
        ) = _extract_model_inputs(Model, ds_ens, FCST_period)
    except KeyError as e:
        print(f"Error: Variable {e} not found in ensemble dataset for {Model}. Available: {list(ds_ens.data_vars)}")
        return None

    spatial_dims = [d for d in surface_temp.dims if d != "number"]
    surface_temp = surface_temp.transpose("number", *spatial_dims)
    surface_rh = surface_rh.transpose("number", *spatial_dims)
    surface_press = surface_press.transpose("number", *spatial_dims)
    Wind = Wind.transpose("number", *spatial_dims)
    SLP = SLP.transpose("number", *spatial_dims)
    TP1 = TP1.transpose("number", *spatial_dims)
    if PrateInHr_raw is not None:
        PrateInHr_raw = PrateInHr_raw.transpose("number", *spatial_dims)
    topo = topo.transpose("number", *spatial_dims)
    temperature_levels = temperature_levels.transpose("number", "isobaricInhPa", *spatial_dims)
    rh_levels = rh_levels.transpose("number", "isobaricInhPa", *spatial_dims)
    geopotential_levels = geopotential_levels.transpose("number", "isobaricInhPa", *spatial_dims)

    active_nums = surface_temp["number"].values
    member_numbers = [int(n) for n in active_nums]

    def _slice_state_to_active(state_val, fill_val=0.0):
        if isinstance(state_val, xr.DataArray) and "number" in state_val.dims:
            return state_val.reindex(number=active_nums, fill_value=fill_val)
        return state_val

    tp_prior_sub = _slice_state_to_active(ens_state.get("TPTimePrior"), fill_val=np.nan)
    if isinstance(tp_prior_sub, xr.DataArray) and np.isnan(tp_prior_sub.values).any():
        tp_prior_sub = tp_prior_sub.fillna(0.0)

    prob_ice_prior_sub = _slice_state_to_active(ens_state.get("ProbIceTimePrior", 0.0), fill_val=0.0)
    sn_tot_sub = _slice_state_to_active(ens_state.get("SN_AmountTotal", 0.0), fill_val=0.0)
    fzra_tot_sub = _slice_state_to_active(ens_state.get("FZRA_AmountTotal", 0.0), fill_val=0.0)

    res = _compute_thermo_and_ptypes_core(
        model_upper, is_rrfs, is_gefs, is_geps, is_ecmwf,
        surface_temp, surface_rh, surface_press, temperature_levels, rh_levels,
        geopotential_levels, pressure1, topo, Wind, SLP, TP1, PrateInHr_raw,
        FCST_period, 0, 0, 0,
        tp_prior_sub,
        sn_tot_sub,
        fzra_tot_sub,
        prob_ice_prior_sub,
    )
    if res is None:
        return None

    def _merge_state_back(prev_state, new_sub):
        if isinstance(prev_state, xr.DataArray) and "number" in prev_state.dims:
            union_nums = np.union1d(prev_state["number"].values, active_nums)
            out = prev_state.reindex(number=union_nums, fill_value=0.0).copy()
            out.loc[dict(number=active_nums)] = new_sub
            return out
        return new_sub

    ens_state["TPTimePrior"] = _merge_state_back(ens_state.get("TPTimePrior"), res["TP1"])
    ens_state["ProbIceTimePrior"] = _merge_state_back(ens_state.get("ProbIceTimePrior"), res["ProbIcePresent"])
    ens_state["SN_AmountTotal"] = _merge_state_back(ens_state.get("SN_AmountTotal"), res["SN_AmountTotal"])
    ens_state["FZRA_AmountTotal"] = _merge_state_back(ens_state.get("FZRA_AmountTotal"), res["FZRA_AmountTotal"])

    fields_3d = res["fields"]
    member_fields_list = []
    for idx in range(len(member_numbers)):
        mem_dict = {
            k: (v.isel(number=idx) if (hasattr(v, "dims") and "number" in v.dims) else v)
            for k, v in fields_3d.items()
        }
        member_fields_list.append(mem_dict)

    return member_numbers, member_fields_list


def compute_ensemble_statistics_fields(member_fields_list, percentiles=(25, 50, 75), prefix="RRFS_ENS", label_name="RRFS"):
    """Computes Ensemble Mean (with modal P-type consensus gated by >= 10% mean Pot) and Percentile fields."""
    ref = member_fields_list[0]
    n_mem = len(member_fields_list)

    def _mean_da(key):
        stacked = np.stack([np.nan_to_num(m[key].values) for m in member_fields_list], axis=0)
        return xr.DataArray(np.nanmean(stacked, axis=0), coords=ref[key].coords, dims=ref[key].dims)

    def _percentiles_da(key, pcts):
        stacked = np.stack([np.nan_to_num(m[key].values) for m in member_fields_list], axis=0)
        q_vals = np.nanpercentile(stacked, pcts, axis=0)
        return {
            p: xr.DataArray(q_vals[idx], coords=ref[key].coords, dims=ref[key].dims)
            for idx, p in enumerate(pcts)
        }

    mean_ProbSN = _mean_da("ProbSN")
    mean_ProbRA = _mean_da("ProbRA")
    mean_ProbFZRA = _mean_da("ProbFZRA")
    mean_ProbPL = _mean_da("ProbPL")
    mean_ProbIce = _mean_da("ProbIcePresent")
    mean_TPTimeNOW = _mean_da("TPTimeNOW")
    mean_PrateInHr = _mean_da("PrateInHr")
    mean_tw_SFC = _mean_da("tw_SFC")
    mean_SLP = _mean_da("SLP")

    ens_modal_ptype_masks = compute_modal_ptype_layers(member_fields_list)
    mean_gates = _build_ptype_category_gates(
        mean_ProbSN, mean_ProbRA, mean_ProbFZRA, mean_ProbPL, min_pot=MIN_POT_PLOT_THRESHOLD
    )
    for key, gate_mask in mean_gates.items():
        ens_modal_ptype_masks[key] = xr.where(gate_mask, ens_modal_ptype_masks[key], 0.0)

    outputs = {
        f"{prefix}_MEAN": {
            "totalEnergyFull": _mean_da("totalEnergyFull"),
            "totalEnergyAloft": _mean_da("totalEnergyAloft"),
            "totalNegativeEnergy": _mean_da("totalNegativeEnergy"),
            "ProbIcePresent": mean_ProbIce,
            "ProbRA": mean_ProbRA,
            "ProbFZRA": mean_ProbFZRA,
            "ProbSN": mean_ProbSN,
            "ProbPL": mean_ProbPL,
            "TPTimeNOW": mean_TPTimeNOW,
            "PrateInHr": mean_PrateInHr,
            "RA_amounts": _mean_da("RA_amounts"),
            "SN_amounts": _mean_da("SN_amounts"),
            "SN_AmountTotal": _mean_da("SN_AmountTotal"),
            "PL_amounts": _mean_da("PL_amounts"),
            "FZRA_amounts": _mean_da("FZRA_amounts"),
            "FZRA_AmountTotal": _mean_da("FZRA_AmountTotal"),
            "tw_SFC": mean_tw_SFC,
            "SLP": mean_SLP,
            "longitude": ref["longitude"],
            "latitude": ref["latitude"],
            "title_label": f"{label_name} Ensemble Mean ({n_mem} Members)",
            **ens_modal_ptype_masks,
        }
    }

    pct_keys = (
        "ProbSN",
        "ProbPL",
        "ProbFZRA",
        "ProbRA",
        "PrateInHr",
        "SLP",
        "SN_amounts",
        "SN_AmountTotal",
        "FZRA_amounts",
        "FZRA_AmountTotal",
        "PL_amounts",
        "RA_amounts",
        "ProbIcePresent",
        "totalEnergyFull",
        "totalEnergyAloft",
        "totalNegativeEnergy",
    )
    pct_grids = {k: _percentiles_da(k, percentiles) for k in pct_keys}

    for p in percentiles:
        model_tag = f"{prefix}_P{int(p):02d}"
        pct_rate_gate = xr.where(pct_grids["PrateInHr"][p] >= MIN_PRATE_IN_HR, pct_grids["PrateInHr"][p], 0.0)
        pct_ptype_masks = compute_dominant_ptype_layers(
            pct_grids["ProbSN"][p],
            pct_grids["ProbRA"][p],
            pct_grids["ProbFZRA"][p],
            pct_grids["ProbPL"][p],
            pct_rate_gate,
        )
        outputs[model_tag] = {
            "totalEnergyFull": pct_grids["totalEnergyFull"][p],
            "totalEnergyAloft": pct_grids["totalEnergyAloft"][p],
            "totalNegativeEnergy": pct_grids["totalNegativeEnergy"][p],
            "ProbIcePresent": pct_grids["ProbIcePresent"][p],
            "ProbRA": pct_grids["ProbRA"][p],
            "ProbFZRA": pct_grids["ProbFZRA"][p],
            "ProbSN": pct_grids["ProbSN"][p],
            "ProbPL": pct_grids["ProbPL"][p],
            "TPTimeNOW": mean_TPTimeNOW,
            "PrateInHr": pct_grids["PrateInHr"][p],
            "RA_amounts": pct_grids["RA_amounts"][p],
            "SN_amounts": pct_grids["SN_amounts"][p],
            "SN_AmountTotal": pct_grids["SN_AmountTotal"][p],
            "PL_amounts": pct_grids["PL_amounts"][p],
            "FZRA_amounts": pct_grids["FZRA_amounts"][p],
            "FZRA_AmountTotal": pct_grids["FZRA_AmountTotal"][p],
            "tw_SFC": mean_tw_SFC,
            "SLP": pct_grids["SLP"][p],
            "longitude": ref["longitude"],
            "latitude": ref["latitude"],
            "title_label": f"{label_name} Ensemble {int(p)}th Percentile ({n_mem} Members)",
            **pct_ptype_masks,
        }

    return outputs


def Looping_Model_Times(Model, Modelb, ds, date_for_filename, FCST_period, Multiplier3, Multiplier6, Multiplier12, TPTimePrior, SN_AmountTotal, FZRA_AmountTotal, ProbIceTimePrior):
    """Single-model wrapper preserving compatibility with non-ensemble models."""
    t0 = time.perf_counter()
    res = compute_member_step(
        Model, ds, FCST_period, Multiplier3, Multiplier6, Multiplier12,
        TPTimePrior, SN_AmountTotal, FZRA_AmountTotal, ProbIceTimePrior
    )
    ds.close()
    if res is None:
        sys.exit(1)
    t1 = time.perf_counter()
    print(f" [{Model} F{FCST_period:03d}] Physics: {t1 - t0:.2f}s")
    render_10panel_figure(Model, Modelb, res["fields"], date_for_filename, FCST_period, also_render_4panel=True)
    return Multiplier3, Multiplier6, Multiplier12, res["TP1"], res["SN_AmountTotal"], res["FZRA_AmountTotal"], res["ProbIcePresent"]


def process_standard_model(fcst_period, model_run_date, date_for_filename, model_a):
    """Thread-safe network download for NAM, NAM_NEST, GFS, and RAP."""
    surface_vars = [":RH:2 m", ":TMP:2 m", ":PRES:surface", ":HGT:surface", ":UGRD:10 m", ":VGRD:10 m"]
    model_upper = model_a.upper()

    if model_upper == "RAP":
        surface_vars.append(":MSLMA:mean sea level")
        if fcst_period > 0:
            surface_vars.extend([":APCP:surface:0-", ":PRATE:surface"])
    elif model_upper == "GFS":
        surface_vars.append(":MSLET:mean sea level")
        if fcst_period > 0:
            bucket_start = ((fcst_period - 1) // 6) * 6
            surface_vars.extend([f":APCP:surface:{bucket_start}-{fcst_period} hour acc", ":PRATE:surface"])
    else:
        surface_vars.append(":MSLET:mean sea level")
        if fcst_period > 0:
            surface_vars.extend([":APCP:surface", ":PRATE:surface"])

    if model_upper == "NAM":
        model_b, x, product = "NAM", 25, "awphys"
    elif model_upper == "NAM_NEST":
        model_b, x, product = "NAM", 25, "conusnest.hiresf"
    elif model_upper == "GFS":
        model_b, x, product = "GFS", 50, "pgrb2.0p25"
    elif model_upper == "RAP":
        model_b, x, product = "RAP", 25, "awp130pgrb"

    save_dir = str(WORK_TMP_DIR / model_a)
    os.makedirs(save_dir, exist_ok=True)

    H = Herbie(model_run_date, model=model_b, product=product, fxx=fcst_period, priority=["aws"], save_dir=save_dir)
    if H.grib is None:
        print(f"{model_upper} hour {fcst_period} not yet available on AWS.")
        return None, model_b

    pressure_levels = []
    for level in range(800, 1001, 25):
        pressure_levels += [f":TMP:{level} mb:", f":HGT:{level} mb:", f":RH:{level} mb:"]
    for level in range(400, 800, x):
        pressure_levels += [f":TMP:{level} mb:", f":HGT:{level} mb:", f":RH:{level} mb:"]

    search_string = "|".join(surface_vars + pressure_levels)
    try:
        local_subset = H.download(search=search_string, overwrite=True, verbose=False)
        return (H, str(local_subset)), model_b
    except Exception as e:
        print(f"Error downloading {model_a} hour {fcst_period}: {e}")
        _cleanup_herbie_files([H])
        return None, model_b


def process_gefs_model(fcst_period, model_run_date, model_a="GEFS_MEM00"):
    """Thread-safe network download for GEFS 0.5-deg members combining atmos.5 (pgrb2ap5) + atmos.5b (pgrb2bp5)."""
    model_upper = model_a.upper()
    _, gefs_member = _parse_gefs_member(model_upper)
    if model_upper == "GEFS_MEAN":
        gefs_member = "mean"

    surface_vars = [
        ":RH:2 m above ground:", ":TMP:2 m above ground:",
        ":PRMSL:mean sea level:", ":PRES:surface:", ":HGT:surface:",
        ":UGRD:10 m above ground:", ":VGRD:10 m above ground:"
    ]
    if fcst_period > 0:
        bucket_start = ((fcst_period - 1) // 6) * 6
        surface_vars.extend([f":APCP:surface:{bucket_start}-{fcst_period} hour acc", ":PRATE:surface:"])

    # pgrb2ap5 (atmos.5) holds 1000, 925, 850, 700, 500, 400 mb; pgrb2bp5 (atmos.5b) holds the 50 mb intermediate levels
    levels_a = (1000, 925, 850, 700, 500, 400)
    levels_b = (950, 900, 800, 750, 650, 600, 550, 450)

    search_a = "|".join(surface_vars + [f":{v}:{lvl} mb:" for lvl in levels_a for v in ("TMP", "HGT", "RH")])
    search_b = "|".join([f":{v}:{lvl} mb:" for lvl in levels_b for v in ("TMP", "HGT", "RH")])

    save_dir = str(WORK_TMP_DIR / model_upper)
    os.makedirs(save_dir, exist_ok=True)

    def _fetch_gefs_prod(prod, search_str):
        h_obj = Herbie(
            model_run_date,
            model="gefs",
            product=prod,
            member=gefs_member,
            fxx=fcst_period,
            priority=["aws", "nomads"],
            save_dir=save_dir,
        )
        if h_obj.grib is None:
            return h_obj, None
        sub_path = h_obj.download(search=search_str, overwrite=True, verbose=False)
        return h_obj, str(sub_path)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(_fetch_gefs_prod, "atmos.5", search_a)
            fut_b = pool.submit(_fetch_gefs_prod, "atmos.5b", search_b) if gefs_member != "mean" else None
            H_a, local_a = fut_a.result()
            H_b, local_b = fut_b.result() if fut_b is not None else (None, None)
    except Exception as e:
        print(f"Error downloading {model_upper} hour {fcst_period}: {e}")
        return None, "gefs"

    if local_a is None:
        print(f"{model_upper} hour {fcst_period} not yet available on AWS.")
        _cleanup_herbie_files([H_a, H_b])
        return None, "gefs"

    return ("GEFS", H_a, local_a, H_b, local_b), "gefs"


def _decode_standard_herbie(download_payload, model_upper):
    """Decodes pre-subsetted local GRIB2 file(s) on the main thread (eccodes-safe)."""
    if len(download_payload) == 5 and download_payload[0] == "GEFS":
        _, H_a, local_a, H_b, local_b = download_payload
        herbie_list = [H_a, H_b]
        file_list = [f for f in (local_a, local_b) if f and os.path.exists(f)]
    else:
        H, local_subset = download_payload
        herbie_list = [H]
        file_list = [local_subset] if local_subset and os.path.exists(local_subset) else []

    min_lat, max_lat, min_lon, max_lon = 35.0, 46.0, 264.0, 277.0
    ds_list = []
    try:
        for f_path in file_list:
            ds_list.extend(cfgrib.open_datasets(f_path, backend_kwargs={"indexpath": ""}))

        merged_vars = {}
        ref_coords = {}
        upper_air_buckets = {}

        for ds in ds_list:
            if 'isobaricInhPa' in ds.dims:
                ds = ds.sel(isobaricInhPa=ds.isobaricInhPa != 2)
            elif 'isobaricInhPa' in ds.coords and float(ds.isobaricInhPa.values) == 2.0:
                continue

            ds_sub = _fast_subset_2d(ds, model_upper, min_lat, max_lat, min_lon, max_lon, stride=1)

            if 'latitude' not in ref_coords and 'latitude' in ds_sub.coords:
                ref_coords['latitude'] = ds_sub.coords['latitude']
            if 'longitude' not in ref_coords and 'longitude' in ds_sub.coords:
                ref_coords['longitude'] = ds_sub.coords['longitude']

            for var_name, da in ds_sub.data_vars.items():
                drop_c = [c for c in da.coords if c not in da.dims]
                da_clean = da.drop_vars(drop_c)
                if 'isobaricInhPa' in da_clean.dims:
                    upper_air_buckets.setdefault(var_name, []).append(da_clean)
                else:
                    merged_vars[var_name] = da_clean

        for var_name, da_list in upper_air_buckets.items():
            combined = xr.concat(da_list, dim='isobaricInhPa').sortby('isobaricInhPa', ascending=False)
            _, unique_idx = np.unique(combined['isobaricInhPa'].values, return_index=True)
            merged_vars[var_name] = combined.isel(isobaricInhPa=unique_idx)

        if model_upper.startswith("GEFS"):
            if "orog" in merged_vars:
                with _CACHE_LOCK:
                    if _GEFS_CACHE["orog"] is None:
                        _GEFS_CACHE["orog"] = merged_vars["orog"].load()
            else:
                with _CACHE_LOCK:
                    cached_orog = _GEFS_CACHE["orog"]
                if cached_orog is not None:
                    merged_vars["orog"] = cached_orog

        ds_final = xr.Dataset(merged_vars, coords=ref_coords)
        if 'isobaricInhPa' in ds_final.dims:
            ds_final = ds_final.sortby('isobaricInhPa', ascending=False)
        return ds_final.load()
    except Exception as e:
        print(f"Error decoding {model_upper} dataset: {e}")
        return None
    finally:
        for ds in ds_list:
            try:
                ds.close()
            except Exception:
                pass
        for f_p in file_list:
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass
        _cleanup_herbie_files(herbie_list)


def process_hrrr_model(fcst_period, model_run_date, date_for_filename):
    """Thread-safe network download of subsetted HRRR prs GRIB2 file."""
    surface_vars = [
        ":RH:2 m above ground:", ":TMP:2 m above ground:",
        ":MSLMA:mean sea level:", ":PRES:surface:", ":HGT:surface:",
        ":UGRD:10 m above ground:", ":VGRD:10 m above ground:"
    ]
    if fcst_period > 0:
        surface_vars.extend([":APCP:surface:0-", ":PRATE:surface:"])

    pressure_levels = []
    for level in range(400, 1001, 25):
        pressure_levels.extend([f":TMP:{level} mb:", f":HGT:{level} mb:", f":RH:{level} mb:"])

    search_string = "|".join(surface_vars + pressure_levels)
    save_dir = str(WORK_TMP_DIR / "HRRR")
    os.makedirs(save_dir, exist_ok=True)

    H = Herbie(model_run_date, model="hrrr", product="prs", fxx=fcst_period, priority=["aws"], save_dir=save_dir)
    if H.grib is None:
        print(f"HRRR hour {fcst_period} not yet available on AWS.")
        return None

    try:
        local_file = H.download(search=search_string, overwrite=True, verbose=False)
        return ("HRRR", H, str(local_file))
    except Exception as e:
        print(f"Error downloading HRRR hour {fcst_period}: {e}")
        _cleanup_herbie_files([H])
        return None


def _decode_hrrr_herbie(download_payload):
    """Decodes subsetted HRRR prs GRIB2 file on the main thread (eccodes-safe)."""
    _, H, prs_path = download_payload
    min_lat, max_lat, min_lon, max_lon = 35.0, 45.0, 264.0, 277.0
    ds_list = []
    try:
        ds_list = cfgrib.open_datasets(prs_path, backend_kwargs={"indexpath": ""})

        merged_vars = {}
        ref_coords = {}

        for ds in ds_list:
            if 'isobaricInhPa' in ds.dims:
                ds = ds.sel(isobaricInhPa=ds.isobaricInhPa != 2)
            elif 'isobaricInhPa' in ds.coords and float(ds.isobaricInhPa.values) == 2.0:
                continue

            ds_sub = _fast_subset_2d(ds, "HRRR", min_lat, max_lat, min_lon, max_lon, stride=1)

            if 'latitude' not in ref_coords and 'latitude' in ds_sub.coords:
                ref_coords['latitude'] = ds_sub.coords['latitude']
            if 'longitude' not in ref_coords and 'longitude' in ds_sub.coords:
                ref_coords['longitude'] = ds_sub.coords['longitude']
            if 'isobaricInhPa' in ds_sub.dims and 'isobaricInhPa' not in ref_coords:
                ref_coords['isobaricInhPa'] = ds_sub.coords['isobaricInhPa']

            for var_name, da in ds_sub.data_vars.items():
                drop_c = [c for c in da.coords if c not in da.dims]
                merged_vars[var_name] = da.drop_vars(drop_c)

        ds_final = xr.Dataset(merged_vars, coords=ref_coords)
        if 'isobaricInhPa' in ds_final.dims:
            ds_final = ds_final.sortby('isobaricInhPa', ascending=False)
        return ds_final.load()
    except Exception as e:
        print(f"Error decoding HRRR dataset: {e}")
        return None
    finally:
        for ds in ds_list:
            try:
                ds.close()
            except Exception:
                pass
        if prs_path and os.path.exists(prs_path):
            try:
                os.remove(prs_path)
            except OSError:
                pass
        _cleanup_herbie_files([H])


def process_rrfs_model(fcst_period, model_run_date, date_for_filename, model_a="RRFS"):
    """Thread-safe network download of subsetted RRFS (deterministic or ensemble member) GRIB2 files."""
    model_upper = model_a.upper()
    _, rrfs_member = _parse_rrfs_member(model_upper)

    pressure_levels = [f":{v}:{lvl} mb:" for lvl in range(400, 1001, 25) for v in ("TMP", "HGT", "RH")]
    prs_search = "|".join(pressure_levels)

    sfc_vars = [
        ":RH:2 m above ground:", ":TMP:2 m above ground:",
        ":MSLET:mean sea level:", ":PRES:surface:", ":HGT:surface:",
        ":UGRD:10 m above ground:", ":VGRD:10 m above ground:"
    ]
    if fcst_period > 0:
        sfc_vars.extend([f":APCP:surface:{fcst_period - 1}-{fcst_period} hour acc", ":PRATE:surface:"])
    sfc_search = "|".join(sfc_vars)

    save_dir = str(WORK_TMP_DIR / model_upper)
    os.makedirs(save_dir, exist_ok=True)

    prs_prod = "prslevnomads" if rrfs_member is not None else "prslev"
    sfc_prod = "2dfldnomads" if rrfs_member is not None else "2dfld"

    def _download_rrfs_prod(prod, search_str):
        herbie_kwargs = {
            "model": "rrfs",
            "product": prod,
            "domain": "conus",
            "fxx": fcst_period,
            "priority": ["aws"],
            "save_dir": save_dir,
        }
        if rrfs_member is not None:
            herbie_kwargs["member"] = rrfs_member

        h_obj = Herbie(model_run_date, **herbie_kwargs)
        if h_obj.grib is None:
            return h_obj, None
        local_file = h_obj.download(search=search_str, overwrite=True, verbose=False)
        return h_obj, str(local_file)

    try:
        with ThreadPoolExecutor(max_workers=2) as prod_pool:
            fut_prs = prod_pool.submit(_download_rrfs_prod, prs_prod, prs_search)
            fut_sfc = prod_pool.submit(_download_rrfs_prod, sfc_prod, sfc_search)
            H_prs, prs_path = fut_prs.result()
            H_sfc, sfc_path = fut_sfc.result()
    except Exception as e:
        print(f"Error downloading {model_upper} hour {fcst_period}: {e}")
        return None

    if prs_path is None or sfc_path is None:
        print(f"{model_upper} hour {fcst_period} not yet available on AWS.")
        _cleanup_herbie_files([H_prs, H_sfc])
        return None

    return ("RRFS", H_prs, prs_path, H_sfc, sfc_path)


def _decode_rrfs_herbie(download_payload, stride=3):
    """Decodes subsetted RRFS GRIB2 files on the main thread (eccodes-safe)."""
    _, H_prs, prs_path, H_sfc, sfc_path = download_payload
    min_lat, max_lat, min_lon, max_lon = 37.0, 45.0, 267.0, 275.0
    ds_list = []
    try:
        ds_list.extend(cfgrib.open_datasets(prs_path, backend_kwargs={"indexpath": ""}))
        ds_list.extend(cfgrib.open_datasets(sfc_path, backend_kwargs={"indexpath": ""}))

        merged_vars = {}
        ref_coords = {}

        for ds in ds_list:
            if 'isobaricInhPa' in ds.dims:
                ds = ds.sel(isobaricInhPa=ds.isobaricInhPa != 2)
            elif 'isobaricInhPa' in ds.coords and float(ds.isobaricInhPa.values) == 2.0:
                continue

            ds_sub = _fast_subset_2d(ds, "RRFS", min_lat, max_lat, min_lon, max_lon, stride=stride)

            if 'latitude' not in ref_coords and 'latitude' in ds_sub.coords:
                ref_coords['latitude'] = ds_sub.coords['latitude']
            if 'longitude' not in ref_coords and 'longitude' in ds_sub.coords:
                ref_coords['longitude'] = ds_sub.coords['longitude']
            if 'isobaricInhPa' in ds_sub.dims and 'isobaricInhPa' not in ref_coords:
                ref_coords['isobaricInhPa'] = ds_sub.coords['isobaricInhPa']

            for var_name, da in ds_sub.data_vars.items():
                drop_c = [c for c in da.coords if c not in da.dims]
                merged_vars[var_name] = da.drop_vars(drop_c)

        ds_final = xr.Dataset(merged_vars, coords=ref_coords)
        if 'isobaricInhPa' in ds_final.dims:
            ds_final = ds_final.sortby('isobaricInhPa', ascending=False)
        return ds_final.load()
    except Exception as e:
        print(f"Error decoding RRFS dataset: {e}")
        return None
    finally:
        for ds in ds_list:
            try:
                ds.close()
            except Exception:
                pass
        for f_p in (prs_path, sfc_path):
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass
        _cleanup_herbie_files([H_prs, H_sfc])


def process_ecmwf_model(fcst_period, model_run_date, date_for_filename, resolution="0p25"):
    """Thread-safe, multi-mirror retry downloader for ECMWF IFS Open Data (0.25 deg)."""
    ecmwf_levels = (1000, 925, 850, 700, 600, 500, 400)
    levels_str = "|".join([str(lvl) for lvl in ecmwf_levels])

    sfc_vars = "2t|2d|msl|sp|z|10u|10v" if fcst_period == 0 else "2t|2d|msl|tp|tprate|sp|z|10u|10v"
    sfc_search = f":({sfc_vars}):sfc:"
    prs_search = f":(t|gh|r):({levels_str}):pl:"
    combined_search = f"{sfc_search}|{prs_search}"

    save_dir = str(WORK_TMP_DIR / "ECMWF_HRES" / f"f{fcst_period:03d}")
    os.makedirs(save_dir, exist_ok=True)

    mirror_order = ["aws", "google", "ecmwf"]
    H = None
    local_subset = None

    for attempt in range(4):
        src = mirror_order[attempt % len(mirror_order)]
        try:
            H = Herbie(model_run_date, model="ifs", product="oper", resolution=resolution, fxx=fcst_period, priority=[src], save_dir=save_dir)
            if H.grib is None:
                continue
            local_subset = H.download(search=combined_search, overwrite=True, verbose=False)
            break
        except Exception as e:
            if attempt < 3:
                wait_sec = 2 ** (attempt + 1)
                print(f"ECMWF hour {fcst_period} retry {attempt + 1}/3 on next mirror after {wait_sec}s ({e})")
                time.sleep(wait_sec)
            else:
                print(f"Error downloading ECMWF hour {fcst_period}: {e}")
                _cleanup_herbie_files([H])
                return None

    if local_subset is None:
        print(f"ECMWF hour {fcst_period} not yet available on any mirror.")
        return None

    H_z = None
    local_z = None
    with _CACHE_LOCK:
        need_z = (fcst_period > 0 and _ECMWF_CACHE["z"] is None)
    if need_z:
        for attempt in range(3):
            src = mirror_order[attempt % len(mirror_order)]
            try:
                H_z = Herbie(model_run_date, model="ifs", product="oper", resolution=resolution, fxx=0, priority=[src], save_dir=save_dir)
                if H_z.grib is not None:
                    local_z = H_z.download(search=":z:sfc:", overwrite=True, verbose=False)
                    break
            except Exception:
                time.sleep(2 ** (attempt + 1))

    return ("ECMWF", H, str(local_subset), H_z, str(local_z) if local_z else None)


def _decode_ecmwf_herbie(download_payload):
    """Decodes pre-downloaded ECMWF subset file(s) on the main thread (eccodes-safe)."""
    _, H, local_subset, H_z, local_z = download_payload
    min_lat, max_lat, min_lon, max_lon = 35.0, 46.0, -95.0, -84.0
    ecmwf_levels = (1000, 925, 850, 700, 600, 500, 400)

    ds_list = []
    try:
        ds_list.extend(cfgrib.open_datasets(local_subset, backend_kwargs={"indexpath": ""}))
        if local_z and os.path.exists(local_z):
            ds_list.extend(cfgrib.open_datasets(local_z, backend_kwargs={"indexpath": ""}))

        merged_vars = {}
        ref_coords = {}

        for ds in ds_list:
            if float(ds.longitude.max()) > 180:
                ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby('longitude')

            lat_slice = slice(max_lat, min_lat) if float(ds.latitude.values.item(0)) > float(ds.latitude.values.item(-1)) else slice(min_lat, max_lat)
            ds_sub = ds.sel(latitude=lat_slice, longitude=slice(min_lon, max_lon))

            if 'isobaricInhPa' in ds_sub.dims:
                ds_sub = ds_sub.sel(isobaricInhPa=ds_sub.isobaricInhPa.isin(ecmwf_levels))

            if 'latitude' not in ref_coords and 'latitude' in ds_sub.coords:
                ref_coords['latitude'] = ds_sub.coords['latitude']
            if 'longitude' not in ref_coords and 'longitude' in ds_sub.coords:
                ref_coords['longitude'] = ds_sub.coords['longitude']
            if 'isobaricInhPa' in ds_sub.dims and 'isobaricInhPa' not in ref_coords:
                ref_coords['isobaricInhPa'] = ds_sub.coords['isobaricInhPa']

            if "z" in ds_sub.data_vars:
                with _CACHE_LOCK:
                    if _ECMWF_CACHE["z"] is None:
                        drop_z = [c for c in ds_sub["z"].coords if c not in ds_sub["z"].dims]
                        _ECMWF_CACHE["z"] = ds_sub["z"].drop_vars(drop_z).load()

            for var_name, da in ds_sub.data_vars.items():
                drop_c = [c for c in da.coords if c not in da.dims]
                merged_vars[var_name] = da.drop_vars(drop_c)

        with _CACHE_LOCK:
            cached_z = _ECMWF_CACHE["z"]
        if cached_z is not None and "z" not in merged_vars:
            merged_vars["z"] = cached_z

        ds_final = xr.Dataset(merged_vars, coords=ref_coords)
        if 'isobaricInhPa' in ds_final.dims:
            ds_final = ds_final.sortby('isobaricInhPa', ascending=False)
        return ds_final.load()
    except Exception as e:
        print(f"Error decoding ECMWF dataset: {e}")
        return None
    finally:
        for ds in ds_list:
            try:
                ds.close()
            except Exception:
                pass
        for f_p in (local_subset, local_z):
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass
        _cleanup_herbie_files([H, H_z])


def process_ecmwf_ens_model(fcst_period, model_run_date, resolution="0p25"):
    """
    Thread-safe, multi-mirror downloader for all 51 ECMWF IFS Ensemble members:
    - Control forecast (number=0) from product='oper' (since IFS Cycle 50r1 merged control into stream=oper)
    - 50 perturbed members (number=1..50) from product='enfo'
    """
    ecmwf_levels = (1000, 925, 850, 700, 600, 500, 400)
    levels_str = "|".join([str(lvl) for lvl in ecmwf_levels])

    sfc_vars = "2t|2d|msl|sp|10u|10v" if fcst_period == 0 else "2t|2d|msl|tp|tprate|sp|10u|10v"
    combined_search = f":({sfc_vars}):sfc:|:(t|gh|r):({levels_str}):pl:"
    ctrl_sfc_vars = "2t|2d|msl|sp|z|10u|10v" if fcst_period == 0 else "2t|2d|msl|tp|tprate|sp|z|10u|10v"
    ctrl_search = f":({ctrl_sfc_vars}):sfc:|:(t|gh|r):({levels_str}):pl:"

    save_dir = str(WORK_TMP_DIR / "ECMWF_ENS" / f"f{fcst_period:03d}")
    os.makedirs(save_dir, exist_ok=True)
    mirror_order = ["aws", "google", "ecmwf"]

    def _fetch_product(prod, search_str):
        h_obj = None
        sub_path = None
        for attempt in range(4):
            src = mirror_order[attempt % len(mirror_order)]
            try:
                h_obj = Herbie(
                    model_run_date, model="ifs", product=prod,
                    resolution=resolution, fxx=fcst_period, priority=[src], save_dir=save_dir
                )
                if h_obj.grib is None:
                    continue
                sub_path = h_obj.download(search=search_str, overwrite=True, verbose=False)
                break
            except Exception as e:
                if attempt < 3:
                    wait_sec = 2 ** (attempt + 1)
                    print(f"ECMWF ({prod}) hour {fcst_period} retry {attempt + 1}/3 after {wait_sec}s ({e})")
                    time.sleep(wait_sec)
                else:
                    print(f"Warning: Error downloading ECMWF ({prod}) hour {fcst_period}: {e}")
                    _cleanup_herbie_files([h_obj])
                    return None, None
        return h_obj, str(sub_path) if sub_path else None

    with ThreadPoolExecutor(max_workers=2) as prod_pool:
        fut_enfo = prod_pool.submit(_fetch_product, "enfo", combined_search)
        fut_ctrl = prod_pool.submit(_fetch_product, "oper", ctrl_search)
        H_enfo, local_enfo = fut_enfo.result()
        H_ctrl, local_ctrl = fut_ctrl.result()

    if local_enfo is None:
        print(f"ECMWF_ENS hour {fcst_period} not yet available on any mirror.")
        _cleanup_herbie_files([H_ctrl])
        return None

    H_z = None
    local_z = None
    with _CACHE_LOCK:
        need_z = (_ECMWF_CACHE["z"] is None and local_ctrl is None)
    if need_z:
        for run_dt_cand in (model_run_date, model_run_date - pd.Timedelta(hours=12)):
            for src in mirror_order:
                try:
                    H_z = Herbie(
                        run_dt_cand, model="ifs", product="oper",
                        resolution=resolution, fxx=0, priority=[src], save_dir=save_dir
                    )
                    if H_z.grib is not None:
                        local_z = H_z.download(search=":z:sfc:", overwrite=True, verbose=False)
                        if local_z and os.path.exists(local_z):
                            break
                except Exception:
                    continue
            if local_z and os.path.exists(local_z):
                break

    return ("ECMWF_ENS", H_enfo, local_enfo, H_ctrl, local_ctrl, H_z, str(local_z) if local_z else None)


def _decode_ecmwf_ens_herbie(download_payload):
    """Decodes all 51 ECMWF ENS members (number=0 control from oper, 1..50 perturbed from enfo) on the main thread."""
    _, H_enfo, local_enfo, H_ctrl, local_ctrl, H_z, local_z = download_payload
    min_lat, max_lat, min_lon, max_lon = 35.0, 46.0, -95.0, -84.0
    ecmwf_levels = (1000, 925, 850, 700, 600, 500, 400)

    ds_list = []
    try:
        if local_z and os.path.exists(local_z):
            ds_list.extend(cfgrib.open_datasets(local_z, backend_kwargs={"indexpath": ""}))
        if local_ctrl and os.path.exists(local_ctrl):
            ds_list.extend(cfgrib.open_datasets(local_ctrl, backend_kwargs={"indexpath": ""}))
        ds_list.extend(cfgrib.open_datasets(local_enfo, backend_kwargs={"indexpath": ""}))

        var_buckets = {}
        ref_coords = {}

        for ds in ds_list:
            if float(ds.longitude.max()) > 180:
                ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")

            lat_slice = (
                slice(max_lat, min_lat)
                if float(ds.latitude.values.item(0)) > float(ds.latitude.values.item(-1))
                else slice(min_lat, max_lat)
            )
            ds_sub = ds.sel(latitude=lat_slice, longitude=slice(min_lon, max_lon))

            if "isobaricInhPa" in ds_sub.dims:
                ds_sub = ds_sub.sel(isobaricInhPa=ds_sub.isobaricInhPa.isin(ecmwf_levels))

            if "latitude" not in ref_coords and "latitude" in ds_sub.coords:
                ref_coords["latitude"] = ds_sub.coords["latitude"]
            if "longitude" not in ref_coords and "longitude" in ds_sub.coords:
                ref_coords["longitude"] = ds_sub.coords["longitude"]
            if "isobaricInhPa" in ds_sub.dims and "isobaricInhPa" not in ref_coords:
                ref_coords["isobaricInhPa"] = ds_sub.coords["isobaricInhPa"]

            topo_key = "z" if "z" in ds_sub.data_vars else ("orog" if "orog" in ds_sub.data_vars else None)
            if topo_key is not None:
                with _CACHE_LOCK:
                    if _ECMWF_CACHE["z"] is None:
                        z_da = ds_sub[topo_key].isel(number=0) if "number" in ds_sub[topo_key].dims else ds_sub[topo_key]
                        if topo_key == "orog":
                            z_da = z_da * 9.80665
                        drop_z = [c for c in z_da.coords if c not in z_da.dims]
                        _ECMWF_CACHE["z"] = z_da.drop_vars(drop_z).load()
                if list(ds_sub.data_vars) == [topo_key]:
                    continue

            for var_name, da in ds_sub.data_vars.items():
                if var_name in ("z", "orog"):
                    continue
                da = _ensure_number_dim(da, default_mem=0)
                drop_c = [c for c in da.coords if c not in da.dims]
                var_buckets.setdefault(var_name, []).append(da.drop_vars(drop_c))

        merged_vars = {}
        for var_name, da_list in var_buckets.items():
            combined = xr.concat(da_list, dim="number").sortby("number")
            _, unique_idx = np.unique(combined["number"].values, return_index=True)
            merged_vars[var_name] = combined.isel(number=unique_idx)

        with _CACHE_LOCK:
            cached_z = _ECMWF_CACHE["z"]
        if cached_z is not None:
            merged_vars["z"] = cached_z
        else:
            print("Warning: Surface geopotential ('z') unavailable; defaulting topo to 0m.")
            merged_vars["z"] = xr.zeros_like(merged_vars["sp"].isel(number=0))

        ds_final = xr.Dataset(merged_vars, coords=ref_coords)
        if "isobaricInhPa" in ds_final.dims:
            ds_final = ds_final.sortby("isobaricInhPa", ascending=False)
        return ds_final.load()
    except Exception as e:
        print(f"Error decoding ECMWF_ENS dataset: {e}")
        return None
    finally:
        for ds in ds_list:
            try:
                ds.close()
            except Exception:
                pass
        for f_p in (local_enfo, local_ctrl, local_z):
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass
        _cleanup_herbie_files([H_enfo, H_ctrl, H_z])


def _get_msc_dir_html(step_dir_url):
    """Fetches and caches MSC Datamart directory HTML listings with retries."""
    with _CACHE_LOCK:
        if step_dir_url in _MSC_DIR_CACHE:
            return _MSC_DIR_CACHE[step_dir_url]
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(step_dir_url, headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=30).read().decode('utf-8', errors='ignore')
            with _CACHE_LOCK:
                _MSC_DIR_CACHE[step_dir_url] = html
            return html
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def process_gem_model(fcst_period, model_run_date, date_for_filename):
    """Parallelized, retry-verified downloader for GEM Global (GDPS) from MSC Datamart."""
    levels = (1000, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400)
    use_long = os.environ.get("ECCC_USE_LONG_NAMES", "0") == "1"

    with _CACHE_LOCK:
        need_orog = (_GEM_CACHE["orog"] is None)

    if use_long:
        requests_list = [
            ("AirTemp", "AGL-2m", fcst_period), ("RelativeHumidity", "AGL-2m", fcst_period),
            ("Pressure", "MSL", fcst_period), ("Pressure", "Sfc", fcst_period),
            ("WindU", "AGL-10m", fcst_period), ("WindV", "AGL-10m", fcst_period),
        ]
        if need_orog:
            requests_list.append(("GeopotentialHeight", "Sfc", 0))
        if fcst_period > 0:
            requests_list.append(("Precip-Accum", "Sfc", fcst_period))
        for lvl in levels:
            lvl_str = f"IsbL-{lvl:04d}"
            requests_list.extend([
                ("AirTemp", lvl_str, fcst_period),
                ("GeopotentialHeight", lvl_str, fcst_period),
                ("RelativeHumidity", lvl_str, fcst_period),
            ])
    else:
        requests_list = [
            ("TMP", "AGL-2m", fcst_period), ("RH", "AGL-2m", fcst_period),
            ("PRMSL", "MSL", fcst_period), ("PRES", "Sfc", fcst_period),
            ("UGRD", "AGL-10m", fcst_period), ("VGRD", "AGL-10m", fcst_period),
        ]
        if need_orog:
            requests_list.append(("HGT", "Sfc", 0))
        if fcst_period > 0:
            requests_list.append(("APCP", "Sfc", fcst_period))
        for lvl in levels:
            lvl_str = f"ISBL_{lvl:04d}"
            requests_list.extend([
                ("TMP", lvl_str, fcst_period),
                ("HGT", lvl_str, fcst_period),
                ("RH", lvl_str, fcst_period),
            ])

    save_dir = str(WORK_TMP_DIR / "GEM" / f"f{fcst_period:03d}")
    os.makedirs(save_dir, exist_ok=True)
    d_str, cyc = date_for_filename.split("_")
    base_url = os.environ.get("GDPS_BASE_URL", f"https://dd.weather.gc.ca/today/model_gdps/15km/{cyc}")

    dir_html_cache = {}
    for step_hr in set(r[-1] for r in requests_list):
        dir_html_cache[step_hr] = _get_msc_dir_html(f"{base_url}/{step_hr:03d}/")

    download_tasks = []
    for var_name, lvl_name, step_hr in requests_list:
        pattern = rf'href="(?:\./)?([^"]*MSC_GDPS_{re.escape(var_name)}_{re.escape(lvl_name)}_[^"]+_PT{step_hr:03d}H\.grib2)"'
        match = re.search(pattern, dir_html_cache[step_hr])
        if match:
            grib_name = os.path.basename(match.group(1))
            download_tasks.append((var_name, lvl_name, f"{base_url}/{step_hr:03d}/{grib_name}", os.path.join(save_dir, grib_name)))

    def _download_one(task):
        var_name, lvl_name, url, local_grib = task
        for attempt in range(3):
            try:
                req_file = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req_file, timeout=30) as resp:
                    expected_len = resp.headers.get("Content-Length")
                    data = resp.read()
                if expected_len is not None and len(data) < int(expected_len):
                    raise IOError(f"Incomplete download: got {len(data)} of {expected_len} bytes")
                with open(local_grib, "wb") as out_f:
                    out_f.write(data)
                return var_name, lvl_name, local_grib
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))

    downloaded_items = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in as_completed([pool.submit(_download_one, t) for t in download_tasks]):
            try:
                downloaded_items.append(fut.result())
            except Exception as dl_err:
                print(f"Warning: GEM parallel download failed: {dl_err}")

    return ("GEM", fcst_period, downloaded_items)


def _decode_gem_herbie(download_payload):
    """Main-thread decoder for GEM Global (GDPS) GRIB2 files (eccodes-safe)."""
    _, fcst_period, downloaded_items = download_payload
    min_lat, max_lat, min_lon, max_lon = 35.0, 46.0, -95.0, -84.0

    sfc_datasets, upper_air_slices = [], {"t": [], "gh": [], "r": []}
    try:
        for var_name, lvl_name, local_grib in downloaded_items:
            try:
                with xr.open_dataset(local_grib, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds_raw:
                    ds = ds_raw.load()

                if var_name in ("GeopotentialHeight", "HGT") and lvl_name == "Sfc":
                    for v in list(ds.data_vars):
                        ds = ds.rename({v: "orog"})
                elif var_name in ("Precip-Accum", "APCP"):
                    for v in list(ds.data_vars):
                        ds = ds.rename({v: "tp"})

                if float(ds.longitude.max()) > 180:
                    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby('longitude')

                lat_slice = (
                    slice(max_lat, min_lat)
                    if float(ds.latitude.values.item(0)) > float(ds.latitude.values.item(-1))
                    else slice(min_lat, max_lat)
                )
                ds_sub = ds.sel(latitude=lat_slice, longitude=slice(min_lon, max_lon))

                if var_name in ("GeopotentialHeight", "HGT") and lvl_name == "Sfc":
                    with _CACHE_LOCK:
                        if _GEM_CACHE["orog"] is None:
                            extra_coords = [c for c in ds_sub["orog"].coords if c not in ds_sub["orog"].dims]
                            _GEM_CACHE["orog"] = ds_sub["orog"].drop_vars(extra_coords)
                elif lvl_name.startswith(("IsbL-", "ISBL_")):
                    sep = "-" if "-" in lvl_name else "_"
                    lvl_val = float(lvl_name.split(sep)[-1])
                    for v_key in ("t", "gh", "r"):
                        if v_key in ds_sub.data_vars:
                            da = ds_sub[v_key]
                            if "isobaricInhPa" not in da.dims:
                                da = da.assign_coords(isobaricInhPa=lvl_val).expand_dims("isobaricInhPa")
                            extra_coords = [c for c in da.coords if c not in da.dims]
                            upper_air_slices[v_key].append(da.drop_vars(extra_coords))
                else:
                    extra_coords = [c for c in ds_sub.coords if c not in ds_sub.dims]
                    sfc_datasets.append(ds_sub.drop_vars(extra_coords))
            except Exception as parse_err:
                print(f"Warning: Could not parse GEM {var_name} ({lvl_name}): {parse_err}")

        with _CACHE_LOCK:
            cached_orog = _GEM_CACHE["orog"]
        if cached_orog is not None:
            sfc_datasets.append(cached_orog.to_dataset(name="orog"))

        upper_air_merged = [
            xr.concat(da_list, dim="isobaricInhPa").sortby("isobaricInhPa", ascending=False).to_dataset(name=v_key)
            for v_key, da_list in upper_air_slices.items() if da_list
        ]
        all_parts = sfc_datasets + upper_air_merged
        if not all_parts:
            print(f"Error: No valid GEM variables decoded for hour {fcst_period}")
            return None
        return xr.merge(all_parts, compat='override').load()
    except Exception as e:
        print(f"Error compiling GEM dataset for hour {fcst_period}: {e}")
        return None
    finally:
        for _, _, f_p in downloaded_items:
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass


def process_geps_model(fcst_period, model_run_date, date_for_filename):
    """Parallelized, retry-verified downloader for Canadian GEPS (21 members) across all 14 standard pressure levels."""
    levels = (1000, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400)

    with _CACHE_LOCK:
        need_orog = (_GEPS_CACHE["orog"] is None)

    requests_list = [
        ("TMP", "TGL_2m", fcst_period),
        ("RH", "TGL_2m", fcst_period),
        ("DEPR", "TGL_2m", fcst_period),
        ("PRMSL", "MSL_0", fcst_period),
        ("PRES", "SFC_0", fcst_period),
        ("UGRD", "TGL_10m", fcst_period),
        ("VGRD", "TGL_10m", fcst_period),
    ]
    if need_orog:
        requests_list.append(("HGT", "SFC_0", 0))
    if fcst_period > 0:
        requests_list.append(("APCP", "SFC_0", fcst_period))

    for lvl in levels:
        lvl_regex = f"ISBL_0?{lvl}"
        requests_list.extend([
            ("TMP", lvl_regex, fcst_period),
            ("HGT", lvl_regex, fcst_period),
            ("RH", lvl_regex, fcst_period),
            ("DEPR", lvl_regex, fcst_period),
        ])

    save_dir = str(WORK_TMP_DIR / "GEPS_ENS" / f"f{fcst_period:03d}")
    os.makedirs(save_dir, exist_ok=True)
    d_str, cyc = date_for_filename.split("_")
    run_stamp = f"{d_str}{cyc}"
    base_url = os.environ.get("GEPS_BASE_URL", f"https://dd.weather.gc.ca/today/ensemble/geps/grib2/raw/{cyc}")

    dir_html_cache = {}
    for step_hr in set(r[-1] for r in requests_list):
        dir_html_cache[step_hr] = _get_msc_dir_html(f"{base_url}/{step_hr:03d}/")

    download_tasks = []
    for var_name, lvl_name, step_hr in requests_list:
        pattern = rf'href="(?:\./)?([^"]*CMC_geps-raw_{re.escape(var_name)}_{lvl_name}_[^"]*_{run_stamp}_P{step_hr:03d}_[^"]+\.grib2)"'
        matches = re.findall(pattern, dir_html_cache[step_hr])
        clean_lvl_name = lvl_name.replace("0?", "")
        for m_href in sorted(set(matches)):
            grib_name = os.path.basename(m_href)
            download_tasks.append((var_name, clean_lvl_name, f"{base_url}/{step_hr:03d}/{grib_name}", os.path.join(save_dir, grib_name)))

    def _download_one(task):
        var_name, lvl_name, url, local_grib = task
        for attempt in range(3):
            try:
                req_file = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req_file, timeout=30) as resp:
                    expected_len = resp.headers.get("Content-Length")
                    data = resp.read()
                if expected_len is not None and len(data) < int(expected_len):
                    raise IOError(f"Incomplete download: got {len(data)} of {expected_len} bytes")
                with open(local_grib, "wb") as out_f:
                    out_f.write(data)
                return var_name, lvl_name, local_grib
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))

    downloaded_items = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in as_completed([pool.submit(_download_one, t) for t in download_tasks]):
            try:
                downloaded_items.append(fut.result())
            except Exception as dl_err:
                print(f"Warning: GEPS parallel download failed: {dl_err}")

    return ("GEPS_ENS", fcst_period, downloaded_items)


def _ensure_number_dim(da, default_mem=0):
    """Strips all non-dimension scalar coordinates and promotes 'number' cleanly to a 1D/ND dimension."""
    if "number" in da.dims:
        extra_coords = [c for c in da.coords if c not in da.dims]
        return da.drop_vars(extra_coords)
    mem_val = int(np.asarray(da.coords["number"].values).item()) if "number" in da.coords else default_mem
    extra_coords = [c for c in da.coords if c not in da.dims]
    da_clean = da.drop_vars(extra_coords)
    return da_clean.expand_dims(number=[mem_val])


def _decode_geps_herbie(download_payload):
    """Main-thread decoder for Canadian GEPS GRIB2 files across all 21 members (number=0..20)."""
    _, fcst_period, downloaded_items = download_payload
    min_lat, max_lat, min_lon, max_lon = 35.0, 46.0, -95.0, -84.0

    sfc_buckets = {}
    upper_air_buckets = {"t": {}, "gh": {}, "r": {}, "depr": {}}
    ref_coords = {}

    try:
        for var_name, lvl_name, local_grib in downloaded_items:
            try:
                mem_match = re.search(r'_[MP](\d{3})(?:_|\.grib2)', os.path.basename(local_grib))
                file_mem_num = int(mem_match.group(1)) if mem_match else 0

                ds_list = cfgrib.open_datasets(local_grib, backend_kwargs={"indexpath": ""})
                for ds_raw in ds_list:
                    ds = ds_raw.load()
                    ds_raw.close()

                    if var_name == "HGT" and lvl_name == "SFC_0":
                        for v in list(ds.data_vars):
                            ds = ds.rename({v: "orog"})
                    elif var_name == "APCP":
                        for v in list(ds.data_vars):
                            ds = ds.rename({v: "tp"})
                    elif var_name == "DEPR":
                        for v in list(ds.data_vars):
                            ds = ds.rename({v: "depr"})

                    if float(ds.longitude.max()) > 180:
                        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")

                    lat_slice = (
                        slice(max_lat, min_lat)
                        if float(ds.latitude.values.item(0)) > float(ds.latitude.values.item(-1))
                        else slice(min_lat, max_lat)
                    )
                    ds_sub = ds.sel(latitude=lat_slice, longitude=slice(min_lon, max_lon))

                    if "latitude" not in ref_coords and "latitude" in ds_sub.coords:
                        ref_coords["latitude"] = ds_sub.coords["latitude"].drop_vars(
                            [c for c in ds_sub.coords["latitude"].coords if c != "latitude"]
                        )
                    if "longitude" not in ref_coords and "longitude" in ds_sub.coords:
                        ref_coords["longitude"] = ds_sub.coords["longitude"].drop_vars(
                            [c for c in ds_sub.coords["longitude"].coords if c != "longitude"]
                        )

                    if var_name == "HGT" and lvl_name == "SFC_0":
                        with _CACHE_LOCK:
                            if _GEPS_CACHE["orog"] is None:
                                orog_da = ds_sub["orog"].isel(number=0) if "number" in ds_sub["orog"].dims else ds_sub["orog"]
                                extra_coords = [c for c in orog_da.coords if c not in orog_da.dims]
                                _GEPS_CACHE["orog"] = orog_da.drop_vars(extra_coords)
                        continue

                    if lvl_name.startswith("ISBL_"):
                        lvl_val = float(re.sub(r"[^0-9.]", "", lvl_name.split("_")[-1]))
                        for v_key in ("t", "gh", "r", "depr"):
                            if v_key in ds_sub.data_vars:
                                da = _ensure_number_dim(ds_sub[v_key], default_mem=file_mem_num)
                                if "isobaricInhPa" not in da.dims:
                                    da = da.expand_dims(isobaricInhPa=[lvl_val])
                                upper_air_buckets[v_key].setdefault(lvl_val, []).append(da)
                    else:
                        for v_key, da in ds_sub.data_vars.items():
                            da = _ensure_number_dim(da, default_mem=file_mem_num)
                            sfc_buckets.setdefault(v_key, []).append(da)
            except Exception as parse_err:
                print(f"Warning: Could not parse GEPS {var_name} ({lvl_name}): {parse_err}")

        merged_vars = {}
        for v_key, da_list in sfc_buckets.items():
            combined = xr.concat(da_list, dim="number", coords="minimal", compat="override").sortby("number")
            _, unique_idx = np.unique(combined["number"].values, return_index=True)
            merged_vars[v_key] = combined.isel(number=unique_idx)

        for v_key, lvl_dict in upper_air_buckets.items():
            if not lvl_dict:
                continue
            lvl_slices = []
            for lvl_val in sorted(lvl_dict.keys(), reverse=True):
                combined_lvl = xr.concat(lvl_dict[lvl_val], dim="number", coords="minimal", compat="override").sortby("number")
                _, unique_idx = np.unique(combined_lvl["number"].values, return_index=True)
                lvl_slices.append(combined_lvl.isel(number=unique_idx))
            merged_vars[v_key] = xr.concat(lvl_slices, dim="isobaricInhPa", coords="minimal", compat="override").sortby("isobaricInhPa", ascending=False)

        if "r2" not in merged_vars and "t2m" in merged_vars and "depr" in merged_vars:
            print(f"[GEPS F{fcst_period:03d}] 'r2' missing — deriving surface RH from DEPR.")
            td2m = merged_vars["t2m"] - merged_vars["depr"]
            merged_vars["r2"] = (mpcalc.relative_humidity_from_dewpoint(merged_vars["t2m"], td2m).metpy.dequantify() * 100.0).clip(0, 100)
        elif "r2" in merged_vars:
            print(f"[GEPS F{fcst_period:03d}] Using direct GRIB 'r2'.")

        if "r" not in merged_vars and "t" in merged_vars and "depr" in merged_vars:
            print(f"[GEPS F{fcst_period:03d}] 'r' missing — deriving upper-air RH from DEPR.")
            td_lvl = merged_vars["t"] - merged_vars["depr"]
            merged_vars["r"] = (mpcalc.relative_humidity_from_dewpoint(merged_vars["t"], td_lvl).metpy.dequantify() * 100.0).clip(0, 100)
        elif "r" in merged_vars:
            print(f"[GEPS F{fcst_period:03d}] Using direct GRIB 'r'.")

        with _CACHE_LOCK:
            cached_orog = _GEPS_CACHE["orog"]
        if cached_orog is not None:
            merged_vars["orog"] = cached_orog
        elif "sp" in merged_vars:
            print("Warning: GEPS surface elevation ('orog') unavailable; defaulting topo to 0m.")
            merged_vars["orog"] = xr.zeros_like(merged_vars["sp"].isel(number=0))

        if not merged_vars:
            print(f"Error: No valid GEPS variables decoded for hour {fcst_period}")
            return None

        ds_final = xr.Dataset(merged_vars, coords=ref_coords)
        if "isobaricInhPa" in ds_final.dims:
            ds_final = ds_final.sortby("isobaricInhPa", ascending=False)
        return ds_final.load()
    except Exception as e:
        import traceback
        print(f"Error compiling GEPS dataset for hour {fcst_period}: {e}")
        traceback.print_exc()
        return None
    finally:
        for _, _, f_p in downloaded_items:
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass


def process_hrdps_model(fcst_period, model_run_date, date_for_filename):
    """Parallelized, retry-verified downloader for HRDPS Continental 2.5km from MSC Datamart."""
    levels = (1000, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400)

    requests_list = [
        ("TMP", "AGL-2m", fcst_period), ("RH", "AGL-2m", fcst_period),
        ("PRMSL", "MSL", fcst_period), ("PRES", "Sfc", fcst_period),
        ("UGRD", "AGL-10m", fcst_period), ("VGRD", "AGL-10m", fcst_period),
    ]
    with _CACHE_LOCK:
        need_orog = (_HRDPS_CACHE["orog"] is None)
    if need_orog:
        requests_list.append(("HGT", "Sfc", 0))
    if fcst_period > 0:
        requests_list.append(("APCP", "Sfc", fcst_period))

    for lvl in levels:
        lvl_str = f"ISBL_{lvl:04d}"
        requests_list.extend([
            ("TMP", lvl_str, fcst_period),
            ("HGT", lvl_str, fcst_period),
            ("RH", lvl_str, fcst_period),
        ])

    save_dir = str(WORK_TMP_DIR / "HRDPS" / f"f{fcst_period:03d}")
    os.makedirs(save_dir, exist_ok=True)
    d_str, cyc = date_for_filename.split("_")
    base_url = os.environ.get("HRDPS_BASE_URL", f"https://dd.weather.gc.ca/today/model_hrdps/continental/2.5km/{cyc}")

    dir_html_cache = {}
    for step_hr in set(r[-1] for r in requests_list):
        dir_html_cache[step_hr] = _get_msc_dir_html(f"{base_url}/{step_hr:03d}/")

    download_tasks = []
    for var_name, lvl_name, step_hr in requests_list:
        pattern = rf'href="(?:\./)?([^"]*MSC_HRDPS_{re.escape(var_name)}_{re.escape(lvl_name)}_[^"]+_PT{step_hr:03d}H\.grib2)"'
        match = re.search(pattern, dir_html_cache[step_hr])
        if match:
            grib_name = os.path.basename(match.group(1))
            download_tasks.append((var_name, lvl_name, f"{base_url}/{step_hr:03d}/{grib_name}", os.path.join(save_dir, grib_name)))

    if not download_tasks:
        print(f"Warning: No HRDPS GRIB2 files matched in {base_url}/{fcst_period:03d}/")

    def _download_one(task):
        var_name, lvl_name, url, local_grib = task
        for attempt in range(3):
            try:
                req_file = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req_file, timeout=30) as resp:
                    expected_len = resp.headers.get("Content-Length")
                    data = resp.read()
                if expected_len is not None and len(data) < int(expected_len):
                    raise IOError(f"Incomplete download: got {len(data)} of {expected_len} bytes")
                with open(local_grib, "wb") as out_f:
                    out_f.write(data)
                return var_name, lvl_name, local_grib
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))

    downloaded_items = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in as_completed([pool.submit(_download_one, t) for t in download_tasks]):
            try:
                downloaded_items.append(fut.result())
            except Exception as dl_err:
                print(f"Warning: HRDPS parallel download failed: {dl_err}")

    return ("HRDPS", fcst_period, downloaded_items)


def _decode_hrdps_herbie(download_payload):
    """Main-thread decoder for HRDPS Continental 2.5km GRIB2 files (eccodes-safe)."""
    _, fcst_period, downloaded_items = download_payload
    min_lat, max_lat, min_lon, max_lon = 35.0, 46.0, -95.0, -84.0

    sfc_datasets, upper_air_slices = [], {"t": [], "gh": [], "r": []}
    try:
        for var_name, lvl_name, local_grib in downloaded_items:
            try:
                with xr.open_dataset(local_grib, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds_raw:
                    ds = ds_raw.load()

                if var_name == "HGT" and lvl_name == "Sfc":
                    for v in list(ds.data_vars):
                        ds = ds.rename({v: "orog"})
                elif var_name == "APCP":
                    for v in list(ds.data_vars):
                        ds = ds.rename({v: "tp"})

                with _CACHE_LOCK:
                    if _HRDPS_CACHE["y_slice"] is None:
                        lats_2d = ds.latitude.values
                        lons_2d = ds.longitude.values
                        lons_norm = ((lons_2d + 180.0) % 360.0) - 180.0
                        mask = (
                            (lats_2d >= min_lat) & (lats_2d <= max_lat) &
                            (lons_norm >= min_lon) & (lons_norm <= max_lon)
                        )
                        y_idx, x_idx = np.where(mask)
                        ny, nx = lats_2d.shape
                        y_s = slice(max(0, int(y_idx.min()) - 2), min(ny, int(y_idx.max()) + 3))
                        x_s = slice(max(0, int(x_idx.min()) - 2), min(nx, int(x_idx.max()) + 3))
                        _HRDPS_CACHE["y_slice"] = y_s
                        _HRDPS_CACHE["x_slice"] = x_s
                        _HRDPS_CACHE["lat_sub"] = lats_2d[y_s, x_s]
                        _HRDPS_CACHE["lon_sub"] = lons_norm[y_s, x_s]

                    y_s = _HRDPS_CACHE["y_slice"]
                    x_s = _HRDPS_CACHE["x_slice"]
                    lat_sub = _HRDPS_CACHE["lat_sub"]
                    lon_sub = _HRDPS_CACHE["lon_sub"]

                spatial_dims = [d for d in ds.dims if d in ("y", "x", "latitude", "longitude")]
                y_dim, x_dim = spatial_dims
                ds_sub = ds.isel({y_dim: y_s, x_dim: x_s}).assign_coords(
                    latitude=((y_dim, x_dim), lat_sub),
                    longitude=((y_dim, x_dim), lon_sub),
                )

                if var_name == "HGT" and lvl_name == "Sfc":
                    with _CACHE_LOCK:
                        if _HRDPS_CACHE["orog"] is None:
                            extra_coords = [c for c in ds_sub["orog"].coords if c not in ds_sub["orog"].dims and c not in ("latitude", "longitude")]
                            _HRDPS_CACHE["orog"] = ds_sub["orog"].drop_vars(extra_coords)
                elif lvl_name.startswith("ISBL_"):
                    lvl_val = float(lvl_name.split("_")[-1])
                    for v_key in ("t", "gh", "r"):
                        if v_key in ds_sub.data_vars:
                            da = ds_sub[v_key]
                            if "isobaricInhPa" not in da.dims:
                                da = da.assign_coords(isobaricInhPa=lvl_val).expand_dims("isobaricInhPa")
                            extra_coords = [c for c in da.coords if c not in da.dims and c not in ("latitude", "longitude")]
                            upper_air_slices[v_key].append(da.drop_vars(extra_coords))
                else:
                    extra_coords = [c for c in ds_sub.coords if c not in ds_sub.dims and c not in ("latitude", "longitude")]
                    sfc_datasets.append(ds_sub.drop_vars(extra_coords))
            except Exception as parse_err:
                print(f"Warning: Could not parse HRDPS {var_name} ({lvl_name}): {parse_err}")

        with _CACHE_LOCK:
            cached_orog = _HRDPS_CACHE["orog"]
        if cached_orog is not None:
            sfc_datasets.append(cached_orog.to_dataset(name="orog"))

        upper_air_merged = [
            xr.concat(da_list, dim="isobaricInhPa").sortby("isobaricInhPa", ascending=False).to_dataset(name=v_key)
            for v_key, da_list in upper_air_slices.items() if da_list
        ]
        all_parts = sfc_datasets + upper_air_merged
        if not all_parts:
            print(f"Error: No valid HRDPS variables decoded for hour {fcst_period}")
            return None
        return xr.merge(all_parts, compat='override').load()
    except Exception as e:
        import traceback
        print(f"Error compiling HRDPS dataset for hour {fcst_period}: {e}")
        traceback.print_exc()
        return None
    finally:
        for _, _, f_p in downloaded_items:
            if f_p and os.path.exists(f_p):
                try:
                    os.remove(f_p)
                except OSError:
                    pass


def fetch_forecast_dataset(fcst_period, model_run_date, date_for_filename, model_a):
    """Unified dispatcher returning (raw_payload, Modelb)."""
    model_upper = model_a.upper()
    is_rrfs, _ = _parse_rrfs_member(model_upper)
    is_gefs, _ = _parse_gefs_member(model_upper)
    is_geps, _ = _parse_geps_member(model_upper)

    if model_upper == "HRRR":
        return process_hrrr_model(fcst_period, model_run_date, date_for_filename), "hrrr"
    elif is_rrfs:
        return process_rrfs_model(fcst_period, model_run_date, date_for_filename, model_a=model_a), "rrfs"
    elif is_gefs or model_upper == "GEFS_MEAN":
        return process_gefs_model(fcst_period, model_run_date, model_a=model_a)
    elif is_geps:
        return process_geps_model(fcst_period, model_run_date, date_for_filename), "geps"
    elif model_upper in ("ECMWF_HRES", "ECMWF"):
        return process_ecmwf_model(fcst_period, model_run_date, date_for_filename), "ifs"
    elif model_upper in ECMWF_ENS_AGG_MODELS:
        return process_ecmwf_ens_model(fcst_period, model_run_date), "enfo"
    elif model_upper in ("GEM", "GDPS"):
        return process_gem_model(fcst_period, model_run_date, date_for_filename), "gdps"
    elif model_upper == "HRDPS":
        return process_hrdps_model(fcst_period, model_run_date, date_for_filename), "hrdps"
    else:
        return process_standard_model(fcst_period, model_run_date, date_for_filename, model_a)


def _decode_payload_on_main_thread(raw_payload, model_upper, rrfs_stride=3):
    """Routes downloaded payloads to their eccodes-safe main-thread decoder."""
    if isinstance(raw_payload, tuple):
        tag = raw_payload[0]
        if tag == "ECMWF":
            return _decode_ecmwf_herbie(raw_payload)
        elif tag == "ECMWF_ENS":
            return _decode_ecmwf_ens_herbie(raw_payload)
        elif tag == "GEM":
            return _decode_gem_herbie(raw_payload)
        elif tag == "GEPS_ENS":
            return _decode_geps_herbie(raw_payload)
        elif tag == "HRDPS":
            return _decode_hrdps_herbie(raw_payload)
        elif tag == "HRRR":
            return _decode_hrrr_herbie(raw_payload)
        elif tag == "RRFS":
            return _decode_rrfs_herbie(raw_payload, stride=rrfs_stride)
        elif tag == "GEFS":
            return _decode_standard_herbie(raw_payload, model_upper)
        else:
            return _decode_standard_herbie(raw_payload, model_upper)
    return raw_payload


def _sync_folder_to_shared_drive(model_name, model_b, date_for_filename):
    """Copies a completed run folder to SHARED_SYNC_DIR (if configured) and cleans up temporary GRIB files."""
    run_hour_str = date_for_filename.split('_')[1]
    folder_name = f"{model_name}_{run_hour_str}Z_WinterPrecipAmounts"
    local_folder = BASE_OUTPUT_DIR / folder_name

    if SHARED_SYNC_DIR and local_folder.is_dir():
        dest_dir = Path(SHARED_SYNC_DIR) / folder_name
        try:
            shutil.copytree(local_folder, dest_dir, dirs_exist_ok=True)
            print(f" -> Synced {folder_name} to {dest_dir}")
        except Exception as sync_err:
            print(f"Warning: Failed to sync {folder_name} to {SHARED_SYNC_DIR}: {sync_err}")

    if WORK_TMP_DIR.exists():
        for f_p in glob.glob(str(WORK_TMP_DIR / '**' / '*.grib2'), recursive=True) + glob.glob(str(WORK_TMP_DIR / '**' / '*.idx'), recursive=True):
            try:
                os.remove(f_p)
            except OSError:
                pass


def _find_latest_msc_run(product_code="GEPS"):
    """Locates the latest active GDPS, GEPS, or HRDPS cycle on ECCC MSC Datamart (/today, dated WXO-DD, and hpfx mirror)."""
    now_utc = datetime.now(timezone.utc)
    candidate_runs = []
    for day_offset in range(3):
        d_str = (now_utc - timedelta(days=day_offset)).strftime('%Y%m%d')
        cycles = ("18", "12", "06", "00") if product_code == "HRDPS" else ("12", "00")
        for cyc in cycles:
            candidate_runs.append((d_str, cyc))

    tried_urls = []
    for d_str, cyc in candidate_runs:
        if product_code == "HRDPS":
            rel_path = f"model_hrdps/continental/2.5km/{cyc}"
            env_key = "HRDPS_BASE_URL"
            long_flag_key = "ECCC_USE_LONG_NAMES"
        elif product_code == "GEPS":
            rel_path = f"ensemble/geps/grib2/raw/{cyc}"
            env_key = "GEPS_BASE_URL"
            long_flag_key = "ECCC_GEPS_USE_LONG_NAMES"
        else:
            rel_path = f"model_gdps/15km/{cyc}"
            env_key = "GDPS_BASE_URL"
            long_flag_key = "ECCC_USE_LONG_NAMES"

else:
            rel_path = f"model_gdps/15km/{cyc}"
            env_key = "GDPS_BASE_URL"
            long_flag_key = "ECCC_USE_LONG_NAMES"

        candidate_bases = [
            f"https://hpfx.collab.science.gc.ca/{d_str}/WXO-DD/{rel_path}",
            f"https://dd.weather.gc.ca/today/{rel_path}",
            f"https://dd.weather.gc.ca/{d_str}/WXO-DD/{rel_path}",
            f"https://dd.alpha.weather.gc.ca/today/{rel_path}",
            f"https://dd.alpha.weather.gc.ca/{d_str}/WXO-DD/{rel_path}",
        ]

        for base_url in candidate_bases:
            for probe_hr in ("000", "003"):
                probe_url = f"{base_url}/{probe_hr}/"
                for attempt in range(2):
                    try:
                        req = urllib.request.Request(probe_url, headers={"User-Agent": "Mozilla/5.0"})
                        html = urllib.request.urlopen(req, timeout=25).read().decode('utf-8', errors='ignore')
                        if product_code == "GEPS":
                            if f"{d_str}{cyc}" in html and ("CMC_geps-raw_TMP_TGL_2m" in html or "CMC_geps-raw_PRMSL" in html):
                                model_run_date = pd.to_datetime(f"{d_str} {cyc}:00:00")
                                date_for_filename = f"{d_str}_{cyc}"
                                os.environ[env_key] = base_url
                                os.environ[long_flag_key] = "0"
                                return model_run_date, date_for_filename, base_url
                        else:
                            if f"{d_str}T{cyc}Z" in html and ("AirTemp_AGL-2m" in html or "TMP_AGL-2m" in html):
                                model_run_date = pd.to_datetime(f"{d_str} {cyc}:00:00")
                                date_for_filename = f"{d_str}_{cyc}"
                                os.environ[env_key] = base_url
                                os.environ[long_flag_key] = "1" if "AirTemp_AGL-2m" in html else "0"
                                return model_run_date, date_for_filename, base_url
                        break  # Got a valid HTTP response without matching files; no need to retry
                    except Exception as exc:
                        tried_urls.append(f"{probe_url} (attempt {attempt+1}/2) -> {exc}")
                        if attempt == 0:
                            import time
                            time.sleep(3)

    print("Diagnostic MSC probe failures (first 10):", tried_urls[:10])
    raise RuntimeError(f"No active {product_code} run found on MSC Datamart.")


def run_rrfs_ensemble_pipeline(members, num_fcst_periods=28, plot_individual_members=False, percentiles=(25, 50, 75), prefetch_hours=4):
    """High-throughput vectorized hour-by-hour RRFS Ensemble pipeline."""
    print("\n=================================================================")
    print("Searching for the latest available RRFS Ensemble run (00/06/12/18 UTC)...")
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    model_run_date = None
    date_for_filename = None

    for hr_back in range(0, 25):
        cand_dt = (now_utc - timedelta(hours=hr_back)).replace(minute=0, second=0, microsecond=0)
        if cand_dt.hour not in (0, 6, 12, 18):
            continue
        H_test = Herbie(
            cand_dt,
            model="rrfs",
            product="prslevnomads",
            domain="conus",
            member=RRFS_ENSEMBLE_MEMBERS[members[0]],
            fxx=0,
            priority=["aws"],
            save_dir=str(WORK_TMP_DIR / "probe"),
        )
        if H_test.grib is not None:
            model_run_date = pd.to_datetime(cand_dt)
            date_for_filename = model_run_date.strftime('%Y%m%d_%H')
            break

    if model_run_date is None:
        raise RuntimeError("No RRFS ensemble run found on AWS in the last 24h.")

    print(f"Latest RRFS Ensemble run found: {model_run_date} UTC")
    hours_to_process = list(range(0, num_fcst_periods + 1))

    ens_state = {
        "SN_AmountTotal": 0.0,
        "FZRA_AmountTotal": 0.0,
        "ProbIceTimePrior": 0.0,
        "TPTimePrior": None,
    }

    pct_tags = [f"RRFS_ENS_P{int(p):02d}" for p in percentiles]
    plot_workers = min(8, max(2, (os.cpu_count() or 4)))
    dl_workers = len(members) * prefetch_hours
    print(f"\n--- Starting Vectorized Pipelined RRFS Ensemble Run ({len(members)} Members | {dl_workers} DL Threads | {plot_workers} Plot Processes) ---")

    x_projected = y_projected = extents = None
    pending_plot_futures = []

    with ThreadPoolExecutor(max_workers=dl_workers) as dl_pool, ProcessPoolExecutor(max_workers=plot_workers) as plot_pool:
        prefetch_map = {}
        for hr in hours_to_process[:prefetch_hours]:
            prefetch_map[hr] = {
                mem: dl_pool.submit(fetch_forecast_dataset, hr, model_run_date, date_for_filename, mem)
                for mem in members
            }

        for idx, FCST_period in enumerate(hours_to_process):
            t_hr_start = time.perf_counter()
            print(f"\n==================== FORECAST HOUR {FCST_period:03d} ====================")

            hr_futures = prefetch_map.pop(FCST_period)
            raw_results = {}
            for mem, fut in hr_futures.items():
                try:
                    raw_results[mem] = fut.result()
                except Exception as dl_err:
                    print(f"Warning: Download failed for {mem} F{FCST_period:03d}: {dl_err}")
                    raw_results[mem] = (None, "rrfs")

            next_idx = idx + prefetch_hours
            if next_idx < len(hours_to_process):
                next_hr = hours_to_process[next_idx]
                prefetch_map[next_hr] = {
                    mem: dl_pool.submit(fetch_forecast_dataset, next_hr, model_run_date, date_for_filename, mem)
                    for mem in members
                }
            t_dl_done = time.perf_counter()

            decoded_mems = []
            valid_mem_names = []
            for mem in members:
                raw_payload, _ = raw_results.get(mem, (None, "rrfs"))
                if raw_payload is None:
                    continue
                ds_mem = _decode_payload_on_main_thread(raw_payload, mem.upper(), rrfs_stride=3)
                if ds_mem is not None:
                    mem_num = RRFS_ENSEMBLE_MEMBERS[mem]
                    decoded_mems.append(ds_mem.assign_coords(number=mem_num).expand_dims("number"))
                    valid_mem_names.append(mem)

            if not decoded_mems:
                print(f"Warning: No valid ensemble members available at F{FCST_period:03d}.")
                ens_state["TPTimePrior"] = None
                continue

            ds_ens = xr.concat(decoded_mems, dim="number")
            for ds_m in decoded_mems:
                ds_m.close()

            print(f"-> Computing Vectorized Physics & MBG P-Types across {len(valid_mem_names)} RRFS members at F{FCST_period:03d}...")
            vec_res = compute_ensemble_step_vectorized("RRFS", ds_ens, FCST_period, ens_state)
            ds_ens.close()
            del ds_ens, decoded_mems
            t_phys_done = time.perf_counter()

            if vec_res is not None:
                member_numbers, member_fields_for_hour = vec_res
                if x_projected is None:
                    x_projected, y_projected, extents, _, _ = _get_projected_grid_and_extents(
                        "RRFS", True, member_fields_for_hour[0]["longitude"].values, member_fields_for_hour[0]["latitude"].values, pre_strided=True
                    )

                if plot_individual_members:
                    for mem_num, m_fields in zip(member_numbers, member_fields_for_hour):
                        mem_tag = f"RRFS_MEM{mem_num:02d}"
                        mem_payload = _pack_plot_payload(m_fields, x_projected, y_projected, extents, stride=1, up_factor=1)
                        pending_plot_futures.append(
                            plot_pool.submit(_worker_render_10panel, mem_tag, "rrfs", mem_payload, date_for_filename, FCST_period)
                        )

                ens_stat_outputs = compute_ensemble_statistics_fields(
                    member_fields_for_hour, percentiles=percentiles, prefix="RRFS_ENS", label_name="RRFS"
                )
                for out_tag, out_fields in ens_stat_outputs.items():
                    plot_payload = _pack_plot_payload(out_fields, x_projected, y_projected, extents, stride=1, up_factor=1)
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_10panel, out_tag, "rrfs", plot_payload, date_for_filename, FCST_period)
                    )
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_4panel, out_tag, "rrfs", plot_payload, date_for_filename, FCST_period)
                    )
                del ens_stat_outputs, member_fields_for_hour

            still_running = []
            for p_fut in pending_plot_futures:
                if p_fut.done():
                    try:
                        print(f"  {p_fut.result()}")
                    except Exception as plot_err:
                        print(f"Warning: Plot worker error: {plot_err}")
                else:
                    still_running.append(p_fut)
            pending_plot_futures = still_running

            if FCST_period % 6 == 0:
                gc.collect()

            print(
                f"[HOUR F{FCST_period:03d}] WaitDL: {t_dl_done - t_hr_start:.2f}s | "
                f"Decode+Physics+Stats: {t_phys_done - t_dl_done:.2f}s | "
                f"In-Flight Plots: {len(pending_plot_futures)}"
            )

        if pending_plot_futures:
            print(f"\nWaiting for final {len(pending_plot_futures)} background plot jobs to finish...")
            for p_fut in as_completed(pending_plot_futures):
                try:
                    print(f"  {p_fut.result()}")
                except Exception as plot_err:
                    print(f"Warning: Plot worker error: {plot_err}")

    print("\n--- Running Final Cleanup Sweep & Sync ---")
    all_output_models = ["RRFS_ENS_MEAN"] + pct_tags + (list(members) if plot_individual_members else [])
    for out_model in all_output_models:
        _sync_folder_to_shared_drive(out_model, "rrfs", date_for_filename)

    if WORK_TMP_DIR.exists():
        shutil.rmtree(WORK_TMP_DIR, ignore_errors=True)
    print(f"RRFS Ensemble Mean & Percentiles processing complete. Outputs saved in: {BASE_OUTPUT_DIR}")


def run_ecmwf_ensemble_pipeline(num_fcst_periods=28, plot_individual_members=False, percentiles=(25, 50, 75), prefetch_hours=4):
    """Vectorized Pipelined ECMWF IFS Ensemble (control + 50 perturbed members = 51 members) runner."""
    print("\n=================================================================")
    print("Searching for the latest available ECMWF IFS Ensemble (enfo) run...")
    H_latest = HerbieLatest(model="ifs", product="enfo", resolution="0p25", fxx=0, periods=12, priority=["aws", "google", "ecmwf"])
    model_run_date = pd.to_datetime(H_latest.date)
    date_for_filename = model_run_date.strftime('%Y%m%d_%H')
    print(f"Latest ECMWF Ensemble run found: {model_run_date} UTC")

    max_fcst_hour = num_fcst_periods * 3
    if max_fcst_hour <= 144:
        hours_to_process = list(range(0, max_fcst_hour + 1, 3))
    else:
        hours_to_process = list(range(0, 145, 3)) + list(range(150, min(max_fcst_hour, 360) + 1, 6))

    ens_state = {
        "SN_AmountTotal": 0.0,
        "FZRA_AmountTotal": 0.0,
        "ProbIceTimePrior": 0.0,
        "TPTimePrior": None,
    }
    pct_tags = [f"ECMWF_ENS_P{int(p):02d}" for p in percentiles]
    plot_workers = min(8, max(2, (os.cpu_count() or 4)))
    print(f"\n--- Starting Vectorized Pipelined ECMWF Ensemble Run (0..{max_fcst_hour}h | {prefetch_hours} DL Threads | {plot_workers} Plot Processes) ---")

    x_projected = y_projected = extents = None
    up_factor = COARSE_UPSAMPLE_FACTOR
    pending_plot_futures = []
    seen_member_tags = set()

    with ThreadPoolExecutor(max_workers=prefetch_hours) as dl_pool, ProcessPoolExecutor(max_workers=plot_workers) as plot_pool:
        prefetch_map = {
            hr: dl_pool.submit(process_ecmwf_ens_model, hr, model_run_date)
            for hr in hours_to_process[:prefetch_hours]
        }

        for idx, FCST_period in enumerate(hours_to_process):
            t_hr_start = time.perf_counter()
            print(f"\n==================== FORECAST HOUR {FCST_period:03d} ====================")

            try:
                raw_payload = prefetch_map.pop(FCST_period).result()
            except Exception as dl_err:
                print(f"Warning: Download failed for ECMWF_ENS F{FCST_period:03d}: {dl_err}")
                raw_payload = None

            next_idx = idx + prefetch_hours
            if next_idx < len(hours_to_process):
                next_hr = hours_to_process[next_idx]
                prefetch_map[next_hr] = dl_pool.submit(process_ecmwf_ens_model, next_hr, model_run_date)
            t_dl_done = time.perf_counter()

            if raw_payload is None:
                print(f"Skipping ECMWF_ENS at F{FCST_period:03d} (missing download).")
                ens_state["TPTimePrior"] = None
                continue

            ds_ens = _decode_payload_on_main_thread(raw_payload, "ECMWF_ENS")
            if ds_ens is None or "number" not in ds_ens.dims:
                print(f"Skipping ECMWF_ENS at F{FCST_period:03d} (decode failed).")
                ens_state["TPTimePrior"] = None
                continue

            n_members = len(ds_ens["number"].values)
            print(f"-> Computing Vectorized Physics & MBG P-Types across {n_members} ECMWF ENS members at F{FCST_period:03d}...")
            vec_res = compute_ensemble_step_vectorized("ECMWF_ENS", ds_ens, FCST_period, ens_state)
            ds_ens.close()
            del ds_ens
            t_phys_done = time.perf_counter()

            if vec_res is not None:
                member_numbers, member_fields_for_hour = vec_res
                if x_projected is None:
                    x_projected, y_projected, extents, _, up_factor = _get_projected_grid_and_extents(
                        "ECMWF_ENS", False, member_fields_for_hour[0]["longitude"].values, member_fields_for_hour[0]["latitude"].values, pre_strided=True
                    )

                if plot_individual_members:
                    for mem_num, m_fields in zip(member_numbers, member_fields_for_hour):
                        mem_tag = f"ECMWF_MEM{mem_num:02d}"
                        seen_member_tags.add(mem_tag)
                        m_fields["title_label"] = f"ECMWF Member {mem_num:02d}"
                        mem_payload = _pack_plot_payload(m_fields, x_projected, y_projected, extents, stride=1, up_factor=up_factor)
                        pending_plot_futures.append(
                            plot_pool.submit(_worker_render_10panel, mem_tag, "enfo", mem_payload, date_for_filename, FCST_period)
                        )

                ens_stat_outputs = compute_ensemble_statistics_fields(
                    member_fields_for_hour, percentiles=percentiles, prefix="ECMWF_ENS", label_name="ECMWF"
                )
                for out_tag, out_fields in ens_stat_outputs.items():
                    plot_payload = _pack_plot_payload(out_fields, x_projected, y_projected, extents, stride=1, up_factor=up_factor)
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_10panel, out_tag, "enfo", plot_payload, date_for_filename, FCST_period)
                    )
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_4panel, out_tag, "enfo", plot_payload, date_for_filename, FCST_period)
                    )
                del ens_stat_outputs, member_fields_for_hour
            else:
                print(f"Warning: No valid ECMWF ensemble members available at F{FCST_period:03d}.")

            still_running = []
            for p_fut in pending_plot_futures:
                if p_fut.done():
                    try:
                        print(f"  {p_fut.result()}")
                    except Exception as plot_err:
                        print(f"Warning: Plot worker error: {plot_err}")
                else:
                    still_running.append(p_fut)
            pending_plot_futures = still_running

            if FCST_period % 12 == 0:
                gc.collect()

            print(
                f"[HOUR F{FCST_period:03d}] WaitDL: {t_dl_done - t_hr_start:.2f}s | "
                f"Decode+Physics+Stats: {t_phys_done - t_dl_done:.2f}s | "
                f"In-Flight Plots: {len(pending_plot_futures)}"
            )

        if pending_plot_futures:
            print(f"\nWaiting for final {len(pending_plot_futures)} background plot jobs to finish...")
            for p_fut in as_completed(pending_plot_futures):
                try:
                    print(f"  {p_fut.result()}")
                except Exception as plot_err:
                    print(f"Warning: Plot worker error: {plot_err}")

    print("\n--- Running Final Cleanup Sweep & Sync ---")
    all_output_models = ["ECMWF_ENS_MEAN"] + pct_tags + (sorted(seen_member_tags) if plot_individual_members else [])
    for out_model in all_output_models:
        _sync_folder_to_shared_drive(out_model, "enfo", date_for_filename)

    if WORK_TMP_DIR.exists():
        shutil.rmtree(WORK_TMP_DIR, ignore_errors=True)
    print(f"ECMWF Ensemble Mean & Percentiles processing complete. Outputs saved in: {BASE_OUTPUT_DIR}")


def run_geps_ensemble_pipeline(num_fcst_periods=28, plot_individual_members=False, percentiles=(25, 50, 75), prefetch_hours=4):
    """Vectorized Pipelined Canadian GEPS (control + 20 perturbed members) runner from ECCC MSC Datamart."""
    print("\n=================================================================")
    print("Searching for the latest available Canadian GEPS Ensemble run (00/12 UTC)...")
    model_run_date, date_for_filename, geps_base = _find_latest_msc_run("GEPS")
    print(f"Latest GEPS Ensemble run found: {model_run_date} UTC ({geps_base})")

    max_fcst_hour = num_fcst_periods * 3
    if max_fcst_hour <= 192:
        hours_to_process = list(range(0, max_fcst_hour + 1, 3))
    else:
        hours_to_process = list(range(0, 193, 3)) + list(range(198, min(max_fcst_hour, 384) + 1, 6))

    ens_state = {
        "SN_AmountTotal": 0.0,
        "FZRA_AmountTotal": 0.0,
        "ProbIceTimePrior": 0.0,
        "TPTimePrior": None,
    }
    pct_tags = [f"GEPS_ENS_P{int(p):02d}" for p in percentiles]
    plot_workers = min(8, max(2, (os.cpu_count() or 4)))
    print(f"\n--- Starting Vectorized Pipelined Canadian GEPS Ensemble Run (0..{max_fcst_hour}h | {prefetch_hours} DL Threads | {plot_workers} Plot Processes) ---")

    x_projected = y_projected = extents = None
    up_factor = COARSE_UPSAMPLE_FACTOR
    pending_plot_futures = []
    seen_member_tags = set()

    with ThreadPoolExecutor(max_workers=prefetch_hours) as dl_pool, ProcessPoolExecutor(max_workers=plot_workers) as plot_pool:
        prefetch_map = {
            hr: dl_pool.submit(process_geps_model, hr, model_run_date, date_for_filename)
            for hr in hours_to_process[:prefetch_hours]
        }

        for idx, FCST_period in enumerate(hours_to_process):
            t_hr_start = time.perf_counter()
            print(f"\n==================== FORECAST HOUR {FCST_period:03d} ====================")

            try:
                raw_payload = prefetch_map.pop(FCST_period).result()
            except Exception as dl_err:
                print(f"Warning: Download failed for GEPS_ENS F{FCST_period:03d}: {dl_err}")
                raw_payload = None

            next_idx = idx + prefetch_hours
            if next_idx < len(hours_to_process):
                next_hr = hours_to_process[next_idx]
                prefetch_map[next_hr] = dl_pool.submit(process_geps_model, next_hr, model_run_date, date_for_filename)
            t_dl_done = time.perf_counter()

            if raw_payload is None:
                print(f"Skipping GEPS_ENS at F{FCST_period:03d} (missing download).")
                ens_state["TPTimePrior"] = None
                continue

            ds_ens = _decode_payload_on_main_thread(raw_payload, "GEPS_ENS")
            if ds_ens is None or "number" not in ds_ens.dims:
                print(f"Skipping GEPS_ENS at F{FCST_period:03d} (decode failed).")
                ens_state["TPTimePrior"] = None
                continue

            n_members = len(ds_ens["number"].values)
            print(f"-> Computing Vectorized Physics & MBG P-Types across {n_members} Canadian GEPS members at F{FCST_period:03d}...")
            vec_res = compute_ensemble_step_vectorized("GEPS_ENS", ds_ens, FCST_period, ens_state)
            ds_ens.close()
            del ds_ens
            t_phys_done = time.perf_counter()

            if vec_res is not None:
                member_numbers, member_fields_for_hour = vec_res
                if x_projected is None:
                    x_projected, y_projected, extents, _, up_factor = _get_projected_grid_and_extents(
                        "GEPS_ENS", False, member_fields_for_hour[0]["longitude"].values, member_fields_for_hour[0]["latitude"].values, pre_strided=True
                    )

                if plot_individual_members:
                    for mem_num, m_fields in zip(member_numbers, member_fields_for_hour):
                        mem_tag = f"GEPS_MEM{mem_num:02d}"
                        seen_member_tags.add(mem_tag)
                        m_fields["title_label"] = f"GEPS Member {mem_num:02d}"
                        mem_payload = _pack_plot_payload(m_fields, x_projected, y_projected, extents, stride=1, up_factor=up_factor)
                        pending_plot_futures.append(
                            plot_pool.submit(_worker_render_10panel, mem_tag, "geps", mem_payload, date_for_filename, FCST_period)
                        )

                ens_stat_outputs = compute_ensemble_statistics_fields(
                    member_fields_for_hour, percentiles=percentiles, prefix="GEPS_ENS", label_name="Canadian GEPS"
                )
                for out_tag, out_fields in ens_stat_outputs.items():
                    plot_payload = _pack_plot_payload(out_fields, x_projected, y_projected, extents, stride=1, up_factor=up_factor)
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_10panel, out_tag, "geps", plot_payload, date_for_filename, FCST_period)
                    )
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_4panel, out_tag, "geps", plot_payload, date_for_filename, FCST_period)
                    )
                del ens_stat_outputs, member_fields_for_hour
            else:
                print(f"Warning: No valid GEPS ensemble members available at F{FCST_period:03d}.")

            still_running = []
            for p_fut in pending_plot_futures:
                if p_fut.done():
                    try:
                        print(f"  {p_fut.result()}")
                    except Exception as plot_err:
                        print(f"Warning: Plot worker error: {plot_err}")
                else:
                    still_running.append(p_fut)
            pending_plot_futures = still_running

            if FCST_period % 12 == 0:
                gc.collect()

            print(
                f"[HOUR F{FCST_period:03d}] WaitDL: {t_dl_done - t_hr_start:.2f}s | "
                f"Decode+Physics+Stats: {t_phys_done - t_dl_done:.2f}s | "
                f"In-Flight Plots: {len(pending_plot_futures)}"
            )

        if pending_plot_futures:
            print(f"\nWaiting for final {len(pending_plot_futures)} background plot jobs to finish...")
            for p_fut in as_completed(pending_plot_futures):
                try:
                    print(f"  {p_fut.result()}")
                except Exception as plot_err:
                    print(f"Warning: Plot worker error: {plot_err}")

    print("\n--- Running Final Cleanup Sweep & Sync ---")
    all_output_models = ["GEPS_ENS_MEAN"] + pct_tags + (sorted(seen_member_tags) if plot_individual_members else [])
    for out_model in all_output_models:
        _sync_folder_to_shared_drive(out_model, "geps", date_for_filename)

    if WORK_TMP_DIR.exists():
        shutil.rmtree(WORK_TMP_DIR, ignore_errors=True)
    print(f"Canadian GEPS Ensemble Mean & Percentiles processing complete. Outputs saved in: {BASE_OUTPUT_DIR}")


def run_gefs_ensemble_pipeline(members=None, num_fcst_periods=28, plot_individual_members=False, percentiles=(25, 50, 75), prefetch_hours=4):
    """Vectorized Pipelined GEFS 31-member (c00 + p01..p30) ensemble runner."""
    if members is None:
        members = list(GEFS_ENSEMBLE_MEMBERS.keys())

    print("\n=================================================================")
    print("Searching for the latest available GEFS Ensemble run (00/06/12/18 UTC)...")
    H_latest = HerbieLatest(
        model="gefs", product="atmos.5", member="c00", fxx=0, periods=12, priority=["aws", "nomads"]
    )
    model_run_date = pd.to_datetime(H_latest.date)
    date_for_filename = model_run_date.strftime('%Y%m%d_%H')
    print(f"Latest GEFS Ensemble run found: {model_run_date} UTC")

    max_fcst_hour = num_fcst_periods * 3
    if max_fcst_hour <= 240:
        hours_to_process = list(range(0, max_fcst_hour + 1, 3))
    else:
        hours_to_process = list(range(0, 241, 3)) + list(range(246, min(max_fcst_hour, 384) + 1, 6))

    ens_state = {
        "SN_AmountTotal": 0.0,
        "FZRA_AmountTotal": 0.0,
        "ProbIceTimePrior": 0.0,
        "TPTimePrior": None,
    }

    pct_tags = [f"GEFS_ENS_P{int(p):02d}" for p in percentiles]
    plot_workers = min(8, max(2, (os.cpu_count() or 4)))
    dl_workers = min(48, len(members) * prefetch_hours)
    print(f"\n--- Starting Vectorized Pipelined GEFS Ensemble Run ({len(members)} Members | 0..{max_fcst_hour}h | {dl_workers} DL Threads | {plot_workers} Plot Processes) ---")

    x_projected = y_projected = extents = None
    up_factor = COARSE_UPSAMPLE_FACTOR
    pending_plot_futures = []

    with ThreadPoolExecutor(max_workers=dl_workers) as dl_pool, ProcessPoolExecutor(max_workers=plot_workers) as plot_pool:
        prefetch_map = {
            hr: {
                mem: dl_pool.submit(fetch_forecast_dataset, hr, model_run_date, date_for_filename, mem)
                for mem in members
            }
            for hr in hours_to_process[:prefetch_hours]
        }

        for idx, FCST_period in enumerate(hours_to_process):
            t_hr_start = time.perf_counter()
            print(f"\n==================== FORECAST HOUR {FCST_period:03d} ====================")

            hr_futures = prefetch_map.pop(FCST_period)
            raw_results = {}
            for mem, fut in hr_futures.items():
                try:
                    raw_results[mem] = fut.result()
                except Exception as dl_err:
                    print(f"Warning: Download failed for {mem} F{FCST_period:03d}: {dl_err}")
                    raw_results[mem] = (None, "gefs")

            next_idx = idx + prefetch_hours
            if next_idx < len(hours_to_process):
                next_hr = hours_to_process[next_idx]
                prefetch_map[next_hr] = {
                    mem: dl_pool.submit(fetch_forecast_dataset, next_hr, model_run_date, date_for_filename, mem)
                    for mem in members
                }
            t_dl_done = time.perf_counter()

            decoded_mems = []
            for m_idx, mem in enumerate(members):
                raw_payload, _ = raw_results.get(mem, (None, "gefs"))
                if raw_payload is None:
                    continue
                ds_mem = _decode_payload_on_main_thread(raw_payload, mem.upper())
                if ds_mem is not None:
                    mem_num = int(mem.replace("GEFS_MEM", ""))
                    decoded_mems.append(ds_mem.assign_coords(number=mem_num).expand_dims("number"))

            if not decoded_mems:
                print(f"Warning: No valid GEFS ensemble members available at F{FCST_period:03d}.")
                ens_state["TPTimePrior"] = None
                continue

            ds_ens = xr.concat(decoded_mems, dim="number")
            for ds_m in decoded_mems:
                ds_m.close()

            print(f"-> Computing Vectorized Physics & MBG P-Types across {len(decoded_mems)} GEFS members at F{FCST_period:03d}...")
            vec_res = compute_ensemble_step_vectorized("GEFS_ENS", ds_ens, FCST_period, ens_state)
            ds_ens.close()
            del ds_ens, decoded_mems
            t_phys_done = time.perf_counter()

            if vec_res is not None:
                member_numbers, member_fields_for_hour = vec_res
                if x_projected is None:
                    x_projected, y_projected, extents, _, up_factor = _get_projected_grid_and_extents(
                        "GEFS_ENS", False, member_fields_for_hour[0]["longitude"].values, member_fields_for_hour[0]["latitude"].values, pre_strided=True
                    )

                if plot_individual_members:
                    for mem_num, m_fields in zip(member_numbers, member_fields_for_hour):
                        mem_tag = f"GEFS_MEM{mem_num:02d}"
                        m_fields["title_label"] = f"GEFS Member {mem_num:02d}"
                        mem_payload = _pack_plot_payload(m_fields, x_projected, y_projected, extents, stride=1, up_factor=up_factor)
                        pending_plot_futures.append(
                            plot_pool.submit(_worker_render_10panel, mem_tag, "gefs", mem_payload, date_for_filename, FCST_period)
                        )

                ens_stat_outputs = compute_ensemble_statistics_fields(
                    member_fields_for_hour, percentiles=percentiles, prefix="GEFS_ENS", label_name="GEFS"
                )
                for out_tag, out_fields in ens_stat_outputs.items():
                    plot_payload = _pack_plot_payload(out_fields, x_projected, y_projected, extents, stride=1, up_factor=up_factor)
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_10panel, out_tag, "gefs", plot_payload, date_for_filename, FCST_period)
                    )
                    pending_plot_futures.append(
                        plot_pool.submit(_worker_render_4panel, out_tag, "gefs", plot_payload, date_for_filename, FCST_period)
                    )
                del ens_stat_outputs, member_fields_for_hour

            still_running = []
            for p_fut in pending_plot_futures:
                if p_fut.done():
                    try:
                        print(f"  {p_fut.result()}")
                    except Exception as plot_err:
                        print(f"Warning: Plot worker error: {plot_err}")
                else:
                    still_running.append(p_fut)
            pending_plot_futures = still_running

            if FCST_period % 12 == 0:
                gc.collect()

            print(
                f"[HOUR F{FCST_period:03d}] WaitDL: {t_dl_done - t_hr_start:.2f}s | "
                f"Decode+Physics+Stats: {t_phys_done - t_dl_done:.2f}s | "
                f"In-Flight Plots: {len(pending_plot_futures)}"
            )

        if pending_plot_futures:
            print(f"\nWaiting for final {len(pending_plot_futures)} background plot jobs to finish...")
            for p_fut in as_completed(pending_plot_futures):
                try:
                    print(f"  {p_fut.result()}")
                except Exception as plot_err:
                    print(f"Warning: Plot worker error: {plot_err}")

    print("\n--- Running Final Cleanup Sweep & Sync ---")
    all_output_models = ["GEFS_ENS_MEAN"] + pct_tags + (list(members) if plot_individual_members else [])
    for out_model in all_output_models:
        _sync_folder_to_shared_drive(out_model, "gefs", date_for_filename)

    if WORK_TMP_DIR.exists():
        shutil.rmtree(WORK_TMP_DIR, ignore_errors=True)
    print(f"GEFS Ensemble Mean & Percentiles processing complete. Outputs saved in: {BASE_OUTPUT_DIR}")


if __name__ == "__main__":
    Modela = os.environ.get("MBG_MODEL", "RRFS_ENSEMBLE")
    num_periods = int(os.environ.get("MBG_FCST_PERIODS", "60"))
    plot_members = os.environ.get("MBG_PLOT_MEMBERS", "false").lower() == "true"
    model_upper = Modela.upper()

    if model_upper == "RRFS_ENSEMBLE":
        run_rrfs_ensemble_pipeline(
            members=["RRFS_MEM01", "RRFS_MEM02", "RRFS_MEM03", "RRFS_MEM04", "RRFS_MEM05"],
            num_fcst_periods=num_periods,
            plot_individual_members=plot_members,
           # percentiles=(25, 50, 75),
            percentiles=(25, 75),
            prefetch_hours=4,
        )
        sys.exit(0)

    if model_upper in ("ECMWF_ENSEMBLE", "ECMWF_ENS"):
        ecmwf_periods = int(os.environ.get("MBG_FCST_PERIODS", "28"))
        run_ecmwf_ensemble_pipeline(
            num_fcst_periods=ecmwf_periods,
            plot_individual_members=plot_members,
           # percentiles=(25, 50, 75),
            percentiles=(25, 75),
            prefetch_hours=4,
        )
        sys.exit(0)

    if model_upper in ("GEPS_ENSEMBLE", "GEPS_ENS", "GEM_ENSEMBLE", "GEM_ENS"):
        geps_periods = int(os.environ.get("MBG_FCST_PERIODS", "28"))
        run_geps_ensemble_pipeline(
            num_fcst_periods=geps_periods,
            plot_individual_members=plot_members,
           # percentiles=(25, 50, 75),
            percentiles=(25, 75),
            prefetch_hours=4,
        )
        sys.exit(0)

    if model_upper in ("GEFS_ENSEMBLE", "GEFS_ENS"):
        gefs_periods = int(os.environ.get("MBG_FCST_PERIODS", "28"))
        run_gefs_ensemble_pipeline(
            num_fcst_periods=gefs_periods,
            plot_individual_members=plot_members,
           # percentiles=(25, 50, 75),
            percentiles=(25, 75),
            prefetch_hours=4,
        )
        sys.exit(0)

    is_rrfs, rrfs_member = _parse_rrfs_member(model_upper)
    is_gefs, gefs_member = _parse_gefs_member(model_upper)

    model_map = {
        "NAM": ("nam", "awphys", None),
        "NAM_NEST": ("nam", "conusnest.hiresf", None),
        "GFS": ("gfs", "pgrb2.0p25", None),
        "RAP": ("rap", "awp130pgrb", None),
        "HRRR": ("hrrr", "prs", None),
        "RRFS": ("rrfs", "prslev", "conus"),
        "RRFS_MEM01": ("rrfs", "prslevnomads", "conus"),
        "RRFS_MEM02": ("rrfs", "prslevnomads", "conus"),
        "RRFS_MEM03": ("rrfs", "prslevnomads", "conus"),
        "RRFS_MEM04": ("rrfs", "prslevnomads", "conus"),
        "RRFS_MEM05": ("rrfs", "prslevnomads", "conus"),
        "ECMWF_HRES": ("ifs", "oper", None),
        "ECMWF": ("ifs", "oper", None),
        "GEM": ("gdps", "15km", None),
        "GDPS": ("gdps", "15km", None),
        "HRDPS": ("hrdps", "continental/2.5km", None),
        "GEFS_MEAN": ("gefs", "atmos.5", None),
        **{k: ("gefs", "atmos.5", None) for k in GEFS_ENSEMBLE_MEMBERS},
    }

    if model_upper not in model_map:
        print(f"Unsupported model '{Modela}'. Exiting.")
        sys.exit(1)

    h_model, h_product, h_domain = model_map[model_upper]

    print(f"Searching for the latest available {model_upper} model run...")
    try:
        if model_upper in ("GEM", "GDPS", "HRDPS"):
            prod_code = "HRDPS" if model_upper == "HRDPS" else "GDPS"
            model_run_date, date_for_filename, resolved_url = _find_latest_msc_run(prod_code)
            print(f"Latest {model_upper} run found: {model_run_date} UTC ({resolved_url})")
        elif rrfs_member is not None:
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            model_run_date = None
            for hr_back in range(0, 25):
                cand_dt = (now_utc - timedelta(hours=hr_back)).replace(minute=0, second=0, microsecond=0)
                if cand_dt.hour not in (0, 6, 12, 18):
                    continue
                H_test = Herbie(
                    cand_dt,
                    model="rrfs",
                    product="prslevnomads",
                    domain="conus",
                    member=rrfs_member,
                    fxx=0,
                    priority=["aws"],
                )
                if H_test.grib is not None:
                    model_run_date = pd.to_datetime(cand_dt)
                    date_for_filename = model_run_date.strftime('%Y%m%d_%H')
                    break

            if model_run_date is None:
                raise RuntimeError(f"No RRFS ensemble member {rrfs_member} run found in the last 24h.")

            print(f"Latest {model_upper} run found: {model_run_date} UTC")
        elif model_upper in ("RAP", "HRRR", "RRFS"):
            allowed_cycles = (3, 9, 15, 21) if model_upper == "RAP" else (0, 6, 12, 18)
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            model_run_date = None
            for hr_back in range(0, 25):
                cand_dt = (now_utc - timedelta(hours=hr_back)).replace(minute=0, second=0, microsecond=0)
                if cand_dt.hour not in allowed_cycles:
                    continue
                check_kwargs = {
                    "model": h_model,
                    "product": h_product,
                    "fxx": 0,
                    "priority": ["aws"],
                    "save_dir": str(WORK_TMP_DIR / "probe"),
                }
                if h_domain:
                    check_kwargs["domain"] = h_domain
                H_test = Herbie(cand_dt, **check_kwargs)
                if H_test.grib is not None:
                    model_run_date = pd.to_datetime(cand_dt)
                    date_for_filename = model_run_date.strftime('%Y%m%d_%H')
                    break

            if model_run_date is None:
                raise RuntimeError(f"No extended {model_upper} cycle {allowed_cycles} found on AWS in the last 24h.")

            print(f"Latest extended {model_upper} run found: {model_run_date} UTC")
        else:
            latest_kwargs = {"model": h_model, "product": h_product, "fxx": 0, "periods": 12}
            if h_domain:
                latest_kwargs["domain"] = h_domain
            if model_upper in ("ECMWF_HRES", "ECMWF"):
                latest_kwargs["resolution"] = "0p25"
                latest_kwargs["priority"] = ["aws", "google", "ecmwf"]
            elif model_upper == "GEFS_MEAN":
                latest_kwargs["member"] = "mean"
            elif gefs_member is not None:
                latest_kwargs["member"] = gefs_member

            H_latest = HerbieLatest(**latest_kwargs)
            model_run_date = pd.to_datetime(H_latest.date)
            date_for_filename = model_run_date.strftime('%Y%m%d_%H')
            print(f"Latest {model_upper} run found: {model_run_date} UTC")
    except Exception as e:
        print(f"Could not automatically locate a recent {model_upper} run: {e}")
        sys.exit(1)

    NUM_of_FCST_PERIODS = num_periods
    NUM_of_FCST_HOURS = (
        NUM_of_FCST_PERIODS * 1
        if (model_upper in ("RAP", "HRRR", "NAM_NEST", "HRDPS") or is_rrfs)
        else NUM_of_FCST_PERIODS * 3
    )

    SN_AmountTotal = 0.0
    FZRA_AmountTotal = 0.0
    ProbIceTimePrior = 0.0
    TPTimePrior = None
    Multiplier3 = 0
    Multiplier6 = 0
    Multiplier12 = 0

    if model_upper in ("HRRR", "RAP", "NAM_NEST", "HRDPS") or is_rrfs:
        hours_to_process = list(range(0, NUM_of_FCST_HOURS + 1))
    else:
        hours_to_process = list(range(0, NUM_of_FCST_HOURS + 1, 3))

    print(f"\n--- Starting Multi-Stream Prefetched Pipeline for {Modela} ---")
    PREFETCH_WINDOW = 4 if model_upper in ("ECMWF_HRES", "ECMWF", "GEM", "GDPS", "HRDPS") else 8

    with ThreadPoolExecutor(max_workers=PREFETCH_WINDOW) as prefetch_executor:
        futures_queue = {
            hr: prefetch_executor.submit(fetch_forecast_dataset, hr, model_run_date, date_for_filename, Modela)
            for hr in hours_to_process[:PREFETCH_WINDOW]
        }

        for idx, FCST_period in enumerate(hours_to_process):
            t_start = time.perf_counter()
            print(f"\n[STREAM] Retrieving Prefetched Forecast Hour: {FCST_period}")

            raw_payload, Modelb = futures_queue.pop(FCST_period).result()
            ds_current = _decode_payload_on_main_thread(raw_payload, model_upper, rrfs_stride=1)
            t_fetch = time.perf_counter()

            next_window_idx = idx + PREFETCH_WINDOW
            if next_window_idx < len(hours_to_process):
                next_hr = hours_to_process[next_window_idx]
                futures_queue[next_hr] = prefetch_executor.submit(
                    fetch_forecast_dataset, next_hr, model_run_date, date_for_filename, Modela
                )

            if ds_current is None:
                print(f"Skipping hour {FCST_period} due to a missing/corrupted download asset.")
                TPTimePrior = None
                continue

            print("FCSTPeriod", FCST_period)
            Multiplier3, Multiplier6, Multiplier12, current_step_tp, SN_AmountTotal, FZRA_AmountTotal, current_step_prob_ice = Looping_Model_Times(
                Modela, Modelb, ds_current, date_for_filename, FCST_period,
                Multiplier3, Multiplier6, Multiplier12, TPTimePrior,
                SN_AmountTotal, FZRA_AmountTotal, ProbIceTimePrior
            )
            t_loop = time.perf_counter()

            TPTimePrior = current_step_tp
            ProbIceTimePrior = current_step_prob_ice

            if model_upper == "NAM_NEST" and FCST_period > 0:
                Multiplier3 += 1 / 3
                if Multiplier3 - math.floor(Multiplier3) >= 0.99:
                    Multiplier3 = math.ceil(Multiplier3)
                if Multiplier3 - math.floor(Multiplier3) <= 0.01:
                    Multiplier3 = math.floor(Multiplier3)
            elif model_upper == "NAM" and FCST_period > 0:
                Multiplier12 += 1 / 4
                if Multiplier12 - math.floor(Multiplier12) >= 0.99:
                    Multiplier12 = math.ceil(Multiplier12)
                if Multiplier12 - math.floor(Multiplier12) <= 0.01:
                    Multiplier12 = math.floor(Multiplier12)
            elif model_upper in ("GFS", "GEFS_MEAN") and FCST_period > 0:
                Multiplier6 = round(Multiplier6 + 0.5, 2)

            del ds_current
            t_end = time.perf_counter()
            print(f"[TIMING F{FCST_period:03d}] Fetch/Download: {t_fetch - t_start:.2f}s | Physics+Plot: {t_loop - t_fetch:.2f}s | Cleanup: {t_end - t_loop:.2f}s")
            gc.collect()

    print("\n--- Running Final Cleanup Sweep & Sync ---")
    if 'Modelb' in locals() and 'date_for_filename' in locals():
        _sync_folder_to_shared_drive(Modela, Modelb, date_for_filename)
    print("Processing complete. Workspace storage cleared.")
