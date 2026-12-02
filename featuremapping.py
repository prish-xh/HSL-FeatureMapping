"""Shared code for the HSL feature-mapping notebooks.

Holds everything that doesn't print results: the camera model, frame geometry, the reference-database
layout, Earth Engine imagery, query-photo rendering, and the matching helpers. The notebooks use it like this:

    import featuremapping as fm
    fm.use_mode("mini")            # or "full"
    from featuremapping import *   # bring the constants and helpers into the notebook

The notebooks' Mode cell reloads this file, so after editing it rerun that cell and the cells below it.
"""
import json
import math
import os
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from glob import glob

import cv2
import ee
import numpy as np
import pandas as pd
from PIL import Image
from global_land_mask import globe
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree

PROJECT = "featuremappingdataset"               # Google Earth Engine cloud project

# =====================================================================================================
# Modes: "mini" is a small test region for trying the algorithm quickly; "full" covers all land
# =====================================================================================================
MODES = {
    "mini": {"data_dir": os.path.join("dataset", "mini"), "region": (40, 50, -125, -110),
             # ocean photos are taken just offshore, since the land region has no open ocean big enough
             "ocean_region": (40, 50, -140, -126),
             "n_queries": {"land": 5, "coast": 5, "ocean": 2}, "n_ocean_tiles": 0,
             "description": "Pacific Northwest test region (40-50 N, 125-110 W)"},
    "full": {"data_dir": os.path.join("dataset", "full"), "region": None, "ocean_region": None,
             "n_queries": {"land": 14, "coast": 5, "ocean": 1}, "n_ocean_tiles": 10,
             "description": "all land on Earth"},
}

def use_mode(mode):
    """Point every helper at the mini or full dataset (folders, region, and how many queries to make)."""
    global MODE, DATA_DIR, REF_DIR, QUERY_DIR, REF_REGION, OCEAN_REGION, N_QUERIES, N_OCEAN_TILES
    cfg = MODES[mode]
    MODE, DATA_DIR = mode, cfg["data_dir"]
    REF_DIR = os.path.join(DATA_DIR, "reference")   # <lens>/<frame_id>_rgb.png, _valid.png, .json, _sift<n>.npz
    QUERY_DIR = os.path.join(DATA_DIR, "queries")   # <lens>/<query_id>_rgb.png, _valid.png, .json
    REF_REGION = cfg["region"]                      # (lat_min, lat_max, lon_min, lon_max), or None for all land
    OCEAN_REGION = cfg["ocean_region"]              # where ocean query photos come from (None = REF_REGION)
    N_QUERIES = dict(cfg["n_queries"])              # query photos per lens, lighting condition, and surface class
    N_OCEAN_TILES = cfg["n_ocean_tiles"]            # open-ocean reference frames kept per lens

def describe_mode():
    return (f"Mode '{MODE}': {MODES[MODE]['description']}\n"
            f"  reference database: {REF_DIR}\n  query photos:       {QUERY_DIR}\n"
            f"  queries per lens and lighting: {N_QUERIES}")

# =====================================================================================================
# Camera and lenses
# =====================================================================================================
# Both cameras share one sensor; the lenses differ in focal length, so FOUND sees a wide area at
# coarse resolution and LOST sees a narrow area at fine resolution.
CAMERA_MODEL = {
    "altitude_km": 420.0,
    "pixel_pitch_mm": 3.45e-3,
    "resolution_px": (2064, 1544),
    "sensor_color": True,
    "bayer_pattern": "RGGB",
    "bit_depth": 12,
    "exposure_ms": 5.0,
    "analog_gain": 1.0,
    "downlink_format": "JPEG",
    "render_oversample_factor": 2,
    "lenses": {
        "FOUND": {"focal_length_mm": 5.9, "f_number": 2.8,
                  "distortion_coefficients": None, "blur_sigma_px": 0.8,
                  "vignetting_strength": 0.30, "noise_std_8bit": 3.0, "jpeg_quality": 85},
        "LOST": {"focal_length_mm": 15.7, "f_number": 2.8,
                 "distortion_coefficients": None, "blur_sigma_px": 0.8,
                 "vignetting_strength": 0.30, "noise_std_8bit": 3.0, "jpeg_quality": 85},
    },
}
W, H = CAMERA_MODEL["resolution_px"]          # image width and height in pixels

# Ground size of one pixel straight down: altitude x pixel size / focal length (FOUND ~245 m, LOST ~92 m).
# Reference maps are saved at exactly this resolution so a photo and its map line up at scale ~1.
LENSES = {
    name: int(CAMERA_MODEL["altitude_km"] * 1000 * CAMERA_MODEL["pixel_pitch_mm"]
              / config["focal_length_mm"])
    for name, config in CAMERA_MODEL["lenses"].items()
}
CAMERA_EFFECTS = True         # add blur, vignetting, noise, and JPEG compression to query photos
CAMERA_MAX_AUTO_GAIN = 16.0   # auto-exposure brightens dim sunset photos, amplifying the sensor noise too

# Imagery date ranges. The reference database uses each hemisphere's summer; queries use the other season,
# so every query is a different acquisition from the map it is matched against.
SEASONS = {"jun-aug": ("2024-06-01", "2024-09-01"), "dec-feb": ("2023-12-01", "2024-03-01")}
SEED = 0                      # fixes every random choice, so reruns produce the same frames and queries

# Surface class of a frame from the land fraction of its footprint (global_land_mask; ice counts as land):
# below 2% land = ocean, above 90% land = land, anything in between = coast
OCEAN_MAX_LAND, LAND_MIN_LAND = 0.02, 0.90

# Reference database: daylight composites, tiled so every land point is inside at least one frame
REF_LENSES = ["FOUND", "LOST"]
REF_OVERLAP = 0.10            # share of a frame's width/height overlapping each neighbour
COVERAGE_SAMPLE_KM = 10       # spacing of the land points used to place frames and check coverage
MIN_SUN_ELEV = 10             # degrees; "day" lighting starts here

def ref_season(lat):
    """Local summer, so polar reference frames are in daylight."""
    return "jun-aug" if lat >= 0 else "dec-feb"

def query_season(lat):
    """Query photos come from the season the reference database does not use."""
    return "dec-feb" if lat >= 0 else "jun-aug"

# Query set: camera-realistic photos at random places, independent of the reference frames
LIGHTING = {"day": (MIN_SUN_ELEV, 90), "sunset": (-6, MIN_SUN_ELEV), "night": (-90, -6)}   # sun elevation, degrees
QUERY_POSE = {"max_rotation_deg": 2.0, "max_altitude_change": 0.02}   # residual error after de-rotating to north-up
NIGHT_FULL_SCALE_RAD = 60.0                                           # VIIRS radiance (nW/cm^2/sr) that saturates a night photo
NIGHT_TINT = np.array([1.0, 0.85, 0.6])                               # colour of artificial lights
TWILIGHT_TINT = np.array([1.0, 0.75, 0.5])                            # colour of the light with the sun on the horizon

# Features stored in the reference database (what the satellite would carry onboard)
FEATURE_COUNT = 4000          # keypoints per frame: more keypoints = more matches, but a bigger database

# =====================================================================================================
# Frame geometry
# =====================================================================================================
R_KM = 6371.0                                  # mean Earth radius, for quick spherical estimates
A_WGS, B_WGS = 6378137.0, 6356752.314245      # WGS84 ellipsoid radii (equator, pole), for exact geometry
E2 = 1 - (B_WGS / A_WGS) ** 2
PHOTO_CENTRE = np.array([[[W / 2 - 0.5, H / 2 - 0.5]]])     # image centre in OpenCV pixel coordinates
_ECEF_TO_GEO = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)   # Earth-centred x/y/z -> lat/lon

# ---------- reference frames: north-up maps ----------
# Each reference frame gets its own map projection centred on the frame. Earth Engine renders the image on
# this projection, and pyproj uses the same definition, so pixel <-> lat/lon conversions match exactly.
def frame_wkt(lat, lon):
    """Azimuthal equidistant projection centred on a frame: north-up, true distances from the centre."""
    return ('PROJCS["frame",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Azimuthal_Equidistant"],'
            f'PARAMETER["latitude_of_center",{lat:.8f}],PARAMETER["longitude_of_center",{lon:.8f}],'
            'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]')

@lru_cache(maxsize=4096)
def frame_crs(lat, lon):
    """(projected -> lon/lat, lon/lat -> projected) transformers for a frame centre."""
    crs = CRS.from_wkt(frame_wkt(lat, lon))
    return (Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
            Transformer.from_crs("EPSG:4326", crs, always_xy=True))

def map_transform(gsd, width=W, height=H):
    """North-up pixel grid (Earth Engine affine) with the frame centre at projected (0, 0)."""
    return [gsd, 0.0, -gsd * width / 2, 0.0, -gsd, gsd * height / 2]

# ---------- query photos: a pinhole camera looking straight down ----------
# A photo pixel is a ray from the satellite through the lens; where that ray hits the Earth is the ground
# point the pixel sees. Doing this exactly (instead of treating the photo as a flat map) reproduces the
# Earth-curvature distortion of the real lenses: about 21 px at FOUND's corners and 3 px for LOST.
def geodetic_to_ecef(lat, lon, h=0.0):
    la, lo = np.radians(lat), np.radians(lon)
    n = A_WGS / np.sqrt(1 - E2 * np.sin(la) ** 2)
    return np.stack([(n + h) * np.cos(la) * np.cos(lo), (n + h) * np.cos(la) * np.sin(lo),
                     (n * (1 - E2) + h) * np.sin(la)], axis=-1)

def camera_axes(meta):
    """Satellite position (ECEF, m) and camera axes: image right, image down, and the boresight (straight down)."""
    la, lo, t = np.radians([meta["center_lat"], meta["center_lon"], meta["rotation_deg"]])
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.cross(up, east)
    S = geodetic_to_ecef(meta["center_lat"], meta["center_lon"], meta["altitude_m"])
    return S, np.cos(t) * east + np.sin(t) * north, np.sin(t) * east - np.cos(t) * north, -up

def pix_to_geo(meta, xy):
    """Pixel coordinates (N x 2, OpenCV convention) in a reference frame or query photo -> (lat, lon) arrays."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if meta["projection"] == "camera":
        # build each pixel's ray direction from the camera axes, then intersect it with the ellipsoid
        S, right, down, bore = camera_axes(meta)
        f = meta["focal_px"]
        d = (((xy[:, 0] - (W / 2 - 0.5)) / f)[:, None] * right
             + ((xy[:, 1] - (H / 2 - 0.5)) / f)[:, None] * down + bore)
        k = np.array([1 / A_WGS, 1 / A_WGS, 1 / B_WGS])           # scale the ellipsoid to a unit sphere
        s, dk = S * k, d * k
        qa, qb, qc = (dk * dk).sum(1), 2 * dk @ s, s @ s - 1
        t = (-qb - np.sqrt(np.maximum(qb ** 2 - 4 * qa * qc, 0))) / (2 * qa)
        P = S + t[:, None] * d
        lon, lat, _ = _ECEF_TO_GEO.transform(P[:, 0], P[:, 1], P[:, 2])
    else:
        # reference frame: pixel -> projected metres (affine grid) -> lat/lon; +0.5 moves to the pixel centre
        a, b, x0, d, e, y0 = meta["transform"]
        c, r = xy[:, 0] + 0.5, xy[:, 1] + 0.5
        lon, lat = frame_crs(float(meta["center_lat"]), float(meta["center_lon"]))[0].transform(
            a * c + b * r + x0, d * c + e * r + y0)
    return np.asarray(lat, float), np.asarray(lon, float)

def geo_to_pix(meta, lat, lon):
    """(lat, lon) -> pixel coordinates (N x 2, OpenCV convention) in a reference frame or query photo."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    if meta["projection"] == "camera":
        # vector from the satellite to the ground point, expressed in camera axes, then the pinhole projection
        S, right, down, bore = camera_axes(meta)
        v = geodetic_to_ecef(lat, lon) - S
        z = v @ bore
        f = meta["focal_px"]
        return np.c_[W / 2 - 0.5 + f * (v @ right) / z, H / 2 - 0.5 + f * (v @ down) / z]
    a, b, x0, d, e, y0 = meta["transform"]
    x, y = frame_crs(float(meta["center_lat"]), float(meta["center_lon"]))[1].transform(lon, lat)
    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    det = a * e - b * d
    return np.c_[(e * dx - b * dy) / det - 0.5, (a * dy - d * dx) / det - 0.5]

def ref_to_photo(ref, q, pts):
    """Exact positions in a query photo of reference-frame pixels (N x 2), from their geometry."""
    return geo_to_pix(q, *pix_to_geo(ref, pts))

# ---------- spherical helpers for layout and sampling (well under 1% from the exact projection) ----------
def unit_vec(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

def km_between(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(np.subtract(lon2, lon1))
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return R_KM * np.arccos(np.clip(c, -1, 1))

def local_xy_km(lat0, lon0, lat, lon):
    """East/north offsets (km) of points from frame centres on an azimuthal equidistant projection."""
    p0, p1, dl = np.radians(lat0), np.radians(lat), np.radians(np.subtract(lon, lon0))
    c = np.arccos(np.clip(np.sin(p0) * np.sin(p1) + np.cos(p0) * np.cos(p1) * np.cos(dl), -1, 1))
    th = np.arctan2(np.sin(dl) * np.cos(p1), np.cos(p0) * np.sin(p1) - np.sin(p0) * np.cos(p1) * np.cos(dl))
    return R_KM * c * np.sin(th), R_KM * c * np.cos(th)

def local_to_geo(lat0, lon0, x, y):
    """Inverse of local_xy_km."""
    c, th, p0 = np.hypot(x, y) / R_KM, np.arctan2(x, y), np.radians(lat0)
    lat = np.arcsin(np.clip(np.sin(p0) * np.cos(c) + np.cos(p0) * np.sin(c) * np.cos(th), -1, 1))
    lon = np.radians(lon0) + np.arctan2(np.sin(th) * np.sin(c) * np.cos(p0), np.cos(c) - np.sin(p0) * np.sin(lat))
    return np.degrees(lat), (np.degrees(lon) + 180) % 360 - 180

def footprint_land_fraction(lat0, lon0, gsd, nx=41, ny=31, chunk=2000):
    """Land share of frame footprints centred at (lat0, lon0), sampled on an nx x ny grid."""
    w, h = W * gsd / 1000, H * gsd / 1000
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(h / 2, -h / 2, ny))
    lat0, lon0 = np.atleast_1d(np.asarray(lat0, float)), np.atleast_1d(np.asarray(lon0, float))
    out = np.empty(len(lat0))
    for s in range(0, len(lat0), chunk):
        la, lo = local_to_geo(lat0[s:s + chunk, None, None], lon0[s:s + chunk, None, None], x, y)
        out[s:s + chunk] = globe.is_land(la, lo).mean(axis=(1, 2))
    return out

def surface_class(land_frac):
    return "ocean" if land_frac < OCEAN_MAX_LAND else "land" if land_frac > LAND_MIN_LAND else "coast"

def in_region(lat, lon, region=None):
    region = REF_REGION if region is None else region
    if region is None:
        return np.ones(np.shape(lat), bool)
    la0, la1, lo0, lo1 = region
    return (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)

def random_points(n, rng, region=None):
    """Points spread uniformly over the sphere (or over `region`, by default REF_REGION when it is set)."""
    region = region if region is not None else REF_REGION
    la0, la1, lo0, lo1 = region if region is not None else (-90, 90, -180, 180)
    lat = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(la0)), np.sin(np.radians(la1)), n)))
    return lat, rng.uniform(lo0, lo1, n)

def fibonacci_points(spacing_km):
    """Nearly evenly spaced points covering the whole sphere."""
    n = int(4 * np.pi * R_KM ** 2 / spacing_km ** 2)
    i = np.arange(n) + 0.5
    lat = np.degrees(np.arcsin(1 - 2 * i / n))
    lon = (np.degrees(np.pi * (1 + 5 ** 0.5) * i) + 180) % 360 - 180
    return lat, lon

# ---------- sun ----------
# Used to pick when each query photo is taken, so it falls in the requested lighting (day, sunset, night).
def sun_position(lat, lon, times):
    """Approximate sun elevation and azimuth (degrees; azimuth clockwise from north)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    doy = np.array([t.timetuple().tm_yday for t in times])
    hr = np.array([t.hour + t.minute / 60 + t.second / 3600 for t in times])
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    cz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    elev = 90 - np.degrees(np.arccos(np.clip(cz, -1, 1)))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi))) + 180
    return elev, az % 360

def pick_capture_time(lat, lon, season, elev_range, rng, tries=10):
    """A random time in the season when the sun's elevation at (lat, lon) is inside elev_range, or None."""
    start, end = (datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in SEASONS[season])
    for _ in range(tries):
        # try a random day, check the sun every 10 minutes, and pick one of the times that fits
        day = start + timedelta(days=int(rng.integers((end - start).days)))
        times = [day + timedelta(minutes=10 * k) for k in range(144)]
        elev, az = sun_position(np.full(144, lat), np.full(144, lon), times)
        ok = np.flatnonzero((elev >= elev_range[0]) & (elev < elev_range[1]))
        if len(ok):
            k = int(rng.choice(ok))
            return times[k], float(elev[k]), float(az[k])
    return None

# =====================================================================================================
# Reference database layout
# =====================================================================================================
# How this works:
#   1. Lay frames in latitude rows from pole to pole, overlapping their neighbours by REF_OVERLAP.
#   2. Sprinkle land points every COVERAGE_SAMPLE_KM over the globe (or REF_REGION).
#   3. Find which frames contain each land point. Any uncovered point gets an extra frame centred on it.
#   4. Keep only frames that contain land, plus a few pure-ocean frames, and label each land/coast/ocean.
def frame_layout(gsd):
    """Rows of frames from pole to pole, with columns spaced for each row's equatorward edge."""
    w, h = W * gsd / 1000 * (1 - REF_OVERLAP), H * gsd / 1000 * (1 - REF_OVERLAP)   # step between frames, km
    dlat = np.degrees(h / R_KM)
    lats, lons = [], []
    for lat in np.arange(-90 + dlat / 2, 90, dlat):
        # rows near the poles are shorter, so they need fewer frames to go around the globe
        edge = max(abs(lat) - dlat / 2, 0.0)
        n = max(1, math.ceil(2 * np.pi * R_KM * np.cos(np.radians(edge)) / w))
        lats += [lat] * n
        lons += list(-180 + (np.arange(n) + 0.5) * 360 / n)
    return np.array(lats), np.array(lons)

def frames_containing(flat, flon, gsd, lat, lon, margin=0.98, chunk=200_000):
    """(point index, frame index) pairs where a point lies inside a frame (footprint shrunk by `margin`)."""
    hw, hh = W * gsd / 2000 * margin, H * gsd / 2000 * margin
    tree = cKDTree(unit_vec(flat, flon))       # fast "which frame centres are near this point" lookup
    pis, fis = [], []
    for s in range(0, len(lat), chunk):
        # candidate frames: centres within half a frame diagonal of the point
        cand = tree.query_ball_point(unit_vec(lat[s:s + chunk], lon[s:s + chunk]), np.hypot(hw, hh) / R_KM)
        n = np.fromiter((len(c) for c in cand), int, len(cand))
        if not n.sum():
            continue
        pi = np.repeat(np.arange(s, s + len(cand)), n)
        fi = np.fromiter((f for c in cand for f in c), int, n.sum())
        # exact test: is the point inside the frame's rectangle?
        x, y = local_xy_km(flat[fi], flon[fi], lat[pi], lon[pi])
        keep = (np.abs(x) <= hw) & (np.abs(y) <= hh)
        pis.append(pi[keep]); fis.append(fi[keep])
    if not pis:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(pis), np.concatenate(fis)

def land_points():
    """Evenly spaced land points (every COVERAGE_SAMPLE_KM) inside REF_REGION, used to place and check frames."""
    lat, lon = fibonacci_points(COVERAGE_SAMPLE_KM)
    keep = in_region(lat, lon)
    lat, lon = lat[keep], lon[keep]
    keep = globe.is_land(lat, lon)
    return lat[keep], lon[keep]

def build_tiles(lens, lat, lon):
    """Reference frames for one lens covering every land point (lat, lon), plus N_OCEAN_TILES ocean frames."""
    gsd = LENSES[lens]
    flat, flon = frame_layout(gsd)
    pi, _ = frames_containing(flat, flon, gsd, lat, lon)
    covered = np.zeros(len(lat), bool)
    covered[pi] = True
    # near the poles the corners of neighbouring rows leave small gaps: add frames centred on uncovered points
    gap, extra = np.flatnonzero(~covered), []
    while len(gap):
        i = gap[0]
        extra.append((lat[i], lon[i]))
        inside, _ = frames_containing(lat[[i]], lon[[i]], gsd, lat[gap], lon[gap])
        gap = np.delete(gap, inside)
    if extra:
        flat, flon = np.r_[flat, [e[0] for e in extra]], np.r_[flon, [e[1] for e in extra]]
    pi, fi = frames_containing(flat, flon, gsd, lat, lon)
    land = np.unique(fi)                       # every frame that contains at least one land point

    # a few frames with no land at all, picked at random
    ocean = np.setdiff1d(np.arange(len(flat)), land)
    ocean = np.random.default_rng(SEED).permutation(ocean[in_region(flat[ocean], flon[ocean])])
    chosen = []
    for part in np.array_split(ocean, max(1, len(ocean) // 500)):
        if len(chosen) >= N_OCEAN_TILES:
            break
        frac = footprint_land_fraction(flat[part], flon[part], gsd)
        chosen += list(part[frac < OCEAN_MAX_LAND][:N_OCEAN_TILES - len(chosen)])

    idx = np.r_[land, chosen].astype(int)
    tiles = pd.DataFrame({"lens": lens, "center_lat": flat[idx], "center_lon": flon[idx]})
    # IDs come from the frame centre, so they stay the same across reruns and modes
    tiles.insert(0, "frame_id", [f"{lens[0]}_{a:+06.2f}_{b:+07.2f}" for a, b in zip(tiles.center_lat, tiles.center_lon)])
    tiles["land_frac"] = footprint_land_fraction(tiles.center_lat.values, tiles.center_lon.values, gsd)
    tiles["class"] = [surface_class(f) for f in tiles.land_frac]
    stats = {"lens": lens, "land_points": len(lat), "uncovered_points": len(lat) - len(np.unique(pi)),
             "frames": len(tiles), "gap_fill_frames": len(extra),
             "frame_km": f"{W * gsd / 1000:.0f} x {H * gsd / 1000:.0f}"}
    return tiles, stats

# =====================================================================================================
# Earth Engine imagery
# =====================================================================================================
S2 = "COPERNICUS/S2_SR_HARMONIZED"
LANDSAT = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC08/C02/T2_L2", "LANDSAT/LC09/C02/T1_L2", "LANDSAT/LC09/C02/T2_L2"]
LANDSAT_FILL_LAT = 55                            # Sentinel-2 thins out poleward of this; Tier 2 covers Antarctica to ~82 S
MODIS = "MODIS/061/MOD09A1"                      # 500 m; fills open ocean and the area near the South Pole
VIIRS = "NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG"     # monthly night-lights radiance
DEM = "COPERNICUS/DEM/GLO30_2024_1"
WORLDCOVER = "ESA/WorldCover/v200"
LAND_COVER = {10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up",
              60: "bare/sparse", 70: "snow and ice", 80: "water", 90: "wetland", 95: "mangroves",
              100: "moss and lichen"}

def init_earth_engine():
    # the high-volume endpoint is Google's recommendation for many parallel computePixels requests
    ee.Initialize(project=PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")
    ee.data.setDeadline(EE_DEADLINE_S * 1000)     # a stalled request fails after this long and is retried

# ---------- request concurrency ----------
# Earth Engine allows 40 concurrent requests per project (and 100 requests/s). Every Earth Engine call in
# this module goes through _EE_GATE, so the notebooks can't exceed that, however many frames download at once.
EE_MAX_CONCURRENT = 40
EE_DEADLINE_S = 120            # seconds before a stalled request is abandoned and retried
DOWNLOAD_WORKERS = 10          # frames downloaded at once; their request pieces share the 40 slots
_EE_GATE = __import__("threading").BoundedSemaphore(EE_MAX_CONCURRENT)
_RETRYABLE = ("429", "too many", "quota", "rate limit", "deadline", "timed out", "timeout", "503", "unavailable")

def ee_call(fn, *args, retries=6, **kwargs):
    """Run one Earth Engine request inside the concurrency gate, retrying (with backoff) when it is
    rate-limited or stalls."""
    for attempt in range(retries):
        with _EE_GATE:
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                msg = f"{type(e).__name__} {e}".lower()
                if attempt == retries - 1 or not any(k in msg for k in _RETRYABLE):
                    raise
        __import__("time").sleep(min(60, 2 ** attempt) * (1 + np.random.random()))   # wait outside the gate

def composite(col, bands=("B4", "B3", "B2"), reducer="median"):
    """Median (or mode) of a collection that may be empty; everything is cast to float so the bands match."""
    empty = ee.Image.constant([0] * len(bands)).rename(list(bands)).toFloat().updateMask(0)
    col = col.map(lambda img: img.toFloat()).merge(ee.ImageCollection([empty]))
    return col.median() if reducer == "median" else col.mode()

def frame_image(region, start, end, lat):
    """Seasonal cloud-masked composite: RGB (uint8), Sentinel-2 SCL labels, and a high-resolution coverage flag."""
    # 1. Sentinel-2 (10 m): drop cloudy scenes, mask clouds and shadows per pixel, take the median of the rest
    col = (ee.ImageCollection(S2).filterBounds(region).filterDate(start, end)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)))
    def clear(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        return img.updateMask(ok)
    hires = composite(col.map(clear).select(["B4", "B3", "B2"]))
    # 2. Landsat 8/9 (30 m) fills polar gaps where Sentinel-2 has no imagery
    if abs(lat) >= LANDSAT_FILL_LAT:
        def landsat_clear(img):
            ok = img.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0)    # dilated cloud, cirrus, cloud, cloud shadow
            rgb = img.select(["SR_B4", "SR_B3", "SR_B2"], ["B4", "B3", "B2"]).multiply(0.275).subtract(2000)
            return rgb.updateMask(ok)                                 # rescaled to Sentinel-2 reflectance x 10000
        landsat = ee.ImageCollection(LANDSAT[0])
        for name in LANDSAT[1:]:
            landsat = landsat.merge(ee.ImageCollection(name))
        hires = hires.unmask(composite(landsat.filterBounds(region).filterDate(start, end).map(landsat_clear)))
    # 3. MODIS (500 m) fills whatever is still empty, e.g. open ocean; it is not counted as valid for matching
    modis = (ee.ImageCollection(MODIS).filterDate(start, end)
             .select(["sur_refl_b01", "sur_refl_b04", "sur_refl_b03"], ["B4", "B3", "B2"]).median())
    # camera-like curve: dark land keeps detail and bright snow/ice doesn't saturate
    rgb = hires.unmask(modis).visualize(bands=["B4", "B3", "B2"], min=0, max=10000, gamma=2.2)
    scl = composite(col.select("SCL"), ("SCL",), "mode").unmask(0).toUint8().rename("SCL")
    valid = hires.select("B4").mask().gt(0).unmask(0).toUint8().rename("valid")      # 1 where Sentinel-2/Landsat exist
    return rgb.addBands(scl).addBands(valid)

def night_image(start, end):
    """VIIRS Day/Night Band radiance (nW/cm^2/sr), median of the season's monthly composites."""
    return ee.ImageCollection(VIIRS).filterDate(start, end).select("avg_rad").median().unmask(0).rename("rad").toFloat()

def hillshade(sun_elev, sun_az):
    """Terrain shading (0-255) for the sun's position; ocean gets the flat-ground value."""
    dem = ee.ImageCollection(DEM).select("DEM")
    dem = dem.mosaic().setDefaultProjection(dem.first().projection())
    elev = max(float(sun_elev), 0.5)
    flat = int(round(255 * np.sin(np.radians(elev))))
    return ee.Terrain.hillshade(dem, float(sun_az), elev).unmask(flat).rename("shade").toUint8()

_PIECES = ThreadPoolExecutor(max_workers=EE_MAX_CONCURRENT)   # request pieces run in parallel, up to the 40-request limit

def fetch(image, grid, tiles=1):
    """Pixels on a frame grid (centre, size, and affine transform), requested as tiles x tiles pieces."""
    a, b, x0, d, e, y0 = grid["transform"]
    wkt = frame_wkt(float(grid["center_lat"]), float(grid["center_lon"]))
    def piece(r, c):
        # each piece is its own request; the affine translation is shifted to that piece's top-left pixel
        return ee_call(ee.data.computePixels, {
            "expression": image, "fileFormat": "NUMPY_NDARRAY",
            "grid": {"dimensions": {"width": len(c), "height": len(r)},
                     "affineTransform": {"scaleX": a, "shearX": b, "translateX": x0 + a * c[0] + b * r[0],
                                         "shearY": d, "scaleY": e, "translateY": y0 + d * c[0] + e * r[0]},
                     "crsWkt": wkt}})
    rows = [[_PIECES.submit(piece, r, c) for c in np.array_split(np.arange(grid["width"]), tiles)]
            for r in np.array_split(np.arange(grid["height"]), tiles)]
    return np.concatenate([np.concatenate([f.result() for f in row], axis=1) for row in rows], axis=0)

def fetch_retry(image, grid, bytes_per_px=5):
    """Request in pieces of about 8 MB (fast for Earth Engine); split further if it still runs out of memory."""
    tiles = max(1, math.ceil(math.sqrt(grid["width"] * grid["height"] * bytes_per_px / 8e6)))
    for t in (tiles, tiles * 2, tiles * 4):
        try:
            return fetch(image, grid, t)
        except ee.EEException as e:
            msg = str(e).lower()
            if "memory" not in msg and "timed out" not in msg and "too large" not in msg:
                raise
            print(f"      too large as {t}x{t}, retrying in smaller tiles")
    raise RuntimeError(f"still too large after splitting into {tiles * 4}x{tiles * 4} tiles")

# =====================================================================================================
# Saving and loading frames
# =====================================================================================================
CLOUD_CLASSES = [3, 8, 9, 10]        # Sentinel-2 SCL: cloud shadow, medium/high cloud, cirrus

def scene_stats(arr):
    """High-resolution coverage and cloud/snow shares of a fetched frame (cloud and snow from Sentinel-2 SCL)."""
    scl = arr["SCL"]
    return {"hires_coverage": round(float((arr["valid"] > 0).mean()), 4),
            "cloud_frac": round(float(np.isin(scl, CLOUD_CLASSES).mean()), 4),
            "snow_frac": round(float((scl == 11).mean()), 4)}

def rgb_of(arr):
    return np.dstack([arr["vis-red"], arr["vis-green"], arr["vis-blue"]]).astype(np.uint8)

def save_frame(folder, name, rgb, valid, meta):
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, name)
    Image.fromarray(rgb).save(base + "_rgb.png")
    Image.fromarray(((valid > 0) * 255).astype(np.uint8)).save(base + "_valid.png")
    with open(base + ".json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

def load_frame(folder, name):
    base = os.path.join(folder, name)
    with open(base + ".json") as f:
        meta = json.load(f)
    return np.array(Image.open(base + "_rgb.png").convert("RGB")), np.array(Image.open(base + "_valid.png")), meta

def read_meta(folder, lens, name):
    """A frame's JSON metadata, or None if it hasn't been downloaded."""
    path = os.path.join(folder, lens, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def valid_mask(valid):
    """Only where there is high-resolution imagery, kept away from the seams."""
    return cv2.erode(((valid > 0) * 255).astype(np.uint8), np.ones((15, 15), np.uint8))

def write_index(folder, df):
    """index.csv listing the frames of the current mode (the notebooks load exactly these)."""
    os.makedirs(folder, exist_ok=True)
    df.drop(columns=["transform"], errors="ignore").to_csv(os.path.join(folder, "index.csv"), index=False)

def load_set(folder):
    """Metadata of every frame listed in a folder's index.csv, as written by the download notebooks."""
    index = os.path.join(folder, "index.csv")
    if not os.path.exists(index):
        raise FileNotFoundError(f"{index} not found - run the download notebook for mode '{MODE}' first")
    listed = pd.read_csv(index)
    id_col = "frame_id" if "frame_id" in listed.columns else "query_id"
    return pd.DataFrame([read_meta(folder, lens, name) for lens, name in zip(listed.lens, listed[id_col])])

# =====================================================================================================
# Downloading
# =====================================================================================================
def run_jobs(jobs, fn, label, workers=None, every=25):
    """Run download jobs in parallel (DOWNLOAD_WORKERS at once); print progress and every failure."""
    workers = workers or DOWNLOAD_WORKERS
    done = failed = 0
    t0 = __import__("time").perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                f.result()
                done += 1
            except Exception as e:
                failed += 1
                job = futures[f]
                print(f"  {label} {job.get('frame_id', job.get('query_id'))} FAILED - {e}")
            if i % every == 0 or i == len(jobs):
                rate = (__import__("time").perf_counter() - t0) / i
                print(f"[{i}/{len(jobs)}] {label}: {done} saved, {failed} failed "
                      f"({rate:.1f} s each, about {rate * (len(jobs) - i) / 60:.0f} min left)")

def ref_meta(t):
    gsd = LENSES[t["lens"]]
    return {"frame_id": t["frame_id"], "set": "reference", "lens": t["lens"], "season": ref_season(t["center_lat"]),
            "projection": "aeqd", "gsd_m": gsd, "width": W, "height": H,
            "center_lat": float(t["center_lat"]), "center_lon": float(t["center_lon"]),
            "transform": map_transform(gsd), "land_frac": round(float(t["land_frac"]), 4), "class": t["class"]}

def download_reference(t):
    """Fetch one reference frame from Earth Engine and save it."""
    meta = ref_meta(t)
    region = ee.Geometry.Point([meta["center_lon"], meta["center_lat"]]).buffer(meta["gsd_m"] * W * 0.75)
    start, end = SEASONS[meta["season"]]
    arr = fetch_retry(frame_image(region, start, end, meta["center_lat"]), meta)
    meta.update(scene_stats(arr))
    save_frame(os.path.join(REF_DIR, meta["lens"]), meta["frame_id"], rgb_of(arr), arr["valid"], meta)

# =====================================================================================================
# Reference feature database
# =====================================================================================================
# SIFT finds distinctive points (corners, blobs) in each frame and describes each with 128 numbers.
# Matching compares these descriptors, so they are computed once and saved next to each frame.
FEATURE_THREADS = 4            # SIFT already uses every core per image; 4 images at once was fastest when measured

def sift_features(img, mask, n=FEATURE_COUNT):
    """SIFT keypoints (N x 2) and descriptors (N x 128, stored as uint8) after a CLAHE contrast boost."""
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    kp, des = cv2.SIFT_create(nfeatures=n).detectAndCompute(gray, mask)    # new objects: safe across threads
    pts = np.float32([k.pt for k in kp]) if kp else np.empty((0, 2), np.float32)
    des = np.clip(np.round(des), 0, 255).astype(np.uint8) if des is not None else np.empty((0, 128), np.uint8)
    return pts, des

def features(img, mask):
    """Features at the database setting (FEATURE_COUNT keypoints)."""
    return sift_features(img, mask, FEATURE_COUNT)

def feature_path(lens, frame_id):
    return os.path.join(REF_DIR, lens, f"{frame_id}_sift{FEATURE_COUNT}.npz")   # new settings -> new files

def compute_features(refs):
    """Extract and save features for reference frames that don't have them yet (FEATURE_THREADS at once)."""
    todo = [r for r in refs.to_dict("records") if not os.path.exists(feature_path(r["lens"], r["frame_id"]))]
    def one(r):
        img, valid, _ = load_frame(os.path.join(REF_DIR, r["lens"]), r["frame_id"])
        pts, des = features(img, valid_mask(valid))
        np.savez(feature_path(r["lens"], r["frame_id"]), pts=pts, des=des)
    with ThreadPoolExecutor(max_workers=FEATURE_THREADS) as pool:
        for i, _ in enumerate(pool.map(one, todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"  features {i}/{len(todo)}")

def load_feature_db(refs):
    """feature_db[(lens, frame_id)] = (keypoints, descriptors) for every reference frame."""
    db = {}
    for r in refs.to_dict("records"):
        with np.load(feature_path(r["lens"], r["frame_id"])) as z:
            db[(r["lens"], r["frame_id"])] = (z["pts"], z["des"])
    return db

# =====================================================================================================
# Query photos
# =====================================================================================================
# How a query photo is made:
#   1. sample_queries picks a random place of the right surface class and a capture time with the right sun.
#   2. render_camera fetches a north-up map around it (2x resolution) and warps it into the camera's view.
#   3. Lighting: day keeps the image, sunset re-lights it (low_sun), night swaps in VIIRS night lights.
#   4. camera_effects adds blur, vignetting, noise, and JPEG, like the real downlinked image.
def camera_effects(img, lens, seed=0, gain=1.0):
    """Lens and sensor effects. `gain` is the auto-exposure gain; it amplifies the sensor noise with the signal."""
    config = CAMERA_MODEL["lenses"][lens]
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if config["blur_sigma_px"] > 0:
        out = cv2.GaussianBlur(out, (0, 0), config["blur_sigma_px"])
    yy, xx = np.mgrid[0:h, 0:w]
    radius_sq = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    out *= (1 - config["vignetting_strength"] * radius_sq)[..., None]
    out += np.random.default_rng(seed).normal(0, config["noise_std_8bit"], out.shape)
    out = np.clip(out * gain, 0, 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    downlink_format = CAMERA_MODEL["downlink_format"].upper()
    if downlink_format == "JPEG":
        extension = ".jpg"
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, config["jpeg_quality"]]
    elif downlink_format == "PNG":
        extension, encode_params = ".png", []
    else:
        raise ValueError(f"Unsupported downlink format: {downlink_format}")
    ok, enc = cv2.imencode(extension, image_bgr, encode_params)
    if not ok:
        raise RuntimeError(f"Could not encode simulated {downlink_format} image")
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def finish_photo(signal, lens, seed, gain=1.0):
    if CAMERA_EFFECTS:
        return camera_effects(signal, lens, seed, gain)
    return np.clip(np.asarray(signal, np.float32) * gain, 0, 255).astype(np.uint8)

def camera_meta(lens, lat, lon, rotation_deg, altitude_change):
    """Pinhole camera looking straight down from above (lat, lon), rotated by rotation_deg from north-up."""
    f = CAMERA_MODEL["lenses"][lens]["focal_length_mm"] / CAMERA_MODEL["pixel_pitch_mm"]
    alt = CAMERA_MODEL["altitude_km"] * 1000 * (1 + altitude_change)
    return {"projection": "camera", "center_lat": float(lat), "center_lon": float(lon), "altitude_m": alt,
            "focal_px": f, "rotation_deg": float(rotation_deg), "gsd_m": alt / f, "width": W, "height": H}

def upsample_nodes(nodes, iu, iv):
    """Bilinear interpolation of a node grid at fractional node indices iu (columns) and iv (rows)."""
    nodes = nodes.astype(np.float32)
    i0 = np.minimum(np.floor(iu).astype(int), nodes.shape[1] - 2)
    fu = (iu - i0).astype(np.float32)
    rows = nodes[:, i0] * (1 - fu) + nodes[:, i0 + 1] * fu
    j0 = np.minimum(np.floor(iv).astype(int), nodes.shape[0] - 2)
    fv = (iv - j0).astype(np.float32)[:, None]
    return rows[j0] * (1 - fv) + rows[j0 + 1] * fv

def render_camera(meta, image, bytes_per_px):
    """Fetch a north-up map around the photo at the render resolution, then warp it into the camera's view."""
    k = CAMERA_MODEL["render_oversample_factor"]
    wr, hr, step = W * k, H * k, 16
    # ray-cast a coarse grid of camera pixels (every 16th) to find the ground each one sees
    cu = np.unique(np.r_[np.arange(0, wr - 1, step), wr - 1])
    cr = np.unique(np.r_[np.arange(0, hr - 1, step), hr - 1])
    uu, vv = np.meshgrid(cu, cr)
    lat, lon = pix_to_geo(meta, np.c_[(uu.ravel() + 0.5) / k - 0.5, (vv.ravel() + 0.5) / k - 0.5])
    # a north-up map just big enough to contain that ground, plus a small margin
    gsd = meta["gsd_m"] / k
    x, y = frame_crs(float(meta["center_lat"]), float(meta["center_lon"]))[1].transform(lon, lat)
    x0, y1 = x.min() - 4 * gsd, y.max() + 4 * gsd
    grid = {"center_lat": meta["center_lat"], "center_lon": meta["center_lon"],
            "width": int(math.ceil((x.max() + 4 * gsd - x0) / gsd)),
            "height": int(math.ceil((y1 - y.min() + 4 * gsd) / gsd)),
            "transform": [gsd, 0.0, x0, 0.0, -gsd, y1]}
    arr = fetch_retry(image, grid, bytes_per_px)
    # map pixel seen by each node of the camera grid, interpolated to every render pixel
    iu = np.interp(np.arange(wr), cu, np.arange(len(cu)))
    iv = np.interp(np.arange(hr), cr, np.arange(len(cr)))
    map_c = upsample_nodes(((x - x0) / gsd - 0.5).reshape(uu.shape), iu, iv)
    map_r = upsample_nodes(((y1 - y) / gsd - 0.5).reshape(uu.shape), iu, iv)
    # warp every band into the camera view, then shrink from render resolution to the sensor resolution
    out = {}
    for band in arr.dtype.names:
        nearest = band in ("valid", "SCL")
        warped = cv2.remap(arr[band].astype(np.float32), map_c, map_r,
                           cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[band] = cv2.resize(warped, (W, H), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return arr, out

def low_sun(rgb, shade, sun_elev):
    """Re-light a daylight image (sun around 45 deg) for a low sun: terrain shading, warmer and dimmer light."""
    # direct sunlight: hillshade relative to a 45 deg sun, and none once the sun is below the horizon
    direct = shade.astype(np.float32) / 255 / np.sin(np.radians(45)) * (sun_elev > 0)
    sky = 0.05 * np.clip((sun_elev + 6) / 16, 0, 1)                 # sky light fades out by -6 deg
    tint = 1 + (TWILIGHT_TINT - 1) * np.clip(1 - sun_elev / MIN_SUN_ELEV, 0, 1)
    return rgb.astype(np.float32) * (direct + sky)[..., None] * tint

def night_signal(rad):
    return np.clip(rad / NIGHT_FULL_SCALE_RAD, 0, 1)[..., None] * 255 * NIGHT_TINT

def land_cover(meta, seed, n=200):
    """Most common ESA WorldCover land class under the photo, from n random pixels (water ignored)."""
    xy = np.random.default_rng(seed).uniform([0, 0], [W, H], (n, 2))
    lat, lon = pix_to_geo(meta, xy)
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(b), float(a)])) for a, b in zip(lat, lon)])
    vals = ee_call((ee.ImageCollection(WORLDCOVER).first().select("Map")
                    .sampleRegions(pts, scale=10).aggregate_array("Map")).getInfo)
    vals = [v for v in vals if v != 80]
    if vals:
        return LAND_COVER.get(max(set(vals), key=vals.count), "other")
    if meta["class"] == "ocean":
        return "water"
    return "snow and ice" if meta["center_lat"] < -60 else "no data"   # WorldCover stops short of Antarctica

def sample_queries(lens, rng):
    """Random query locations per lighting and surface class, each with a capture time giving that lighting."""
    gsd = LENSES[lens]
    hw, hh = W * gsd / 2000, H * gsd / 2000
    rows = []
    for lighting, elev_range in LIGHTING.items():
        for cls, n in N_QUERIES.items():
            region = OCEAN_REGION if cls == "ocean" and OCEAN_REGION is not None else REF_REGION
            # ocean photos use their own random stream, so changing their count doesn't move the other photos
            r = np.random.default_rng([SEED, zlib.crc32(f"{lens}-{lighting}".encode())]) if cls == "ocean" else rng
            got = 0
            for _ in range(500 * n):
                if got == n:
                    break
                lat, lon = (float(v[0]) for v in random_points(1, r, region))
                # the whole photo must be inside the region (when set), so the database can cover it
                clat, clon = local_to_geo(lat, lon, np.array([-hw, hw, hw, -hw]), np.array([hh, hh, -hh, -hh]))
                if not in_region(clat, clon, region).all():
                    continue
                frac = float(footprint_land_fraction(lat, lon, gsd)[0])
                if surface_class(frac) != cls:
                    continue
                season = query_season(lat)
                capture = pick_capture_time(lat, lon, season, elev_range, r)
                if capture is None:          # e.g. no daylight near the pole in winter
                    continue
                # residual pose error: small rotation left after de-rotating to north-up, small altitude change
                meta = camera_meta(lens, lat, lon, r.uniform(-1, 1) * QUERY_POSE["max_rotation_deg"],
                                   r.uniform(-1, 1) * QUERY_POSE["max_altitude_change"])
                meta.update({"query_id": f"{lens[0]}q_{lat:+07.3f}_{lon:+08.3f}", "set": "query", "lens": lens,
                             "class": cls, "land_frac": round(frac, 4), "lighting": lighting, "season": season,
                             "capture_time": capture[0].isoformat(), "sun_elev": round(capture[1], 1),
                             "sun_az": round(capture[2], 1)})
                rows.append(meta)
                got += 1
            if got < n:
                print(f"  {lens} {lighting} {cls}: only found {got} of {n} locations")
    return rows

def download_query(q):
    """Render one query photo for its lighting condition and save it."""
    meta = dict(q)
    start, end = SEASONS[meta["season"]]
    region = ee.Geometry.Point([meta["center_lon"], meta["center_lat"]]).buffer(meta["gsd_m"] * W * 0.8)
    seed = zlib.crc32(meta["query_id"].encode())       # same noise every time this photo is made
    if meta["lighting"] == "night":
        # night: only artificial lights are visible; the whole frame counts as valid
        _, cam = render_camera(meta, night_image(start, end), bytes_per_px=4)
        photo = finish_photo(night_signal(cam["rad"]), meta["lens"], seed)
        valid = np.full((H, W), 255, np.uint8)
    else:
        image = frame_image(region, start, end, meta["center_lat"])
        if meta["lighting"] == "sunset":
            image = image.addBands(hillshade(meta["sun_elev"], meta["sun_az"]))
        arr, cam = render_camera(meta, image, bytes_per_px=6)
        meta.update(scene_stats(arr))
        rgb, valid = np.dstack([cam["vis-red"], cam["vis-green"], cam["vis-blue"]]), cam["valid"]
        if meta["lighting"] == "sunset":
            # darker scene; auto-exposure brightens it back (up to CAMERA_MAX_AUTO_GAIN), amplifying noise
            dim = low_sun(rgb, cam["shade"], meta["sun_elev"])
            gain = float(np.clip(rgb.mean() / max(dim.mean(), 1e-3), 1, CAMERA_MAX_AUTO_GAIN))
            meta["exposure_gain"] = round(gain, 2)
            photo = finish_photo(dim, meta["lens"], seed, gain)
        else:
            photo = finish_photo(rgb, meta["lens"], seed)
    meta["land_cover"] = land_cover(meta, seed)
    save_frame(os.path.join(QUERY_DIR, meta["lens"]), meta["query_id"], photo, valid, meta)

# ---------- synthetic clouds ----------
# The downloaded imagery is cloud-masked, so clouds are added afterwards to measure how matching degrades.
# A cloud field is fractal noise (several scales of smoothed random noise), thresholded so `cover` of the
# photo is cloud, with soft edges and a shadow offset from each cloud. The camera doesn't know where the
# clouds are, so the photo's valid mask is left unchanged: clouds hide the ground and add false features.
CLOUD_SHADOW_PX = (25, 18)     # shadow offset in pixels (depends on cloud height and sun angle)

def cloud_field(shape, seed, octaves=6):
    """Fractal noise in [0, 1] with large, cloud-like blobs."""
    rng = np.random.default_rng(seed)
    h, w = shape
    field = np.zeros(shape, np.float32)
    for o in range(octaves):
        cells = 2 ** (o + 2)                                   # 4, 8, 16, ... cells across the image
        small = rng.random((max(2, cells * h // w), cells)).astype(np.float32)
        field += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * 0.55 ** o
    field -= field.min()
    return field / field.max()

def add_clouds(photo, cover, seed=0, softness=0.04, scale=4):
    """The photo with `cover` (0-1) of it hidden by clouds and their shadows."""
    if cover <= 0:
        return photo.copy()
    h, w = photo.shape[:2]
    small = (h // scale, w // scale)                           # clouds are smooth, so build them small
    field = cloud_field(small, seed)
    t = np.quantile(field, 1 - cover)                          # threshold giving the requested cover
    alpha = np.clip((field - t) / softness + 0.5, 0, 1)        # soft cloud edges
    texture = 0.85 + 0.15 * cloud_field(small, seed + 1, 4)    # brighter tops, greyer bases
    shadow = np.roll(alpha, (CLOUD_SHADOW_PX[0] // scale, CLOUD_SHADOW_PX[1] // scale), axis=(0, 1))
    alpha, texture, shadow = (cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR) for a in (alpha, texture, shadow))
    out = photo.astype(np.float32) * (1 - 0.55 * shadow)[..., None]     # shadows darken the ground
    cloud = (245 * texture)[..., None] * np.array([1.0, 1.0, 1.02], np.float32)
    out = out * (1 - alpha[..., None]) + cloud * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

# =====================================================================================================
# Matching and locating
# =====================================================================================================
def home_frame(q, refs, ref_records):
    """The same-lens reference frame whose centre is nearest the photo centre."""
    same = refs[refs.lens == q["lens"]]
    d = km_between(q["center_lat"], q["center_lon"], same.center_lat.values, same.center_lon.values)
    return ref_records[(q["lens"], same.frame_id.values[int(np.argmin(d))])]

def match_count(fa, fb):
    """Consistent matches under a realistic transform: shift + rotation (< 15 deg) + scale ~1."""
    (pa, da), (pb, db) = fa, fb
    if len(pa) < 2 or len(pb) < 2:
        return 0, None
    good = [m for m, *n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
            if n and m.distance < 0.8 * n[0].distance]
    if len(good) < 4:
        return 0, None
    A = pa[[m.queryIdx for m in good]]
    B = pb[[m.trainIdx for m in good]]
    M, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return 0, None
    scale = np.hypot(M[0, 0], M[1, 0])
    angle = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    if not (0.9 < scale < 1.1 and abs(angle) < 15):
        return 0, None                      # not a transform a de-rotated nadir camera could produce
    return int(inl.sum()), np.vstack([M, [0, 0, 1]])

def mean_position(lats, lons, weights):
    v = (unit_vec(np.asarray(lats), np.asarray(lons)) * np.asarray(weights, float)[:, None]).sum(0)
    return float(np.degrees(np.arcsin(v[2] / np.linalg.norm(v)))), float(np.degrees(np.arctan2(v[1], v[0])))

def locate(fp, lens, candidates, pool, feature_db, ref_records, same_place_px=10):
    """Score candidate frames, merge frames that agree on the photo centre, and rank the resulting locations.

    The photo centre doesn't need to be near any frame centre: each matching frame maps the photo centre
    into its own pixels (through the fitted transform) and converts that to latitude/longitude."""
    return group_places(score_frames(fp, lens, candidates, pool, feature_db), lens, ref_records, same_place_px)

def score_frames(fp, lens, frames, pool, feature_db):
    """match_count of the photo against each frame (in parallel threads): {frame_id: (inliers, transform)}."""
    frames = list(frames)
    return dict(zip(frames, pool.map(lambda f: match_count(feature_db[(lens, f)], fp), frames)))

def group_places(scores, lens, ref_records, same_place_px=10):
    """Turn per-frame matches into ranked locations (groups of frames that agree on the photo centre)."""
    # 1. each frame that matched gives an estimate of where the photo centre is on Earth
    hyps = []
    for f, (inl, T) in scores.items():
        if inl:
            est = cv2.perspectiveTransform(PHOTO_CENTRE, np.linalg.inv(T)).reshape(1, 2)
            lat, lon = pix_to_geo(ref_records[(lens, f)], est)
            hyps.append((inl, f, float(lat[0]), float(lon[0])))
    radius_km = same_place_px * LENSES[lens] / 1000
    # 2. group estimates that agree (overlapping frames seeing the same photo); a group's score is its total inliers
    places = []
    for inl, f, lat, lon in sorted(hyps, reverse=True):
        for p in places:
            if km_between(lat, lon, p["lat"], p["lon"]) <= radius_km:
                p["members"].append((inl, f, lat, lon))
                p["score"] += inl
                break
        else:
            places.append({"lat": lat, "lon": lon, "score": inl, "members": [(inl, f, lat, lon)]})
    for p in places:
        w, _, la, lo = zip(*p["members"])
        p["est_lat"], p["est_lon"] = mean_position(la, lo, w)
    return sorted(places, key=lambda p: -p["score"])

# =====================================================================================================
# Search shortlist: vote for the most likely frames before the full RANSAC check
# =====================================================================================================
# Matching a photo against every frame (about 1,600 FOUND or 8,700 LOST frames in full mode) is slow.
# Instead, one approximate nearest-neighbour index (FLANN) holds every reference descriptor of a lens.
# Each photo descriptor finds its nearest reference descriptor, which votes for the frame it came from;
# only the SHORTLIST frames with the most votes get the full match_count check.
SHORTLIST = 20
SHORTLIST_SEEDS = 5            # the top-voted frames whose overlapping neighbours are also checked
VOTE_DESCRIPTORS = 500         # descriptors per frame in the index; keeps full-mode memory to ~2 GB for LOST

class ShortlistIndex:
    def __init__(self, lens, frame_ids, feature_db, ref_records, per_frame=VOTE_DESCRIPTORS):
        self.frames = np.array(frame_ids)
        rng = np.random.default_rng(SEED)
        owners, descs = [], []
        for i, f in enumerate(frame_ids):
            d = feature_db[(lens, f)][1]
            if len(d) > per_frame:                 # the same fixed sample on every run
                d = d[np.sort(rng.choice(len(d), per_frame, replace=False))]
            descs.append(d)
            owners.append(np.full(len(d), i, np.int32))
        self.owner = np.concatenate(owners)
        cv2.setRNGSeed(SEED)                       # FLANN's KD-trees are random; this makes them repeatable
        self.flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 64})   # 1 = KD-tree
        self.flann.add([np.concatenate(descs).astype(np.float32)])
        self.flann.train()
        # frames that overlap each other (centres closer than a frame diagonal): a photo's score adds up the
        # inliers of every overlapping frame at its location, so those neighbours must be checked together
        lat = np.array([ref_records[(lens, f)]["center_lat"] for f in frame_ids])
        lon = np.array([ref_records[(lens, f)]["center_lon"] for f in frame_ids])
        diag_km = np.hypot(W, H) * LENSES[lens] / 1000
        self.neighbours = cKDTree(unit_vec(lat, lon)).query_ball_point(unit_vec(lat, lon), diag_km / R_KM)

    def shortlist(self, des, allowed=None, k=SHORTLIST, seeds=SHORTLIST_SEEDS):
        """The k most-voted frames plus every frame overlapping the top `seeds` of them (only frames in
        `allowed`, if given)."""
        if len(des) == 0:
            return []
        cv2.setRNGSeed(SEED)
        votes = np.bincount(self.owner[[m.trainIdx for m in self.flann.match(des.astype(np.float32))]],
                            minlength=len(self.frames))
        order = np.argsort(-votes, kind="stable")
        order = [i for i in order if votes[i] > 0]
        if allowed is not None:
            allowed = set(allowed)
            order = [i for i in order if self.frames[i] in allowed]
        picked = list(order[:k])
        for i in order[:seeds]:                    # complete the neighbourhood around the strongest candidates
            picked += [j for j in self.neighbours[i] if allowed is None or self.frames[j] in allowed]
        return [self.frames[i] for i in dict.fromkeys(picked)]   # unique, in vote order

    def neighbours_of(self, frame_ids):
        """Every frame overlapping any of frame_ids."""
        pos = {f: i for i, f in enumerate(self.frames)}
        return {self.frames[j] for f in frame_ids for j in self.neighbours[pos[f]]}

EXPAND_MIN_INLIERS = 8         # a frame matching with at least this many inliers gets its neighbours checked too

def search(fp, lens, index, pool, feature_db, ref_records, allowed=None, same_place_px=10):
    """Find the photo in the database: check the shortlist, then keep adding the overlapping neighbours of
    any frame that matched, so every frame at a promising location is counted.
    Returns (ranked locations, frames that were checked)."""
    allowed = None if allowed is None else set(allowed)
    todo = index.shortlist(fp[1], allowed)
    scores = {}
    while todo:
        scores.update(score_frames(fp, lens, todo, pool, feature_db))
        hits = [f for f in todo if scores[f][0] >= EXPAND_MIN_INLIERS]
        todo = [f for f in index.neighbours_of(hits)
                if f not in scores and (allowed is None or f in allowed)]
    return group_places(scores, lens, ref_records, same_place_px), list(scores)

# =====================================================================================================
# SuperPoint + LightGlue
# =====================================================================================================
def torch_device():
    """Intel GPU ('xpu') when this PyTorch build supports it, otherwise the CPU."""
    import torch
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"

class LightGlueMatcher:
    """SuperPoint keypoints + LightGlue matching, with reference-frame features cached across photos."""
    def __init__(self, max_keypoints=1024, device=None):
        import torch
        from lightglue import LightGlue, SuperPoint
        self.torch, self.device = torch, device or torch_device()
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)
        self.cache = {}

    def feats(self, img, mask, key=None):
        """SuperPoint features inside the mask; cached under `key` when given (e.g. a reference frame ID)."""
        if key is not None and key in self.cache:
            return self.cache[key]
        from lightglue.utils import numpy_image_to_torch
        torch = self.torch
        with torch.no_grad():
            f = self.extractor.extract(numpy_image_to_torch(img).to(self.device))   # keypoints in full-image pixels
        kp = f["keypoints"][0].cpu().numpy()
        keep = mask[np.clip(kp[:, 1].astype(int), 0, mask.shape[0] - 1),
                    np.clip(kp[:, 0].astype(int), 0, mask.shape[1] - 1)] > 0
        idx = torch.from_numpy(np.flatnonzero(keep)).to(self.device)
        for k in ("keypoints", "keypoint_scores", "descriptors"):
            f[k] = f[k][:, idx]
        if key is not None:
            self.cache[key] = f
        return f

    def match(self, fr, fp):
        """Matched points (reference pixels, photo pixels)."""
        from lightglue.utils import rbd
        if fr["keypoints"].shape[1] < 2 or fp["keypoints"].shape[1] < 2:
            return np.empty((0, 2)), np.empty((0, 2))
        with self.torch.no_grad():
            m = rbd(self.matcher({"image0": fr, "image1": fp}))["matches"].cpu().numpy()
        return fr["keypoints"][0].cpu().numpy()[m[:, 0]], fp["keypoints"][0].cpu().numpy()[m[:, 1]]


use_mode("mini")
