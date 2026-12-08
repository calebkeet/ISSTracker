#!/usr/bin/env python3
"""
ISS Globe for a small SPI TFT (480x320) on a Raspberry Pi - no GPU, no X11.

* Renders a textured globe in software (numpy) and writes RGB565 straight to the panel's
  Linux framebuffer (/dev/fbN).
* The camera follows the ISS's longitude (view latitude is fixed), so the ISS stays
  horizontally centred and the ground scrolls beneath it.
* ISS = white dot, with a fading ground-track trail behind it.
* HOLD a physical push-button on a GPIO pin: simulated time accelerates (eased) and shows where
  the ISS will be; release and the clock returns to the present (fade / snap / rewind).
* HUD: real time, simulated time, country/ocean (offline lookup), lat/lon/alt.

Usage
  python3 iss_globe_spi.py                    # auto-detect the SPI framebuffer
  python3 iss_globe_spi.py --fb /dev/fb1 --fps
  python3 iss_globe_spi.py --demo             # auto-press the "button" periodically (no wiring)
  python3 iss_globe_spi.py --png out.png --frames 100 --hold-frames 60   # headless test render
  python3 iss_globe_spi.py --check            # compare SGP4 with wheretheiss.at, then exit
"""
import argparse
import glob
import json
import math
import os
import sys
import textwrap
import threading
import time

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from sgp4.api import Satrec

# ───────────────────────────── configuration ─────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EARTH_TEXTURE = os.path.join(HERE, "earth.jpg")        # equirectangular, 2:1
NE_SCALE = "110m"                                      # Natural Earth detail: 110m | 50m

GPIO_PIN = 21            # BCM number (physical pin 40); other leg of the button -> GND (pin 39)
TARGET_FPS = 12          # the SPI link, not the CPU, is usually the limit: tune with --fps

# time-lapse
MAX_SPEED = 300.0        # simulated seconds per real second at full ramp (~1 orbit / 19 s)
RAMP_UP_S = 2.0          # real seconds to reach MAX_SPEED (smootherstep easing)
MAX_OFFSET_S = 3 * 3600  # furthest look-ahead
RETURN_MODE = "fade"     # on release: "fade" (dip to black, then now) | "snap" | "rewind"
FADE_S = 0.6             # total fade duration (out + in)
REWIND_S = 1.5           # only used by "rewind"

# look
CAM_LAT_DEG = 15.0       # fixed view latitude (camera elevation). Longitude follows the ISS.
ALT_EXAG = 2.0           # altitude exaggeration for drawing only (1.0 = true scale)
TRAIL_SPAN_S = 2400.0    # trail length in simulated seconds (~43 % of an orbit)
TRAIL_N = 120
TEX_W, TEX_H = 1024, 512 # texture resolution used by the renderer (TEX_W must be 2**n)
SHADE_LEVELS = 24
AMBIENT = 0.30

TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
TLE_MAX_AGE_S = 6 * 3600
USER_AGENT = "iss-globe/2.0 (class project; Raspberry Pi)"

R_MEAN_KM = 6371.0088
WGS84_A = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

WHITE, DIM, AMBER = (235, 240, 255), (140, 155, 185), (255, 200, 70)


# ───────────────────────────── clock (lets tests freeze/advance time) ─────────
class Clock:
    def __init__(self, base=None, manual=False):
        self.base, self.manual = base, manual
        self.virt = 0.0
        self.m0 = time.monotonic()

    def now(self):
        if self.base is None:
            return time.time()
        if self.manual:
            return self.base + self.virt
        return self.base + (time.monotonic() - self.m0)

    def advance(self, dt):
        self.virt += dt


CLOCK = Clock()


# ───────────────────────────── math helpers ──────────────────────────────────
def smootherstep(x):
    x = 0.0 if x < 0.0 else 1.0 if x > 1.0 else x
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def unix_to_jd_fr(t):
    day = t / 86400.0
    whole = math.floor(day)
    return 2440587.5 + whole, day - whole


def gmst_deg(jd, fr):
    d = (jd - 2451545.0) + fr
    return (280.46061837 + 360.98564736629 * d) % 360.0


def teme_to_ecef(r, gmst):
    c, s = math.cos(math.radians(gmst)), math.sin(math.radians(gmst))
    return (c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2])


def ecef_to_geodetic(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    alt = 0.0
    for _ in range(6):
        s = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
        alt = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * n / (n + alt)))
    return math.degrees(lat), math.degrees(lon), alt


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_MEAN_KM * math.asin(min(1.0, math.sqrt(a)))


def iss_state(sat, t_unix):
    jd, fr = unix_to_jd_fr(t_unix)
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        return None
    g = gmst_deg(jd, fr)
    lat, lon, alt = ecef_to_geodetic(*teme_to_ecef(r, g))
    return {"lat": lat, "lon": lon, "alt": alt}


def trail_ecef(sat, t_unix, dts):
    """Ground-fixed (ECEF) positions at t_unix - dts[i], scene units (Earth radius = 1,
    altitude exaggerated by ALT_EXAG). Each point uses ITS OWN sidereal angle -> a ground track."""
    jd0, fr0 = unix_to_jd_fr(t_unix)
    fr = fr0 - dts / 86400.0
    jd = np.full_like(fr, jd0)
    e, r, _ = sat.sgp4_array(jd, fr)
    if np.any(e != 0):
        return None
    d = (jd0 - 2451545.0) + fr
    g = np.radians((280.46061837 + 360.98564736629 * d) % 360.0)
    c, s = np.cos(g), np.sin(g)
    x = c * r[:, 0] + s * r[:, 1]
    y = -s * r[:, 0] + c * r[:, 1]
    z = r[:, 2]
    rn = np.sqrt(x * x + y * y + z * z)
    k = (1.0 + ALT_EXAG * (rn - R_MEAN_KM) / R_MEAN_KM) / rn
    return np.stack([x * k, y * k, z * k], axis=1)


def project(P, cam_lon_deg, elev_deg):
    """ECEF scene points (N,3) -> (x_s, y_s, depth) in the camera frame.
    Camera sits over meridian cam_lon at latitude elev; +x_s = east (screen right), +y_s = up."""
    lc, e = math.radians(cam_lon_deg), math.radians(elev_deg)
    cl, sl, ce, se = math.cos(lc), math.sin(lc), math.cos(e), math.sin(e)
    px = cl * P[:, 0] + sl * P[:, 1]
    py = -sl * P[:, 0] + cl * P[:, 1]
    pz = P[:, 2]
    return py, -se * px + ce * pz, ce * px + se * pz


# ───────────────────────────── TLE manager ───────────────────────────────────
class TleStore:
    def __init__(self, path, download=True):
        self.path, self.download = path, download
        self.sat = None
        self.status = "no orbit data yet"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._load_disk()
        if download:
            threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _parse(text):
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        for i in range(len(lines) - 1):
            if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
                return lines[i], lines[i + 1]
        return None

    def _install(self, text):
        pair = self._parse(text)
        if pair is None:
            raise ValueError("no TLE in response")
        self.sat = Satrec.twoline2rv(*pair)
        self.status = "ok"

    def _load_disk(self):
        try:
            with open(self.path) as f:
                self._install(f.read())
        except Exception:
            pass

    def age_hours(self, t_unix):
        if self.sat is None:
            return None
        jd, fr = unix_to_jd_fr(t_unix)
        return ((jd + fr) - (self.sat.jdsatepoch + self.sat.jdsatepochF)) * 24.0

    def _loop(self):
        last_ok = 0.0     # time of the last successful download in THIS run (0 = none yet)
        while True:
            try:
                age = self.age_hours(time.time())
                # Judge freshness by the TLE's epoch (file mtime lies after a git clone / copy).
                # Never re-download more often than every 2 h (CelesTrak asks for restraint).
                stale = self.sat is None or (age is not None and age > TLE_MAX_AGE_S / 3600.0)
                if stale and time.time() - last_ok > 2 * 3600:
                    r = requests.get(TLE_URL, timeout=15, headers={"User-Agent": USER_AGENT})
                    r.raise_for_status()
                    self._install(r.text)
                    with open(self.path, "w") as f:
                        f.write(r.text)
                    last_ok = time.time()
                time.sleep(600)
            except Exception as ex:
                self.status = "TLE download failed: %s" % type(ex).__name__
                print(self.status, "-", ex, file=sys.stderr)
                time.sleep(300)


# ───────────────────────────── offline reverse geocoding ─────────────────────
class RegionFinder:
    def __init__(self, data_dir, scale):
        self.ready, self.error = False, None
        self._dir, self._scale = data_dir, scale
        threading.Thread(target=self._load, daemon=True).start()

    @staticmethod
    def _name(props):
        for k in ("NAME_EN", "NAME", "ADMIN", "name_en", "name"):
            if props.get(k):
                return props[k]
        return "?"

    def _read(self, fname):
        from shapely.geometry import shape
        with open(os.path.join(self._dir, fname), encoding="utf-8") as f:
            feats = [ft for ft in json.load(f)["features"] if ft.get("geometry")]
        return [shape(ft["geometry"]) for ft in feats], [self._name(ft["properties"]) for ft in feats]

    @staticmethod
    def _bounds(geoms):
        return np.array([g.bounds for g in geoms], dtype=np.float64)   # minx, miny, maxx, maxy

    def _load(self):
        try:
            s = self._scale
            self.cg, self.cn = self._read("ne_%s_admin_0_countries.geojson" % s)
            self.mg, self.mn = self._read("ne_%s_geography_marine_polys.geojson" % s)
            self.cb, self.mb = self._bounds(self.cg), self._bounds(self.mg)
            self.marea = [g.area for g in self.mg]
            self.ready = True
        except Exception as ex:
            self.error = "%s: %s" % (type(ex).__name__, ex)
            print("RegionFinder disabled:", self.error, file=sys.stderr)

    @staticmethod
    def _hits(geoms, bounds, pt, lon, lat):
        """Bounding-box prefilter in numpy, then exact test. Works on Shapely 1.x and 2.x."""
        cand = np.nonzero((bounds[:, 0] <= lon) & (lon <= bounds[:, 2]) &
                          (bounds[:, 1] <= lat) & (lat <= bounds[:, 3]))[0]
        return [int(i) for i in cand if geoms[int(i)].intersects(pt)]

    def lookup(self, lat, lon):
        if self.error:
            return "(no region data)"
        if not self.ready:
            return "loading map..."
        from shapely.geometry import Point
        pt = Point(lon, lat)
        hits = self._hits(self.cg, self.cb, pt, lon, lat)
        if hits:
            return self.cn[hits[0]]
        hits = self._hits(self.mg, self.mb, pt, lon, lat)
        if hits:
            return self.mn[min(hits, key=lambda i: self.marea[i])]
        return "open water"


# ───────────────────────────── simulation state ──────────────────────────────
class State:
    def __init__(self, tle, regions):
        self.tle, self.regions = tle, regions
        self.flags = {"gpio": False, "demo": False}
        self.offset = 0.0
        self.rate = 0.0
        self.mode = "live"                 # live | hold | fade | return
        self.hold_t = self.fade_t = self.ret_t = self.ret_from = 0.0
        self.iss = None
        self.cam_lon = 0.0
        self.trail = None
        self.region = ""
        self.last_region_t = -1.0
        self.dts = np.linspace(0.0, TRAIL_SPAN_S, TRAIL_N)

    def step(self, dt):
        held = any(self.flags.values())
        prev = self.offset
        if held:
            if self.mode != "hold":                      # also cancels a fade / rewind in progress
                self.mode, self.hold_t = "hold", 0.0
            self.hold_t += dt
            speed = MAX_SPEED * smootherstep(self.hold_t / RAMP_UP_S)
            self.offset = min(self.offset + speed * dt, MAX_OFFSET_S)
        else:
            if self.mode == "hold":
                if RETURN_MODE == "snap" or self.offset == 0.0:
                    self.offset, self.mode = 0.0, "live"
                elif RETURN_MODE == "rewind":
                    self.mode, self.ret_t, self.ret_from = "return", 0.0, self.offset
                else:
                    self.mode, self.fade_t = "fade", 0.0
            if self.mode == "return":
                self.ret_t += dt
                self.offset = self.ret_from * (1.0 - smootherstep(self.ret_t / REWIND_S))
                if self.ret_t >= REWIND_S:
                    self.offset, self.mode = 0.0, "live"
            elif self.mode == "fade":
                self.fade_t += dt
                if self.fade_t >= FADE_S / 2:
                    self.offset = 0.0                      # swap time while the screen is dark
                if self.fade_t >= FADE_S:
                    self.mode = "live"
        self.rate = (self.offset - prev) / dt if (dt > 0 and self.mode in ("hold", "return")) else 0.0

        sat = self.tle.sat
        if sat is None:
            self.iss = None
            return
        t_sim = CLOCK.now() + self.offset
        st = iss_state(sat, t_sim)
        self.iss = st
        if st is None:
            return
        self.cam_lon = st["lon"]                          # <- camera follows ISS longitude
        tr = trail_ecef(sat, t_sim, self.dts)
        if tr is not None:
            self.trail = tr
        now = time.monotonic()
        if now - self.last_region_t > 0.12:
            self.last_region_t = now
            self.region = self.regions.lookup(st["lat"], st["lon"])

    def dim_level(self):
        """0..3 brightness steps for the fade (0 = full)."""
        if self.mode != "fade":
            return 0
        b = abs(2.0 * self.fade_t / FADE_S - 1.0)
        return 0 if b > 0.75 else 1 if b > 0.5 else 2 if b > 0.25 else 3


# ───────────────────────────── RGB565 helpers ────────────────────────────────
def pack565(rgb):
    r = rgb[..., 0].astype(np.uint16)
    g = rgb[..., 1].astype(np.uint16)
    b = rgb[..., 2].astype(np.uint16)
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def unpack565_to_rgb8(v):
    v = v.astype(np.uint16)
    r = ((v >> 11) & 31) << 3
    g = ((v >> 5) & 63) << 2
    b = (v & 31) << 3
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def pack1(r, g, b):
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def dim565(f, k):
    if k == 0:
        return f
    if k == 1:
        return (f & 0xF7DE) >> 1
    if k == 2:
        return (f & 0xE79C) >> 2
    return np.zeros_like(f)


def load_texture_levels(path, cache_dir):
    """(SHADE_LEVELS, TEX_H, TEX_W) uint16 RGB565 textures, pre-multiplied by a brightness level."""
    st = os.stat(path)
    key = "tex_%dx%d_%d_%d_%d.npy" % (TEX_W, TEX_H, SHADE_LEVELS, int(st.st_mtime), st.st_size)
    cp = os.path.join(cache_dir, key)
    if os.path.exists(cp):
        try:
            return np.load(cp)
        except Exception:
            pass
    img = Image.open(path)
    if abs(img.width / img.height - 2.0) > 0.02:
        print("WARNING: texture is not 2:1; it will be stretched (needs equirectangular).",
              file=sys.stderr)
    try:
        img.draft("RGB", (2 * TEX_W, 2 * TEX_H))          # fast JPEG downscale on decode
    except Exception:
        pass
    img = img.convert("RGB").resize((TEX_W, TEX_H), Image.LANCZOS)
    a = np.asarray(img, dtype=np.uint16)
    out = np.empty((SHADE_LEVELS, TEX_H, TEX_W), dtype=np.uint16)
    for k in range(SHADE_LEVELS):
        f = int(round(256.0 * k / (SHADE_LEVELS - 1)))
        r, g, b = (a[..., 0] * f) >> 8, (a[..., 1] * f) >> 8, (a[..., 2] * f) >> 8
        out[k] = (r >> 3 << 11) | (g >> 2 << 5) | (b >> 3)
    try:
        np.save(cp, out)
    except Exception:
        pass
    return out


def load_font(size, bold=False, mono=False):
    names = []
    if mono:
        names += ["DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"]
    names += ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for d in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/TTF/"):
        for n in names:
            if os.path.exists(d + n):
                return ImageFont.truetype(d + n, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


# ───────────────────────────── renderer ──────────────────────────────────────
class Renderer:
    def __init__(self, W, H, tex_path, show_fps=False):
        self.W, self.H, self.show_fps = W, H, show_fps
        s = self.s = H / 320.0
        self.R = int(round(130 * s))
        self.CX = W // 2
        self.CY = int(round(154 * s))
        self.fps = 0.0
        self.tex = load_texture_levels(tex_path, DATA_DIR)
        self.tex_flat = self.tex.reshape(-1)
        self._build_lut()
        self._build_background()
        self.f_small = load_font(max(9, int(round(11 * s))), mono=True)
        self.f_big = load_font(max(12, int(round(15 * s))), bold=True)
        self.f_med = load_font(max(11, int(round(13 * s))), bold=True, mono=True)
        self._blocks = {}
        self._dot = self._disk_offsets(3)
        self._ring = self._disk_offsets(4.5)

    # ---- one-time precomputation -------------------------------------------
    def _build_lut(self):
        W, H, R, CX, CY = self.W, self.H, self.R, self.CX, self.CY
        ys, xs = np.mgrid[CY - R:CY + R + 1, CX - R:CX + R + 1]
        xu = (xs - CX) / float(R)
        yu = (CY - ys) / float(R)
        r2 = xu * xu + yu * yu
        m = r2 <= 1.0
        x_s, y_s = xu[m], yu[m]
        z_s = np.sqrt(1.0 - r2[m])
        e = math.radians(CAM_LAT_DEG)
        px = -math.sin(e) * y_s + math.cos(e) * z_s        # toward camera meridian
        py = x_s                                           # east
        pz = math.cos(e) * y_s + math.sin(e) * z_s         # north
        lam = np.degrees(np.arctan2(py, px))               # longitude relative to camera
        phi = np.degrees(np.arcsin(np.clip(pz, -1, 1)))
        self.col_base = np.round(lam / 360.0 * TEX_W).astype(np.int32)
        row = np.clip(np.floor((90.0 - phi) / 180.0 * TEX_H).astype(np.int32), 0, TEX_H - 1)
        L = np.array([-0.5, 0.45, 0.75])
        L /= np.linalg.norm(L)
        shade = AMBIENT + (1.0 - AMBIENT) * np.clip(x_s * L[0] + y_s * L[1] + z_s * L[2], 0, 1)
        lvl = np.round(shade * (SHADE_LEVELS - 1)).astype(np.int32)
        self.lvl_off = ((lvl * TEX_H + row) * TEX_W).astype(np.int32)
        self.disk_flat = (ys[m] * W + xs[m]).astype(np.int32)

    def _build_background(self):
        W, H = self.W, self.H
        yy, xx = np.mgrid[0:H, 0:W]
        rho = np.hypot(xx - self.CX, yy - self.CY) / self.R
        glow = np.where(rho > 1.0, np.clip(1.0 - (rho - 1.0) / 0.08, 0, 1) ** 2 * 0.7, 0.0)
        rgb = glow[..., None] * np.array([70.0, 140.0, 255.0])
        bg = pack565(rgb.astype(np.uint8))
        rng = np.random.default_rng(7)
        for _ in range(int(80 * self.s * self.s)):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            if rho[y, x] > 1.12:
                v = int(rng.integers(50, 190))
                bg[y, x] = pack1(v, v, min(255, v + 25))
        self.bg = bg

    @staticmethod
    def _disk_offsets(rad):
        n = int(math.ceil(rad))
        pts = [(dx, dy) for dy in range(-n, n + 1) for dx in range(-n, n + 1) if dx * dx + dy * dy <= rad * rad]
        a = np.array(pts, dtype=np.int32)
        return a[:, 0], a[:, 1]

    # ---- drawing primitives --------------------------------------------------
    def _blend(self, fr, xs, ys, rgb, alpha):
        ok = (xs >= 0) & (xs < self.W) & (ys >= 0) & (ys < self.H)
        xs, ys, alpha = xs[ok], ys[ok], alpha[ok]
        d = fr[ys, xs].astype(np.int32)
        r, g, b = ((d >> 11) & 31) << 3, ((d >> 5) & 63) << 2, (d & 31) << 3
        r = (r + (rgb[0] - r) * alpha).astype(np.int32)
        g = (g + (rgb[1] - g) * alpha).astype(np.int32)
        b = (b + (rgb[2] - b) * alpha).astype(np.int32)
        fr[ys, xs] = (pack1(r, g, b)).astype(np.uint16)

    def _stamp(self, fr, x, y, offs, color):
        xs, ys = offs[0] + x, offs[1] + y
        ok = (xs >= 0) & (xs < self.W) & (ys >= 0) & (ys < self.H)
        fr[ys[ok], xs[ok]] = pack1(*color)

    def _block(self, lines, font, color):
        key = (tuple(lines), id(font), color)
        hit = self._blocks.get(key)
        if hit is not None:
            return hit
        gap = 2
        lh = int(font.size if hasattr(font, "size") else 12) + gap
        w = max(int(font.getlength(ln)) for ln in lines) + 2
        h = lh * len(lines)
        img = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(img)
        for i, ln in enumerate(lines):
            d.text((1, i * lh), ln, font=font, fill=color)
        arr = np.asarray(img)
        blk = (w, h, pack565(arr), arr.any(axis=2))
        if len(self._blocks) > 300:
            self._blocks.clear()
        self._blocks[key] = blk
        return blk

    def _text(self, fr, x, y, lines, font, color, align="left", valign="top"):
        w, h, packed, mask = self._block(lines, font, color)
        if align == "right":
            x = x - w
        if valign == "bottom":
            y = y - h
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, self.W), min(y + h, self.H)
        if x1 <= x0 or y1 <= y0:
            return
        sub = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
        dst = fr[y0:y1, x0:x1]
        dst[mask[sub]] = packed[sub][mask[sub]]

    # ---- the frame -------------------------------------------------------------
    def render(self, A):
        W, H, s = self.W, self.H, self.s
        fr = self.bg.copy()

        # globe: one gather from the pre-shaded RGB565 texture stack
        shift = int(round(((A.cam_lon + 180.0) % 360.0) / 360.0 * TEX_W))
        idx = self.lvl_off + ((self.col_base + shift) & (TEX_W - 1))
        fr.reshape(-1)[self.disk_flat] = self.tex_flat.take(idx)

        # trail + ISS dot
        if A.iss is not None and A.trail is not None:
            xs_, ys_, dep = project(A.trail, A.cam_lon, CAM_LAT_DEG)
            hidden = (dep < 0) & (xs_ * xs_ + ys_ * ys_ < 1.0)
            sx = self.CX + xs_ * self.R
            sy = self.CY - ys_ * self.R
            n = len(sx)
            D = 4
            t = np.linspace(0, n - 1, (n - 1) * D + 1)
            i0 = np.floor(t).astype(int)
            i1 = np.minimum(i0 + 1, n - 1)
            fx = np.interp(t, np.arange(n), sx)
            fy = np.interp(t, np.arange(n), sy)
            vis = ~(hidden[i0] | hidden[i1])
            alpha = (1.0 - t / (n - 1)) ** 1.2 * 0.95 + 0.05
            px_, py_ = np.round(fx).astype(np.int32)[vis], np.round(fy).astype(np.int32)[vis]
            for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                self._blend(fr, px_ + ox, py_ + oy, (255, 205, 80), alpha[vis])
            if not hidden[0]:
                hx, hy = int(round(sx[0])), int(round(sy[0]))
                self._stamp(fr, hx, hy, self._ring, (10, 10, 20))
                self._stamp(fr, hx, hy, self._dot, (255, 255, 255))

        self._hud(fr, A)
        return dim565(fr, A.dim_level())

    def _hud(self, fr, A):
        W, H, s = self.W, self.H, self.s
        m = max(4, int(round(6 * s)))
        st = A.iss
        now = CLOCK.now()
        simt = now + A.offset

        if st is None:
            self._text(fr, m, m, ["waiting for", "orbit data..."], self.f_big, WHITE)
            self._text(fr, m, m + int(40 * s), textwrap.wrap(A.tle.status, 16) or [""], self.f_small, DIM)
        else:
            lines = textwrap.wrap(A.region or "...", width=13)[:3] or ["..."]
            self._text(fr, m, m, lines, self.f_big, WHITE)
            lat = "%.1f\u00b0%s" % (abs(st["lat"]), "N" if st["lat"] >= 0 else "S")
            lon = "%.1f\u00b0%s" % (abs(st["lon"]), "E" if st["lon"] >= 0 else "W")
            self._text(fr, W - m, m, [lat, lon, "%.0f km" % st["alt"]], self.f_small, DIM, align="right")

        utc = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))
        lines = ["NOW %s UTC" % utc(now), "    %s" % time.strftime("%H:%M:%S %Z", time.localtime(now))]
        if abs(A.offset) < 0.5 and A.mode in ("live", "fade"):
            lines.append("SIM live")
            col = DIM
        else:
            same_day = time.gmtime(simt).tm_yday == time.gmtime(now).tm_yday
            lines.append("SIM %s UTC" % utc(simt))
            off = int(abs(A.offset))
            tail = "+%d:%02d:%02d" % (off // 3600, off % 3600 // 60, off % 60)
            if not same_day:
                tail += " " + time.strftime("%m-%d", time.gmtime(simt))
            lines.append("    " + tail)
            col = AMBER
        # NOW lines dim; SIM lines amber when simulating
        n_sim = len(lines) - 2
        lh = int(self.f_small.size) + 2
        self._text(fr, m, H - m - 3, lines[2:], self.f_small, col, valign="bottom")
        self._text(fr, m, H - m - 3 - n_sim * lh, lines[:2], self.f_small, DIM, valign="bottom")

        right = []
        age = A.tle.age_hours(simt)
        if age is not None:
            right.append("TLE %.1f h%s" % (age, "  STALE" if age > 12 else ""))
        if A.tle.status not in ("ok", "no orbit data yet"):
            right.append("download failed")
        if self.show_fps:
            right.append("%.0f fps" % self.fps)
        if right:
            stale_col = AMBER if (age is not None and age > 12) else DIM
            self._text(fr, W - m, H - m - 3, right, self.f_small, stale_col, align="right", valign="bottom")
        if A.mode in ("hold", "return") and abs(A.rate) > 1:
            lab = ("x%d" if A.rate > 0 else "<< x%d") % round(abs(A.rate))
            self._text(fr, W - m, int(H * 0.5), [lab], self.f_med, AMBER, align="right")

        # look-ahead bar along the bottom edge
        bh = max(2, int(round(3 * s)))
        x0, x1 = m, W - m
        fr[H - bh:H, x0:x1] = pack1(35, 40, 55)
        frac = min(1.0, A.offset / MAX_OFFSET_S)
        if frac > 0:
            fr[H - bh:H, x0:x0 + int((x1 - x0) * frac)] = pack1(*AMBER)


# ───────────────────────────── framebuffer output ────────────────────────────
class FbOut:
    def __init__(self, path, want_w, want_h, rotate="auto"):
        self.path = path
        sysd = "/sys/class/graphics/%s/" % os.path.basename(path)

        def rd(name, default=None):
            try:
                with open(sysd + name) as f:
                    return f.read().strip()
            except Exception:
                return default

        vs = rd("virtual_size")
        self.fw, self.fh = ([int(v) for v in vs.split(",")] if vs else (want_w, want_h))
        self.bpp = int(rd("bits_per_pixel", 16))
        self.stride = int(rd("stride", self.fw * self.bpp // 8))
        if rotate == "auto":
            self.k = 1 if (self.fw, self.fh) == (want_h, want_w) and want_w != want_h else 0
        else:
            self.k = (int(rotate) // 90) % 4
        flags = os.O_WRONLY | (os.O_CREAT if not os.path.exists(path) else 0)
        self.fd = os.open(path, flags)
        if self.bpp not in (16, 32):
            raise RuntimeError("unsupported framebuffer depth: %d bpp" % self.bpp)
        if self.bpp == 16:
            self.buf = np.zeros((self.fh, self.stride // 2), dtype=np.uint16)
        else:
            self.buf = np.zeros((self.fh, self.stride // 4), dtype=np.uint32)
        print("framebuffer %s: %dx%d %dbpp stride=%d rotate=%d" %
              (path, self.fw, self.fh, self.bpp, self.stride, self.k * 90))

    def push(self, frame):
        f = np.rot90(frame, self.k) if self.k else frame
        if self.bpp == 16:
            self.buf[:, :self.fw] = f
        else:
            f = f.astype(np.uint32)
            r, g, b = ((f >> 11) & 31) << 3, ((f >> 5) & 63) << 2, (f & 31) << 3
            self.buf[:, :self.fw] = (r << 16) | (g << 8) | b
        data = self.buf.tobytes()
        os.lseek(self.fd, 0, os.SEEK_SET)
        mv, n = memoryview(data), 0
        while n < len(data):
            n += os.write(self.fd, mv[n:])


def find_fb():
    best = None
    for p in sorted(glob.glob("/sys/class/graphics/fb[0-9]*")):
        try:
            name = open(p + "/name").read().strip()
        except Exception:
            continue
        low = name.lower()
        print("  %s: %s" % (os.path.basename(p), name))
        if "vc4" in low or "bcm2708" in low or "simple" in low:
            continue
        if any(k in low for k in ("ili", "st77", "mipi", "tft", "spi", "hx8", "ssd", "fb_")):
            best = "/dev/" + os.path.basename(p)
    return best


# ───────────────────────────── GPIO button ───────────────────────────────────
def setup_gpio(A, pin):
    try:
        from gpiozero import Button
        btn = Button(pin, pull_up=True, bounce_time=0.03)
        btn.when_pressed = lambda: A.flags.__setitem__("gpio", True)
        btn.when_released = lambda: A.flags.__setitem__("gpio", False)
        print("GPIO button ready on BCM %d (other leg to GND)" % pin)
        return btn
    except Exception as ex:
        print("GPIO button disabled (%s: %s)" % (type(ex).__name__, ex), file=sys.stderr)
        return None


# ───────────────────────────── validation / png ──────────────────────────────
def run_check(tle_path):
    store = TleStore(tle_path)
    for _ in range(40):
        if store.sat is not None:
            break
        time.sleep(0.5)
    if store.sat is None:
        print("No TLE available:", store.status)
        return
    r = requests.get("https://api.wheretheiss.at/v1/satellites/25544", timeout=10,
                     headers={"User-Agent": USER_AGENT}).json()
    st = iss_state(store.sat, float(r["timestamp"]))
    d = great_circle_km(st["lat"], st["lon"], r["latitude"], r["longitude"])
    print("TLE age at that instant : %.1f h" % store.age_hours(r["timestamp"]))
    print("SGP4 lat/lon/alt        : %.3f %.3f %.1f km" % (st["lat"], st["lon"], st["alt"]))
    print("API  lat/lon/alt        : %.3f %.3f %.1f km" % (r["latitude"], r["longitude"], r["altitude"]))
    print("ground-track difference : %.1f km  (API timestamp rounding alone: up to ~7.7 km)" % d)


def frame_to_image(frame):
    return Image.fromarray(unpack565_to_rgb8(frame), "RGB")


# ───────────────────────────── main ──────────────────────────────────────────
def main():
    global CLOCK
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb", help="framebuffer device (default: auto-detect SPI panel)")
    ap.add_argument("--size", help="render size WxH (default: from framebuffer, else 480x320)")
    ap.add_argument("--rotate", default="auto", help="auto | 0 | 90 | 180 | 270")
    ap.add_argument("--pin", type=int, default=GPIO_PIN)
    ap.add_argument("--no-gpio", action="store_true")
    ap.add_argument("--demo", action="store_true", help="auto-press the button (8 s every 25 s)")
    ap.add_argument("--fps", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tle", default=os.path.join(DATA_DIR, "iss.tle"))
    ap.add_argument("--offline", action="store_true", help="never download a TLE")
    ap.add_argument("--now", type=float, help="freeze 'now' at this POSIX time (testing)")
    ap.add_argument("--png", help="render headless to this PNG and exit")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--hold-frames", type=int, default=0)
    args = ap.parse_args()

    if args.now is not None:
        CLOCK = Clock(base=args.now, manual=bool(args.png))
    if args.check:
        run_check(args.tle)
        return

    fbpath = None
    if not args.png:
        fbpath = args.fb or find_fb()
        if fbpath is None:
            sys.exit("No SPI framebuffer found. List them with: cat /sys/class/graphics/fb*/name\n"
                     "then pass one with --fb /dev/fbN")
    if args.size:
        W, H = [int(v) for v in args.size.lower().split("x")]
    else:
        W, H = 480, 320
        if fbpath:
            try:
                fw, fh = [int(v) for v in open("/sys/class/graphics/%s/virtual_size" %
                                              os.path.basename(fbpath)).read().split(",")]
                W, H = max(fw, fh), min(fw, fh)
            except Exception:
                pass

    tle = TleStore(args.tle, download=not args.offline)
    regions = RegionFinder(DATA_DIR, NE_SCALE)
    A = State(tle, regions)
    rend = Renderer(W, H, EARTH_TEXTURE, show_fps=args.fps)

    if args.png:                                        # deterministic headless render
        for _ in range(100):
            if tle.sat is not None and (regions.ready or regions.error):
                break
            time.sleep(0.1)
        if not isinstance(CLOCK, Clock) or CLOCK.base is None:
            CLOCK = Clock(base=time.time(), manual=True)
        dt = 1.0 / 10.0
        for i in range(args.frames):
            A.flags["demo"] = i < args.hold_frames
            A.step(dt)
            CLOCK.advance(dt)
            A.last_region_t = -1.0
        frame_to_image(rend.render(A)).save(args.png)
        print("saved", args.png, "offset=%.0f s mode=%s region=%s" % (A.offset, A.mode, A.region))
        return

    out = FbOut(fbpath, W, H, args.rotate)
    if not args.no_gpio:
        keep = setup_gpio(A, args.pin)                  # noqa: F841 (keep reference alive)

    period = 1.0 / TARGET_FPS
    last = time.monotonic()
    t_start, frames, fps_t = last, 0, last
    try:
        while True:
            t0 = time.monotonic()
            dt = min(t0 - last, 0.25)
            last = t0
            if args.demo:
                A.flags["demo"] = 5.0 <= ((t0 - t_start) % 25.0) < 13.0
            A.step(dt)
            out.push(rend.render(A))
            frames += 1
            if t0 - fps_t >= 2.0:
                rend.fps, frames, fps_t = frames / (t0 - fps_t), 0, t0
                if args.fps:
                    print("%.1f fps  (render+write)" % rend.fps)
            spare = period - (time.monotonic() - t0)
            if spare > 0:
                time.sleep(spare)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
