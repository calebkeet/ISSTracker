#!/usr/bin/env python3
"""
ISS Globe - Raspberry Pi 3B + small touchscreen
================================================
* Textured Earth (inertial frame: the planet spins, the ISS orbit plane stays put)
* ISS marker + fading trail, positions from SGP4 propagated locally from a TLE
* HOLD the on-screen button (touch), a GPIO push-button, or SPACE:
      time accelerates with easing -> ISS shows where it WILL be;
  release -> time eases back to the present.
* HUD: real time, simulated time, country / ocean under the ISS (offline lookup)

Run:   python3 iss_globe.py            (fullscreen)
       python3 iss_globe.py --windowed --size 800x480
       python3 iss_globe.py --check    (compare SGP4 against wheretheiss.at, then exit)
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import gpiozero
import shapely

import numpy as np
import requests
from PIL import Image
from sgp4.api import Satrec

# ───────────────────────────── configuration ─────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EARTH_TEXTURE = os.path.join(HERE, "earth.jpg")      # equirectangular, 2:1
NE_SCALE = "110m"            # "110m" (fast, coarse) or "50m" (better coastlines, slower)

GPIO_PIN = 22                # BCM number. CHECK it is free on YOUR screen/HAT.

FRAME_MS = 33                # ~30 fps target

# time-lapse behaviour
MAX_SPEED = 600.0            # sim-seconds per real second at full ramp (~1 orbit / 9 s)
RAMP_UP_S = 2.0              # real seconds to reach MAX_SPEED (smootherstep)
RETURN_S = 1.5               # real seconds for the rewind to "now" (smootherstep)
MAX_OFFSET_S = 6 * 3600      # how far ahead you may look (TLE error grows with time)

# look
ALT_EXAG = 4.0               # altitude exaggeration (true 420 km would hug the surface)
TRAIL_SPAN_S = 2200.0        # trail length in simulated seconds (~40 % of an orbit)
TRAIL_N = 120
CAM_DIST = 4.2
CAM_FOV_DEG = 38.0
CAM_ELEV_DEG = 28.0
CAM_AZ_START = 20.0
CAM_DRIFT_DEG_S = 0.5        # slow camera drift so the view is never static (0 = off)

TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
TLE_MAX_AGE_S = 6 * 3600     # do not re-download more often than this
USER_AGENT = "iss-globe/1.0 (class project; Raspberry Pi)"

R_MEAN_KM = 6371.0088
WGS84_A = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


# ───────────────────────────── math helpers ──────────────────────────────────
def smootherstep(x):
    x = 0.0 if x < 0.0 else 1.0 if x > 1.0 else x
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def unix_to_jd_fr(t):
    """POSIX seconds -> (jd, fr) with jd at 0h, as SGP4 wants."""
    day = t / 86400.0
    whole = math.floor(day)
    return 2440587.5 + whole, day - whole


def gmst_deg(jd, fr):
    """Greenwich mean sidereal time (degrees), IAU-1982 linear term (good to ~1e-4 deg here)."""
    d = (jd - 2451545.0) + fr
    return (280.46061837 + 360.98564736629 * d) % 360.0


def teme_to_ecef(r, gmst):
    c, s = math.cos(math.radians(gmst)), math.sin(math.radians(gmst))
    return (c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2])


def ecef_to_geodetic(x, y, z):
    """WGS84 geodetic lat/lon (deg), altitude (km). Iterative; fine for LEO."""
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
    """Full state at POSIX time t_unix, or None on SGP4 error."""
    jd, fr = unix_to_jd_fr(t_unix)
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        return None
    g = gmst_deg(jd, fr)
    lat, lon, alt = ecef_to_geodetic(*teme_to_ecef(r, g))
    return {"r": np.array(r), "lat": lat, "lon": lon, "alt": alt, "gmst": g,
            "speed": math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)}


def scene_pos(r):
    """TEME km (N,3) or (3,) -> scene units (Earth radius = 1) with exaggerated altitude."""
    r = np.atleast_2d(np.asarray(r, dtype=np.float64))
    rn = np.linalg.norm(r, axis=1)
    k = (1.0 + ALT_EXAG * (rn - R_MEAN_KM) / R_MEAN_KM) / rn
    return r * k[:, None]


def trail_positions(sat, t_unix, dts):
    """Scene positions at t_unix - dts[i]. Returns (N,3) float32 or None."""
    jd0, fr0 = unix_to_jd_fr(t_unix)
    fr = fr0 - dts / 86400.0
    jd = np.full_like(fr, jd0)
    e, r, _ = sat.sgp4_array(jd, fr)
    if np.any(e != 0):
        return None
    return np.ascontiguousarray(scene_pos(r), dtype=np.float32)


# ───────────────────────────── TLE manager ───────────────────────────────────
class TleStore:
    """Keeps a Satrec for the ISS. Downloads in a background thread, caches to disk."""

    def __init__(self, path):
        self.path = path
        self.sat = None
        self.status = "no orbit data yet"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._load_disk()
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
        sat = Satrec.twoline2rv(*pair)
        self.sat = sat                      # atomic reference swap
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
        while True:
            try:
                stale = (not os.path.exists(self.path)
                         or time.time() - os.path.getmtime(self.path) > TLE_MAX_AGE_S)
                if stale:
                    r = requests.get(TLE_URL, timeout=15, headers={"User-Agent": USER_AGENT})
                    r.raise_for_status()
                    self._install(r.text)
                    with open(self.path, "w") as f:
                        f.write(r.text)
                time.sleep(600)
            except Exception as ex:
                self.status = "TLE download failed: %s" % type(ex).__name__
                time.sleep(900)             # be polite after failures


# ───────────────────────────── offline reverse geocoding ─────────────────────
class RegionFinder:
    """Point-in-polygon on Natural Earth countries, then marine polygons for oceans/seas."""

    def __init__(self, data_dir, scale):
        self.ready = False
        self.error = None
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
            feats = json.load(f)["features"]
        geoms = [shape(ft["geometry"]) for ft in feats if ft.get("geometry")]
        names = [self._name(ft["properties"]) for ft in feats if ft.get("geometry")]
        return geoms, names

    def _load(self):
        try:
            from shapely.strtree import STRtree
            s = self._scale
            self.cg, self.cn = self._read("ne_%s_admin_0_countries.geojson" % s)
            self.mg, self.mn = self._read("ne_%s_geography_marine_polys.geojson" % s)
            self.ctree, self.mtree = STRtree(self.cg), STRtree(self.mg)
            self.marea = [g.area for g in self.mg]
            self.ready = True
        except Exception as ex:
            self.error = "%s: %s" % (type(ex).__name__, ex)
            print("RegionFinder disabled:", self.error, file=sys.stderr)

    def lookup(self, lat, lon):
        if self.error:
            return "(no region data)"
        if not self.ready:
            return "loading map data..."
        from shapely.geometry import Point
        pt = Point(lon, lat)
        hits = self.ctree.query(pt, predicate="intersects")
        if len(hits):
            return self.cn[int(hits[0])]
        hits = self.mtree.query(pt, predicate="intersects")
        if len(hits):
            return self.mn[int(min(hits, key=lambda i: self.marea[int(i)]))]
        return "open water"


# ───────────────────────────── application state ─────────────────────────────
class App:
    def __init__(self, args):
        self.args = args
        self.W, self.H = [int(v) for v in args.size.lower().split("x")]
        self.tle = TleStore(os.path.join(DATA_DIR, "iss.tle"))
        self.region_finder = RegionFinder(DATA_DIR, NE_SCALE)
        self.flags = {"touch": False, "gpio": False, "key": False}
        self.gpio_btn = None

        self.offset = 0.0
        self.rate = 0.0
        self.mode = "live"          # live | hold | return
        self.hold_t = self.ret_t = self.ret_from = 0.0

        self.iss = None
        self.trail_pos = None
        self.trail_dts = np.linspace(0.0, TRAIL_SPAN_S, TRAIL_N)
        a = np.linspace(1.0, 0.0, TRAIL_N) ** 1.5
        col = np.zeros((TRAIL_N, 4), dtype=np.float32)
        col[:, 0], col[:, 1], col[:, 2], col[:, 3] = 1.0, 0.82, 0.25, a
        self.trail_col = np.ascontiguousarray(col)

        self.region = ""
        self.last_region_t = 0.0
        self.last_t = time.monotonic()
        self.cam_az = CAM_AZ_START
        self.t0 = time.monotonic()
        self.frames, self.fps, self.fps_t = 0, 0.0, time.monotonic()

        self.tex = None
        self.earth_list = None
        self.marker_list = None

    # ---- simulation clock + orbit ------------------------------------------
    def step(self, dt):
        held = any(self.flags.values())
        prev = self.offset
        if held:
            if self.mode != "hold":
                self.mode, self.hold_t = "hold", 0.0
            self.hold_t += dt
            speed = MAX_SPEED * smootherstep(self.hold_t / RAMP_UP_S)
            self.offset = min(self.offset + speed * dt, MAX_OFFSET_S)
        else:
            if self.mode == "hold":
                self.mode, self.ret_t, self.ret_from = "return", 0.0, self.offset
            if self.mode == "return":
                self.ret_t += dt
                self.offset = self.ret_from * (1.0 - smootherstep(self.ret_t / RETURN_S))
                if self.ret_t >= RETURN_S:
                    self.offset, self.mode = 0.0, "live"
        self.rate = (self.offset - prev) / dt if dt > 0 else 0.0

        self.cam_az += CAM_DRIFT_DEG_S * dt

        sat = self.tle.sat
        if sat is None:
            self.iss = None
            return
        t_sim = time.time() + self.offset
        st = iss_state(sat, t_sim)
        self.iss = st
        if st is None:
            return
        tp = trail_positions(sat, t_sim, self.trail_dts)
        if tp is not None:
            self.trail_pos = tp
        now = time.monotonic()
        if now - self.last_region_t > 0.12:
            self.last_region_t = now
            self.region = self.region_finder.lookup(st["lat"], st["lon"])


S = None  # singleton, set in main()

# ───────────────────────────── OpenGL part ───────────────────────────────────
from OpenGL.GL import *      # noqa: E402
from OpenGL.GLU import *     # noqa: E402
from OpenGL.GLUT import *    # noqa: E402


def build_earth_list(stacks=40, slices=80):
    """Sphere mesh with EXACT equirectangular mapping (no fudge offsets).
    Vertex (lat, lon) -> x=cos(lat)cos(lon), y=cos(lat)sin(lon), z=sin(lat): this is the ECEF
    frame, so rotating by GMST about +z gives the inertial (TEME) frame SGP4 uses.
    Texture: u=(lon+180)/360 ; v=(90-lat)/180 (image row 0 = north pole, so no flip)."""
    lst = glGenLists(1)
    glNewList(lst, GL_COMPILE)
    for i in range(stacks):
        lat0 = 90.0 - 180.0 * i / stacks
        lat1 = 90.0 - 180.0 * (i + 1) / stacks
        glBegin(GL_TRIANGLE_STRIP)
        for j in range(slices + 1):
            lon = -180.0 + 360.0 * j / slices
            for lat in (lat0, lat1):
                la, lo = math.radians(lat), math.radians(lon)
                x, y, z = math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)
                glNormal3f(x, y, z)
                glTexCoord2f((lon + 180.0) / 360.0, (90.0 - lat) / 180.0)
                glVertex3f(x, y, z)
        glEnd()
    glEndList()
    return lst


def build_marker_list():
    lst = glGenLists(1)
    glNewList(lst, GL_COMPILE)
    q = gluNewQuadric()
    gluSphere(q, 0.03, 14, 10)
    gluDeleteQuadric(q)
    glEndList()
    return lst


def load_texture(path):
    img = Image.open(path).convert("RGB")
    if abs(img.width / img.height - 2.0) > 0.02:
        print("WARNING: texture is not 2:1 - it will be stretched; a map must be equirectangular.",
              file=sys.stderr)
    maxsz = int(glGetIntegerv(GL_MAX_TEXTURE_SIZE))
    w = min(2048, maxsz)           # VideoCore IV: keep it modest
    img = img.resize((w, w // 2), Image.LANCZOS)
    data = np.asarray(img, dtype=np.uint8)
    tid = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tid)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGB, img.width, img.height,
                      GL_RGB, GL_UNSIGNED_BYTE, data)
    return tid


# ---- text -------------------------------------------------------------------
def _safe(s):
    return "".join(ch if ord(ch) < 256 else "?" for ch in s)


def text_width(font, s):
    return sum(glutBitmapWidth(font, ord(c)) for c in _safe(s))


def draw_text(x, y, s, font, color):
    glColor4f(*color)
    glRasterPos2f(x, y)
    for ch in _safe(s):
        glutBitmapCharacter(font, ord(ch))


def fmt_offset(sec):
    sign = "+" if sec >= 0 else "-"
    sec = int(abs(sec))
    return "%s%02d:%02d:%02d" % (sign, sec // 3600, (sec % 3600) // 60, sec % 60)


def button_rect():
    bw = max(int(0.36 * S.W), 150)
    bh = max(int(0.17 * S.H), 46)
    m = 8
    return (S.W - bw - m, m, S.W - m, m + bh)      # x0, y0, x1, y1 (origin bottom-left)


def draw_hud():
    W, H = S.W, S.H
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, W, 0, H)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    BIG, SMALL = GLUT_BITMAP_HELVETICA_18, GLUT_BITMAP_HELVETICA_12
    white, dim, amber = (1, 1, 1, 1), (0.7, 0.75, 0.85, 1), (1.0, 0.8, 0.25, 1)

    st = S.iss
    if st is None:
        draw_text(10, H - 24, "waiting for orbit data...", BIG, white)
        draw_text(10, H - 42, S.tle.status, SMALL, dim)
    else:
        ns = "N" if st["lat"] >= 0 else "S"
        ew = "E" if st["lon"] >= 0 else "W"
        draw_text(10, H - 24, S.region, BIG, white)
        draw_text(10, H - 42, "%6.2f%s  %7.2f%s" % (abs(st["lat"]), ns, abs(st["lon"]), ew), SMALL, dim)
        draw_text(10, H - 56, "alt %.0f km" % st["alt"], SMALL, dim)

    # time block (bottom-left)
    now = time.time()
    simt = now + S.offset
    utc = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t))
    draw_text(10, 44, "NOW  %s UTC" % utc(now), SMALL, dim)
    draw_text(10, 30, "       %s" % time.strftime("%H:%M:%S %Z (local)", time.localtime(now)), SMALL, dim)
    if abs(S.offset) < 0.5 and S.mode == "live":
        draw_text(10, 14, "SIM   live", SMALL, dim)
    else:
        draw_text(10, 14, "SIM  %s UTC  (%s)" % (utc(simt), fmt_offset(S.offset)), SMALL, amber)

    # data-quality line (top-right)
    age = S.tle.age_hours(simt)
    if age is not None:
        msg = "TLE age %.1f h" % age
        draw_text(W - 10 - text_width(SMALL, msg), H - 16, msg, SMALL, dim)

    # button
    x0, y0, x1, y1 = button_rect()
    pressed = any(S.flags.values())
    frac = min(1.0, abs(S.rate) / MAX_SPEED)
    glColor4f(0.15, 0.2, 0.3, 0.85)
    glRectf(x0, y0, x1, y1)
    if frac > 0:
        glColor4f(0.95, 0.65, 0.1, 0.9)
        glRectf(x0, y0, x0 + (x1 - x0) * frac, y1)
    glColor4f(1, 1, 1, 1 if pressed else 0.5)
    glBegin(GL_LINE_LOOP)
    glVertex2f(x0, y0); glVertex2f(x1, y0); glVertex2f(x1, y1); glVertex2f(x0, y1)
    glEnd()
    label = ("TIME-LAPSE x%d" % round(abs(S.rate))) if abs(S.rate) > 1 else "HOLD: TIME-LAPSE"
    if S.rate < -1:
        label = "REWIND x%d" % round(abs(S.rate))
    draw_text((x0 + x1) / 2 - text_width(BIG, label) / 2, (y0 + y1) / 2 - 6, label, BIG, white)

    if S.args.fps:
        draw_text(W - 70, H - 30, "%.0f fps" % S.fps, SMALL, dim)

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST)


# ---- GLUT callbacks ---------------------------------------------------------
def display():
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glLightfv(GL_LIGHT0, GL_POSITION, (-3.0, 4.0, 5.0, 0.0))   # eye space: fixed to camera
    az, el = math.radians(S.cam_az), math.radians(CAM_ELEV_DEG)
    gluLookAt(CAM_DIST * math.cos(el) * math.cos(az),
              CAM_DIST * math.cos(el) * math.sin(az),
              CAM_DIST * math.sin(el),
              0, 0, 0, 0, 0, 1)

    gmst = S.iss["gmst"] if S.iss else 0.0

    # Earth (ECEF mesh rotated by GMST -> inertial frame)
    glEnable(GL_LIGHTING)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, S.tex)
    glColor3f(1, 1, 1)
    glPushMatrix()
    glRotatef(gmst, 0, 0, 1)
    glCallList(S.earth_list)
    glPopMatrix()
    glDisable(GL_TEXTURE_2D)
    glDisable(GL_LIGHTING)

    if S.iss is not None and S.trail_pos is not None:
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(3.0)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, S.trail_pos)
        glColorPointer(4, GL_FLOAT, 0, S.trail_col)
        glDrawArrays(GL_LINE_STRIP, 0, len(S.trail_pos))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

        p = S.trail_pos[0]                      # head of trail == current ISS position
        pulse = 1.0 + 0.5 * (0.5 + 0.5 * math.sin(2.0 * math.pi * (time.monotonic() - S.t0) / 1.6))
        glPushMatrix()
        glTranslatef(float(p[0]), float(p[1]), float(p[2]))
        glColor4f(1.0, 0.25, 0.15, 0.28)
        glPushMatrix()
        glScalef(1.8 * pulse, 1.8 * pulse, 1.8 * pulse)
        glCallList(S.marker_list)
        glPopMatrix()
        glColor4f(1.0, 0.15, 0.1, 1.0)
        glCallList(S.marker_list)
        glPopMatrix()

    draw_hud()
    glutSwapBuffers()


def reshape(w, h):
    h = max(h, 1)
    S.W, S.H = w, h
    glViewport(0, 0, w, h)
    aspect = w / float(h)
    fovy = CAM_FOV_DEG
    if aspect < 1.0:   # portrait: widen vertical FOV so the orbit still fits horizontally
        fovy = math.degrees(2 * math.atan(math.tan(math.radians(CAM_FOV_DEG) / 2) / aspect))
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(fovy, aspect, 0.5, 50.0)
    glMatrixMode(GL_MODELVIEW)


def tick(_value):
    now = time.monotonic()
    dt = min(now - S.last_t, 0.1)
    S.last_t = now
    S.step(dt)
    S.frames += 1
    if now - S.fps_t >= 2.0:
        S.fps, S.frames, S.fps_t = S.frames / (now - S.fps_t), 0, now
        if S.args.fps:
            print("fps %.1f" % S.fps)
    glutPostRedisplay()
    glutTimerFunc(FRAME_MS, tick, 0)


def on_mouse(button, state, x, y):
    if button != GLUT_LEFT_BUTTON:
        return
    if state == GLUT_DOWN:
        x0, y0, x1, y1 = button_rect()
        yy = S.H - y
        if x0 <= x <= x1 and y0 <= yy <= y1:
            S.flags["touch"] = True
    else:
        S.flags["touch"] = False          # release anywhere ends it


def on_key(key, x, y):
    if key == b" ":
        S.flags["key"] = True
    elif key in (b"q", b"\x1b"):
        try:
            glutLeaveMainLoop()
        except Exception:
            os._exit(0)


def on_key_up(key, x, y):
    if key == b" ":
        S.flags["key"] = False


# ---- GPIO button ------------------------------------------------------------
def setup_gpio(pin):
    """Button between GPIO<pin> and GND; internal pull-up; callbacks run in gpiozero's thread."""
    try:
        from gpiozero import Button
        btn = Button(pin, pull_up=True, bounce_time=0.03)
        btn.when_pressed = lambda: S.flags.__setitem__("gpio", True)
        btn.when_released = lambda: S.flags.__setitem__("gpio", False)
        print("GPIO button on BCM %d ready" % pin)
        return btn
    except Exception as ex:
        print("GPIO button disabled (%s: %s)" % (type(ex).__name__, ex), file=sys.stderr)
        return None


# ---- validation -------------------------------------------------------------
def run_check():
    store = TleStore(os.path.join(DATA_DIR, "iss.tle"))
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
    print("SGP4  lat/lon/alt        : %.3f %.3f %.1f km" % (st["lat"], st["lon"], st["alt"]))
    print("API   lat/lon/alt        : %.3f %.3f %.1f km" % (r["latitude"], r["longitude"], r["altitude"]))
    print("ground-track difference  : %.1f km" % d)
    print("(API timestamp is whole seconds: up to ~7.7 km of that is just rounding)")


# ---- main -------------------------------------------------------------------
def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="800x480", help="WxH (window size; ignored when fullscreen)")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--pin", type=int, default=GPIO_PIN)
    ap.add_argument("--no-gpio", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fps", action="store_true")
    args = ap.parse_args()
    if args.check:
        run_check()
        return

    S = App(args)
    glutInit()
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(S.W, S.H)
    glutCreateWindow(b"ISS Globe")
    if not args.windowed:
        glutFullScreen()
        glutSetCursor(GLUT_CURSOR_NONE)
    glutIgnoreKeyRepeat(1)

    glClearColor(0.0, 0.0, 0.03, 1.0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.30, 0.30, 0.30, 1.0))

    S.tex = load_texture(EARTH_TEXTURE)
    S.earth_list = build_earth_list()
    S.marker_list = build_marker_list()

    if not args.no_gpio:
        S.gpio_btn = setup_gpio(args.pin)

    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutMouseFunc(on_mouse)
    glutKeyboardFunc(on_key)
    glutKeyboardUpFunc(on_key_up)
    glutTimerFunc(FRAME_MS, tick, 0)
    glutMainLoop()


if __name__ == "__main__":
    main()