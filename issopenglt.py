from OpenGL.GLUT import *
from OpenGL.GLU  import *
from OpenGL.GL   import *
from PIL         import Image
import numpy
import requests
import numpy as np
import math

# ── globals ──────────────────────────────────────────────────────────────────
texture_id  = None
rotation    = 0.0        # current Earth rotation angle (degrees)
iss_lat     = 0.0
iss_lon     = 0.0

# ── ISS fetch ─────────────────────────────────────────────────────────────────
def fetch_iss():
    global iss_lat, iss_lon
    try:
        r = requests.get("https://api.wheretheiss.at/v1/satellites/25544", timeout=5)
        d = r.json()
        iss_lat = d['latitude']
        iss_lon = d['longitude']
    except Exception as e:
        print("ISS fetch failed:", e)

# ── texture loader (called ONCE at startup) ───────────────────────────────────
def load_texture(filename):
    img      = Image.open(filename).convert("RGB")  # ensure RGB, no alpha surprises
    img      = img.transpose(Image.FLIP_TOP_BOTTOM)  # OpenGL origin is bottom-left
    img_data = numpy.array(img, numpy.uint8)         # uint8, not int8!

    tid = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tid)                # bind BEFORE setting parameters
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S,     GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T,     GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB,
                 img.width, img.height, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, img_data)
    return tid

# ── lat/lon → Cartesian (unit sphere) ────────────────────────────────────────
def latlon_to_xyz(lat, lon, r=1.05):
    phi   = math.radians(lon + 270)
    theta = math.radians(90 - lat)   # colatitude
    x = r * np.cos(phi) * np.sin(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(theta)
    return x, y, z

# ── draw ISS as a red dot ─────────────────────────────────────────────────────
def draw_iss():
    x, y, z = latlon_to_xyz(iss_lat, iss_lon)
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glColor3f(1.0, 0.0, 0.0)
    glPointSize(8.0)
    glBegin(GL_POINTS)
    glVertex3f(x, y, z)
    glEnd()
    glEnable(GL_LIGHTING)

# ── main draw callback ────────────────────────────────────────────────────────
def draw_scene():
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glPushMatrix()

    # Spin the Earth
    glRotatef(rotation, 0, 0, 1)

    # Draw textured sphere using a GLU quadric (proper UV mapping)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    quad = gluNewQuadric()
    gluQuadricTexture(quad, GL_TRUE)
    gluQuadricNormals(quad, GLU_SMOOTH)
    gluSphere(quad, 1.0, 64, 64)
    gluDeleteQuadric(quad)
    glDisable(GL_TEXTURE_2D)

    draw_iss()

    glPopMatrix()
    glutSwapBuffers()

# ── animation timer ───────────────────────────────────────────────────────────
ISS_REFRESH_MS = 5000    # re-fetch ISS position every 5 seconds
FRAME_MS       = 16      # ~60 fps

def on_frame(value):
    global rotation
    rotation = (rotation + 0.2) % 360    # rotate Earth slowly
    glutPostRedisplay()
    glutTimerFunc(FRAME_MS, on_frame, 0)

def on_iss_refresh(value):
    fetch_iss()
    glutTimerFunc(ISS_REFRESH_MS, on_iss_refresh, 0)

# ── lighting setup ────────────────────────────────────────────────────────────
def setup_lighting():
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_POSITION, [5, 5, 10, 1])
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  [1.0, 1.0, 1.0, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.2, 0.2, 0.2, 1.0])
    glEnable(GL_TEXTURE_2D)

# ── entry point ───────────────────────────────────────────────────────────────
def main():
    global texture_id

    fetch_iss()   # get initial ISS position before first draw

    glutInit()
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(800, 800)
    glutCreateWindow(b"ISS Tracker - OpenGL")

    setup_lighting()
    texture_id = load_texture('earth.jpg')   # load once here, not per-frame

    glMatrixMode(GL_PROJECTION)
    gluPerspective(50, 1, 0.1, 100)
    glMatrixMode(GL_MODELVIEW)
    gluLookAt(4, 0, 0,
              0, 0, 0,
              0, 0, 1)
    glPushMatrix()

    glutDisplayFunc(draw_scene)
    glutTimerFunc(FRAME_MS,       on_frame,       0)   # start render loop
    glutTimerFunc(ISS_REFRESH_MS, on_iss_refresh, 0)   # start ISS polling

    glutMainLoop()

if __name__ == '__main__':
    main()