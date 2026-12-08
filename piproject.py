import json, time, requests
from datetime import datetime
import requests
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import PIL

plt.ion()
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(projection='3d')

from piproject_fns import *

def setsymbounds():
    a = 2.5
    ax.set_xlim(-a,a)
    ax.set_ylim(-a,a)
    ax.set_zlim(-a,a)

def plotsphere():

    phi, theta = np.mgrid[0:2 * np.pi:50j, 0:np.pi:25j]
    x,y,z = sphere(2,phi,theta)
    # ax.plot_surface(x, y, z, cmap='viridis', alpha=0.3)
    ax.plot3D(x, y, z)
    setsymbounds()
    # ax.grid(False)
    # ax.set_axis_off()
    ax.set_aspect('equal')

def plotearth():

    bm = PIL.Image.open('earth.jpg')
    # it's big, so I'll rescale it, convert to array, and divide by 256 to get RGB values that matplotlib accept
    bm = np.array(bm.resize([d for d in bm.size])) / 256.

    # coordinates of the image - don't know if this is entirely accurate, but probably close
    lons = np.linspace(-180, 180, bm.shape[1]) * np.pi / 180
    lats = np.linspace(-90, 90, bm.shape[0])[::-1] * np.pi / 180
    r = 1.5
    x = r * np.outer(np.cos(lons), np.cos(lats)).T
    y = r * np.outer(np.sin(lons), np.cos(lats)).T
    z = r * np.outer(np.ones(np.size(lons)), np.sin(lats)).T
    ax.plot_surface(x, y, z, rstride=4, cstride=4, facecolors=bm, alpha=0.3)
    setsymbounds()
    ax.grid(False)
    ax.set_axis_off()
    ax.set_aspect('equal')


def plotiss(lat, lon):
    phi = np.radians(lon); theta = np.radians(90-lat)
    x,y,z = sphere(2.1,phi,theta)
    # ax.plot3D(x, y, z)
    ax.scatter(x, y, z, color='red', s=80, zorder=5, label='ISS')

# lat = 23
# lon = -171

#initial plotting
plotsphere()
lat, lon = getcoords()
plotiss(lat,lon)
ax.view_init(elev=20, azim=-25)
# plt.show()
fig.show()

def locate(lat, lon):
    url = (
        f"https://nominatim.openstreetmap.org/reverse"
        f"?format=jsonv2&lat={lat}&lon={lon}&layer=address"
        f"&email=10953034@uvu.edu"
    )

    osm = requests.get(url,
                       headers={'User-Agent': 'UVU-Arduino-Project/1.0 (10953034@uvu.edu)'},
                       timeout=10)
    osmdata = osm.json()

    try:
        if 'error' in osmdata and osmdata['error'] == 'Unable to geocode':
            ocean = getocean(osmdata)
            print(f"The ISS is currently over: {ocean}")
        else:
            state = osmdata['address']['state']
            cocode = osmdata['address']['country_code'].upper()
            print(f"The ISS is currently over: {state}, {cocode}\n")
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
    except:
        print(f"Request failed: Something went wrong.")

print(lat,lon)
locate(lat,lon)

    # Get ocean by checking last country/coast

# xlist = []; ylist = []; zlist = []



# while True:
#     lat, lon = getcoords()
#     phi = np.radians(lon); theta = np.radians(90-lat)
#     x,y,z = sphere(2.1,phi,theta)
#     xlist.append(x)
#     ylist.append(y)
#     zlist.append(z)
#     # plotiss(lat,lon)
#     print(f"x: {xlist} y: {ylist} z: {zlist}")
#     ax.scatter(xlist, ylist, zlist, color='red', s=80, zorder=5, label='ISS')
#     plt.pause(0.01)
#     time.sleep(5)