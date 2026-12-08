import json, time, requests
from datetime import datetime
import requests
import numpy as np
import matplotlib.pyplot as plt

def sphere(r, phi,theta):
    x = r * np.cos(phi) * np.sin(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(theta)
    return x, y, z

def getcoords():
    req = requests.get("https://api.wheretheiss.at/v1/satellites/25544")
    obj = req.json()
    return obj['latitude'], obj['longitude']

def getocean(data):
    if 'error' not in data:
        return data.get('name', 'Unknown Ocean')
    return 'Open Ocean (unidentified)'
