# camera.py
from dataclasses import dataclass
import math

@dataclass
class Camera:
    r: float = 18.0              # radius from origin
    th: float = math.pi * 0.60   # polar angle from +z
    ph: float = 0.40             # azimuth
    fov: float = 45.0            # vertical FOV in degrees

    def to_tuple(self):
        return (float(self.r), float(self.th), float(self.ph), float(self.fov))
