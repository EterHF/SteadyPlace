"""Fixed calibration and printable fiducials used with actual RGB images."""
from dataclasses import dataclass

import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
WIDTH, HEIGHT = 960, 600
EYE = np.array([1.20, -.04, .58])
LOOK_AT = np.array([.50, .00, .18])
FOV_Y = 35.
STATION_Y = .18


def unit(vector):
    return vector / np.linalg.norm(vector)


optical_z = unit(LOOK_AT - EYE)
optical_x = unit(np.cross(optical_z, [0., 0., 1.]))
CAMERA_TO_WORLD = np.column_stack((optical_x, np.cross(optical_z, optical_x), optical_z))
focal = .5 * HEIGHT / np.tan(np.radians(FOV_Y / 2))
K = np.array([[focal, 0., (WIDTH-1)/2], [0., focal, (HEIGHT-1)/2], [0., 0., 1.]])


@dataclass(frozen=True)
class Label:
    body: str
    center: tuple
    right: tuple
    up: tuple
    width: float

    def frame(self):
        return np.column_stack((self.right, self.up, np.cross(self.right, self.up)))


# Width is the black code including its border. The white quiet zone surrounds it.
TRAY_LABEL = Label("tray", (.11112, 0., 0.), (0, 1, 0), (0, 0, 1), .033)


def detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    return cv2.aruco.ArucoDetector(DICTIONARY, params)
