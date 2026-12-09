"""Fixed calibration and printable fiducials used with actual RGB images."""

from dataclasses import dataclass

import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
WIDTH, HEIGHT = 960, 600
EYE = np.array([1.20, -0.04, 0.58])
LOOK_AT = np.array([0.50, 0.00, 0.18])
FOV_Y = 35.0
STATION_Y = 0.18


def unit(vector):
    return vector / np.linalg.norm(vector)


optical_z = unit(LOOK_AT - EYE)
optical_x = unit(np.cross(optical_z, [0.0, 0.0, 1.0]))
CAMERA_TO_WORLD = np.column_stack((optical_x, np.cross(optical_z, optical_x), optical_z))
focal = 0.5 * HEIGHT / np.tan(np.radians(FOV_Y / 2))
K = np.array([[focal, 0.0, (WIDTH - 1) / 2], [0.0, focal, (HEIGHT - 1) / 2], [0.0, 0.0, 1.0]])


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
TRAY_LABEL = Label("tray", (0.11112, 0.0, 0.0), (0, 1, 0), (0, 0, 1), 0.033)


def detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    return cv2.aruco.ArucoDetector(DICTIONARY, params)


TABLE_Z = 0.12
OPEN = 255.0
HOLD = 118.0
DESCEND_S = 0.47
TOUCHDOWN_S = 0.49
SETTLE_S = 0.14
OPEN_S = 0.24
RETRACT_S = 0.55


FEED = np.array([0.54, -0.176])
TRAY_XY = np.array([0.52, STATION_Y])
TOP, BARE, EMPTY = 2, 3, 4
PAD = Label("tray", (0, 0, 0.0152), (0, 1, 0), (-1, 0, 0), 0.035)
POCKET = Label("world", (*FEED, TABLE_Z + 0.0002), (0, 1, 0), (-1, 0, 0), 0.035)


TAG_WIDTH = 0.026
