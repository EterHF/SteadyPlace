"""A fixed RGB camera and printable ArUco labels. No scene state leaves the camera."""
from dataclasses import dataclass

import cv2
import mujoco as mj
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
LABELS = {0: Label("tray", (.11112, 0., 0.), (0, 1, 0), (0, 0, 1), .033)}
for block in range(1, 5):
    name = f"block{block}"
    LABELS[2*block-1] = Label(name, (.02512, 0., 0.), (0, 1, 0), (0, 0, 1), .036)
    LABELS[2*block] = Label(name, (0., 0., .02512), (0, 1, 0), (-1, 0, 0), .036)


class RGBCamera:
    """Renderer side only. Generate depth-tested pixels from the physical scene and decals."""

    def __init__(self, model, data):
        self.model = model
        camera = model.camera("overview").id
        model.cam_pos[camera] = EYE
        gl_rotation = CAMERA_TO_WORLD * [1, -1, -1]
        mj.mju_mat2Quat(model.cam_quat[camera], np.ascontiguousarray(gl_rotation.ravel()))
        model.cam_fovy[camera] = FOV_Y
        mj.mj_forward(model, data)
        self.renderer = mj.Renderer(model, height=HEIGHT, width=WIDTH)
        self.tiles = []
        for marker_id, label in LABELS.items():
            frame = label.frame()
            center = np.array(label.center)
            cell = label.width / 6
            body = model.body(label.body).id
            tiles = [(center, .64 * label.width, 1.)]
            pattern = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, 6)
            for row, col in zip(*np.nonzero(pattern == 0)):
                offset = [(col-2.5)*cell, (2.5-row)*cell, .00008]
                tiles.append((center + frame @ offset, .501*cell, .014))
            self.tiles.append((body, frame, [(p, np.array([r, r, .000025]),
                                             np.array([c, c, c, 1.], dtype=np.float32))
                                            for p, r, c in tiles]))

    def read(self, data):
        self.renderer.update_scene(data, camera="overview")
        scene = self.renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for body, face, tiles in self.tiles:
            origin = data.xpos[body]
            rotation = data.xmat[body].reshape(3, 3)
            orientation = np.ascontiguousarray((rotation @ face).ravel())
            for offset, size, color in tiles:
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_BOX, size, origin + rotation @ offset,
                                orientation, color)
                geom.specular = 0.
                scene.ngeom += 1
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    return cv2.aruco.ArucoDetector(DICTIONARY, params)


if __name__ == "__main__":
    import argparse
    from PIL import Image
    from sim.stack import StackRun
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    args = parser.parse_args()
    scene = StackRun(1.387, tray_phase=np.radians(54.5))
    camera = RGBCamera(scene.model, scene.data)
    try:
        rgb = camera.read(scene.data)
        Image.fromarray(rgb).save(args.output)
        corners, ids, _ = detector().detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        print("Visible printed codes", [] if ids is None else sorted(ids.ravel().tolist()))
        assert ids is not None and 0 in ids and len({LABELS[int(i)].body for i in ids.ravel()}) == 5
    finally:
        camera.close()
