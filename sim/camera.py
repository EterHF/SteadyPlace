"""Physical rendering of the camera and printed markers."""

import cv2
import mujoco as mj
import numpy as np

from sim.calibration import CAMERA_TO_WORLD, DICTIONARY, FOV_Y, HEIGHT, WIDTH


class RGBCamera:
    """Renderer side only. Generate depth-tested pixels from the physical scene and decals."""

    def __init__(self, model, data, *, decals, physical_origin):
        self.model = model
        camera = model.camera("overview").id
        model.cam_pos[camera] = physical_origin
        gl_rotation = CAMERA_TO_WORLD * [1, -1, -1]
        mj.mju_mat2Quat(model.cam_quat[camera], np.ascontiguousarray(gl_rotation.ravel()))
        model.cam_fovy[camera] = FOV_Y
        mj.mj_forward(model, data)
        self.renderer = mj.Renderer(model, height=HEIGHT, width=WIDTH)
        self.tiles = []
        for marker_id, label in decals:
            frame = label.frame()
            center = np.array(label.center)
            cell = label.width / 6
            body = model.body(label.body).id
            tiles = [(center, 0.64 * label.width, 1.0)]
            pattern = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, 6)
            for row, col in zip(*np.nonzero(pattern == 0)):
                offset = [(col - 2.5) * cell, (2.5 - row) * cell, 0.00008]
                tiles.append((center + frame @ offset, 0.501 * cell, 0.014))
            self.tiles.append(
                (
                    body,
                    frame,
                    [
                        (p, np.array([r, r, 0.000025]), np.array([c, c, c, 1.0], dtype=np.float32))
                        for p, r, c in tiles
                    ],
                )
            )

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
                mj.mjv_initGeom(
                    geom, mj.mjtGeom.mjGEOM_BOX, size, origin + rotation @ offset, orientation, color
                )
                geom.specular = 0.0
                scene.ngeom += 1
        return self.renderer.render()

    def close(self):
        self.renderer.close()
