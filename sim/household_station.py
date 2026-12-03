"""Variable physical stock, anonymous optical labels, and independent transport evaluation."""
from functools import partial
import cv2
import mujoco as mj
import numpy as np

from sim.anonymous_station import Cell, place_until_empty
from sim.anonymous_vision import BARE, EMPTY, PAD, POCKET, TOP
from sim.camera_geometry import Label, TRAY_LABEL
from sim.capacity_trials import paired_transport
from sim.household_objects import CATALOG, package_model
from sim.household_vision import PackageCentering, TAG_WIDTH, TopReader, TopVision
from sim.local_visual_control import PredictiveTrayMotion


class PackageCell(Cell):
    def __init__(self,job,**hooks):
        case=job["case"];self.stationary=job["speed"]=="static"
        ids=np.random.default_rng([case.get("identity_seed",case["seed"]),43]).permutation(len(job["items"]))
        self.stock_by_id=dict(zip(ids,job["items"]))
        super().__init__(case,"mixed",motion=PredictiveTrayMotion(),**hooks)
        self.dt=self.score_dt=.002
        self.substeps=round(self.dt/self.model.opt.timestep)
        self.fixed_score=[0,0,True,False]

    def sensors(self,motion,anchor):
        return TopVision(motion),TopReader()

    def station_model(self,n):
        return package_model([self.stock_by_id[i] for i in range(n)])

    def part_half_height(self,i):
        return CATALOG[self.stock_by_id[i]].height_mm/2000

    def order_clearance(self):
        half=np.array([self.part_half_height(i) for i in self.sequence])
        return (half[:-1]+half[1:])/2

    def decals(self):
        yield 0,TRAY_LABEL
        yield BARE,PAD
        yield EMPTY,POCKET
        for i,body in enumerate(self.blocks):
            yield TOP,Label(self.model.body(body).name,(0,0,self.part_half_height(i)+.00012),(0,1,0),(-1,0,0),TAG_WIDTH)

    def tray_reference(self):
        return (0.,0.) if self.stationary else super().tray_reference()

    def apply_actuators(self,effort,grip):
        self.data.ctrl[:7]=effort;self.data.ctrl[self.gripper]=grip
        for _ in range(self.substeps):
            pos,vel=self.tray_reference()
            self.data.ctrl[self.tray_drive]=(self._tray_inertial_force(self.model.body_mass[self.tray],pos)
                +self.model.dof_damping[self.slide_v]*vel+1100.*(pos-self.data.qpos[self.slide_q])
                +62.*(vel-self.tray_velocity))
            mj.mj_step(self.model,self.data)
        mj.mj_forward(self.model,self.data);self.read_encoders()

    def transport_tick_score(self,elapsed,loaded,ordered,arm):
        if elapsed<=5.0+1.e-8:
            self.fixed_score[0]+=1;self.fixed_score[1]+=loaded
            self.fixed_score[2]&=ordered;self.fixed_score[3]|=arm


def run_job(job,**hooks):
    cv2.setNumThreads(1)
    cell=PackageCell(job,**hooks)
    try:
        heights=[2*cell.part_half_height(i) for i in cell.sequence]
        return paired_transport(cell,partial(place_until_empty,policy_type=PackageCentering),heights)
    finally:
        cell.close()
