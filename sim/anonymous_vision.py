"""An anonymous single-pocket station. The estimator receives RGB and encoder FK at exposure."""
from collections import deque
from dataclasses import dataclass
import cv2
import numpy as np

from sim.camera_geometry import CAMERA_TO_WORLD, EYE, K, TRAY_LABEL, STATION_Y, Label, detector
from sim.workcell import BLOCK_WIDTH, TABLE_Z
from sim.visual_perception import SQUARE, rays_at_plane, refine_border

FEED = np.array([.54, -.176])
TRAY_XY = np.array([.52, STATION_Y])
HALF = BLOCK_WIDTH / 2
SIDE, TOP, BARE, EMPTY = 1, 2, 3, 4
PAD = Label('tray', (0, 0, .0152), (0, 1, 0), (-1, 0, 0), .035)
POCKET = Label('world', (*FEED, TABLE_Z+.0002), (0, 1, 0), (-1, 0, 0), .035)


def printed_faces(bodies):
    yield 0, TRAY_LABEL
    yield BARE, PAD
    yield EMPTY, POCKET
    for body in bodies:
        yield TOP, Label(body, (0,0,.02512), (0,1,0), (-1,0,0), .036)
        for n in ((1,0,0),(0,1,0),(-1,0,0),(0,-1,0)):
            yield SIDE, Label(body, tuple(.02512*np.array(n)), tuple(np.cross((0,0,1),n)), (0,0,1), .036)


@dataclass
class View:
    displacement: float | None
    blocks: list  # list of anonymous (center, square yaw) pairs
    feeder: np.ndarray | None
    bare: bool
    empty: bool


def square_yaw(v):
    return (np.arctan2(v[1],v[0])+np.pi/4) % (np.pi/2) - np.pi/4


class Reader:
    def __init__(self, *, anchor=False):
        self.reader=detector()
        self.anchor=anchor
        self.registration=deque(maxlen=9)
        self.origin=EYE.copy()

    def read(self, rgb):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        corners, ids, _=self.reader.detectMarkers(gray)
        pairs=[] if ids is None else sorted(zip(ids.ravel().tolist(),corners),key=lambda v:(v[0],*v[1][0].mean(axis=0)))
        pairs=[(tag,refine_border(gray,quad[0].astype(float))) for tag,quad in pairs]
        if self.anchor:
            for tag,p in pairs:
                if tag==EMPTY:
                    measured=rays_at_plane(p,2,POCKET.center[2],EYE).mean(axis=0)[:2]
                    self.registration.append(FEED-measured)
                    self.origin=EYE+np.r_[np.median(self.registration,axis=0),0.]
        blocks=[]; feeds=[]; tray=None; bare=empty=False
        for tag,p in pairs:
            if tag==0:
                world=rays_at_plane(p,0,.52+TRAY_LABEL.center[0],self.origin)
                tray=float(world[:,1].mean()-STATION_Y)
            elif tag==BARE:
                bare=True
            elif tag==EMPTY:
                empty=True
            elif tag in (TOP,SIDE):
                obj=SQUARE*.036
                ok,r,t=cv2.solvePnP(obj,p,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok or t[2,0]<=0: continue
                rot=CAMERA_TO_WORLD@cv2.Rodrigues(r)[0]; normal=rot[:,2]
                center=self.origin+CAMERA_TO_WORLD@t[:,0]-.02512*normal
                if tag==TOP and normal[2]<.70 or tag==SIDE and abs(normal[2])>.55: continue
                if tag==TOP:
                    projected=rays_at_plane(p,2,TABLE_Z+BLOCK_WIDTH+.00012,self.origin).mean(axis=0)
                    if np.linalg.norm(projected[:2]-FEED)<.04 and abs(center[2]-TABLE_Z-HALF)<.025:
                        feeds.append(projected[:2])
                yaw=square_yaw(rot[:,0] if tag==TOP else normal)
                blocks.append((center,float(yaw)))
        if not feeds:
            feeds=[c[:2] for c,_ in blocks if np.linalg.norm(c[:2]-FEED)<.035 and abs(c[2]-TABLE_Z-HALF)<.014]
        return View(tray,blocks,np.median(feeds,axis=0) if feeds else None,bare,empty)


@dataclass
class Sample:
    stamp: float
    view: View
    tcp: np.ndarray
    rot: np.ndarray


@dataclass
class Surface:
    center: np.ndarray   # tray-relative x/y and world z of the receiving face
    yaw: float
    speed_y: float
    scatter: float
    stamp: float
    on_tray: bool         # visible landing pad


class StationVision:
    def __init__(self,motion):
        self.history=deque(maxlen=36)
        self.motion=motion

    def ingest(self, sample):
        if self.history and sample.stamp<=self.history[-1].stamp: return
        self.history.append(sample)
        self.motion.update(sample.stamp,sample.view.displacement)

    def feeder(self, now):
        recent=[s.view for s in self.history if now-s.stamp<=.48]
        pickups=[v.feeder for v in recent[-3:] if v.feeder is not None]
        if len(pickups)>=2: return 'loaded',np.median(pickups,axis=0)
        if len(recent)>=3 and all(v.empty and v.feeder is None for v in recent[-3:]): return 'empty',None
        return 'unknown',None

    def surface(self, now, expected=None, *, exclude_gripper=False):
        records=[]; pads=[]
        for s in self.history:
            if now-s.stamp>.60 or s.view.displacement is None: continue
            ref=TRAY_XY+[0,s.view.displacement]; available=[]
            for center,yaw in s.view.blocks:
                if np.linalg.norm(center[:2]-ref)>.074 or center[2]<TABLE_Z+.012: continue
                if exclude_gripper and np.linalg.norm(center-s.tcp)<.035: continue
                face_z=center[2]+HALF
                if expected is not None and abs(face_z-expected.center[2])>.024: continue
                available.append((center,yaw))
            if available:
                z=max(c[2] for c,_ in available)
                top=[(c,y) for c,y in available if z-c[2]<.018]
                pos=np.median([c for c,_ in top],axis=0)
                angle=np.angle(np.mean([np.exp(4j*y) for _,y in top]))/4
                records.append((s.stamp,np.r_[pos[:2]-ref,pos[2]+HALF],angle))
            elif s.view.bare: pads.append(s.stamp)
        if records:
            z=max(p[2] for _,p,_ in records)
            records=[r for r in records if z-r[1][2]<.023]
        if len(records)>=2 and now-records[-1][0]<.40:
            stamps=np.array([s for s,_,_ in records]);points=np.array([p for _,p,_ in records]);delta=stamps-stamps.mean()
            slope=float(np.clip(np.dot(delta,points[:,1]-points[:,1].mean())/max(np.dot(delta,delta),1e-8),-.045,.045))
            center=np.median(points,axis=0);center[1]=np.median(points[:,1]+slope*(stamps[-1]-stamps))
            angle=np.angle(np.mean([np.exp(4j*y) for _,_,y in records]))/4
            return Surface(center,float(angle),slope,float(np.median(np.linalg.norm(points[:,:2]-center[:2],axis=1))),float(stamps[-1]),False)
        if len(pads)>=2 and now-pads[-1]<.40 and (expected is None or expected.on_tray):
            return Surface(np.array([0.,0.,TABLE_Z]),0.,0.,0.,pads[-1],True)
        return None

    def grip_offset(self, now, since, wrist_rot):
        estimates=[]
        for s in self.history:
            if s.stamp<since or now-s.stamp>1.2: continue
            close=[c for c,_ in s.view.blocks if np.linalg.norm(c-s.tcp)<.028]
            if close: estimates.append(s.rot.T@(np.median(close,axis=0)-s.tcp))
        if not estimates: return np.zeros(3),False
        return np.clip(wrist_rot@np.median(estimates,axis=0),-.012,.012),True

    def visual_gap(self,now):
        # Reward from RGB after release. This interface also works with repeated identical tags.
        values=[]
        for s in self.history:
            if now-s.stamp>.45 or s.view.displacement is None: continue
            base=TRAY_XY+[0,s.view.displacement]
            points=sorted((c for c,_ in s.view.blocks if np.linalg.norm(c[:2]-base)<.09 and c[2]>TABLE_Z+.008),key=lambda c:-c[2]);groups=[]
            for p in points:
                if not groups or abs(p[2]-groups[-1][0][2])>.024: groups.append([p])
                else: groups[-1].append(p)
            if not groups: continue
            c=np.median(groups[0],axis=0);xy=base if len(groups)==1 else np.median(groups[1],axis=0)[:2]
            values.append(np.linalg.norm(c[:2]-xy)*1000.)
        return float(np.median(values)) if values else None
