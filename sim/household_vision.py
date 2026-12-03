"""Generic top-face pose from delivered RGB. All products share one printed pattern."""
import cv2
import numpy as np

from sim.anonymous_vision import BARE, EMPTY, FEED, TOP, TRAY_XY, StationVision, Surface, View, square_yaw
from sim.camera_geometry import CAMERA_TO_WORLD, EYE, K, STATION_Y, TRAY_LABEL, detector
from sim.local_visual_control import VisualCentering
from sim.visual_perception import SQUARE, rays_at_plane, refine_border
from sim.workcell import TABLE_Z


TAG_WIDTH = .026


class TopReader:
    def __init__(self):
        self.detector=detector()
        self.corners_m=SQUARE*TAG_WIDTH

    def read(self,rgb):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        quads,ids,_=self.detector.detectMarkers(gray)
        tray=None;faces=[];feed=[];bare=empty=False
        entries=[] if ids is None else sorted(zip(ids.ravel().tolist(),quads),key=lambda a:(a[0],*a[1][0].mean(axis=0)))
        for kind,quad in entries:
            if kind==BARE:bare=True;continue
            if kind==EMPTY:empty=True;continue
            p=refine_border(gray,quad[0].astype(float))
            if kind==0:
                world=rays_at_plane(p,0,.52+TRAY_LABEL.center[0],EYE)
                tray=float(world[:,1].mean()-STATION_Y)
            elif kind==TOP:
                ok,r,t=cv2.solvePnP(self.corners_m,p,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok or t[2,0]<=0:continue
                rot=CAMERA_TO_WORLD@cv2.Rodrigues(r)[0]
                if rot[2,2]<.65:continue
                top=EYE+CAMERA_TO_WORLD@t[:,0]-.00012*rot[:,2]
                faces.append((top,float(square_yaw(rot[:,0]))))
                if np.linalg.norm(top[:2]-FEED)<.042 and TABLE_Z+.018<=top[2]<=TABLE_Z+.105:
                    feed.append(top)
        return View(tray,faces,np.median(feed,axis=0) if feed else None,bare,empty)


class TopVision(StationVision):
    def __init__(self,motion):
        super().__init__(motion)
        self.held_half=None

    def surface(self,now,expected=None,*,exclude_gripper=False):
        records=[];pads=[]
        for s in self.history:
            if not 0<=now-s.stamp<=.40 or s.view.displacement is None:continue
            rail=TRAY_XY+[0,s.view.displacement]
            visible=[]
            for top,yaw in s.view.blocks:
                if np.linalg.norm(top[:2]-rail)>.077 or top[2]<TABLE_Z+.016:continue
                if exclude_gripper and self.held_half is not None:
                    held_top=s.tcp + s.rot@np.array([0.,0.,-self.held_half])
                    if np.linalg.norm(top-held_top)<.040:continue
                if expected is not None and abs(top[2]-expected.center[2])>.026:continue
                visible.append((top,yaw))
            if visible:
                top,yaw=max(visible,key=lambda entry:entry[0][2])
                records.append((s.stamp,np.r_[top[:2]-rail,top[2]],yaw))
            elif s.view.bare:
                pads.append(s.stamp)
        if records:
            z=max(r[1][2] for r in records)
            records=[r for r in records if z-r[1][2]<.020]
        if len(records)>=2:
            pts=np.asarray([p for _,p,_ in records]);center=np.median(pts,axis=0)
            yaw=np.angle(np.mean([np.exp(4j*a) for _,_,a in records]))/4
            return Surface(center,float(yaw),0.,float(np.median(np.linalg.norm(pts[:,:2]-center[:2],axis=1))),
                           records[-1][0],False)
        if len(pads)>=2 and (expected is None or expected.on_tray):
            return Surface(np.array([0.,0.,TABLE_Z]),0.,0.,0.,pads[-1],True)
        return None

    def grip_offset(self,now,since,wrist_rot):
        offsets=[]
        for s in self.history:
            if s.stamp<since or now-s.stamp>1.2:continue
            for top,_ in s.view.blocks:
                center=top+s.rot@np.array([0.,0.,self.held_half])
                if np.linalg.norm(center-s.tcp)<.029:
                    offsets.append(s.rot.T@(center-s.tcp))
        if not offsets:return np.zeros(3),False
        return np.clip(wrist_rot@np.median(offsets,axis=0),-.012,.012),True


class PackageCentering(VisualCentering):
    def pickup_geometry(self,source):
        half=.5*(float(source[2])-TABLE_Z)
        self.port.vision.held_half=half
        return np.r_[source[:2],TABLE_Z+half],half
