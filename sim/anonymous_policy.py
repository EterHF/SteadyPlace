"""One stationary placement policy for an arbitrary sequence of visible receiving surfaces."""
import numpy as np

from sim.anonymous_vision import HALF, TABLE_Z, TRAY_XY
from sim.workcell import DESCEND_S, HOLD, OPEN, OPEN_S, RETRACT_S, SETTLE_S, TOUCHDOWN_S

INSPECT=np.array([.415,-.065,.415])


class EndJob(Exception): pass
class BlindStop(Exception): pass


class SharedPlacement:
    def __init__(self, port):
        self.port=port

    def pickup_geometry(self, source):
        return np.r_[source, TABLE_Z+HALF], HALF

    def pickup_and_place(self):
        p=self.port; vision=p.vision
        status,source=vision.feeder(p.now)
        surface=vision.surface(p.now)
        if status=='empty':raise EndJob
        if status!='loaded':raise BlindStop('feeder_unobservable')
        if surface is None:raise BlindStop('support_unobservable')
        if not TABLE_Z-.01<=surface.center[2]<=.59:raise BlindStop('outside_workspace')
        source,half_height=self.pickup_geometry(source)
        yaw=0.
        local=np.r_[TRAY_XY+surface.center[:2],surface.center[2]+half_height-.0007]
        above=local+[0,0,.084];lift=source.copy();lift[2]=max(.27,above[2]);p.move('approach',source+[0,0,.083],.78)
        p.move('approach',source,.56);p.move('grip',source,.32,grip=HOLD)
        since=p.now+.10
        p.move('lift',lift,.60,grip=HOLD,payload=.085)
        unobstructed=vision.surface(p.now,surface,exclude_gripper=True)
        if unobstructed is not None: surface=unobstructed
        p.move('follow',above,1.08,follow=True,grip=HOLD,payload=.085,yaw=yaw)
        now=p.now; seen=vision.surface(now,surface,exclude_gripper=True)
        support=seen if seen is not None else surface
        grip,available=vision.grip_offset(now,since,p.wrist_rotation)
        xy,a,inputs=self.alignment(vision,support,now,grip,available)
        place=np.r_[TRAY_XY+xy,support.center[2]+half_height-.0007-grip[2]]
        if 'sensor_input' in inputs:
            inputs['sensor_input']['feeder_xy_m']=source[:2].tolist()
            inputs['placement_reference_m']=place.tolist()
        kw=dict(follow=True,grip=HOLD,payload=.085,yaw=yaw)
        p.move('descend',place+[0,0,.023],DESCEND_S,**kw)
        p.move('touch',place,TOUCHDOWN_S,soft=True,**kw);p.move('settle',place,SETTLE_S,soft=True,**kw)
        p.move('open',place,OPEN_S,follow=True,yaw=yaw,soft=True)
        p.move('retract',above,RETRACT_S,follow=True,yaw=yaw)
        p.move('inspect',INSPECT,.72); p.move('observe',INSPECT,.32)
        local_error=vision.visual_gap(p.now)
        after=vision.surface(p.now)
        observed_rise=None if after is None else float(after.center[2]-support.center[2])
        return dict(**inputs,action=a.tolist(),camera_gap_mm=local_error,
            observed_rise_m=observed_rise,
            support_z_m=float(support.center[2]),support_from_pad=bool(support.on_tray),
            age_ms=1000*(now-support.stamp),grip_seen=available,refresh=seen is not None)
