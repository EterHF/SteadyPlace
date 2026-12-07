"""MuJoCo plant, anonymous RGB camera, and an independent variable-inventory scorer."""
from copy import deepcopy
from heapq import heappush, heappop
from time import monotonic
import cv2
import mujoco as mj
import numpy as np

from sim.anonymous_policy import BlindStop, EndJob, INSPECT
from sim.anonymous_vision import FEED, HALF, Reader, Sample, StationVision, TRAY_XY, printed_faces
from sim.cartesian_tracking import CartesianTrackingRun
from sim.rgb_camera import RGBCamera
from sim.camera_geometry import EYE
from sim.stack import build_model
from sim.workcell import BLOCK_WIDTH, OPEN, TABLE_Z
from sim.visual_perception import TrackingLost
from sim.local_visual_control import LocalTrayMotion, PredictiveTrayMotion, VisualCentering

PROFILES={'clear':{},'delay':{'ms':100},'pixel':{'px':.5},'bias':{'bias_mm':5.},
          'mixed':{'ms':100,'bias_mm':5.,'px':.5},'jitter':{'jitter':True,'bias_mm':5.,'px':.5}}


def make_model(count):
    def populate(scene):
        world=scene.find('worldbody'); old=[b for b in world.findall('body') if b.get('name','').startswith('block')]
        template=old[0];
        for b in old:world.remove(b)
        for i in range(count):
            # Unfed parts are behind the optical center; no unused stock appears even in the raw image.
            b=deepcopy(template);b.set('name',f'block{i+1}');b.set('pos',f'{2.6+.065*i} .18 0')
            geom=b.find('geom');geom.set('name',f'cube{i+1}');geom.set('rgba','.82 .57 .23 1');world.append(b)
    model=build_model(configure_scene=populate)
    # MuJoCo's auto-computed scene extent otherwise changes clipping/illumination with inventory.
    model.stat.extent=2.4
    model.stat.center[:]=[.48,0.,.25]
    return model


class Port:
    """Only robot FK, the delivered-camera estimator and a motion command cross this boundary."""
    def __init__(self,vision,clock,rotation,move,*,tcp_velocity=None,tcp_position=None):
        self.vision=vision;self._clock=clock;self._rotation=rotation;self.move=move
        self._tcp_velocity=tcp_velocity
        self._tcp_position=tcp_position
    @property
    def now(self):return self._clock()
    @property
    def wrist_rotation(self):return self._rotation()
    @property
    def tcp_velocity(self):
        if self._tcp_velocity is None:
            raise RuntimeError("Encoder velocity is unavailable on this port")
        return self._tcp_velocity()
    @property
    def tcp_position(self):
        if self._tcp_position is None:
            raise RuntimeError("Encoder position is unavailable on this port")
        return self._tcp_position()


class Cell(CartesianTrackingRun):
    def sensors(self,motion,anchor):
        return StationVision(motion),Reader(anchor=anchor)

    def station_model(self,n):
        return make_model(n)

    def decals(self):
        return printed_faces([self.model.body(i).name for i in self.blocks])

    def part_half_height(self,i):
        return HALF

    def order_clearance(self):
        return HALF

    def __init__(self,case,camera,record=None,*,motion=None,anchor=False,sensor_score=None,packet_record=None,command_record=None):
        self.vision,self.reader=self.sensors(LocalTrayMotion() if motion is None else motion,anchor)
        self.queue=[];self.tick=0;self.accepted=0
        self.sensor_score=sensor_score
        self.packet_record=packet_record
        self.command_record=command_record
        self.record=record;self.stage='initialize';self.attempts=[];self.active=None;self.loaded=None
        rng=np.random.default_rng([case['seed'],77]);n=case['height'];k=case['prebuilt']
        if not 0<=k<=n or n<1:raise ValueError('Invalid initial feeder and stack inventory')
        ids=np.random.default_rng([case.get('identity_seed',case['seed']),43]);order=ids.permutation(n).tolist()
        self.sequence=order;self.prefix=order[:k];self.stock=list(order[k:])
        pocket_rng=np.random.default_rng([case['seed'],81])
        self.pick_offsets={i:pocket_rng.uniform(-.0015,.0015,2) for i in order}
        self.camera_profile=dict(PROFILES[camera]);self.camera_profile['bias_mm']=self.camera_profile.get('bias_mm',0)*case['sign']
        self.camera_seed=case['noise']
        super().__init__(case['period'],tray_phase=case['phase'],
            surface_friction=(case['mu'],case['tray_mu']),model=self.station_model(n))
        self.model.body_pos[self.arm_root,1]+=case.get('mount_y_mm',0.)/1000
        self.grip_delay=case.get('gripper_delay_s',0.)
        self.grip_queue=[];self.last_grip_command=OPEN;self.applied_grip=OPEN
        physical_origin=EYE+[0.,self.camera_profile.get('bias_mm',0.)/1000,0.]
        self.camera=RGBCamera(self.model,self.data,physical_origin=physical_origin,
                              decals=self.decals())
        self.arm_geoms=set(np.flatnonzero(self.model.body_rootid[self.model.geom_bodyid]==self.arm_root))
        self.cube_ids=set(self.cubes);self.previous_stage='initialize'
        tray=self.data.xpos[self.tray].copy()
        for j,i in enumerate(self.prefix):
            self.set_cube(i,np.r_[tray[:2]+rng.uniform(-.0007,.0007,2),TABLE_Z+(j+.5)*BLOCK_WIDTH],self.tray_velocity)
        self.refill();mj.mj_forward(self.model,self.data);self.witness=[]

    def set_cube(self,i,xyz,vy=0.):
        joint=self.model.body_jntadr[self.blocks[i]];adr=self.model.jnt_qposadr[joint];v=self.model.jnt_dofadr[joint]
        self.data.qpos[adr:adr+7]=[*xyz,1,0,0,0];self.data.qvel[v:v+6]=[0,vy,0,0,0,0]

    def refill(self):
        # External one-pocket feeder introduces only untouched stock. Held/placed bodies stay dynamic.
        if self.stock:
            i=self.stock.pop(0);self.set_cube(i,np.r_[FEED+self.pick_offsets[i],TABLE_Z+self.part_half_height(i)]);self.loaded=i
            mj.mj_forward(self.model,self.data)
        else:self.loaded=None

    def close(self):self.camera.close()

    def capture(self):
        now=float(self.data.time)
        if now+1e-8>=self.tick*.1:
            tick=self.tick; self.tick+=1
            rgb=self.camera.read(self.data)
            sigma=self.camera_profile.get('px',0.)
            if sigma:
                shift=np.random.default_rng([self.camera_seed,tick,17]).normal(0,sigma,2)
                warp=np.float32([[1.,0.,shift[0]],[0.,1.,shift[1]]])
                rgb=cv2.warpAffine(rgb,warp,(rgb.shape[1],rgb.shape[0]),borderMode=cv2.BORDER_REPLICATE)
            delay=self.camera_profile.get('ms',0)/1000
            if self.camera_profile.get('jitter'):delay=np.random.default_rng([self.camera_seed,tick,89]).uniform(.04,.16)
            heappush(self.queue,(now+delay,tick,now,rgb,self.arm.position.copy(),self.arm.rotation.copy()))
        previous=self.accepted
        while self.queue and self.queue[0][0]<=now+1e-9:
            _,_,stamp,rgb,position,rotation=heappop(self.queue)
            if self.vision.history and stamp<=self.vision.history[-1].stamp:continue
            rgb.setflags(write=False)
            if self.record is not None:self.record(rgb,stamp,self.stage)
            if self.packet_record is not None:self.packet_record(stamp,now,rgb,position,rotation)
            self.vision.ingest(Sample(stamp,self.reader.read(rgb),position,rotation));self.accepted+=1
        if self.sensor_score is not None and self.accepted!=previous and self.stage!='verify':
            try:estimate=self.vision.motion.state(now)
            except TrackingLost:estimate=None
            # One-way, after frame delivery. Only scalar copies cross into the evaluation logger.
            self.sensor_score(now,estimate,float(self.data.qpos[self.slide_q]),float(self.data.qvel[self.slide_v]))

    def acceleration_reference(self,s,ds,dds):
        y,dy,ddy=self.optical_motion
        result=dds*self.segment_delta
        result[1]+=(self.frame_start+self.frame_change*s)*ddy+self.frame_change*(2*ds*dy+dds*y)
        return result

    def begin_measure(self,stage):
        if stage=='grip' and self.loaded is not None:
            self.active=self.loaded
            self.attempts.append(dict(id=self.active,grasped=False,lift_mm=0.,first_touch_s=None,peak_n=None,
                actual_touch_s=None,actual_peak_n=None,actual_surface=None,supported=False))

    def normal(self,geom,other):
        total=0.
        for i,contact in enumerate(self.data.contact):
            if (contact.geom1==geom and contact.geom2==other) or (contact.geom2==geom and contact.geom1==other):
                mj.mj_contactForce(self.model,self.data,i,self.force);total+=self.force[0]
        return total

    def score_motion(self,stage):
        if self.active is None:return
        i=self.active;m=self.attempts[-1]
        if stage=='grip' or stage=='lift':
            if not m['grasped']:m['grasped']=bool(self.gripping(i))
            m['lift_mm']=max(m['lift_mm'],float(1000*(self.data.xpos[self.blocks[i],2]-TABLE_Z-self.part_half_height(i))))
        elif stage in ('descend','touch','settle','open','retract'):
            pos=self.sequence.index(i); below=self.supports[0] if pos==0 else self.cubes[self.sequence[pos-1]]
            if m['actual_touch_s'] is None or self.data.time-m['actual_touch_s']<.1:
                f=0.;surface=None;cube=self.cubes[i]
                for k,contact in enumerate(self.data.contact):
                    if cube not in (contact.geom1,contact.geom2):continue
                    other=contact.geom2 if cube==contact.geom1 else contact.geom1
                    if other in self.arm_geoms:continue
                    mj.mj_contactForce(self.model,self.data,k,self.force);f+=float(self.force[0])
                    surface=other
                if f>.05 and m['actual_touch_s'] is None:
                    m['actual_touch_s']=float(self.data.time);m['actual_surface']='intended' if surface==below else 'other'
                if m['actual_touch_s'] is not None:m['actual_peak_n']=max(m['actual_peak_n'] or 0.,f)
            if m['first_touch_s'] is None or self.data.time-m['first_touch_s']<.1 or stage=='retract':
                f=self.normal(self.cubes[i],below)
                if m['first_touch_s'] is None and f>.05:m['first_touch_s']=float(self.data.time)
                if m['first_touch_s'] is not None and self.data.time-m['first_touch_s']<.1:m['peak_n']=max(m['peak_n'] or 0.,float(f))
                if stage=='retract':m['supported']=bool(f>.05)

    def deliver_gripper(self,command):
        now=self.data.time
        if command!=self.last_grip_command:
            heappush(self.grip_queue,(now+self.grip_delay,command))
            self.last_grip_command=command
        while self.grip_queue and self.grip_queue[0][0]<=now+1e-9:
            self.applied_grip=heappop(self.grip_queue)[1]
        return self.applied_grip

    def move_to(self,stage,target,duration,*,follow=False,grip=OPEN,payload=0.,yaw=0.,soft=False,
                vertical_reference=None,contact_control=None):
        self.stage=stage;self.begin_measure(stage)
        ticks=max(1,round(duration/self.dt));self.segment_start=float(self.data.time)
        self.segment_duration=ticks*self.dt;self.segment_delta=target-self.reference;self.frame_start=int(self.follow)
        self.frame_change=int(follow)-int(self.follow);self.yaw_delta=yaw-self.last_yaw
        for tick in range(ticks):
            self.capture()
            self.optical_motion=self.vision.motion.state(self.data.time) if self.follow or follow else (0.,0.,0.)
            s,ds,_=self.motion_fraction();weight=self.frame_start+self.frame_change*s
            pos=self.reference+s*self.segment_delta;vel=ds*self.segment_delta
            pos[1]+=weight*self.optical_motion[0];vel[1]+=weight*self.optical_motion[1]+self.frame_change*ds*self.optical_motion[0]
            command=grip(tick*self.dt) if callable(grip) else grip
            normal_acceleration=None
            if vertical_reference is not None:
                pos[2],vel[2],normal_acceleration=vertical_reference(float(self.data.time))
            load=payload(tick*self.dt) if callable(payload) else payload
            gain,rail=(620. if soft else 1000.,0.) if contact_control is None else contact_control(float(self.data.time))
            super()._step(pos,vel,self.deliver_gripper(command),load,gain,
                          vertical_acceleration=normal_acceleration,rail_acceleration=rail)
            if self.command_record is not None:self.command_record(self.data.time,self.data.ctrl[:7].copy(),command)
            self.score_motion(stage)
        self.reference=target.copy();self.last_yaw=yaw;self.follow=follow
        if vertical_reference is not None:
            self.reference[2]=pos[2]
        if stage=='retract':
            self.active=None
            if self.loaded is not None and np.linalg.norm(self.data.xpos[self.blocks[self.loaded],:2]-FEED)>.046:
                self.refill()

    def chain(self):
        positions=self.data.xpos[[self.blocks[i] for i in self.sequence]]
        delta=np.diff(positions,axis=0)
        return positions,delta

    def verify(self):
        pos,rel=self.chain();initial=rel[:,1].copy();expected=[self.cubes[i] for i in self.sequence]
        pairs={tuple(sorted((g,h))) for g,h in zip(expected,[self.supports[0],*expected[:-1]])}
        result=[];stable=True;min_separation=self.order_clearance()
        tick_score=getattr(self,"transport_tick_score",None)
        verify_start=float(self.data.time)
        for _ in range(6):
            hits=arm=0;ordered=True;slip=0.;ticks=round(self.period/self.dt)
            def step():
                nonlocal hits,arm,ordered,slip
                _,delta=self.chain();current_order=bool(np.all(delta[:,2]>min_separation));ordered &= current_order
                if len(delta):slip=max(slip,float(np.max(np.abs(delta[:,1]-initial)))*1000)
                contacts=set();touch=False
                for k,c in enumerate(self.data.contact):
                    pair=tuple(sorted((int(c.geom1),int(c.geom2))))
                    if pair in pairs:
                        mj.mj_contactForce(self.model,self.data,k,self.force)
                        if self.force[0]>0:contacts.add(pair)
                    if (c.geom1 in self.cube_ids and c.geom2 in self.arm_geoms) or (c.geom2 in self.cube_ids and c.geom1 in self.arm_geoms):touch=True
                hits+=len(contacts)==len(pairs);arm+=touch
                if tick_score is not None:
                    tick_score(self.data.time-verify_start,len(contacts)==len(pairs),current_order,touch)
            # The scorer slices time into cycles. The resting robot holds the same pose each tick.
            self.stage='verify'
            for _ in range(ticks):
                self.capture()
                effort=self.arm.torque(INSPECT,np.zeros(3),np.zeros(3),0.,0.,0.,0.,1000.)
                self.apply_actuators(effort,self.deliver_gripper(OPEN))
                if self.command_record is not None:self.command_record(self.data.time,effort,OPEN)
                step()
            stable=stable and ordered and hits/ticks>=.99 and arm==0
            _,d=self.chain();err=float(np.linalg.norm(d[:,:2],axis=1).max()*1000) if len(d) else 0.
            observed=self.vision.surface(self.data.time)
            result.append(dict(held=bool(stable),support_fraction=hits/ticks,arm_steps=arm,ordered=bool(ordered),
                slip_mm=slip,end_mm=err,camera_gap_mm=self.vision.visual_gap(self.data.time),
                camera_surface_z=None if observed is None else float(observed.center[2])))
        return result


METHODS = ('center','anchor','predict','registered_predictor')


def place_until_empty(port,policy_type=VisualCentering):
    planner=policy_type(port)
    events=[];stop='visual_no_progress'
    port.move('inspect',INSPECT,.82);port.move('observe',INSPECT,.36)
    last_surface=None;last_change=port.now
    try:
        while True:
            e=planner.pickup_and_place();events.append(e)
            if last_surface is None or abs(e['support_z_m']-last_surface)>.015:
                last_surface=e['support_z_m'];last_change=port.now
            elif port.now-last_change>22.:break
            if port.now>300.:  # equipment watchdog, also active for an intermittent collapsed feeder
                stop='equipment_timeout';break
    except EndJob:stop='visible_empty'
    except (BlindStop,TrackingLost) as exc:stop=str(exc)
    time_s=port.now
    return events,stop,time_s,planner.last_support_age_s


def rollout(case,method,camera='clear',*,record=None,sensor_score=None,packet_record=None,command_record=None,port_record=None):
    if method not in METHODS:raise ValueError(f'Unknown visual controller {method}')
    cv2.setNumThreads(1);start=monotonic()
    motion=PredictiveTrayMotion() if method in ('predict','registered_predictor') else LocalTrayMotion()
    cell=Cell(case,camera,record,motion=motion,anchor=method in ('anchor','registered_predictor'),
              sensor_score=sensor_score,packet_record=packet_record,command_record=command_record)
    try:
        port=Port(cell.vision,lambda:float(cell.data.time),lambda:cell.arm.rotation.copy(),cell.move_to)
        if port_record is not None:
            port=port_record.wrap(port)
        events,stop,time_s,last_age=place_until_empty(port)
        if cell.follow:
            try:cell.move_to('inspect',INSPECT,.72)
            except TrackingLost:
                cell.follow=False;cell.reference=cell.arm.position.copy()
                cell.move_to('inspect',INSPECT,.72)
        expected=len(cell.sequence)-len(cell.prefix)
        valid=(stop=='visible_empty' and len(cell.attempts)==expected and len(events)==expected and
               all(m['grasped'] and m['lift_mm']>65 and m['supported'] for m in cell.attempts))
        # All starts stay in the success denominator. Endpoint distances for an unfinished tower are undefined.
        complete=cell.loaded is None and not cell.stock and len({m['id'] for m in cell.attempts})==expected
        cycles=cell.verify();peaks=[m['actual_peak_n'] for m in cell.attempts if m['actual_peak_n'] is not None]
        return dict(case=case,method=method,camera=camera,stop=stop,events=events,attempts=cell.attempts,complete=bool(complete),
            rejected_support_age_s=last_age if stop=='support_observation_expired' else None,
            success3=bool(valid and cycles[2]['held']),success6=bool(valid and cycles[5]['held']),
            end_mm=cycles[2]['end_mm'] if complete else None,slip_mm=max(c['slip_mm'] for c in cycles[:3]) if complete else None,
            peak_n=max(peaks) if peaks else None,last_peak_n=cell.attempts[-1]['actual_peak_n'] if cell.attempts else None,
            work_s=time_s,cycles=cycles,frame_count=cell.tick,delivered=cell.accepted,anchor_frames=len(cell.reader.registration),estimated_origin_delta_mm=(1000*(cell.reader.origin-EYE)).tolist(),wall_s=round(monotonic()-start,3))
    finally:cell.close()
