"""Post-hoc matched transport of an aligned, equally moving, freely contacting stack."""
import math

import mujoco as mj
import numpy as np


class ReferenceSetupError(RuntimeError):
    pass


def centered_transport(cell, heights_m, parked_q, *, ramp_cycles=0):
    """Use a private MjData with the real trial's model, drive clock, rail position and velocity."""
    model = cell.model
    data = mj.MjData(model)
    order = list(cell.sequence)
    bodies = np.array([cell.blocks[i] for i in order])
    geoms = [cell.cubes[i] for i in order]
    joints = model.body_jntadr[bodies]
    q = model.jnt_qposadr[joints]
    v = model.jnt_dofadr[joints]
    heights = np.array(heights_m, dtype=float)
    if len(heights) != len(q) or np.any(heights <= 0):
        raise ValueError("Require one measured fixture height per physical item")
    tray_geom = cell.supports[0]
    sq, sv = cell.slide_q, cell.slide_v
    at, y0, v0 = float(cell.data.time), float(cell.data.qpos[sq]), float(cell.data.qvel[sv])
    data.qpos[:9] = parked_q
    data.qpos[sq] = y0
    data.ctrl[cell.gripper] = 255.
    mj.mj_forward(model, data)
    origin = data.geom_xpos[tray_geom].copy()
    origin[2] += model.geom_size[tray_geom, 2]
    data.qpos[q] = origin[0]
    data.qpos[q+1] = origin[1]
    data.qpos[q+2] = origin[2] + np.cumsum(heights) - .5*heights
    data.qpos[q+3] = 1.
    mj.mj_forward(model, data)
    damping = model.dof_damping[sv]
    tray_mass = model.body_mass[cell.tray]
    omega = 2*math.pi/cell.period
    stationary = getattr(cell, "stationary", False)
    force = np.zeros(6)
    pairs = {tuple(sorted((g,b))) for g,b in zip(geoms, [tray_geom,*geoms[:-1]])}
    transported_geoms = {*geoms,tray_geom}

    def step(yref, vref, aref, refresh):
        data.ctrl[cell.tray_drive] = (tray_mass*aref + damping*vref
                                      + 1100*(yref-data.qpos[sq]) + 62*(vref-data.qvel[sv]))
        # Only hold the independent parked robot against its gravity. No test body is actuated.
        data.qfrc_applied[:7] = data.qfrc_bias[:7]
        mj.mj_step(model, data)
        if refresh:mj.mj_forward(model, data)

    def contacts():
        load = set()
        touched = False
        for index, contact in enumerate(data.contact):
            a,b = int(contact.geom1), int(contact.geom2)
            pair = tuple(sorted((a,b)))
            if pair in pairs:
                mj.mj_contactForce(model, data, index, force)
                if force[0] > 0:
                    load.add(pair)
            if (a in transported_geoms and b in cell.arm_geoms) or (b in transported_geoms and a in cell.arm_geoms):
                touched = True
        return len(load) == len(pairs), touched

    dt = model.opt.timestep
    nominal_z = origin[2] + np.cumsum(heights) - .5*heights
    data.qfrc_applied[:7] = data.qfrc_bias[:7]

    def rest_acceleration(compression_mm):
        data.qpos[q+2] = nominal_z - np.cumsum(compression_mm)/1000
        data.qacc_warmstart[:] = 0.
        mj.mj_forward(model,data)
        return data.qacc[v+2].copy()

    # Solve for the tiny vertical penetrations that balance gravity in this soft-contact solver.
    # All other poses stay exactly upright and centered. There is no constraint after release.
    compression=.04*np.arange(len(q),0,-1,dtype=float)
    for _ in range(30):
        acc=rest_acceleration(compression)
        if np.max(np.abs(acc))<.005:break
        delta=.0005*np.eye(len(q))
        jac=np.column_stack([(rest_acceleration(compression+d)-acc)/.0005 for d in delta])
        direction=np.linalg.lstsq(jac,-acc,rcond=1.e-8)[0]
        for factor in (1.,.5,.25,.125,.0625,.015625):
            candidate=np.clip(compression+factor*direction,.0003,4.)
            if np.linalg.norm(rest_acceleration(candidate))<np.linalg.norm(acc):
                compression=candidate
                break
        else:break
    residual=float(np.max(np.abs(rest_acceleration(compression))))
    linear_residual=float(np.linalg.norm(data.qacc[v[:,None]+np.arange(3)],axis=1).max())
    angular_residual=float(np.linalg.norm(data.qacc[v[:,None]+np.arange(3,6)],axis=1).max())
    rest_loaded,rest_touched=contacts()
    if residual>.15 or not rest_loaded or rest_touched:
        raise ReferenceSetupError(f"Could not establish static load at every interface: residual={residual}, "
                                  f"loaded={rest_loaded}, arm_contact={rest_touched}, compression={compression}")
    data.qvel[sv] = v0
    data.qvel[v+1] = v0
    data.qacc_warmstart[:] = 0.
    data.time = at
    mj.mj_forward(model,data)
    loaded, touching = contacts()
    start = dict(clock_s=at,rail_y_m=y0,rail_v_m_s=v0,all_interfaces_loaded=loaded,arm_contact=touching,
                 static_vertical_residual_m_s2=residual,compression_mm=compression.tolist(),
                 static_linear_residual_m_s2=linear_residual,static_angular_residual_rad_s2=angular_residual,
                 max_center_error_mm=float(1000*np.abs(data.xpos[bodies,:2]-origin[:2]).max()),
                 max_relative_velocity_mm_s=float(1000*np.abs(data.qvel[v+1]-v0).max()))
    if not loaded or touching or start["max_center_error_mm"]>1.e-6 or start["max_relative_velocity_mm_s"]>1.e-6:
        raise ReferenceSetupError("Invalid aligned reference at handoff")
    stable = True
    cycles = []
    max_accel = max_slide = 0.
    score_dt=getattr(cell,"score_dt",dt)
    substeps=round(score_dt/dt)
    if substeps<1 or abs(score_dt-substeps*dt)>1.e-10:raise ValueError("Nonintegral scoring interval")
    ticks = round(cell.period/score_dt)
    ramp=[]
    if ramp_cycles:
        duration=ramp_cycles*ticks*score_dt
        for _ in range(ramp_cycles):
            hits=arm=0;ordered=True
            for k in range(ticks*substeps):
                t=data.time-at;u=min(1.,max(0.,t/duration))
                f=u**3*(10-15*u+6*u*u)
                df=30*u*u*(1-u)**2/duration
                ddf=60*u*(1-u)*(1-2*u)/duration**2
                angle=omega*data.time+cell.tray_phase
                cs,sn=math.cos(angle),math.sin(angle)
                y=.105*f*cs;vel=.105*(df*cs-f*omega*sn)
                accel=.105*((ddf-f*omega**2)*cs-2*df*omega*sn)
                step(y,vel,accel,(k+1)%substeps==0)
                if (k+1)%substeps:continue
                load,touch=contacts();hits+=load;arm+=touch
                ordered &= bool(np.all(np.diff(data.xpos[bodies,2])>.25*(heights[:-1]+heights[1:])))
            stable=stable and ordered and hits/ticks>=.99 and arm==0
            ramp.append(dict(held=bool(stable),support_fraction=hits/ticks,arm_steps=arm,ordered=ordered))
    observation_start=float(data.time)
    fixed_samples=fixed_hits=fixed_arm=0;fixed_order=bool(stable)
    first_order_loss=first_unloaded=None
    for _ in range(6):
        hits = arm = 0
        ordered = True
        slip = 0.
        for k in range(ticks*substeps):
            if stationary:
                yref = vref = aref = 0.
            else:
                angle = omega*data.time + cell.tray_phase
                yref = .105*math.cos(angle)
                vref = -.105*omega*math.sin(angle)
                aref = -omega**2*yref
            step(yref, vref, aref,(k+1)%substeps==0)
            if (k+1)%substeps:continue
            pos = data.xpos[bodies]
            dy = np.diff(pos[:,1])
            max_slide = max(max_slide,1000*abs(pos[0,1]-data.geom_xpos[tray_geom,1]))
            max_accel = max(max_accel,abs(data.qacc[sv]))
            slip = max(slip,float(np.max(np.abs(dy)))*1000.)
            current_order=bool(np.all(np.diff(pos[:,2]) > .25*(heights[:-1]+heights[1:])))
            ordered &= current_order
            supported, touch = contacts()
            elapsed=data.time-observation_start
            if first_order_loss is None and not current_order:first_order_loss=float(elapsed)
            if first_unloaded is None and not supported:first_unloaded=float(elapsed)
            if elapsed<=5.0+1.e-8:
                fixed_samples+=1;fixed_hits+=supported;fixed_arm+=touch;fixed_order &= current_order
            hits += supported
            arm += touch
        stable = stable and ordered and hits/ticks >= .99 and arm == 0
        error = np.linalg.norm(np.diff(data.xpos[bodies,:2],axis=0),axis=1)
        cycles.append(dict(held=bool(stable),ordered=ordered,support_fraction=hits/ticks,arm_steps=arm,
                           end_mm=float(1000*max(error)),slip_mm=slip))
    return dict(valid=True,initial=start,three=cycles[2]["held"],six=cycles[5]["held"],cycles=cycles,ramp=ramp,
                first_order_loss_s=first_order_loss,first_unloaded_s=first_unloaded,
                fixed5=bool(fixed_order and fixed_arm==0 and fixed_hits/fixed_samples>=.99),
                peak_rail_accel_m_s2=float(max_accel),base_tray_slip_mm=float(max_slide))
