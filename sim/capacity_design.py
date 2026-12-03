"""Experimental case assignment, completely outside the sensor port."""
from pathlib import Path
import numpy as np

from sim.household_objects import HOUSEHOLD
from sim.study_io import read


def fixture(cfg,i):
    rng=np.random.default_rng([cfg["seed"],i,33])
    phase=float((i+rng.random())*2*np.pi/cfg["pairs"])
    seed,noise=map(int,rng.integers(1,2**31-1,size=2))
    return dict(seed=seed,noise=noise,phase=phase,sign=1 if i%2 else -1,
                mount_y_mm=1. if i%4>=2 else -1.,gripper_delay_s=.02 if i%2 else 0.,
                prebuilt=0,mu=.22,tray_mu=.24)


def jobs_for_pair(cfg,i,calibrated):
    physical=fixture(cfg,i)
    rng=np.random.default_rng([cfg["seed"],i,8701])
    stream=rng.choice(HOUSEHOLD,max(cfg["counts"]),replace=True).tolist()
    regimes={"static":cfg["stationary_window_s"]/6,"low":cfg["low_period_s"],
             "high":cfg["high_periods_s"][i%3]}
    if calibrated is not None and calibrated!=cfg["low_period_s"]:
        regimes["validated"]=calibrated
    candidate=cfg.get("exploratory_period_s")
    if candidate is not None and candidate not in (calibrated,cfg["low_period_s"]):
        regimes["candidate"]=candidate
    jobs=[]
    for n in cfg["counts"]:
        forward=stream[:n]
        orders=[("cubes","identical",["cube"]*n),("household","drawn",forward),("household","reverse",forward[::-1])]
        for speed,period in regimes.items():
            for family,ordering,items in orders:
                jobs.append(dict(key=f"P{i:02}_{n:02}_{speed}_{family}_{ordering}",pair=f"P{i:02}",
                                 count=n,speed=speed,case=dict(physical,height=n,period=period),
                                 family=family,ordering=ordering,items=items))
    return jobs


def ladder_jobs(cfg):
    root=Path(__file__).resolve().parents[1]
    calibration=read(root/"results/stack_capacity/refinement/summary.json")
    selected=calibration["selected_period_s"]
    cases=[jobs_for_pair(cfg,i,selected) for i in range(cfg["pairs"])]
    return sorted((row for group in cases for row in group),key=lambda r:
                  (r["count"],["static","low","high","candidate","validated"].index(r["speed"]),r["pair"],r["family"],r["ordering"]))
