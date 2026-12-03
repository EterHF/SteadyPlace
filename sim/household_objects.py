"""Simulation fixtures for upright packages. This module is never imported by the robot policy."""
from dataclasses import dataclass
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np

from sim.stack import build_model


@dataclass(frozen=True)
class Package:
    title: str
    kind: str
    width_mm: float
    depth_mm: float
    height_mm: float
    mass_g: float
    color: str


CATALOG = {
    "cube": Package("标准方块","box",50,50,50,85,".82 .57 .23 1"),
    "carton": Package("小纸盒","box",66,44,38,55,".53 .67 .82 1"),
    "tin": Package("圆形茶叶罐","cylinder",58,58,52,105,".76 .54 .35 1"),
    "soap_case": Package("椭圆皂盒","oval",70,48,34,72,".42 .66 .62 1"),
    "spice_jar": Package("窄盖调料罐","shoulder",58,58,72,125,".66 .47 .59 1"),
    "yogurt_cup": Package("带盖酸奶杯","frustum",64,64,56,110,".80 .74 .53 1"),
}
HOUSEHOLD = tuple(k for k in CATALOG if k != "cube")


def rings(p):
    x,y,z = p.width_mm/2000,p.depth_mm/2000,p.height_mm/2000
    if p.kind == "oval":
        profiles=[(-z,x,y),(z,x,y)]
    elif p.kind == "frustum":
        profiles=[(-z,.021,.021),(z,x,y)]
    elif p.kind == "shoulder":
        profiles=[(-z,x,y),(.48*z,x,y),(z,.0245,.0245)]
    else:raise ValueError(p.kind)
    angles=np.arange(32)*2*np.pi/32
    return " ".join(f"{v:.9f}" for h,a,b in profiles for t in angles for v in (a*np.cos(t),b*np.sin(t),h))


def package_model(keys_by_body):
    def populate(scene):
        world=scene.find("worldbody");asset=scene.find("asset")
        for body in list(world.findall("body")):
            if body.get("name","").startswith("block"):world.remove(body)
        for key in sorted(set(keys_by_body)):
            p=CATALOG[key]
            if p.kind not in ("box","cylinder"):
                ET.SubElement(asset,"mesh",name=key,vertex=rings(p))
        for i,key in enumerate(keys_by_body):
            p=CATALOG[key]
            body=ET.SubElement(world,"body",name=f"block{i+1}",pos=f"{2.6+.09*i} .18 0")
            ET.SubElement(body,"freejoint")
            geom=dict(name=f"cube{i+1}",mass=str(p.mass_g/1000),rgba=p.color,
                      friction=".22 .005 .0007",solref=".008 1")
            if p.kind=="box":
                geom.update(type="box",size=" ".join(str(z/2000) for z in (p.width_mm,p.depth_mm,p.height_mm)))
            elif p.kind=="cylinder":
                geom.update(type="cylinder",size=f"{p.width_mm/2000} {p.height_mm/2000}")
            else:geom.update(type="mesh",mesh=key)
            ET.SubElement(body,"geom",**geom)
    model=build_model(configure_scene=populate)
    model.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_MULTICCD)
    model.opt.timestep=.0005
    model.stat.extent=2.4;model.stat.center[:]=[.48,0.,.25]
    return model
