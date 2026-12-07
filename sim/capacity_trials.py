"""Paired experimental evaluation. Only the sensor port crosses into the placement controller."""
from hashlib import sha256
import cv2
import numpy as np

from sim.anonymous_policy import INSPECT
from sim.anonymous_station import Cell, Port, place_until_empty
from sim.local_visual_control import PredictiveTrayMotion
from sim.transport_reference import ReferenceSetupError, centered_transport
from sim.visual_perception import TrackingLost


class StreamDigest:
    def __init__(self):
        self.pixels = sha256()
        self.commands = sha256()

    def packet(self, stamp, arrival, pixels, position, rotation):
        self.pixels.update(np.asarray([stamp, arrival, *position, *rotation.ravel()], dtype="<f8").tobytes())
        self.pixels.update(memoryview(np.ascontiguousarray(pixels)))

    def command(self, stamp, torque, grip):
        self.commands.update(np.asarray([stamp, *torque, grip], dtype="<f8").tobytes())


def paired_transport(cell, controller, heights):
    parked = cell.data.qpos[:9].copy()
    port = Port(cell.vision,lambda:float(cell.data.time),lambda:cell.arm.rotation.copy(),cell.move_to,
                tcp_velocity=lambda:cell.arm.velocity,tcp_position=lambda:cell.arm.position.copy())
    events, stop, work, _ = controller(port)
    if cell.follow:
        try:
            cell.move_to("inspect", INSPECT, .72)
        except TrackingLost:
            cell.follow = False
            cell.reference = cell.arm.position.copy()
    n = len(cell.sequence)
    attempts = cell.attempts
    complete = cell.loaded is None and not cell.stock and len({a["id"] for a in attempts}) == n
    issued = stop == "visible_empty" and len(attempts) == len(events) == n
    lifted = all(a["grasped"] and a["lift_mm"] > 65 for a in attempts)
    supported = all(a["supported"] for a in attempts)
    valid = issued and lifted and supported
    # Evaluate the reference on a separate MjData after the final controller decision, including failures.
    try:
        ideal = centered_transport(cell, heights, parked)
    except ReferenceSetupError as error:
        ideal = dict(valid=False,initial={},three=None,six=None,cycles=[],reason=str(error))
    cycles = cell.verify()
    peaks = [a["actual_peak_n"] for a in attempts if a["actual_peak_n"] is not None]
    cause = (stop if stop != "visible_empty" else "incomplete" if not (issued and complete)
             else "grasp_or_lift" if not lifted else "unsupported_at_withdrawal" if not supported
             else "transport_instability" if not cycles[5]["held"] else "success")
    robot = dict(three=bool(valid and cycles[2]["held"]),six=bool(valid and cycles[5]["held"]),
                 work_s=work,complete=bool(complete),attempts=len(attempts),placed_and_lifted=sum(
                     a["grasped"] and a["lift_mm"]>65 and a["supported"] for a in attempts),
                 stop=stop,cause=cause,cycles=cycles,peak_n=max(peaks) if peaks else None,
                 events=events,frames_delivered=cell.accepted)
    if hasattr(cell,"fixed_score"):
        samples,hits,order,arm=cell.fixed_score
        robot["fixed5"]=bool(valid and samples>0 and hits/samples>=.99 and order and not arm)
    return dict(robot=robot, ideal=ideal)


def reproduce_legacy(job):
    cv2.setNumThreads(1)
    case = job["case"]
    streams = StreamDigest()
    cell = Cell(case, "mixed", motion=PredictiveTrayMotion(), packet_record=streams.packet,
                command_record=streams.command)
    try:
        row = paired_transport(cell, place_until_empty, [.05]*4)
    finally:
        cell.close()
    expected = job["original"]
    if (streams.pixels.hexdigest()!=expected["delivered_packets_sha256"]
            or streams.commands.hexdigest()!=expected["commands_sha256"]
            or [row["robot"][k] for k in ("three","six")] != [expected["success3"],expected["success6"]]):
        raise RuntimeError("Original RGB, force command or original outcome mismatch at "+job["key"])
    row["original_streams_reproduced"] = True
    return row
