"""Fixed-step MuJoCo dynamics shared by Studio and the offline factory bake."""

import math
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from agent3d.desk import require
from agent3d.factory_drives import STOPS, add_drives, mechanism_parts, xyz

FPS = 24
END = 18.75  # shutter closed; from here on the hidden return is procedural


def body_name(name):
    if name.startswith(("bot_sole", "bot_boot", "bot_shin")):
        return "foot" + name[-1]
    if name.startswith(("bot_head", "bot_ear", "bot_visor", "bot_eye")):
        return "head"
    if name in ("bot_socket", "bot_aerial", "bot_beacon"):
        return "antenna"
    return "robot"


def model_for(objects, hz, times):
    feed, belt, _ = objects["line_pallet"]["animate"]["move"]["keys"][0][1]
    dock = objects["shuttle_pad"]["animate"]["move"]["keys"][0][1][1]
    require(
        all(type(v) in (int, float) and math.isfinite(v) for v in (feed, belt, dock)),
        "Factory drives require numeric coordinates",
    )
    # SI units, MuJoCo quaternions (w,x,y,z). Only load-bearing surfaces
    # participate. The grouping also prevents self-contact inside mechanisms.
    xml = ET.fromstring(f"""
    <mujoco>
      <option timestep="{1 / hz}" integrator="implicitfast" cone="elliptic" impratio="8" iterations="40"/>
      <default>
        <geom type="box" solref=".005 1" solimp=".95 .99 .001" friction="1 .005 .001"/>
      </default>
      <worldbody>
        <body name="robot" pos="{feed} {belt} .72">
          <freejoint/>
          <geom name="shell" pos="0 0 .54" size=".345 .245 .245" mass="4"/>
          <geom name="neck" pos="0 0 .785" size=".14 .14 .045" mass=".25"/>
        </body>
        <body name="head" pos="{feed} {belt} 3.21">
          <freejoint/>
          <geom name="head" size=".484 .348 .31" mass="1.2"/>
          <geom name="ear0" pos="-.524 0 0" size=".041 .085 .085" mass=".05" friction="1.5 .005 .001"/>
          <geom name="ear1" pos=".524 0 0" size=".041 .085 .085" mass=".05" friction="1.5 .005 .001"/>
        </body>
        <body name="antenna" pos="4.22 {belt} 1.74">
          <freejoint/>
          <geom name="socket" pos="0 0 .039" size=".074 .074 .039" mass=".09"/>
          <geom name="bulb" type="sphere" pos="0 0 .225" size=".075" mass=".025"/>
        </body>
        <geom name="magazine" pos="4.22 {belt} 1.712" size=".745 .78 .0275"/>
        <geom name="floor" pos="0 0 -.05" size="5.5 3.14 .06"/>
        <geom name="roller_bed" pos="-1.01 {belt} .44" size="3.84 .51 .24" conaffinity="1" contype="1"/>
      </worldbody>
      <equality>
        <weld name="neck_lock" body1="robot" body2="head" relpose="0 0 1.14 1 0 0 0" active="false"/>
        <weld name="magnet" body1="installer_tool" body2="antenna" relpose="0 0 -.714 1 0 0 0" active="false"/>
        <weld name="socket_lock" body1="head" body2="antenna" relpose="0 0 .31 1 0 0 0" active="false"/>
      </equality>
    </mujoco>""")
    world = xml.find("worldbody")
    robot = world.find("body")
    for i in range(2):
        foot = ET.SubElement(robot, "body", name=f"foot{i}")
        for axis in ("0 1 0", "0 0 1"):
            ET.SubElement(foot, "joint", type="slide", axis=axis, damping="220")
        ET.SubElement(
            foot,
            "geom",
            name=f"sole{i}",
            pos=xyz([(-1) ** (1 - i) * 0.19, -0.038, 0.032]),
            size=".1535 .206 .032",
            mass="1",
            friction="1.2 .005 .001",
            priority="2",
        )
    drives = add_drives(xml, objects, times, belt)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), drives, (feed, dock, belt)


def leg_targets(times, distance):
    # Two prismatic actuators per leg. Only relative foot travel is commanded.
    legs = np.zeros((len(times), 4))
    phase = np.clip((times - 12.5) * 2, 0, 6)
    for i in range(2):
        travel = np.zeros_like(phase)
        for step in range(i, 6, 2):
            u = np.clip(phase - step, 0, 1)
            length = min(step + 1.5, 6) - max(step - 0.5, 0)
            travel += length * u * u * (3 - 2 * u)
            legs[:, 2 * i + 1] += 0.092 * np.sin(np.pi * u) ** 2
        legs[:, 2 * i] = (travel - phase) * distance / 6
    return legs


class FactorySimulation:
    def __init__(self, doc, substeps=24, grip=1.5, traction=1.2):
        require(type(substeps) is int and 12 <= substeps <= 96, "Expected 12..96 steps per frame")
        self.hz = hz = FPS * substeps
        self.total = round(END * hz)
        times = np.arange(self.total + 1) / hz
        self.model, drives, (feed, dock, belt) = model_for(doc["objects"], hz, times)
        self.destination = (feed, dock, 0.72)
        self.data = mj.MjData(self.model)
        self.targets, lead, self.groups = drives
        # Feed target velocity into the position servo so damping acts on velocity error.
        self.commands = self.targets[:-1] + np.diff(self.targets, axis=0) * hz * lead
        self.limits = self.model.actuator_forcerange[:, 1]
        joints = self.model.actuator_trnid[:, 0]
        self.qindex = self.model.jnt_qposadr[joints]
        self.vindex = self.model.jnt_dofadr[joints]
        self.drive_parts = mechanism_parts(doc["objects"])
        self.axes = [self.model.joint(j).name for j in joints]
        self.hinges = self.model.jnt_type[joints] == mj.mjtJoint.mjJNT_HINGE
        self.legs = leg_targets(times, dock - belt)
        self.rates = np.diff(self.legs, axis=0) * hz
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.tracked = {
            name: self.data.body(name) for name in ("robot", "foot0", "foot1", "head", "antenna")
        }
        self.tracked.update({name: self.data.body(name) for name in self.axes})
        self.locks = {self.model.equality(i).name: i for i in range(self.model.neq)}
        self.force = np.zeros(6)
        self.configure(grip, traction, 9.81)
        self.reset()

    def configure(self, grip, traction, gravity, drag=0):
        for value, bound in ((grip, 2), (traction, 2), (gravity, 25), (drag, 100)):
            require(type(value) in (float, int) and 0 <= value <= bound, "Invalid physics parameter")
        for name in ("left", "right", "ear0", "ear1"):
            self.model.geom(name).friction[0] = grip
        for name in ("sole0", "sole1"):
            self.model.geom(name).friction[0] = traction
        self.model.opt.gravity[2] = -gravity

        # Additional viscous resistance; 100% demands rated effort at 1 m/s or 1 rad/s.
        self.model.dof_damping[self.vindex] = self.limits * (drag / 100)

    def reset(self, obstacle=None):
        require(
            obstacle is None or (isinstance(obstacle, str) and obstacle in STOPS),
            "Unknown mechanical stop",
        )
        mj.mj_resetData(self.model, self.data)
        self.obstacle = obstacle
        if obstacle:
            index = self.model.body("stop_" + obstacle).mocapid[0]
            self.data.mocap_pos[index] = STOPS[obstacle][0]
        self.stall = None
        self.overload_start = np.full(len(self.axes), -1)
        self.overload_pos = np.zeros(len(self.axes))
        self.peak_effort = np.zeros(len(self.axes))
        self.peak_error = np.zeros(len(self.axes))
        self.step = 0
        self.hits = {}
        self.events = {}
        self.peak = {}
        self.worst = None
        self.max_pen = 0
        self.data.qpos[self.qindex] = self.targets[0]
        self.data.ctrl[:] = self.targets[0]
        mj.mj_forward(self.model, self.data)

    def poses(self):
        return {k: (v.xpos.copy(), v.xquat.copy()) for k, v in self.tracked.items()}

    def check_drives(self, step):
        # A momentary current limit on acceleration is not a jam. Require
        # sustained saturation, tracking error AND little actual joint travel.
        effort = np.abs(self.data.actuator_force)
        position = self.data.qpos[self.qindex]
        error = np.abs(self.targets[step] - position)
        np.maximum(self.peak_effort, effort, out=self.peak_effort)
        np.maximum(self.peak_error, error, out=self.peak_error)
        strained = (effort >= self.limits * 0.98) & (error > 0.02)
        self.overload_start[~strained] = -1
        for i in np.flatnonzero(strained):
            start = self.overload_start[i]
            if start < 0 or abs(self.overload_pos[i] - position[i]) > 0.02:
                self.overload_start[i] = step
                self.overload_pos[i] = position[i]
            elif step - start >= 0.1 * self.hz:
                self.stall = {
                    "drive": self.groups[i],
                    "axis": self.axes[i],
                    "time": step / self.hz,
                    "effort": float(effort[i]),
                    "limit": float(self.limits[i]),
                    "error": float(error[i]),
                    "hinge": bool(self.hinges[i]),
                }
                return

    def drive_state(self):
        # Show the most heavily loaded axis of each mechanism.
        result = {}
        for i, group in enumerate(self.groups):
            load = abs(float(self.data.actuator_force[i])) / float(self.limits[i])
            if group not in result or result[group]["load"] < load:
                result[group] = {
                    "axis": self.axes[i],
                    "load": load,
                    "effort": float(self.data.actuator_force[i]),
                    "hinge": bool(self.hinges[i]),
                    "error": float(self.targets[self.step, i] - self.data.qpos[self.qindex[i]]),
                }
        return result

    def advance(self, count, impulse=0):
        """Integrate without changing the timestep when browser cadence fluctuates."""
        require(type(count) is int and count > 0, "Invalid step count")
        require(type(impulse) in (float, int) and 0 <= impulse <= 20, "Invalid impulse")
        if self.stall:
            return {}
        d, m = self.data, self.model
        legs, rates = self.legs, self.rates
        names, force = self.names, self.force
        hits, peak, events = self.hits, self.peak, self.events
        locks, tracked = self.locks, self.tracked
        envelope = {}
        end = min(self.total, self.step + count)
        for step in range(self.step, end):
            t = step / self.hz
            d.ctrl[:] = self.commands[step]
            # Robot free joint (7 positions, 6 velocities), then four leg sliders.
            d.qfrc_applied[6:10] = 55000 * (legs[step] - d.qpos[7:11]) + 220 * rates[step]
            # Attitude control for the two-axis walking mechanism.
            d.qfrc_applied[3:6] = np.clip(-3200 * d.qpos[4:7] - 95 * d.qvel[3:6], -35, 35)
            # A horizontal impulse at the torso COM, applied for one fixed step.
            if impulse and step == self.step:
                d.body("robot").xfrc_applied[1] = -impulse * self.hz
            mj.mj_step(m, d)
            if impulse and step == self.step:
                d.body("robot").xfrc_applied[1] = 0
            touching = {}
            for j, c in enumerate(d.contact):
                pair = tuple(sorted([names[c.geom1], names[c.geom2]]))
                mj.mj_contactForce(m, d, j, force)
                if force[0] <= 0.001:
                    continue
                touching[pair] = touching.get(pair, 0.0) + float(force[0])
                if -c.dist > self.max_pen:
                    self.worst = [float(t), *pair]
                    self.max_pen = -c.dist
            for pair, normal in touching.items():
                hits[pair] = hits.get(pair, 0) + 1
                peak[pair] = max(peak.get(pair, 0), normal)
                envelope[pair] = max(envelope.get(pair, 0), normal)
            for lock, pair, after in [
                ("magnet", ("bulb", "tip"), 0),
                ("neck_lock", ("head", "press"), 7),
                ("socket_lock", ("head", "socket"), 11),
            ]:
                if t >= after and pair in touching and lock not in events:
                    if lock == "neck_lock" and (
                        ("head", "neck") not in touching
                        or np.linalg.norm(tracked["head"].xpos - tracked["robot"].xpos - [0, 0, 1.14])
                        > 0.01
                    ):
                        continue
                    if lock == "socket_lock" and (
                        "neck_lock" not in events
                        or "magnet" not in events
                        or np.linalg.norm(tracked["antenna"].xpos - tracked["head"].xpos - [0, 0, 0.31])
                        > 0.01
                    ):
                        continue
                    events[lock] = float(t)
                    if lock == "socket_lock":
                        d.eq_active[locks["magnet"]] = False
                    d.eq_active[locks[lock]] = True
            self.check_drives(step + 1)
            if self.stall:
                end = step + 1
                break
        self.step = end
        # mj_step leaves the pre-integration poses in xpos.
        mj.mj_kinematics(m, d)
        return {"+".join(k): round(v, 3) for k, v in sorted(envelope.items())}

    def report(self):
        hits = self.hits
        hz = self.hz
        report = {
            "steps": self.step,
            "stall": self.stall,
            "axes": {
                name: {
                    "peak_effort": float(self.peak_effort[i]),
                    "limit": float(self.limits[i]),
                    "peak_error": float(self.peak_error[i]),
                    "hinge": bool(self.hinges[i]),
                }
                for i, name in enumerate(self.axes)
            },
            "hz": hz,
            "worst": self.worst,
            "max_penetration_mm": 1000 * float(self.max_pen),
            "events": self.events,
            "peak_normal_N": {"+".join(k): round(v, 3) for k, v in sorted(self.peak.items())},
            "contacts": {"+".join(k): round(v / hz, 4) for k, v in sorted(hits.items())},
        }
        report["end_error_mm"] = 1000 * math.dist(self.tracked["robot"].xpos, self.destination)
        required = {
            "ear0+left",
            "ear1+right",
            "head+neck",
            "head+press",
            "head+socket",
            "pallet+sole0",
            "pallet+sole1",
            "shuttle+sole0",
            "shuttle+sole1",
        }
        report["passed"] = (
            not self.stall
            and self.step == self.total
            and len(self.events) == 3
            and required <= report["contacts"].keys()
            and report["end_error_mm"] < 30
            and self.max_pen < 0.002
            and not any("floor" in pair for pair in hits)
            and not any(self.data.warning.number)
        )
        return report


def simulate(doc, substeps=24, grip=1.5, traction=1.2, drag=0, obstacle=None):
    run = FactorySimulation(doc, substeps, grip, traction)
    run.configure(grip, traction, 9.81, drag)
    run.reset(obstacle)
    start = time.perf_counter()
    frames = [run.poses()]
    forces = [{}]
    while run.step < run.total and not run.stall:
        forces.append(run.advance(substeps))
        frames.append(run.poses())
    report = run.report()
    report.update(seconds=time.perf_counter() - start, frame_peak_N=forces, grip=grip, traction=traction)
    return frames, report
