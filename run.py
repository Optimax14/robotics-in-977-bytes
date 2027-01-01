"""Watch the program in walk.py walk a robot.   python run.py go2|spot|anymal|g1|h1 [--shove 0.6] [--headless]
Needs: pip install numpy mujoco, and mujoco_menagerie next to this file (see README). On a Mac, start it with mjpython instead of python.
The program gets the model, the simulator state and a speed; it returns joint torques, clipped here to each robot's motor limits."""
import argparse, os, pathlib, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import mujoco, numpy as np

HERE = pathlib.Path(__file__).parent
ROBOTS = {  # scene file, asked speed in m/s, then anything the model file leaves out
    "go2": ("unitree_go2", 0.8, {}),
    "spot": ("boston_dynamics_spot", 0.8, dict(limit=[45, 45, 115] * 4)),
    "anymal": ("anybotics_anymal_c", 0.6, dict(pose={"HAA": 0, "LF_HFE": .4, "RF_HFE": .4, "LH_HFE": -.4, "RH_HFE": -.4, "LF_KFE": -.8, "RF_KFE": -.8, "LH_KFE": .8, "RH_KFE": .8})),
    "g1": ("unitree_g1", 0.4, dict(pose={"hip_pitch": -.3, "knee": .6, "ankle_pitch": -.3})),
    "h1": ("unitree_h1", 0.4, {}),
}

def load(name, menagerie):
    folder, speed, extra = ROBOTS[name]
    M = mujoco.MjModel.from_xml_path(str(menagerie / folder / "scene.xml")); d = mujoco.MjData(M); joints = M.actuator_trnid[:, 0]
    limit = np.array(extra["limit"], float) if "limit" in extra else np.where(M.actuator_forcelimited, M.actuator_forcerange[:, 1], M.actuator_ctrlrange[:, 1])
    M.actuator_gainprm[:, 0] = 1; M.actuator_biasprm[:] = 0; M.actuator_biastype[:] = 0; M.actuator_gaintype[:] = 0; M.actuator_forcelimited[:] = 0; M.actuator_ctrlrange[:] = np.c_[-limit, limit]  # motors become plain torque sources
    if M.nkey: mujoco.mj_resetDataKeyframe(M, d, 0)
    for key, angle in extra.get("pose", {}).items():
        for j in joints:
            if key in M.joint(int(j)).name: d.qpos[M.jnt_qposadr[j]] = angle
    d.qvel[:] = 0; d.qpos[2] += .1
    for _ in range(2000):  # lower the robot until its feet touch the floor
        mujoco.mj_forward(M, d)
        if d.ncon and min(c.dist for c in d.contact) < -.0004: break
        d.qpos[2] -= .0005
    return M, d, limit, M.jnt_dofadr[joints], speed

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("robot", choices=ROBOTS); p.add_argument("--shove", type=float, default=0., help="sideways push in m/s, every 3 s"); p.add_argument("--seconds", type=float, default=20.); p.add_argument("--headless", action="store_true"); p.add_argument("--menagerie", type=pathlib.Path, default=HERE / "mujoco_menagerie"); p.add_argument("--code", type=pathlib.Path, default=HERE / "walk.py"); a = p.parse_args()
    space = {}; source = a.code.read_text().strip(); exec(source, space); M, d, limit, motor, speed = load(a.robot, a.menagerie); mass = M.body_mass.sum(); height = d.subtree_com[1][2]; print(f"{len(source.encode())} bytes, {a.robot}, {mass:.0f} kg, asked for {speed} m/s")
    view = None
    if not a.headless: import mujoco.viewer; view = mujoco.viewer.launch_passive(M, d); view.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; view.cam.trackbodyid = 1; view.cam.distance = 4 * height + .5
    while d.time < a.seconds and (view is None or view.is_running()):
        start = time.time(); mujoco.mj_step1(M, d); d.ctrl[:] = np.clip(space["f"](M, d, speed)[motor], -limit, limit)
        d.xfrc_applied[1, 1] = a.shove * mass / .1 * (d.time > 2 and d.time % 3 < .1) * (-1) ** int(d.time // 3); mujoco.mj_step2(M, d)
        if d.subtree_com[1][2] < .6 * height: print(f"fell after {d.time:.1f} s"); break
        if view: view.sync(); time.sleep(max(0, M.opt.timestep - time.time() + start))
    else: print(f"still walking after {d.time:.0f} s, {d.subtree_com[1][0]:.1f} m forward")
    if view: sys.stdout.flush(); os._exit(0)  # the viewer can hang or crash while Python shuts down, so skip that
