"""Wrappers for simulation visualization: laser pointer indicator and camera preview windows."""

import gymnasium as gym
import mujoco
import numpy as np

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False


class CameraPreviewWrapper(gym.Wrapper):
    """Shows front and wrist camera feeds from the sim env in two small cv2 windows."""

    def __init__(
        self,
        env: gym.Env,
        window_size: int = 256,
    ):
        super().__init__(env)
        self._win_front = "Sim Camera: Front"
        self._win_wrist = "Sim Camera: Wrist"
        self._show_cameras = False
        if _CV2_AVAILABLE:
            try:
                cv2.namedWindow(self._win_front, cv2.WINDOW_NORMAL)
                cv2.namedWindow(self._win_wrist, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self._win_front, window_size, window_size)
                cv2.resizeWindow(self._win_wrist, window_size, window_size)
                cv2.moveWindow(self._win_front, 0, 50)
                cv2.moveWindow(self._win_wrist, window_size + 20, 50)
                self._show_cameras = True
            except cv2.error:
                print("[CameraPreviewWrapper] cv2 GUI not available (headless build), camera windows disabled.")
        else:
            print("[CameraPreviewWrapper] cv2 not available, camera windows disabled.")

    def step(self, action):
        result = self.env.step(action)
        self._update_cameras()
        return result

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._update_cameras()
        return result

    def close(self):
        if self._show_cameras:
            cv2.destroyWindow(self._win_front)
            cv2.destroyWindow(self._win_wrist)
        return self.env.close()

    def _update_cameras(self):
        if not self._show_cameras:
            return
        frames = self.unwrapped.render()  # [front_rgb, wrist_rgb], each (H, W, 3) uint8
        if len(frames) >= 2:
            cv2.imshow(self._win_front, cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR))
            cv2.imshow(self._win_wrist, cv2.cvtColor(frames[1], cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)


class GripperLaserWrapper(gym.Wrapper):
    """Adds a vertical laser projection from the gripper to the first surface below it."""

    def __init__(
        self,
        env: gym.Env,
        laser_rgba: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.4),
        dot_rgba: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.8),
        laser_radius: float = 0.002,
        dot_radius: float = 0.008,
    ):
        super().__init__(env)
        self._laser_rgba = np.array(laser_rgba, dtype=np.float32)
        self._dot_rgba = np.array(dot_rgba, dtype=np.float32)
        self._laser_radius = laser_radius
        self._dot_radius = dot_radius
        self._viewer_handle = self._find_viewer_handle()
        # Cache the robot body id to exclude from ray casting
        base = self.unwrapped
        self._robot_body_id = mujoco.mj_name2id(base._model, mujoco.mjtObj.mjOBJ_BODY, "link0")
        # Cache cube half-size for manual overlap check
        self._block_half = base._model.geom("block").size.copy()  # [hx, hy, hz]

    def _find_viewer_handle(self):
        from gym_hil.wrappers.viewer_wrapper import PassiveViewerWrapper

        env = self.env
        while env is not None:
            if isinstance(env, PassiveViewerWrapper):
                return env._viewer
            env = getattr(env, "env", None)
        return None

    def _get_tcp_pos(self):
        base = self.unwrapped
        return base._data.sensor("2f85/pinch_pos").data.copy()

    def _update_laser(self):
        if self._viewer_handle is None:
            return

        base = self.unwrapped
        model = base._model
        data = base._data

        tcp_pos = self._get_tcp_pos()

        # --- Ray cast straight down from the gripper ---
        ray_origin = tcp_pos.astype(np.float64)
        ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        geomid = np.array([-1], dtype=np.int32)

        dist = mujoco.mj_ray(
            model, data,
            pnt=ray_origin,
            vec=ray_dir,
            geomgroup=None,       # check all geom groups
            flg_static=1,         # include static geoms (table)
            bodyexclude=self._robot_body_id,  # exclude robot base body
            geomid=geomid,
        )

        if dist < 0:
            hit_z = 0.0
        else:
            hit_z = tcp_pos[2] - dist

        # --- Manual cube overlap check ---
        # mj_ray misses a geom when the ray origin is inside it.
        # If the gripper XY overlaps the cube and is below cube top,
        # the ray passed through the cube; use cube top as hit_z.
        block_pos = data.sensor("block_pos").data
        bh = self._block_half
        in_xy = (
            abs(tcp_pos[0] - block_pos[0]) < bh[0]
            and abs(tcp_pos[1] - block_pos[1]) < bh[1]
        )
        if in_xy:
            cube_top_z = block_pos[2] + bh[2]
            if tcp_pos[2] < cube_top_z + 0.01:
                # TCP is inside or very close to cube – use cube top
                hit_z = max(hit_z, cube_top_z)

        # Don't draw if gripper is at or below the hit surface
        if tcp_pos[2] <= hit_z + 0.001:
            return

        scn = self._viewer_handle.user_scn
        scn.ngeom = 0

        laser_mid_z = (hit_z + tcp_pos[2]) / 2.0
        laser_half_height = (tcp_pos[2] - hit_z) / 2.0

        # Laser cylinder
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=np.array([self._laser_radius, self._laser_radius, laser_half_height]),
                pos=np.array([tcp_pos[0], tcp_pos[1], laser_mid_z]),
                mat=np.eye(3).flatten(),
                rgba=self._laser_rgba,
            )
            scn.ngeom += 1

        # Dot on the hit surface
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([self._dot_radius, self._dot_radius, self._dot_radius]),
                pos=np.array([tcp_pos[0], tcp_pos[1], hit_z + 0.001]),
                mat=np.eye(3).flatten(),
                rgba=self._dot_rgba,
            )
            scn.ngeom += 1

    def step(self, action):
        result = self.env.step(action)
        self._update_laser()
        return result

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._update_laser()
        return result
