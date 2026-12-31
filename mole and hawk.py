'''
*****************************************************************************************
*
*        =================================================
*                    IEEE Robotrix 2025-26
*        =================================================
*
*  This script is intended for implementation of the final hackathon
*  task of IEEE Robotrix 2025-26
*
*****************************************************************************************
'''

# Team Name:
# Team Members:
# Filename:            task.py
# Functions:           control_logic, get_camera_image, send_mole_velocity, send_hawk_velocity,
#                      wrap_angle, detect, plan_path, choose_goal, pursue, wheel_speeds,
#                      calibrate, find_heading, pixel_to_world, show
#                      (classes: Config, Frame, WorldMap, HeadingEstimator, StuckMonitor, Robots)
# Global variables:    NONE (Only allowed if strictly required)

####################### IMPORT MODULES #######################
## You are not allowed to make any changes in this section. ##
##############################################################
import sys
import traceback
import time
import os
import math
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import numpy as np
import cv2
import random
##############################################################

################# ADD GLOBAL VARIABLES HERE ##################
# (Avoid global state as much as possible)
##############################################################

################# ADD UTILITY FUNCTIONS HERE #################


class Config:
    """Tunable constants (read only, no shared state)."""
    # Camera
    IMG_SIZE = 512                  # px, square image
    CENTRE = 256.0                  # px, principal point
    CAM_HEIGHT = 2.48               # m, camera height above the floor
    FOCAL_PX = 256.0                # 512 px image with 90 degree FOV
    # Mole (Pioneer P3-DX)
    WHEEL_RADIUS = 0.0975           # m
    TRACK_WIDTH = 0.33              # m
    V_MAX = 0.48                    # m/s (prevents corner overshoots)
    W_MAX = 2.2                     # rad/s
    LOOKAHEAD = 0.40                # m
    # Hawk
    HAWK_GAIN = 3.0                 # 1/s
    HAWK_V_MAX = 1.5                # m/s
    HAWK_LEAD = 0.80                # m, look ahead along path to spot junctions early
    # Map and planner
    RES = 0.05                      # m per map cell
    ARENA = 15.0                    # m, arena side
    MARGIN = 0.6                    # m, start point to the two nearest outer walls
    HARD_CLEAR = 0.26               # m, safer clearance without blocking corridors
    SOFT_CLEAR = 0.55               # m, stronger centerline preference
    MARKER_MASK_PX = 36             # px, area hidden by the rover body


def wrap_angle(a):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


# ------------------------------------------------------------------ Vision
class Frame:
    """Everything extracted from one camera image."""

    def __init__(self, img, walls, end, visible, mark, bbox):
        self.img, self.walls, self.end, self.visible = img, walls, end, visible
        self.mark, self.bbox = mark, bbox


def detect(img):
    """Colour segmentation: red wall tops, blue/green end zone, yellow rover marker."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = (cv2.inRange(hsv, (0, 110, 60), (9, 255, 255)) |
           cv2.inRange(hsv, (170, 110, 60), (180, 255, 255)))
    blue = cv2.inRange(hsv, (100, 120, 50), (135, 255, 255))
    green = cv2.inRange(hsv, (35, 100, 50), (85, 255, 255))
    end_mask = blue | green
    yellow = cv2.inRange(hsv, (18, 110, 110), (38, 255, 255))

    # Pixels we can trust. The border and the rover body are excluded.
    visible = np.zeros(red.shape, np.uint8)
    visible[4:-4, 4:-4] = 255

    mark, bbox = None, None
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        best = max(contours, key=cv2.contourArea)
        m = cv2.moments(best)
        if m['m00'] > 30:
            mark = np.array([m['m10'] / m['m00'], m['m01'] / m['m00']])
            bbox = cv2.boundingRect(best)
            centre = (int(mark[0]), int(mark[1]))
            # The rover body may be red: it is neither "wall" nor "free floor"
            cv2.circle(red, centre, Config.MARKER_MASK_PX, 0, -1)
            cv2.circle(visible, centre, Config.MARKER_MASK_PX, 0, -1)
    return Frame(img, red, end_mask, visible, mark, bbox)


def pixel_to_world(px, jac, drone):
    """Image point -> world point, for the plane described by the Jacobian."""
    return drone + np.linalg.solve(jac, px - Config.CENTRE)


# ------------------------------------------------------------------ Mapping
class WorldMap:
    """Top-down map, in metres from the take-off point (+x right, +y up)."""

    def __init__(self):
        c = Config
        self.x0 = -c.MARGIN - 0.4
        self.y1 = c.MARGIN + 0.4
        self.n = int((c.ARENA + 0.8) / c.RES)
        self.wall_hits = np.zeros((self.n, self.n), np.float32)
        self.wall_seen = np.zeros((self.n, self.n), np.float32)
        self.end = np.zeros((self.n, self.n), np.uint8)

    def cell(self, p):
        """World point -> (row, col)."""
        return (int(round((self.y1 - p[1]) / Config.RES)),
                int(round((p[0] - self.x0) / Config.RES)))

    def _project(self, mask, jac, drone):
        """Resample an image mask onto the map grid."""
        res = Config.RES
        offset = Config.CENTRE + jac @ (np.array([self.x0, self.y1]) - drone)
        mat = np.float32([[jac[0, 0] * res, -jac[0, 1] * res, offset[0]],
                          [jac[1, 0] * res, -jac[1, 1] * res, offset[1]]])
        out = cv2.warpAffine(mask, mat, (self.n, self.n),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return out > 127

    def update(self, frame, jac_wall, jac_floor, drone):
        """Fuse one frame. Wall tops and the floor lie at different depths."""
        seen = self._project(frame.visible, jac_wall, drone)
        hit = self._project(frame.walls, jac_wall, drone)
        self.wall_hits[seen & hit] += 1
        self.wall_seen[seen] += 1
        end = self._project(frame.end, jac_floor, drone)
        floor_seen = self._project(frame.visible, jac_floor, drone)
        self.end[end & floor_seen] = 1

    def walls(self):
        return (self.wall_hits >= 2) & (self.wall_hits > 0.5 * self.wall_seen)


# ------------------------------------------------------------------ Planning
def choose_goal(world, start, origin, xs, ys, allowed, clear):
    """Deepest visible point of the end zone (far from start), else the far corner."""
    c = Config
    depth = cv2.distanceTransform(world.end, cv2.DIST_L2, 5)[::2, ::2]
    dist_from_origin = np.hypot(xs[None, :] - origin[0], ys[:, None] - origin[1])
    valid = (depth > 0) & allowed & (clear > c.HARD_CLEAR) & (dist_from_origin > 2.0)
    if valid.any():
        rows, cols = np.nonzero(valid & (depth >= 0.7 * depth[valid].max()))
        k = np.argmin((xs[cols] - start[0]) ** 2 + (ys[rows] - start[1]) ** 2)
        return int(rows[k]), int(cols[k])
    far = c.ARENA - c.MARGIN - 0.9
    step = 2 * c.RES
    return int(round((world.y1 + far) / step)), int(round((far - world.x0) / step))


def plan_path(world, start, origin):
    """
    A* on a 0.1 m grid (bucket queue). Unexplored space is assumed free, so the
    path is re-planned as walls appear. Returns a list of world points.
    """
    c = Config
    free = (~world.walls()).astype(np.uint8)
    clear = cv2.distanceTransform(free, cv2.DIST_L2, 5)[::2, ::2] * c.RES
    n = clear.shape[0]
    step = 2 * c.RES

    # Stay inside the arena (the outer wall has an opening at the start)
    xs = world.x0 + np.arange(n) * step
    ys = world.y1 - np.arange(n) * step
    lo, hi = -c.MARGIN + 0.15, c.ARENA - c.MARGIN - 0.15
    allowed = ((xs[None, :] > lo) & (xs[None, :] < hi) &
               (ys[:, None] < -lo) & (ys[:, None] > -hi))

    target = choose_goal(world, start, origin, xs, ys, allowed, clear)

    ramp = np.clip((c.SOFT_CLEAR - clear) / (c.SOFT_CLEAR - c.HARD_CLEAR), 0, 1)
    cost = (1.0 + 10.0 * ramp ** 2).tolist()
    blocked = ((clear <= c.HARD_CLEAR) | ~allowed).tolist()

    r0, c0 = world.cell(start)
    src = (min(max(r0 // 2, 0), n - 1), min(max(c0 // 2, 0), n - 1))

    def heuristic(node):
        dr, dc = abs(node[0] - target[0]), abs(node[1] - target[1])
        return max(dr, dc) + 0.414 * min(dr, dc)

    moves = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414))
    best_g, parent, done = {src: 0.0}, {src: None}, set()
    buckets = {int(heuristic(src) * 4): [src]}
    closest = src
    while buckets:
        key = min(buckets)
        node = buckets[key].pop()
        if not buckets[key]:
            del buckets[key]
        if node in done:
            continue
        done.add(node)
        if heuristic(node) < heuristic(closest):
            closest = node
        if node == target:
            break
        for dr, dc, dist in moves:
            nxt = (node[0] + dr, node[1] + dc)
            if not (0 <= nxt[0] < n and 0 <= nxt[1] < n):
                continue
            weight = cost[nxt[0]][nxt[1]]
            if blocked[nxt[0]][nxt[1]]:
                # Only allowed to squeeze out if the rover is already next to a wall
                if abs(nxt[0] - src[0]) > 3 or abs(nxt[1] - src[1]) > 3:
                    continue
                weight = 40.0
            g = best_g[node] + dist * weight
            if g < best_g.get(nxt, 1e18):
                best_g[nxt], parent[nxt] = g, node
                buckets.setdefault(int((g + heuristic(nxt)) * 4), []).append(nxt)

    path, node = [], closest
    while node is not None:
        path.append(np.array([xs[node[1]], ys[node[0]]]))
        node = parent[node]
    return path[::-1]


# ------------------------------------------------------------------ Control
def pursue(path, pos, heading):
    """Pure pursuit towards a point ahead on the path. Returns (v, w)."""
    if len(path) < 3:
        return -0.25, 0.9          # no usable route: reverse and turn

    i = int(np.argmin([np.linalg.norm(p - pos) for p in path]))
    goal = next((p for p in path[i:] if np.linalg.norm(p - pos) >= Config.LOOKAHEAD),
                path[-1])
    err = wrap_angle(math.atan2(goal[1] - pos[1], goal[0] - pos[0]) - heading)
    w = float(np.clip(3.0 * err, -Config.W_MAX, Config.W_MAX))
    if abs(err) > 0.55:
        return 0.0, w              # pivot in place on sharp turns
    return Config.V_MAX * max(0.30, math.cos(err) ** 3), w


def wheel_speeds(v, w):
    """Body velocity -> wheel joint velocities (rad/s)."""
    half = w * Config.TRACK_WIDTH / 2.0
    return (v - half) / Config.WHEEL_RADIUS, (v + half) / Config.WHEEL_RADIUS


class HeadingEstimator:
    """Wheel-command prediction, corrected by the direction the marker moves."""

    def __init__(self, heading, pos):
        self.heading = heading
        self._reset(pos)

    def _reset(self, pos):
        self.anchor = pos.copy()
        self.predicted = np.zeros(2)
        self.turned = 0.0

    def update(self, v, w, dt, pos):
        self.predicted += v * dt * np.array([math.cos(self.heading), math.sin(self.heading)])
        self.heading = wrap_angle(self.heading + w * dt)
        self.turned += abs(w * dt)
        if self.turned > 0.5:
            self._reset(pos)                  # marker motion is unreliable while turning
        elif np.linalg.norm(self.predicted) > 0.12:
            moved = pos - self.anchor
            if np.linalg.norm(moved) > 0.06:
                err = wrap_angle(math.atan2(moved[1], moved[0]) -
                                 math.atan2(self.predicted[1], self.predicted[0]))
                self.heading = wrap_angle(self.heading + 0.6 * err)
            self._reset(pos)


class StuckMonitor:
    """Backs the Mole off firmly when it stops making progress."""

    def __init__(self, pos):
        self.anchor = pos.copy()
        self.idle = 0.0
        self.recover = 0.0
        self.turn = 0.9

    def check(self, pos, v, dt):
        if self.recover > 0:
            self.recover -= dt
            self.anchor, self.idle = pos.copy(), 0.0
            return True
        if np.linalg.norm(pos - self.anchor) > 0.08:
            self.anchor, self.idle = pos.copy(), 0.0
        else:
            self.idle += dt if abs(v) > 0.05 else 0.25 * dt
        if self.idle > 1.0:
            self.recover, self.idle = 1.5, 0.0
            self.turn = -self.turn
        return False


# ------------------------------------------------------------------ Simulator I/O
class Robots:
    """One 'tick' of the pair: command both robots, advance time, read the camera."""

    def __init__(self, sim):
        self.sim = sim
        self.drone = np.zeros(2)              # dead-reckoned Hawk position
        self.time = sim.getSimulationTime()
        self.stepping = True
        try:
            sim.setStepping(True)             # keeps commands and images in lock-step
        except Exception:
            self.stepping = False

    def tick(self, wheels=(0.0, 0.0), hawk=(0.0, 0.0)):
        """Returns (image or None, elapsed sim time, still running)."""
        send_mole_velocity(self.sim, *wheels)
        send_hawk_velocity(self.sim, *hawk)
        if self.stepping:
            self.sim.step()
        else:
            time.sleep(0.05)
        now = self.sim.getSimulationTime()
        # Clamp dt to prevent huge jumps during screen recording or lag spikes
        dt = min(max(now - self.time, 0.0), 0.25)
        self.time = now
        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            return None, dt, False
        self.drone = self.drone + np.array(hawk) * dt
        return get_camera_image(self.sim), dt, True

    def look(self, ticks=0, wheels=(0.0, 0.0), hawk=(0.0, 0.0)):
        """Apply a command, stop both robots, and return a fresh detection."""
        for _ in range(ticks):
            self.tick(wheels, hawk)
        img = None
        for _ in range(3):
            img = self.tick()[0]
        if img is None:
            raise RuntimeError('No camera image: is the simulation running?')
        return detect(img)


# ------------------------------------------------------------------ Start-up
def calibrate(robots):
    """
    Learn how Hawk motion moves the image, so no camera orientation is assumed.
    Returns pixel Jacobians (px per metre) for wall tops, floor and rover marker.
    """
    robots.look(1)
    columns, marker_scales = [], []

    for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        a = robots.look()
        before = robots.drone.copy()
        b = robots.look(20, hawk=tuple(0.5 * axis))
        dist = float(np.dot(robots.drone - before, axis))

        h, w = a.walls.shape[:2]
        window = cv2.createHanningWindow((w, h), cv2.CV_32F)

        wall_px_a = int(np.count_nonzero(a.walls))
        wall_px_b = int(np.count_nonzero(b.walls))

        gray_a = cv2.cvtColor(a.img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_b = cv2.cvtColor(b.img, cv2.COLOR_BGR2GRAY).astype(np.float32)

        candidates = [("gray", gray_a, gray_b)]
        if wall_px_a > 500 and wall_px_b > 500:
            candidates.append(("walls", np.float32(a.walls), np.float32(b.walls)))

        best = None
        for mode, src_a, src_b in candidates:
            shift, resp = cv2.phaseCorrelate(src_a, src_b, window)
            print(f"[CAL] axis={axis.tolist()} mode={mode} dist={dist:.3f}m "
                  f"wall_px=({wall_px_a},{wall_px_b}) "
                  f"shift={shift} resp={resp:.3f}")
            if best is None or resp > best[2]:
                best = (mode, np.array(shift), resp)

        if best is None:
            cv2.imwrite("calibration_debug.png", b.img)
            raise RuntimeError("Calibration failed: no usable image for phase correlation")

        mode, shift, resp = best

        if dist < 1e-3:
            cv2.imwrite("calibration_debug.png", b.img)
            raise RuntimeError(f"Hawk did not move (dist={dist:.4f} m)")

        if np.linalg.norm(shift) < 5.0:
            print(f"[CAL] WARNING: very small image shift ({np.linalg.norm(shift):.2f} px). "
                  "The Hawk may not be moving in the simulation.")

        columns.append(-shift / dist)
        if a.mark is not None and b.mark is not None:
            marker_scales.append(np.linalg.norm(b.mark - a.mark) / dist)

        robots.look(20, hawk=tuple(-0.5 * axis))

    if len(columns) < 2:
        raise RuntimeError("Calibration failed: not enough motion axes measured")

    u, s, vt = np.linalg.svd(np.column_stack(columns))
    rotation = u @ vt
    wall_scale = float(np.mean(s))
    floor_scale = Config.FOCAL_PX / Config.CAM_HEIGHT
    marker_scale = float(np.mean(marker_scales)) if marker_scales else 1.15 * floor_scale

    print(f"[CAL] measured wall_scale={wall_scale:.1f} px/m, "
          f"floor_scale={floor_scale:.1f} px/m, "
          f"marker_scale={marker_scale:.1f} px/m")

    if not 1.05 * floor_scale < wall_scale < 2.0 * floor_scale:
        cv2.imwrite("calibration_debug.png", b.img)
        print("=== CALIBRATION FALLBACK ===")
        print("Measured wall scale is outside the valid range.")
        print("Using the geometric floor scale instead.")
        print("Check that the Hawk actually moves in CoppeliaSim.")
        wall_scale = 1.25 * floor_scale

    print(f"Calibrated: walls {wall_scale:.0f}, floor {floor_scale:.0f}, "
          f"marker {marker_scale:.0f} px/m")
    return rotation * wall_scale, rotation * floor_scale, rotation * marker_scale


def find_heading(robots, jac_mark, start):
    """Drive a short way (forwards, else backwards). Returns (heading, position)."""
    pos = start
    for direction in (1.0, -1.0):
        frame = robots.look(14, wheels=wheel_speeds(0.3 * direction, 0.0))
        if frame.mark is None:
            continue
        pos = pixel_to_world(frame.mark, jac_mark, robots.drone)
        moved = (pos - start) * direction
        if np.linalg.norm(moved) > 0.08:
            return math.atan2(moved[1], moved[0]), pos
    print('Warning: heading unknown, assuming +x')
    return 0.0, pos


# ------------------------------------------------------------------ Display
def show(frame, world, path, pos):
    """Debug windows for the screen recording."""
    view = frame.img.copy()
    if frame.bbox is not None:
        x, y, w, h = frame.bbox
        cv2.rectangle(view, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 255, 0), 2)
        cv2.putText(view, 'MOLE', (x - 6, y - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
    status = 'END ZONE IN SIGHT' if world.end.any() else 'EXPLORING'
    cv2.putText(view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imshow('Hawk camera', view)

    canvas = np.full((world.n, world.n, 3), 120, np.uint8)
    canvas[world.wall_seen > 0] = (235, 235, 235)
    canvas[world.end > 0] = (220, 120, 40)
    canvas[world.walls()] = (0, 0, 200)
    for p in path:
        r, c = world.cell(p)
        cv2.circle(canvas, (c, r), 1, (0, 160, 0), -1)
    r, c = world.cell(pos)
    cv2.circle(canvas, (c, r), 4, (0, 220, 255), -1)
    cv2.imshow('Map built by the Hawk',
               cv2.resize(canvas, (512, 512), interpolation=cv2.INTER_AREA))
    cv2.waitKey(1)


##############################################################

def get_camera_image(sim):
    '''
	Purpose:
	---
    Function to get camera image from CoppeliaSim world.
    You are NOT allowed to modify this function

	Input Arguments:
	---
    `sim` : ZeroMQ RemoteAPI object
	
	Returns:
	---
	`img` : A single frame of the Hawk's camera output
    '''
    packed = sim.getBufferSignal('hawk_image')
    if packed is None:
        return None

    resX = sim.getInt32Signal('hawk_res_x')
    resY = sim.getInt32Signal('hawk_res_y')

    img = np.frombuffer(packed, dtype=np.uint8)
    img = img.reshape((resY, resX, 3))
    img = cv2.flip(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 0)
    return img


def send_mole_velocity(sim, vl, vr) -> None:
    '''
	Purpose:
	---
    Helper function to send velocity commands to the Mole
    You are NOT allowed to modify this function

	Input Arguments:
	---
    `sim` : ZeroMQ RemoteAPI object
    `vl`  : Target Velocity of the left mole wheel
    `vr`  : Target Velocity of the right mole wheel
	
	Returns:
	---
	None
    '''
    sim.setFloatSignal('mole_left_vel', float(vl))
    sim.setFloatSignal('mole_right_vel', float(vr))


def send_hawk_velocity(sim, vx, vy) -> None:
    '''
	Purpose:
	---
    Helper function to send velocity commands to the Hawk
    You are NOT allowed to modify this function

	Input Arguments:
	---
    `sim` : ZeroMQ RemoteAPI object
    `vx`  : Target Velocity of the Hawk in the X direction
    `vy`  : Target Velocity of the Hawk in the Y direction
	
	Returns:
	---
	None
    '''
    sim.setFloatSignal('hawk_vx', float(vx))
    sim.setFloatSignal('hawk_vy', float(vy))


##############################################################

def control_logic(sim):
    """
    Purpose:
    ---
    Guide the blind Mole to the end zone using only the Hawk's camera.

    1. Calibrate the camera by moving the Hawk a little.
    2. Nudge the Mole to find which way it faces.
    3. Loop: detect -> map walls -> re-plan (A*) -> steer the Mole -> follow it.

    Input Arguments:
    ---
    `sim` : ZeroMQ RemoteAPI object

    Returns:
    ---
    None
    """
    send_mole_velocity(sim, 0, 0)             # the Mole drives by itself until told otherwise
    send_hawk_velocity(sim, 0, 0)
    robots = Robots(sim)
    try:
        jac_wall, jac_floor, jac_mark = calibrate(robots)
        world = WorldMap()

        frame = robots.look(1)
        if frame.mark is None:
            raise RuntimeError('Mole marker not visible at start')
        world.update(frame, jac_wall, jac_floor, robots.drone)
        start = pixel_to_world(frame.mark, jac_mark, robots.drone)
        heading, pos = find_heading(robots, jac_mark, start)

        estimator = HeadingEstimator(heading, pos)
        monitor = StuckMonitor(pos)
        path, v, w, ticks = [], 0.0, 0.0, 0
        velocity = np.zeros(2)
        hawk = (0.0, 0.0)

        while True:
            ###########################
            # WRITE YOUR CODE HERE ON #
            ###########################
            img, dt, running = robots.tick(wheel_speeds(v, w), hawk)
            if not running:
                break
            if img is None or dt == 0.0:
                continue
            ticks += 1
            frame = detect(img)

            if frame.mark is None:            # lost: stop the Mole, go to where it was
                v, w = 0.0, 0.0
                hawk = tuple(np.clip(2.0 * (pos - robots.drone), -1.0, 1.0))
                continue

            new_pos = pixel_to_world(frame.mark, jac_mark, robots.drone)
            velocity = 0.7 * velocity + 0.3 * (new_pos - pos) / dt
            pos = new_pos
            estimator.update(v, w, dt, pos)

            # Hawk: lead ahead along the path so A* sees junctions early
            hawk_target = pos
            if len(path) >= 3:
                i = int(np.argmin([np.linalg.norm(p - pos) for p in path]))
                ahead = next((p for p in path[i:] if np.linalg.norm(p - pos) >= Config.HAWK_LEAD),
                             path[-1])
                offset = ahead - pos
                dist = np.linalg.norm(offset)
                if dist > Config.HAWK_LEAD:
                    offset = offset * (Config.HAWK_LEAD / dist)
                hawk_target = pos + offset

            hawk = tuple(np.clip(velocity + Config.HAWK_GAIN * (hawk_target - robots.drone),
                                 -Config.HAWK_V_MAX, Config.HAWK_V_MAX))

            world.update(frame, jac_wall, jac_floor, robots.drone)

            # Stop cleanly if the Mole has reached the end zone
            r_cur, c_cur = world.cell(pos)
            if (0 <= r_cur < world.n and 0 <= c_cur < world.n and
                    world.end[r_cur, c_cur] > 0 and
                    np.linalg.norm(pos - start) > 2.0):
                print("[CTRL] Reached end zone! Stopping.")
                break

            # Replan less often and avoid unnecessary detours
            if ticks % 6 == 1 or len(path) < 3:
                candidate = plan_path(world, pos, start)
                if len(candidate) >= 3:
                    if len(path) < 3 or ticks % 18 == 1:
                        path = candidate
                    elif np.linalg.norm(candidate[-1] - path[-1]) < 1.5:
                        path = candidate

            if monitor.check(pos, v, dt):
                v, w = -0.35, monitor.turn
            else:
                v, w = pursue(path, pos, estimator.heading)

            if ticks % 10 == 0:
                print(f"[CTRL] ticks={ticks} path={len(path)} "
                      f"pos=({pos[0]:.2f},{pos[1]:.2f}) "
                      f"heading={estimator.heading:.2f} "
                      f"v={v:.2f} w={w:.2f} "
                      f"walls={int(world.walls().sum())}")

            if ticks % 3 == 0:
                show(frame, world, path, pos)
    finally:
        send_mole_velocity(sim, 0, 0)
        send_hawk_velocity(sim, 0, 0)
        if robots.stepping:
            sim.setStepping(False)

    return None

######### YOU ARE NOT ALLOWED TO MAKE CHANGES TO THE MAIN CODE BELOW #########

if __name__ == "__main__":
	client = RemoteAPIClient()
	sim = client.require('sim')	

	try:

		## Start the simulation using ZeroMQ RemoteAPI
		try:
			return_code = sim.startSimulation()
			if sim.getSimulationState() != sim.simulation_stopped:
				print('\nSimulation started correctly in CoppeliaSim.')
			else:
				print('\nSimulation could not be started correctly in CoppeliaSim.')
				sys.exit()

		except Exception:
			print('\n[ERROR] Simulation could not be started !!')
			traceback.print_exc(file=sys.stdout)
			sys.exit()

		## Runs the control logic written by participants
		try:
			control_logic(sim)

		except Exception:
			print('\n[ERROR] Your control_logic function throwed an Exception, kindly debug your code!')
			print('Stop the CoppeliaSim simulation manually if required.\n')
			traceback.print_exc(file=sys.stdout)
			print()
			sys.exit()

		
		## Stop the simulation
		try:
			return_code = sim.stopSimulation()
			time.sleep(0.5)
			if sim.getSimulationState() == sim.simulation_stopped:
				print('\nSimulation stopped correctly in CoppeliaSim.')
			else:
				print('\nSimulation could not be stopped correctly in CoppeliaSim.')
				sys.exit()

		except Exception:
			print('\n[ERROR] Simulation could not be stopped !!')
			traceback.print_exc(file=sys.stdout)
			sys.exit()

	except KeyboardInterrupt:
		## Stop the simulation
		return_code = sim.stopSimulation()
		time.sleep(0.5)
		if sim.getSimulationState() == sim.simulation_stopped:
			print('\nSimulation interrupted by user in CoppeliaSim.')
		else:
			print('\nSimulation could not be interrupted. Stop the simulation manually .')
			sys.exit()