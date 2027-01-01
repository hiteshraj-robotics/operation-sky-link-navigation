# Operation Sky Link

Vision-only autonomous maze navigation in CoppeliaSim — guiding a blind ground rover (**Mole**) through a 15 m × 15 m maze using only an overhead drone camera (**Hawk**). Built independently after enrolling in **IEEE Robotrix 2025-26** by revisiting the challenge problem statement.

![Event](https://img.shields.io/badge/Event-IEEE%20Robotrix%202025--26-E4E4E7?style=flat-square&labelColor=18181B)
![Python](https://img.shields.io/badge/Python-3.x-E4E4E7?style=flat-square&labelColor=18181B&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-E4E4E7?style=flat-square&labelColor=18181B&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Grid%20Mapping-E4E4E7?style=flat-square&labelColor=18181B&logo=numpy&logoColor=white)
![Simulator](https://img.shields.io/badge/Simulator-CoppeliaSim-E4E4E7?style=flat-square&labelColor=18181B)

<img src="demo.gif" width="640" alt="Autonomous maze navigation preview showing CoppeliaSim, Hawk camera feed, and occupancy map" />

<sub>Sped-up 15 s preview (from a 2 min 14 s continuous run): startup calibration, live occupancy mapping, A* planning, and pure pursuit tracking.</sub>

## Hard Constraints

- **No ground-truth APIs** — `sim.getObjectPosition()` is not called anywhere.
- **No shared global state** — state stays encapsulated inside `control_logic()` and its helper classes.
- **Velocity-only actuation** — driven through `send_mole_velocity()` and `send_hawk_velocity()` over the ZeroMQ Remote API (`sim.setStepping(True)`).
- **Local visual sensing only** — 512 × 512 downward camera feed on the Hawk; protected simulator bootstrap and I/O helpers remain untouched.

## Navigation Pipeline

```text
  [1. Startup Calibration]   Hawk X/Y motion -> phaseCorrelate + SVD -> jac_wall, jac_floor, jac_mark
             |               Mole fwd/back nudge -> initial heading
             v
  [2. Vision & Mapping]      HSV masks (red walls, end zone, yellow marker) -> 36 px rover mask
             |               warpAffine -> 0.05 m occupancy grid (lock at >= 2 hits, > 50% ratio)
             v
  [3. Costmap & A*]          Downsample to 0.10 m -> distanceTransform clearance costmap
             |               Optimistic bucket-queue A* with path-commitment hysteresis
             v
  [4. Control & Recovery]    Pure pursuit (0.40 m lookahead) + odometry/vision heading fusion
                             Hawk leads 0.80 m ahead along path + alternating stall recovery
```

## Module Breakdown & Key Parameters

| Subsystem | Components | Key Configuration |
| :--- | :--- | :--- |
| **Calibration** | `calibrate`, `find_heading` | Separate pixel-to-meter Jacobians for wall tops (`jac_wall`), floor (`jac_floor`), and marker (`jac_mark`) via `cv2.phaseCorrelate()` and SVD |
| **Mapping** | `detect`, `WorldMap` | `0.05 m` grid resolution, `36 px` rover body mask, cell lock at `>= 2` hits and `> 50%` hit ratio |
| **Planning** | `choose_goal`, `plan_path` | `0.10 m` planning grid, `HARD_CLEAR = 0.26 m`, `SOFT_CLEAR = 0.55 m`, penalty `1 + 10 * ramp²` |
| **Replanning** | Path hysteresis | Replan every `6` ticks (early switch only if goal shifts `< 1.5 m`); full refresh every `18` ticks |
| **Pure Pursuit** | `pursue`, `Robots` | `0.40 m` lookahead, max linear speed `0.48 m/s`, pivot in place when error `> 0.55 rad` |
| **Heading Fusion** | `HeadingEstimator` | Integrates `w * dt` and corrects drift using visual marker displacement over `0.12 m` straight segments |
| **Drone Lead** | Hawk lookahead | Tracks `0.80 m` ahead of the Mole along the active path to expose upcoming junctions early |
| **Safety & Finish** | `StuckMonitor` | `dt` clamped to `0.25 s`; `1.5 s` alternating recovery (`-0.35 m/s`, `±0.9 rad/s`) after `1.0 s` stall; stops in end zone `> 2.0 m` from start |

## Run Locally

1. Open the *Operation Sky Link* scene in CoppeliaSim *(scene file is not redistributed here)*.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the controller:
   ```bash
   python "mole and hawk.py"
   ```

<details>
<summary><strong>Design Notes & Trade-offs</strong></summary>

A reactive right-hand wall follower operates entirely in pixel space and avoids dead-reckoning drift, which works cleanly on simply-connected mazes. This implementation instead commits to a full metric navigation stack—camera Jacobian calibration, occupancy mapping, clearance-weighted A*, and pure pursuit—to handle disconnected walls/loops and compute shortest low-cost routes, trading off higher sensitivity to odometry drift and replanning tuning.

</details>

<details>
<summary><strong>Repository Files</strong></summary>

```text
.
├── mole and hawk.py    # Vision, calibration, mapping, A* planning, and control
├── requirements.txt    # coppeliasim-zmqremoteapi-client, numpy, opencv-python
├── demo.gif            # 640×344 sped-up run preview
├── .gitignore          # Ignores caches, .ttt scenes, raw videos, calibration_debug.png
└── README.md
```

</details>

---

**Hitesh Rajpurohit** &middot; Robotics & Automation, VTU
