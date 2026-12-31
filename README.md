# Operation Sky Link — Vision-Only Autonomous Maze Navigation

After enrolling in **IEEE Robotrix 2025-26**, I revisited the *Operation Sky Link* problem statement independently to build and refine a complete vision-only navigation stack in CoppeliaSim. The controller guides a blind differential-drive rover (**Mole**) through a 15 m × 15 m maze using only the downward-facing camera of an overhead drone (**Hawk**).

**Author:** Hitesh Rajpurohit

![Operation Sky Link Autonomous Navigation Demo](demo.gif)

## Challenge Constraints
* **No Ground-Truth APIs:** `sim.getObjectPosition()` is not used anywhere.
* **No Shared Global State:** All robot state is encapsulated locally inside `control_logic()` and its helper classes.
* **Velocity-Only Control:** Both robots receive only velocity commands over the CoppeliaSim ZeroMQ Remote API (`send_mole_velocity`, `send_hawk_velocity`).
* **Protected Template Integrity:** `get_camera_image()`, the velocity senders, and the simulator bootstrap block remain untouched.

## System Architecture
1. **Startup Calibration (`calibrate`, `find_heading`):** Moves the Hawk along X and Y and applies `cv2.phaseCorrelate()` with SVD to estimate separate pixel-to-meter Jacobians for wall tops (`jac_wall`), floor (`jac_floor`), and the rover marker (`jac_mark`). A short forward/backward nudge determines the Mole's initial heading.
2. **Vision & Occupancy Mapping (`detect`, `WorldMap`):** Segments red wall tops, blue/green end-zone regions, and the yellow rover marker in HSV space, masks out a `36 px` radius around the Mole body so it is not mapped as a wall, and projects masks onto a `0.05 m` top-down grid via `cv2.warpAffine()`. Cells become walls only when hit at least twice and in over 50% of observations.
3. **Path Planning (`choose_goal`, `plan_path`):** Runs optimistic bucket-queue A* on a downsampled `0.10 m` grid. A `cv2.distanceTransform()` clearance map enforces `HARD_CLEAR = 0.26 m` and applies a quadratic penalty (`1 + 10 * ramp²`) inside `SOFT_CLEAR = 0.55 m` to keep paths centered in corridors. Replanning uses commitment hysteresis (every 6 ticks, switching early only if the goal shifts less than `1.5 m`, with a full refresh every 18 ticks).
4. **Control, Lookahead & Recovery (`pursue`, `HeadingEstimator`, `StuckMonitor`, `Robots`):**
   * **Pure pursuit:** Tracks a `0.40 m` lookahead point at up to `0.48 m/s`, pivoting in place when heading error exceeds `0.55 rad`.
   * **Heading fusion:** Integrates commanded angular velocity (`w * dt`) and corrects drift from visual marker motion over `0.12 m` straight segments.
   * **Hawk forward lookahead:** Flies `0.80 m` ahead of the Mole along the active path so upcoming junctions and dead ends are mapped earlier while keeping the rover in frame.
   * **Timing & recovery:** Clamps simulation `dt` to `0.25 s` against recording/lag spikes, triggers alternating `1.5 s` reverse-and-turn recovery (`-0.35 m/s`, `±0.9 rad/s`) if stalled for `1.0 s`, and stops upon entering the end zone more than `2.0 m` from start.

## Repository Structure
```text
.
├── mole and hawk.py    # Complete vision, mapping, planning, and control script
├── requirements.txt    # Python dependencies
├── demo.gif            # Sped-up preview of an autonomous maze run
├── .gitignore          # Excludes local caches, scene files, raw videos, and debug images
└── README.md
```

## Tech Stack
* **Simulator:** CoppeliaSim (ZeroMQ Remote API, lock-step mode via `sim.setStepping(True)`)
* **Language & Libraries:** Python, OpenCV, NumPy

## How to Run
1. Open the *Operation Sky Link* CoppeliaSim scene (not redistributed in this repository).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the controller:
   ```bash
   python "mole and hawk.py"
   ```
