# UR5 (CB-series) meshes: source

Copied unchanged (sha256 identical) on 9 Dec 2026 for WP 3.1 (`docs/thesis/wp31_cameras_spec.md`):

- Source: ROS-Industrial `universal_robot`, https://github.com/ros-industrial/universal_robot,
  branch `noetic-devel`, commit `39ad110d8f2e8f66856a201cca88aa7a7025e3eb` (20 Jul 2026).
- Files: `ur_description/meshes/ur5/collision/{base,shoulder,upperarm,forearm,wrist1,wrist2,wrist3}.stl`
  (binary STL, metres) and `ur_description/LICENSE` (copied as `LICENSE`).
- The visual meshes of the source are DAE only, which MuJoCo does not load; these collision
  meshes stand in for them (silhouette IoU against the DAE visuals 0.969-1.000, 4 views per link;
  `docs/thesis/progress.md`, WP 3.1 Step 0b).

Licence. The source's README ("License") states that only the UR8 Long, UR15, UR18, UR20 and
UR30 meshes fall under Universal Robots' "Terms and Conditions for use of Graphical
Documentation", and that "All other content is licensed under the BSD-3-Clause license or
Apache-2.0 respectively". `ur_description/package.xml` declares `<license>BSD</license>` and
lists separate licence files only for those five mesh folders. `ur_description/LICENSE` (copied
here) is the BSD-3-Clause text; it carries no copyright line.

The joint origins and mesh placements used by the twin are in `src/twin/ur5_meshes.py`.
