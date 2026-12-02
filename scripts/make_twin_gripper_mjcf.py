"""Write src/twin/assets/robotiq_2f85_closed.xml: Menagerie's 2F-85 baked closed (WP 2.3, O27).

    python scripts/make_twin_gripper_mjcf.py

Like make_twin_ur5_mjcf.py: the file is generated, never hand-edited; tests/test_twin_scene.py
checks that the committed file equals the generator output and that the baked poses equal
Menagerie's at rest (A8). The closed position comes from configs/twin_laptop_scene.json
(gripper.closed_position); the Menagerie files are the unchanged copies in
src/twin/assets/robotiq_2f85/ (commit in the same config). Prints what the bake implies.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from twin import gripper as tg  # noqa: E402


def main() -> None:
    b = tg.bake_closed_gripper()
    with tg.BAKED_ASSET_PATH.open("w", encoding="utf-8", newline="\n") as f:
        f.write(tg.baked_gripper_xml(b))
    tip_from_face = b.fingertip[2] - b.mount_face[2]
    print(f"wrote {tg.BAKED_ASSET_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(
        f"closed position {b.ctrl:g}/255: driver {b.driver_angle:.4f} rad; "
        f"pad gap {b.pad_gap * 1e3:.2f} mm"
    )
    print(
        f"mount face (Menagerie root) in base_mount: {b.mount_face.round(6).tolist()}; "
        f"lowest base_mount-mesh point in the root frame: "
        f"z = {b.mount_face_mesh_min_z * 1e3:.3f} mm"
    )
    print(
        f"lowest fingertip point {tip_from_face * 1e3:.2f} mm from the mount face "
        f"(lateral {b.fingertip[:2].round(6).tolist()} m); mass {b.mass:.4f} kg; "
        f"body box half-size {b.body_box['size'].round(4).tolist()} m"
    )


if __name__ == "__main__":
    main()
