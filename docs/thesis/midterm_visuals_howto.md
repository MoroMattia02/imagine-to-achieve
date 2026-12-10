# Twin videos and the MuJoCo viewer: commands

These commands assume the session from `prompt_o46_videos.md` has been merged and pushed. If Claude Code had to name a flag or file differently, `docs/code/visualise.md` in the repo is the authority.

---

## A. Make the videos (lab PC, over SSH, no screen needed)

```bash
ssh moro@biorobpclab3                       # the address you normally use
cd /data/moro/imagine-to-achieve
git pull
source .venv/bin/activate                   # or however you usually activate the repo's environment
export MUJOCO_GL=egl                        # off-screen rendering on the GPU

# The three episodes, the arm driven by its measured joints (the default)
python scripts/twin_make_videos.py --episodes 4 14 24

# The same with the full twin chain: recorded commands -> IK -> controller model
python scripts/twin_make_videos.py --episodes 4 14 24 --drive commanded

ls -lh outputs/videos/
```

What you get in `outputs/videos/`, per episode (example: episode 4):

| File | What it shows |
|---|---|
| `ep004_side_by_side_measured.mp4` | Twin (left) next to the real main camera (right). **The one for the slides** |
| `ep004_twin_d405_0_rgb_measured.mp4` | Twin from the main camera's placeholder viewpoint |
| `ep004_twin_d405_1_rgb_measured.mp4` | Twin from the side camera's placeholder viewpoint |
| `ep004_twin_overview_measured.mp4` | Twin from a free overview camera |
| `..._commanded.mp4` | The same, driven through the controller model |
| `ep004_replay.npz` | The replay for the viewer (section C) |

If an episode has no side-by-side, the script found a person in its real main-camera frames and skipped it on purpose.

---

## B. Copy the videos to your laptop

On your **laptop** (PowerShell on Windows, or a terminal on macOS or Linux):

```bash
scp -r moro@biorobpclab3:/data/moro/imagine-to-achieve/outputs/videos ./twin_videos
```

The MP4s open in any video player and can be dropped straight into slides.

---

## C. Open the MuJoCo viewer (needs a screen)

The viewer opens a window, so it **does not work over a plain SSH session**. Use one of the two options below.

### Option 1: sitting at the lab PC's desktop

Open a terminal on the lab PC itself (not over SSH):

```bash
cd /data/moro/imagine-to-achieve
source .venv/bin/activate
unset MUJOCO_GL                             # the viewer uses the normal display, not EGL

python scripts/twin_view.py --scene laptop --episode 4
python scripts/twin_view.py --scene laptop --episode 4 --speed 0.5 --loop    # slower, repeating
```

### Option 2: on your Windows laptop

**One-time setup** (PowerShell):

```powershell
git clone https://github.com/MoroMattia02/imagine-to-achieve.git
cd imagine-to-achieve
git checkout twin
python -m venv .venv                       # needs Python 3.11
.venv\Scripts\activate
pip install -e ".[dev]"
python -c "import mujoco; print(mujoco.__version__)"     # must match the lab PC (4.0.1)
```

**Each time:**

```powershell
cd imagine-to-achieve
.venv\Scripts\activate
git pull
scp moro@biorobpclab3:/data/moro/imagine-to-achieve/outputs/videos/ep004_replay.npz .
python scripts/twin_view.py --scene laptop --replay ep004_replay.npz
python scripts/twin_view.py --scene laptop --replay ep004_replay.npz --speed 0.5 --loop
```

The laptop needs no dataset: the `.npz` holds the whole replay. If the viewer refuses the file, the laptop's repo or MuJoCo version differs from the lab PC's. Run `git pull` on both, and check the MuJoCo version.

### Viewer controls

| Action | Mouse / key |
|---|---|
| Rotate the view | left button + drag |
| Move the view | right button + drag |
| Zoom | scroll wheel |
| Focus on an object | double-click it |
| Show joints, contacts, frames | the panel on the left ("Rendering" and "Visualization") |
| Close | close the window, or Esc |

---

## Things to keep in mind for the slides

- The twin's cameras are **placeholders set by eye**: the twin's view resembles the real one but is not calibrated. The label in the side-by-side says so. Keep it.
- The laptop's position and hinge are placeholders too. A lid that closes a few frames early or late is expected, not a bug.
- Real frames: **main camera only**. The side camera shows people.
- If a command fails with an EGL or GLFW error: section A needs `export MUJOCO_GL=egl`; section C needs a real screen and `MUJOCO_GL` unset.
