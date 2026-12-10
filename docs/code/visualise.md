# Videos and the viewer

How to make videos of the twin replaying a demo, and how to look at a replay in MuJoCo's viewer.
These are tools for talks and for checking things by eye; no result depends on them. Two scripts:

- `scripts/twin_make_videos.py` makes the videos and the replay files, on the lab PC;
- `scripts/twin_view.py` opens a window and plays a replay, on the lab PC's desktop or on a laptop.

In the commands, replace `<user>@<lab-pc>` with the address you use to log in to the lab PC.
Steps marked *(check)* have not been run on that machine yet.

## 1. Make the videos (lab PC)

Works over SSH; no screen is needed.

```bash
cd /data/moro/imagine-to-achieve
git pull
source .venv/bin/activate
export MUJOCO_GL=egl

python scripts/twin_make_videos.py                      # episodes 4, 14, 24, measured joints
python scripts/twin_make_videos.py --drive commanded    # the same, through the controller model
ls -lh outputs/videos/
```

About 20 seconds per drive for the three episodes. What you get in `outputs/videos/` (not in git),
for episode 4:

| File | What it shows |
|---|---|
| `ep004_side_by_side_measured.mp4` | the twin (left) and the real main camera (right); **the one for slides** |
| `ep004_twin_d405_0_rgb_measured.mp4` | the twin from the main camera's placeholder viewpoint |
| `ep004_twin_d405_1_rgb_measured.mp4` | the twin from the side camera's placeholder viewpoint |
| `ep004_twin_overview_measured.mp4` | the twin from a free overview camera |
| `ep004_..._commanded.mp4` | the same four, for the other drive |
| `ep004_replay.npz`, `ep004_replay_commanded.npz` | the replays, for the viewer |

**The two drives.** `measured` moves the arm along the joints the robot really had. `commanded` runs
the whole chain instead: the recorded commands, the policy's action format, inverse kinematics and
the controller model. It works in chunks of 64 frames, so its videos end up to 1.5 seconds earlier.

| Option | Meaning |
|---|---|
| `--episodes 4 14` | which episodes |
| `--drive measured` or `commanded` | how the arm is driven (above) |
| `--cameras d405_0_rgb overview` | which views of the twin |
| `--export-only` | write only the replay files, no video |
| `--checked 7` | episode 7's contact sheet shows nobody (next paragraph) |

**People.** Real frames come from the main camera only, because the side camera shows people. Before
the side-by-side, the script saves one real frame in every 30 to `outputs/video_checks/`. Episodes 4,
14 and 24 were checked by eye: nobody is visible. For any other episode the script makes no
side-by-side. Look at its sheet; if nobody is visible, run it again with `--checked <episode>`.

## 2. Copy them to a laptop

On the **laptop** (PowerShell on Windows, or a terminal on macOS or Linux):

```bash
scp -r <user>@<lab-pc>:/data/moro/imagine-to-achieve/outputs/videos ./twin_videos
```

The MP4s open in any player and can be dropped into slides.

## 3. Open the viewer

The viewer opens a window, so it does not work over plain SSH.

### On the lab PC's desktop

In a terminal on the lab PC itself:

```bash
cd /data/moro/imagine-to-achieve
source .venv/bin/activate
unset MUJOCO_GL                 # the viewer uses the normal display, not EGL

python scripts/twin_view.py --scene laptop --episode 4
python scripts/twin_view.py --scene laptop --episode 4 --speed 0.5 --loop    # slower, repeating
```

`--episode` always plays the measured drive. For the other one, play its file:
`--replay outputs/videos/ep004_replay_commanded.npz`.

### On a Windows laptop

The laptop needs no dataset: the replay file holds every frame.

**Once**, in PowerShell *(check)*. It needs Python 3.11 and Git. Only two packages are installed;
the rest of the repository's dependencies are not needed for this.

```powershell
git clone https://github.com/MoroMattia02/imagine-to-achieve.git
cd imagine-to-achieve
git checkout twin
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy==2.4.6 mujoco==4.0.1
```

If PowerShell refuses to run `Activate.ps1`, allow it once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**Each time** *(check)*:

```powershell
cd imagine-to-achieve
.venv\Scripts\Activate.ps1
git pull
scp <user>@<lab-pc>:/data/moro/imagine-to-achieve/outputs/videos/ep004_replay.npz .
python scripts/twin_view.py --scene laptop --replay ep004_replay.npz
python scripts/twin_view.py --scene laptop --replay ep004_replay.npz --speed 0.5 --loop
```

### Controls

| To do this | Use |
|---|---|
| turn the view | left drag |
| move the view | right drag (with Shift: in the other plane) |
| zoom | scroll wheel, or middle drag |
| centre the view on a point | **right** double-click on it |
| select an object | double-click on it |
| look through the twin's own cameras | `[` and `]`; Esc goes back to the free view |
| show or hide the panels | Tab (left), Shift+Tab (right) |
| show joints, contacts, frames | the left panel, under "Rendering" and "Visualization" |
| list every key | F1 |
| close | close the window |

The replay is only shown, not simulated. So pushing objects with Ctrl + drag, and the Space and
speed keys, change nothing; use `--speed` and `--loop` instead *(check)*. Without `--loop`, the
viewer stops on the last frame.

## If something goes wrong

| Message or problem | What to do |
|---|---|
| "... does not match this machine, so it is not played" | the replay was made with another version of the configs or of MuJoCo: `git pull` on both machines, check that the laptop has `mujoco==4.0.1`, and make the file again with `--export-only` |
| "The viewer needs a screen" | you are on SSH: use the lab PC's desktop or a laptop |
| an EGL or OpenGL error while making videos | `export MUJOCO_GL=egl` |
| a GLFW error while opening the viewer | `unset MUJOCO_GL`, and check that you have a screen |

## What to say when showing them

- **The twin's cameras are placeholders set by eye.** The view resembles the real one but is not
  calibrated. The label in the side-by-side says so; keep it.
- **The laptop's place, angle and hinge are placeholders too.** Every episode's laptop is placed
  from that episode's own hand movement, which is noisy: in episode 14 it is clearly turned compared
  with the real one. The lid always starts at 45°; in episode 24 the real one starts lower, so the
  twin's lid starts to close about half a second early.
- **The grey block between the fingers is a placeholder** for the real tape, whose shape is unknown.
- **30 frames per second is the data's row rate.** Whether the recording really ran at that speed is
  not known (V28), so the videos may play faster or slower than the real motion.
