# Achoo Bot — MuJoCo demo

The simulation uses the existing perception code in the repository root.
Its fitted policy is included; teammates do not need to train before running.

## One-time setup

Use Windows 11, WSL2 Ubuntu 24.04, ROS 2 Jazzy and Windows Python. Clone this
repository on a Windows drive so Windows and WSL access the same files.
The Windows dependency set was tested with 64-bit Python 3.15. Pip also
resolved all required Windows wheels for Python 3.12; runtime behavior on that
interpreter has not been tested here.

From the repository root in PowerShell:

```powershell
python -m venv .venv_demo
.\.venv_demo\Scripts\python.exe -m pip install -r simulations/mujoco_demo/requirements.txt
```

In WSL Ubuntu (after installing ROS 2 Jazzy and the Ubuntu prerequisites in the
root README), change to this same clone under `/mnt/c/...` and run:

```bash
python3 -m venv "$HOME/.venvs/achoo-bot"
source "$HOME/.venvs/achoo-bot/bin/activate"
python -m pip install -r src/vision_system/requirements.txt
source /opt/ros/jazzy/setup.bash
python -c 'import rclpy, cv2, mediapipe, tensorflow, tensorflow_hub'
```

The first YAMNet load may require internet access. The model files already in
`src/vision_system/models/` are reused. No Gazebo or colcon build is required for
this MuJoCo demo, which invokes the root monitor directly. The WSL environment
must be based on Python 3.12 for the Ubuntu ROS Jazzy bindings.
The Linux requirements specifically pin OpenCV contrib, tf-keras and setuptools,
and include PyYAML for ROS imports. Use the corrected requirements file rather
than the earlier version of the dependency list.

## Run

From the repository root, in two PowerShell terminals:

```powershell
.\simulations\mujoco_demo\start_demo.ps1 -Vision -MovingHand
.\simulations\mujoco_demo\start_demo.ps1 -Perception
```

Use Space in MuJoCo or S in the monitor for a manual trigger. Sneeze recognition
requires both recent audio and hand-near-face cues. The current audio threshold
is 0.05 and is experimental; false positives are possible. Use `-Threshold 0.25`
to adjust, `-MicDevice N` to select a device, and `-Distro` if Ubuntu has another
WSL registration name. `-Python` permits another Windows interpreter;
`-VisionPython` permits another WSL interpreter. The default WSL user is used
unless `-LinuxUser` is supplied. No personal folder path is hardcoded.

The automatic demo is independent of perception:

```powershell
.\simulations\mujoco_demo\start_demo.ps1 -Auto -Vision -MovingHand
```

Close the simulation and rerun for a fresh tissue. Stop perception with Ctrl+C.
For microphone device indices:

```powershell
.\.venv_demo\Scripts\python.exe mic_sender.py --list-devices
```

## Checks

```powershell
.\simulations\mujoco_demo\start_demo.ps1 -Headless -Seed 300
.\simulations\mujoco_demo\start_demo.ps1 -Headless -Vision -MovingHand -Seed 340
.\simulations\mujoco_demo\start_demo.ps1 -Perception -Check
```

The last command starts the actual models and ROS bridge on separate test ports,
sends synthetic JPEG and silent PCM chunks over the real Windows-to-WSL transport,
then stops without accessing the webcam or microphone. It is a startup check,
not a live recognition test. Full recognition accuracy depends on the devices,
lighting and audio input. See logs/ in the demo directory if startup fails.

## Training and limitations

The model learns layout-conditioned option goals, gripper values and nominal
option transitions from successful simulated demonstrations. Explicit contact,
lift, settling, retry and stop rules supervise the learned goals. No welded
attachment is used for the rigid tissue. The optional camera localizes a white
object and a visible palm marker with calibrated simulated RGB-D observations.
The moving seated mesh is simplified. Flexible pickup is an unsuccessful
experiment, not part of the working delivery policy. The saved evaluation files
record the small held-out test sets; they do not establish real-world reliability.

To reproduce training, run `closed_loop.py` in this directory. Additional tests
are `test_vision.py`, `test_flexible_pickup.py`, and `run_bridge_test.sh` (WSL).
The source arm and human model licenses and provenance are included in assets/.
