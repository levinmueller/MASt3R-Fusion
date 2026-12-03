"""Prepare the rpg_trajectory_evaluation of a MASt3R-Fusion run on a ROS bag.

MASt3R-Fusion reads the images and the IMU directly from the bag (RosbagDataset and
ms_opt.imu_format: rosbag), so nothing is extracted. For a time interval of the bag, this
script writes:
  - the image indices for main.py (--start_from / --end_at);
  - the calibration file for --calib (Tic);
  - the GT and VIO trajectories, converted to the CAMERA_LEFT frame, as
    rpg_trajectory_evaluation result folders;
  - with --estimate, the same for the MASt3R-Fusion trajectory.
It also checks the IMU against the GT and the run config against the bag (see "Checks").

Run it from the repository root (the configs inherit paths relative to it), with the same
--config as main.py:

    # 1. Interval, calibration, GT and VIO, checks. Prints the main.py command
    python scripts/prepare_rpg_eval.py <bag> <out> --config config/<run>.yaml \\
        --time_reference motion_onset --end 300
    # 2. MASt3R-Fusion with the printed command, e.g.
    python main.py --dataset <bag> --config config/<run>.yaml --calib <out>/calib.yaml \\
        --start_from <i0> --end_at <i1> --result_path <out>/result.txt --save_h5 --no-viz
    # 3. Add the estimate: result.txt of main.py, or the result of main_global_optimization.py
    python scripts/prepare_rpg_eval.py <bag> <out> --config config/<run>.yaml \\
        --time_reference motion_onset --end 300 --estimate <out>/result.txt
    # 4. Evaluate (rpg repo): python scripts/analyze_trajectory_single.py <out>/mast3r_fusion

The interval [--start, --end] is in seconds after the image chosen with --time_reference
(required):
  - motion_onset: the last image before the GT moves for the first time;
  - bag_start: the first image of the bag.
The images are those of dataset.image_topic of the config, numbered as RosbagDataset does
(frame i of main.py is message i of the topic). The interval ends before the last IMU
sample, since MASt3R-Fusion needs IMU data after each image.

The MASt3R-Fusion trajectory is the pose of the camera (CAMERA_LEFT, OpenCV optical frame,
Tic of --calib) in a metric, gravity-aligned world (z up). To compare them, the GT (pose of
BASE) and the VIO (pose of MAST_IMU) are converted to poses of CAMERA_LEFT, and aligned
with posyaw:

    T_world_cam = T_world_base * T_BASE_MAST_IMU * T_MAST_IMU_CAMERA_LEFT  (GT)
    T_vio_cam   = T_vio_imu    *                   T_MAST_IMU_CAMERA_LEFT  (VIO)

--estimate accepts:
  - result.txt of main.py (17 columns: t, pose, scale, bias, frame id, keyframe flag).
    The poses before the VI initialization (7th keyframe) are dropped: they are not metric
    and not gravity-aligned. The last row per timestamp is kept, because the keyframes are
    written twice and rewritten at the VI initialization. After frame 100, the
    non-keyframe rows are IMU predictions; --keyframes_only keeps only the keyframes;
  - the result of main_global_optimization.py (20 columns, keyframes, stamps in ms);
  - a TUM trajectory (8 columns).
With --estimate, the interval is also limited to the time span of the estimate.

Checks (summary at the end; they do not stop the script):
  - the IMU frame_id is MAST_IMU, which Tic and T_BASE_MAST_IMU refer to;
  - the mean accel at rest, before the motion onset, matches lunar gravity rotated into the
    IMU with the GT orientation. This checks the IMU frame, the specific-force sign, the
    magnitude 1.62 m/s^2, and that the GT world is z-up (needed for posyaw);
  - the gyro rotated to BASE matches the GT angular rate. This gives the time offset of
    the IMU stamps to the GT stamps;
  - the IMU rate, gaps and coverage, and the GT rate (rpg associates within 0.02 s);
  - the config: imu_format rosbag, no EuRoC IMU noise, model.square for square images,
    and that the model checkpoint files exist.

Output:

    <out>/calib.yaml      --calib of main.py: Tic. The intrinsics come from camera_info
    <out>/run_info.yaml   interval, reference image, image indices (without --estimate)
    <out>/vio/            stamped_groundtruth.txt, stamped_traj_estimate.txt, eval_cfg.yaml
    <out>/mast3r_fusion/  the same with the --estimate trajectory (--name)

The saved_results of a previous rpg run in the output folders are removed.
"""
import argparse
import pathlib
import shutil
import sys

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

# The repository root, for the mast3r_fusion package without installing it
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
# The bag reading and topic selection of main.py (RosbagDataset, ms_opt.imu_format: rosbag)
from mast3r_fusion import rosbag_utils  # noqa: E402
from mast3r_fusion.config import config, get_Tic, load_config  # noqa: E402

# Topics, nav_msgs/Odometry, geometry_msgs/PoseStamped, PoseWithCovarianceStamped or
# TransformStamped. GT: pose of BASE, VIO: pose of MAST_IMU (None or missing = skipped)
GROUND_TRUTH_TOPIC = "/darts_hifi/odom"
VIO_TOPIC = "/imu_pose_with_cov_image_rate"
# Other kind of bags: global localization as GT (pose of BASE), VIO at the IMU rate
# GROUND_TRUTH_TOPIC = "/global_localization/odom_baselink"
# VIO_TOPIC = "/imu_pose_with_cov_imu_rate"
# The image and IMU topics are dataset.image_topic / dataset.imu_topic of --config

# Defaults of --start / --end [s], relative to the image chosen with --time_reference.
# A start of None is that image (negative times are before it), an end of None the end
START_TIME_SEC = None
END_TIME_SEC = None

# The GT moves when its position differs by more than MOTION_THRESHOLD_M from its first pose,
# or its orientation by more than MOTION_THRESHOLD_DEG (None = the orientation is not checked)
MOTION_THRESHOLD_M = 0.1
MOTION_THRESHOLD_DEG = None
# Header time [s] from which on the motion onset is searched, None = from the first GT pose
MOTION_SEARCH_START_SEC = None

# GT samples kept around the evaluated interval, rpg associates with up to 0.02 s
GT_MARGIN_SEC = 1.0
# MASt3R-Fusion is metric and gravity-aligned after the VI initialization, as the VIO
ALIGN_TYPE = "posyaw"

# Fixed transforms from the TF of the recording (ros2 run tf2_ros tf2_echo <A> <B>),
# translation [x, y, z] in m, quaternion [qx, qy, qz, qw]. T_A_B is the pose of frame B
# in frame A (maps B coordinates to A coordinates). Check them against the bag's /tf_static
T_BASE_MAST_IMU = (
    [0.24339151277612778, 0.004104999999999997, 1.3275548974081373],
    [-0.34681054294555325, -0.6129418219188458, 0.6172985213992183, -0.350666944154928],
)
# = Tic of MASt3R-Fusion (camera to IMU)
T_MAST_IMU_CAMERA_LEFT = (
    [0.004542881608781625, 0.08637154930966295, -0.10116439694352483],
    [-0.4986637537868743, -0.5026015311182185, -0.49345739516285964, 0.5051989318435773],
)

# Frame of the IMU messages that Tic and T_BASE_MAST_IMU refer to (compared case-insensitively)
EXPECTED_IMU_FRAME = "MAST_IMU"
# As hard-coded in mast3r_fusion/global_opt.py, vio_utils.py, main_global_optimization.py
GRAVITY = 1.62
# global_opt.py runs the VI initialization (solve_VI_init) at the 7th keyframe
KEYFRAMES_FOR_VI_INIT = 7
# IMUPool.get_records needs an IMU sample after each image
IMU_END_MARGIN_SEC = 0.05
# Estimate stamps: the ones of main_global_optimization.py are rounded to 1 ms
TIME_TOLERANCE_NS = 2_000_000

# Checks
REST_WINDOW_SEC = 30.0  # IMU at rest before the motion onset, for the accel check
REST_END_GUARD_SEC = 1.0  # Without the last second before the onset
RATE_CHECK_SEC = 120.0  # Motion after the onset, for the gyro / GT angular rate check
RATE_GRID_HZ = 50.0
MAX_LAG_SEC = 1.0
LAG_STEP_SEC = 0.005
ACCEL_ANGLE_TOL_DEG = 5.0
ACCEL_NORM_TOL = 0.1  # m/s^2
LAG_TOL_SEC = 0.02
RATE_RESIDUAL_TOL = 0.3  # RMS residual / RMS of the GT angular rate
MIN_RATE_SIGNAL = 0.005  # rad/s, below it the rover hardly rotates
MAX_GT_PERIOD_SEC = 0.02
# config/base_euroc.yaml (ADIS16448), inherited by config/dune_rosbag.yaml
EUROC_IMU_NOISE = [0.001962, 0.001028445124575, 0.00004905, 0.00000036361026075]

HEADER = "# timestamp tx ty tz qx qy qz qw\n"
# Results of a previous rpg run, with the cached GT association and relative errors that
# rpg would reuse, stale when the trajectories are rewritten
RPG_RESULTS_DIR = "saved_results"
NS = 1_000_000_000


class Checks:
    """Results of the checks, summarized at the end"""

    def __init__(self):
        self.results = []

    def add(self, status, name, message):
        self.results.append((status, name, message))
        print(f"[{status}] {name}: {message}")

    def summary(self):
        print("\nChecks:")
        for status, name, message in self.results:
            print(f"  [{status:4s}] {name}: {message}")
        if any(status == "FAIL" for status, _, _ in self.results):
            print("  Some checks FAILED: fix the data or the transforms before trusting the results")


def make_transform(translation, quaternion):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    transform[:3, 3] = translation
    return transform


R_BASE_IMU = make_transform(*T_BASE_MAST_IMU)[:3, :3]


def stamp_to_ns(stamp):
    # ROS1 (secs, nsecs) / ROS2 (sec, nanosec)
    sec = getattr(stamp, "sec", getattr(stamp, "secs", None))
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsecs", None))
    return int(sec) * NS + int(nsec)


def raw_stamp_ns(raw, t_bag):
    """Header stamp [ns] of a serialized message, the bag time for unstamped ones, as
    rosbag_utils.header_stamp (the frame and IMU timestamps of MASt3R-Fusion)"""
    sec, nsec = np.frombuffer(raw, "<u4", 2, 4)
    return int(sec) * NS + int(nsec) if sec > 0 else int(t_bag)


def ns_to_seconds_string(t_ns):
    t_ns = int(t_ns)
    return f"{t_ns // NS}.{t_ns % NS:09d}"


def pose_of(msg):
    """Position and quaternion (x, y, z, w) of the supported pose messages"""
    if hasattr(msg, "transform"):  # TransformStamped
        p, q = msg.transform.translation, msg.transform.rotation
    else:
        pose = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose
        p, q = pose.position, pose.orientation
    return [p.x, p.y, p.z], [q.x, q.y, q.z, q.w]


def read_trajectory(reader, topic, t_min_ns, t_max_ns):
    """Stamps [ns] and 4x4 poses of the messages of a topic within [t_min_ns, t_max_ns]"""
    connections = [c for c in reader.connections if c.topic == topic]
    if not connections:
        pose_types = ["Odometry", "PoseStamped", "PoseWithCovarianceStamped", "TransformStamped"]
        candidates = sorted(
            f"{c.topic} ({c.msgtype})" for c in reader.connections if c.msgtype.split("/")[-1] in pose_types
        )
        raise ValueError(f"Topic {topic} not found in the bag. Pose topics:\n  " + "\n  ".join(candidates))
    stamps_ns, poses = [], []
    for connection, _, raw in reader.messages(connections=connections):
        msg = reader.deserialize(raw, connection.msgtype)
        t_ns = stamp_to_ns(msg.header.stamp)
        if not t_min_ns <= t_ns <= t_max_ns:
            continue
        if not poses:
            child = getattr(msg, "child_frame_id", "")
            print(f"{topic}: frame '{msg.header.frame_id}'" + (f", child '{child}'" if child else ""))
        stamps_ns.append(t_ns)
        poses.append(make_transform(*pose_of(msg)))
    if not poses:
        raise ValueError(f"No messages of {topic} in the selected time range")
    order = np.argsort(stamps_ns, kind="stable")
    stamps_ns = np.array(stamps_ns, dtype=np.int64)[order]
    poses = np.stack(poses)[order]
    print(f"{topic}: {len(stamps_ns)} poses, {(stamps_ns[-1] - stamps_ns[0]) * 1e-9:.1f} s")
    return stamps_ns, poses


def read_image_stamps(reader, connections):
    """Header stamps [ns] of the images, in the order of RosbagDataset: frame i of main.py
    (before --start_from and dataset.subsample) is message i of the topic"""
    return np.array(
        [raw_stamp_ns(raw, t_bag) for _, t_bag, raw in reader.messages(connections=connections)],
        dtype=np.int64,
    )


def find_gt_motion_onset_ns(reader):
    """(first, last) header stamp [ns] of the GT poses before the GT moves for the first
    time by more than the thresholds from its first pose, None if it never moves"""
    search_ns = -np.inf if MOTION_SEARCH_START_SEC is None else round(MOTION_SEARCH_START_SEC * 1e9)
    connections = [c for c in reader.connections if c.topic == GROUND_TRUTH_TOPIC]
    if not connections:
        raise ValueError(f"Topic {GROUND_TRUTH_TOPIC} not found in the bag")
    first, first_ns, rest_ns = None, None, None
    for connection, _, raw in reader.messages(connections=connections):
        msg = reader.deserialize(raw, connection.msgtype)
        t_ns = stamp_to_ns(msg.header.stamp)
        if t_ns < search_ns:
            continue
        position, quaternion = pose_of(msg)
        position, rotation = np.array(position), Rotation.from_quat(quaternion)
        if first is None:
            first, first_ns = (position, rotation), t_ns
        else:
            moved = np.linalg.norm(position - first[0]) > MOTION_THRESHOLD_M
            if MOTION_THRESHOLD_DEG is not None:
                angle = np.degrees((first[1].inv() * rotation).magnitude())
                moved = moved or angle > MOTION_THRESHOLD_DEG
            if moved:
                return first_ns, rest_ns
        rest_ns = t_ns
    return None


def scan_imu(reader, connections, windows):
    """The stamps [ns] of all IMU messages, the frame_id, and the measurements within the
    windows [(t0_ns, t1_ns)]: stamps [ns], gyro [rad/s], accel [m/s^2], sorted by time"""
    all_stamps, stamps, gyro, accel, frame_id = [], [], [], [], None
    for connection, t_bag, raw in reader.messages(connections=connections):
        t_ns = raw_stamp_ns(raw, t_bag)
        all_stamps.append(t_ns)
        in_window = any(t0 <= t_ns <= t1 for t0, t1 in windows)
        if frame_id is not None and not in_window:
            continue  # Not deserialized
        msg = reader.deserialize(raw, connection.msgtype)
        if frame_id is None:
            frame_id = msg.header.frame_id
        if in_window:
            w, a = msg.angular_velocity, msg.linear_acceleration
            stamps.append(t_ns)
            gyro.append([w.x, w.y, w.z])
            accel.append([a.x, a.y, a.z])
    if not all_stamps:
        raise ValueError("No IMU messages in the bag")
    order = np.argsort(stamps, kind="stable")
    return dict(
        all_stamps=np.sort(np.array(all_stamps, dtype=np.int64)),
        frame_id=frame_id,
        stamps=np.array(stamps, dtype=np.int64).reshape(-1)[order],
        gyro=np.array(gyro, dtype=np.float64).reshape(-1, 3)[order],
        accel=np.array(accel, dtype=np.float64).reshape(-1, 3)[order],
    )


def find_camera_info(reader, image_topic):
    """The CameraInfo that main.py reads when --calib has no intrinsics
    (RosbagDataset.read_camera_info): of the closest namespace of the image topic"""
    connections = [
        c
        for c in reader.connections
        if c.msgtype == "sensor_msgs/msg/CameraInfo" and image_topic.startswith(c.topic.rsplit("/", 1)[0] + "/")
    ]
    if not connections:
        return None, None
    connection = max(connections, key=lambda c: len(c.topic.rsplit("/", 1)[0]))
    _, _, raw = next(reader.messages(connections=[connection]))
    return connection.topic, reader.deserialize(raw, connection.msgtype)


def angle_deg(a, b):
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def check_accel_at_rest(imu, gt_stamps, gt_poses, window, checks):
    """Mean accel at rest vs gravity rotated into MAST_IMU with the GT orientation.
    Returns the gyro bias at rest (zeros if not available)"""
    sel = (imu["stamps"] >= window[0]) & (imu["stamps"] <= window[1])
    if sel.sum() < 20:
        checks.add("SKIP", "accel at rest", f"only {sel.sum()} IMU samples at rest before the motion onset")
        return np.zeros(3)
    accel, gyro = imu["accel"][sel], imu["gyro"][sel]
    f, bias = accel.mean(0), gyro.mean(0)
    i = np.argmin(np.abs(gt_stamps - (window[0] + (window[1] - window[0]) // 2)))
    R_world_imu = gt_poses[i, :3, :3] @ R_BASE_IMU
    expected = R_world_imu.T @ np.array([0.0, 0.0, GRAVITY])
    angle, norm = angle_deg(f, expected), np.linalg.norm(f)
    np.set_printoptions(precision=4, suppress=True)
    print(
        f"At rest ({(window[1] - window[0]) * 1e-9:.1f} s, {sel.sum()} samples): accel {f} "
        f"(std {accel.std(0)}), |accel| {norm:.4f} m/s^2, expected {expected}; gyro {bias} rad/s "
        f"(std {gyro.std(0)})"
    )
    message = f"|f| = {norm:.3f} m/s^2 (expected {GRAVITY}), {angle:.2f} deg from the expected direction"
    if angle < ACCEL_ANGLE_TOL_DEG and abs(norm - GRAVITY) < ACCEL_NORM_TOL:
        checks.add("PASS", "accel at rest", message)
    else:
        if angle_deg(f, -expected) < ACCEL_ANGLE_TOL_DEG:
            hint = "opposite direction: accel sign flipped (not specific force) or GT world z-down"
        elif abs(norm - 9.81) < 0.5:
            hint = "Earth gravity in the IMU data, but 1.62 is hard-coded in MASt3R-Fusion"
        elif norm < 0.2:
            hint = "gravity removed from the accel, MASt3R-Fusion needs specific force"
        else:
            hint = "IMU data not in MAST_IMU, T_BASE_MAST_IMU wrong, or the rover not at rest"
        checks.add("FAIL", "accel at rest", f"{message}: {hint}")
    checks.add("INFO", "gyro bias at rest", f"{bias} rad/s")
    return bias


def check_angular_rate(imu, bias, gt_stamps, gt_poses, window, checks):
    """Gyro rotated to BASE vs the GT body angular rate: residual and time offset"""
    ref = window[0]
    sel = (imu["stamps"] >= window[0]) & (imu["stamps"] <= window[1])
    gsel = (gt_stamps >= window[0] - NS) & (gt_stamps <= window[1] + NS)
    if sel.sum() < 100 or gsel.sum() < 10:
        checks.add("SKIP", "gyro vs GT rate", "not enough IMU / GT data after the motion onset")
        return
    t_imu = (imu["stamps"][sel] - ref) * 1e-9
    w_imu = (imu["gyro"][sel] - bias) @ R_BASE_IMU.T  # In BASE
    g_ns = gt_stamps[gsel] - ref
    rotations = Rotation.from_matrix(gt_poses[gsel, :3, :3])
    dt = np.diff(g_ns) * 1e-9
    valid = dt > 0
    w_gt = (rotations[:-1].inv() * rotations[1:]).as_rotvec()[valid] / dt[valid, None]
    t_gt = ((g_ns[:-1] + g_ns[1:]) * 0.5e-9)[valid]
    lo = max(t_imu[0], t_gt[0]) + MAX_LAG_SEC
    hi = min(t_imu[-1], t_gt[-1]) - MAX_LAG_SEC
    if hi - lo < 10.0:
        checks.add("SKIP", "gyro vs GT rate", f"only {max(hi - lo, 0):.1f} s of overlapping IMU / GT data")
        return
    grid = np.arange(lo, hi, 1.0 / RATE_GRID_HZ)

    def interp(t, w, at):
        return np.stack([np.interp(at, t, w[:, k]) for k in range(3)], 1)

    gt = interp(t_gt, w_gt, grid)
    signal = np.sqrt(np.mean(np.sum(gt**2, 1)))
    if signal < MIN_RATE_SIGNAL:
        checks.add("SKIP", "gyro vs GT rate", f"the rover hardly rotates (RMS {signal:.4f} rad/s)")
        return
    # IMU stamp = GT stamp + lag: the IMU sample of time t has the stamp t + lag
    lags = np.arange(-MAX_LAG_SEC, MAX_LAG_SEC + 1e-9, LAG_STEP_SEC)
    residuals = np.array(
        [np.sqrt(np.mean(np.sum((gt - interp(t_imu, w_imu, grid + lag)) ** 2, 1))) for lag in lags]
    )
    best = np.argmin(residuals)
    lag, ratio = lags[best], residuals[best] / signal
    ratio_0 = residuals[np.argmin(np.abs(lags))] / signal
    message = (
        f"IMU stamps - GT stamps = {lag * 1e3:+.0f} ms, residual {ratio:.2f} of the GT rate "
        f"(RMS {signal:.3f} rad/s; {ratio_0:.2f} without offset)"
    )
    if ratio > RATE_RESIDUAL_TOL:
        checks.add("FAIL", "gyro vs GT rate", f"{message}: the gyro in BASE does not match the GT, IMU frame?")
    elif abs(lag) > LAG_TOL_SEC:
        checks.add(
            "WARN",
            "gyro vs GT rate",
            f"{message}: time offset. If the images are on the GT clock, run main.py with "
            f"--imu_dt {-lag:.3f}",
        )
    else:
        checks.add("PASS", "gyro vs GT rate", message)


def check_config(camera_info, checks):
    """The parts of the run config that the bag data depend on"""
    if not config.get("use_calib"):
        checks.add("FAIL", "config", "use_calib is False, main.py needs the calibration (Tic)")
    if config["ms_opt"].get("imu_format") != "rosbag":
        checks.add(
            "FAIL",
            "config",
            f"ms_opt.imu_format is {config['ms_opt'].get('imu_format')}: the printed command reads "
            "the IMU from the bag only with imu_format: rosbag (inherit config/rosbag.yaml last)",
        )
    for section in ["ms_opt", "global_opt"]:
        noise = config.get(section, {}).get("imu_noise")
        if noise is not None and np.allclose(noise, EUROC_IMU_NOISE):
            checks.add(
                "WARN",
                "config",
                f"{section}.imu_noise is the EuRoC ADIS16448 one (config/base_euroc.yaml), "
                "inherit the rover base config",
            )
    model = config.get("model", {})
    if model.get("type", "mast3r") != "dune":
        checks.add("INFO", "model", f"{model.get('type', 'mast3r')} (no DUNE model section in the config)")
        return
    realm = model.get("realm", {})
    checks.add(
        "INFO",
        "model",
        f"DUNE, img_size {model.get('img_size')}, square {model.get('square', False)}, encoder "
        f"{model.get('student_checkpoint') or realm.get('dune_checkpoint')}, head {realm.get('pretrained_head')}",
    )
    if camera_info is not None and camera_info.width == camera_info.height and not model.get("square", False):
        checks.add(
            "WARN",
            "model",
            f"{camera_info.width}x{camera_info.height} images with model.square False: they are "
            "center-cropped to 4:3, set model.square: True",
        )
    paths = [realm.get(k) for k in ["dune_checkpoint", "pretrained_head", "base_checkpoint"]]
    paths += [model.get("student_checkpoint"), model.get("retrieval_checkpoint")]
    for path in dict.fromkeys(p for p in paths if p):  # Unique, in order
        if not pathlib.Path(path).is_file():
            checks.add(
                "WARN",
                "model",
                f"{path} not found (REALM fetches its own files from the Hugging Face Hub, "
                "the refined checkpoint has to be here)",
            )


def rate_summary(stamps_ns, what="poses"):
    """Frequency from the median time between messages (robust to gaps), and the mean one"""
    if len(stamps_ns) < 2:
        return f"{len(stamps_ns)} {what}, no frequency"
    dt = np.diff(stamps_ns) * 1e-9
    duration = (stamps_ns[-1] - stamps_ns[0]) * 1e-9
    median_dt = np.median(dt)
    rate = 1 / median_dt if median_dt > 0 else float("nan")
    mean_rate = (len(stamps_ns) - 1) / duration if duration > 0 else float("nan")
    return (
        f"{rate:8.2f} Hz (mean {mean_rate:.2f} Hz, max gap {dt.max():.3f} s), "
        f"{len(stamps_ns)} {what} over {duration:.1f} s"
    )


def write_rpg_trajectory(path, stamps_ns, poses):
    quaternions = Rotation.from_matrix(poses[:, :3, :3]).as_quat()  # x, y, z, w
    with open(path, "w") as f:
        f.write(HEADER)
        for t_ns, pose, q in zip(stamps_ns, poses, quaternions):
            values = " ".join(f"{v:.9f}" for v in [*pose[:3, 3], *q])
            f.write(f"{ns_to_seconds_string(t_ns)} {values}\n")


def write_result_folder(folder, gt_stamps_ns, gt_poses, align_type):
    folder.mkdir(parents=True, exist_ok=True)
    write_rpg_trajectory(folder / "stamped_groundtruth.txt", gt_stamps_ns, gt_poses)
    (folder / "eval_cfg.yaml").write_text(f"align_type: {align_type}\nalign_num_frames: -1\n")
    if (folder / RPG_RESULTS_DIR).is_dir():
        shutil.rmtree(folder / RPG_RESULTS_DIR)
        print(f"Removed the stale rpg results in {folder / RPG_RESULTS_DIR}")


def read_estimate(path, keyframes_only=False):
    """Rows (t [s], tx, ty, tz, qx, qy, qz, qw) of a MASt3R-Fusion result, sorted by time,
    and a description of what was kept"""
    data = np.loadtxt(path, comments="#", ndmin=2)
    columns = data.shape[1]
    if columns == 17:  # main.py
        frame_ids = data[:, 15].astype(np.int64)
        is_keyframe = data[:, 16] > 0.5
        keyframe_ids = np.unique(frame_ids[is_keyframe])
        if len(keyframe_ids) < KEYFRAMES_FOR_VI_INIT:
            raise ValueError(
                f"{path}: {len(keyframe_ids)} keyframes, the VI initialization (keyframe "
                f"{KEYFRAMES_FOR_VI_INIT}) was not reached"
            )
        first_id = keyframe_ids[KEYFRAMES_FOR_VI_INIT - 1]
        keep = frame_ids >= first_id
        if keyframes_only:
            keep &= is_keyframe
        data = data[keep]
        kind = f"main.py result from frame {first_id} (VI initialization)" + (
            ", keyframes only" if keyframes_only else ""
        )
    elif columns == 20:
        kind = "main_global_optimization.py result (keyframes)"
    elif columns == 8:
        kind = "TUM trajectory"
    else:
        raise ValueError(f"{path}: {columns} columns, expected 17 (main.py), 20 (global optimization) or 8 (TUM)")
    # The last row per timestamp: keyframes are written twice, and rewritten at the VI init
    last = {row[0]: row[:8] for row in data}
    data = np.array([last[t] for t in sorted(last)])
    norms = np.linalg.norm(data[:, 4:8], axis=1)
    if np.any(np.abs(norms - 1) > 1e-3):
        print(f"[Warning] {path}: quaternion norms {norms.min():.4f} - {norms.max():.4f}, normalized")
    data[:, 4:8] /= norms[:, None]
    return data, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", type=pathlib.Path, help="ROS1 .bag, ROS2 .db3 / .mcap or bag folder")
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--config", required=True, help="The config of main.py (topics, model, IMU)")
    parser.add_argument(
        "--time_reference", choices=["motion_onset", "bag_start"], required=True,
        help="--start / --end relative to the last image before the GT moves for the first "
        "time (motion_onset) or to the first image of the bag (bag_start)",
    )
    parser.add_argument("--start", type=float, default=START_TIME_SEC, help="Start time [s]")
    parser.add_argument("--end", type=float, default=END_TIME_SEC, help="End time [s]")
    parser.add_argument("--estimate", type=pathlib.Path, help="MASt3R-Fusion result, e.g. <out>/result.txt")
    parser.add_argument("--name", default="mast3r_fusion", help="Output folder of the --estimate trajectory")
    parser.add_argument("--keyframes_only", action="store_true", help="Only the keyframes of a main.py result")
    parser.add_argument("--align_type", default=ALIGN_TYPE, choices=["posyaw", "se3", "sim3", "none"])
    parser.add_argument("--no_checks", action="store_true", help="Skip the IMU / GT checks")
    args = parser.parse_args()

    if not pathlib.Path(args.config).is_file():
        raise FileNotFoundError(f"{args.config} not found (run from the repository root)")
    load_config(args.config)
    dataset_cfg = config.get("dataset", {})
    subsample = int(dataset_cfg.get("subsample", 1))
    checks = Checks()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reader = rosbag_utils.open_bag(args.bag)
    try:
        # The image and IMU topics as main.py selects them
        image_connections = rosbag_utils.find_connections(
            reader, rosbag_utils.IMAGE_TYPES, dataset_cfg.get("image_topic"), avoid=["depth"]
        )
        imu_connections = rosbag_utils.find_connections(reader, rosbag_utils.IMU_TYPES, dataset_cfg.get("imu_topic"))
        if not image_connections or not imu_connections:
            raise ValueError(f"No {'image' if not image_connections else 'IMU'} topic in {args.bag}")
        image_topic, imu_topic = image_connections[0].topic, imu_connections[0].topic
        image_stamps = read_image_stamps(reader, image_connections)
        print(f"{image_topic}: {len(image_stamps)} images")
        if np.any(np.diff(image_stamps) <= 0):
            checks.add("WARN", "images", "header stamps not increasing in the bag order, MASt3R-Fusion expects it")

        # Reference image and interval [ns], both ends included
        onset = find_gt_motion_onset_ns(reader)
        if onset is not None:
            print(f"GT at rest from {ns_to_seconds_string(onset[0])} s to {ns_to_seconds_string(onset[1])} s")
        if args.time_reference == "motion_onset":
            if onset is None:
                raise ValueError(f"The GT does not move by more than {MOTION_THRESHOLD_M} m")
            search_ns = -np.inf if MOTION_SEARCH_START_SEC is None else round(MOTION_SEARCH_START_SEC * 1e9)
            candidates = image_stamps[image_stamps >= search_ns]
            before = candidates[candidates <= onset[1]]
            # The first image if the GT already moves before it
            reference_ns = int(before.max() if len(before) else candidates.min())
            print(f"Last image before motion (t=0):  {ns_to_seconds_string(reference_ns)} s")
        else:
            reference_ns = int(image_stamps.min())
            print(f"First image of the bag (t=0):    {ns_to_seconds_string(reference_ns)} s")
        t_min_ns = reference_ns + round((args.start or 0.0) * 1e9)
        t_max_ns = np.inf if args.end is None else reference_ns + round(args.end * 1e9)

        # IMU: all stamps (coverage, rate), the measurements of the check windows
        windows = []
        if onset is not None and not args.no_checks:
            rest_window = (max(onset[0], onset[1] - round(REST_WINDOW_SEC * 1e9)), onset[1] - round(REST_END_GUARD_SEC * 1e9))
            rate_window = (onset[1], onset[1] + round(RATE_CHECK_SEC * 1e9))
            windows = [w for w in [rest_window, rate_window] if w[1] > w[0]]
        imu = scan_imu(reader, imu_connections, windows)
        last_imu_ns = int(imu["all_stamps"][-1])
        imu_end_ns = last_imu_ns - round(IMU_END_MARGIN_SEC * 1e9)
        if t_max_ns > imu_end_ns:
            if np.any(image_stamps > imu_end_ns):
                print(f"Interval ends before the last IMU sample ({ns_to_seconds_string(last_imu_ns)} s)")
            t_max_ns = imu_end_ns
        if t_min_ns > t_max_ns:
            raise ValueError("Empty time range, the start is after the end")

        # Image indices for main.py: frames [start_from, end_at) of the topic
        in_interval = np.flatnonzero((image_stamps >= t_min_ns) & (image_stamps <= t_max_ns))
        if len(in_interval) == 0:
            raise ValueError(f"No images of {image_topic} in the selected time range")
        start_from, end_at = int(in_interval[0]), int(in_interval[-1]) + 1
        frame_stamps = image_stamps[start_from:end_at:subsample]

        estimate = None
        if args.estimate is not None:
            estimate, kind = read_estimate(args.estimate, args.keyframes_only)
            est_min_ns = round(estimate[0, 0] * 1e9) - TIME_TOLERANCE_NS
            est_max_ns = round(estimate[-1, 0] * 1e9) + TIME_TOLERANCE_NS
            print(
                f"{args.estimate}: {kind}, {len(estimate)} poses, {estimate[0, 0]:.3f} s to {estimate[-1, 0]:.3f} s"
            )
            t_min_ns, t_max_ns = max(t_min_ns, est_min_ns), min(t_max_ns, est_max_ns)
            if t_min_ns > t_max_ns:
                raise ValueError(f"{args.estimate} is outside the selected time range")
            # 1 us slack for the float seconds of the estimate
            in_range = (estimate[:, 0] >= (t_min_ns - 1000) * 1e-9) & (estimate[:, 0] <= (t_max_ns + 1000) * 1e-9)
            estimate = estimate[in_range]
            if len(estimate) == 0:
                raise ValueError(f"No poses of {args.estimate} in the selected time range")
        print(
            f"Evaluated interval (header times): {ns_to_seconds_string(t_min_ns)} s to "
            f"{ns_to_seconds_string(t_max_ns)} s ({(t_max_ns - t_min_ns) * 1e-9:.1f} s)"
        )

        # GT over the interval and the check windows, VIO over the interval
        margin_ns = round(GT_MARGIN_SEC * 1e9)
        gt_min_ns = min([t_min_ns - margin_ns] + [w[0] - margin_ns for w in windows])
        gt_max_ns = max([t_max_ns + margin_ns] + [w[1] + margin_ns for w in windows])
        all_gt_stamps, all_T_world_base = read_trajectory(reader, GROUND_TRUTH_TOPIC, gt_min_ns, gt_max_ns)
        vio = None
        if VIO_TOPIC is not None and any(c.topic == VIO_TOPIC for c in reader.connections):
            vio = read_trajectory(reader, VIO_TOPIC, t_min_ns, t_max_ns)
        else:
            print(f"[Warning] VIO topic {VIO_TOPIC} not in the bag, no vio folder written")
        camera_info_topic, camera_info = find_camera_info(reader, image_topic)
    finally:
        reader.close()

    # Checks of the data and the config
    if not args.no_checks:
        if imu["frame_id"].lower() == EXPECTED_IMU_FRAME.lower():
            checks.add("PASS", "IMU frame", f"{imu_topic} in '{imu['frame_id']}'")
        else:
            checks.add(
                "FAIL",
                "IMU frame",
                f"{imu_topic} in '{imu['frame_id']}', Tic is the camera in {EXPECTED_IMU_FRAME}: use "
                f"T_{imu['frame_id']}_CAMERA_LEFT, or confirm that the frames are the same",
            )
        if onset is None:
            checks.add("SKIP", "accel at rest / gyro vs GT rate", "the GT does not move")
        else:
            bias = np.zeros(3)
            if len(windows) and windows[0][1] < onset[1]:
                bias = check_accel_at_rest(imu, all_gt_stamps, all_T_world_base, windows[0], checks)
            else:
                checks.add("SKIP", "accel at rest", "no time at rest before the motion onset")
            check_angular_rate(imu, bias, all_gt_stamps, all_T_world_base, windows[-1], checks)
        imu_in = imu["all_stamps"][(imu["all_stamps"] >= t_min_ns) & (imu["all_stamps"] <= t_max_ns)]
        if len(imu_in) > 1:
            max_gap = np.diff(imu_in).max() * 1e-9
            status = "WARN" if max_gap > 0.1 else "PASS"
            checks.add(
                status,
                "IMU rate",
                rate_summary(imu_in, "samples")
                + (" (gaps > 0.1 s: MASt3R-Fusion uses loose IMU noise there)" if max_gap > 0.1 else ""),
            )
        gt_in = all_gt_stamps[(all_gt_stamps >= t_min_ns) & (all_gt_stamps <= t_max_ns)]
        if len(gt_in) > 1:
            period = np.median(np.diff(gt_in)) * 1e-9
            status = "WARN" if period > MAX_GT_PERIOD_SEC else "PASS"
            checks.add(status, "GT rate", f"{1 / period:.1f} Hz (rpg associates within 0.02 s)")
        if camera_info is None:
            checks.add(
                "FAIL",
                "intrinsics",
                f"no camera_info for {image_topic}: add width, height and calibration to calib.yaml",
            )
        else:
            supported = camera_info.distortion_model in ["", "plumb_bob", "rational_polynomial"]
            K = np.array(getattr(camera_info, "k", getattr(camera_info, "K", None))).reshape(3, 3)
            D = np.array(getattr(camera_info, "d", getattr(camera_info, "D", None)))
            checks.add(
                "PASS" if supported else "FAIL",
                "intrinsics",
                f"{camera_info_topic}: {camera_info.width}x{camera_info.height}, "
                f"'{camera_info.distortion_model}', fx {K[0, 0]:.2f} fy {K[1, 1]:.2f} cx {K[0, 2]:.2f} "
                f"cy {K[1, 2]:.2f}, D {np.round(D, 6).tolist()}",
            )
        check_config(camera_info, checks)

    # Calibration for main.py, read back as main.py reads it
    calib_path = args.output_dir / "calib.yaml"
    t, q = T_MAST_IMU_CAMERA_LEFT
    calib_path.write_text(
        "# --calib of main.py, written by scripts/prepare_rpg_eval.py\n"
        + (
            f"# Intrinsics left out: main.py reads them from {camera_info_topic}\n"
            if camera_info is not None
            else "# No camera_info in the bag: add width, height and calibration [fx, fy, cx, cy, dist.]\n"
        )
        + "# Tic: pose of CAMERA_LEFT in MAST_IMU (camera to IMU), from the TF of the recording\n"
        "Tic:\n"
        f"  translation: [{', '.join(repr(float(v)) for v in t)}]\n"
        f"  quaternion_xyzw: [{', '.join(repr(float(v)) for v in q)}]\n"
    )
    Tic = get_Tic(yaml.safe_load(calib_path.read_text()), calib_path)
    assert np.allclose(Tic, make_transform(*T_MAST_IMU_CAMERA_LEFT))

    # GT and VIO as poses of CAMERA_LEFT
    T_imu_cam = make_transform(*T_MAST_IMU_CAMERA_LEFT)
    T_base_cam = make_transform(*T_BASE_MAST_IMU) @ T_imu_cam
    gt_sel = (all_gt_stamps >= t_min_ns - margin_ns) & (all_gt_stamps <= t_max_ns + margin_ns)
    gt_stamps, T_world_base = all_gt_stamps[gt_sel], all_T_world_base[gt_sel]
    T_world_cam = T_world_base @ T_base_cam
    if vio is not None:
        vio_dir = args.output_dir / "vio"
        write_result_folder(vio_dir, gt_stamps, T_world_cam, ALIGN_TYPE)
        write_rpg_trajectory(vio_dir / "stamped_traj_estimate.txt", vio[0], vio[1] @ T_imu_cam)
        print(f"Wrote {vio_dir}")
    if estimate is not None:
        est_dir = args.output_dir / args.name
        write_result_folder(est_dir, gt_stamps, T_world_cam, args.align_type)
        with open(est_dir / "stamped_traj_estimate.txt", "w") as f:
            f.write(HEADER)
            for row in estimate:
                f.write(f"{row[0]:.9f} " + " ".join(f"{v:.9f}" for v in row[1:]) + "\n")
        print(f"Wrote {est_dir} (align_type {args.align_type})")
    else:
        (args.output_dir / "run_info.yaml").write_text(
            f"bag: {args.bag}\nconfig: {args.config}\ntime_reference: {args.time_reference}\n"
            f"reference_stamp: {ns_to_seconds_string(reference_ns)}\n"
            f"start: {'null' if args.start is None else args.start}\n"
            f"end: {'null' if args.end is None else args.end}\n"
            f"interval: [{ns_to_seconds_string(t_min_ns)}, {ns_to_seconds_string(t_max_ns)}]\n"
            f"image_topic: {image_topic}\nimu_topic: {imu_topic}\n"
            f"start_from: {start_from}\nend_at: {end_at}\nsubsample: {subsample}\nframes: {len(frame_stamps)}\n"
        )

    print("\nEstimated frequencies (from the header stamps):")
    print(f"  GT  {GROUND_TRUTH_TOPIC}: {rate_summary(gt_stamps)}")
    in_interval = (gt_stamps >= t_min_ns) & (gt_stamps <= t_max_ns)
    gt_positions = T_world_base[in_interval, :3, 3]
    gt_path = np.linalg.norm(np.diff(gt_positions, axis=0), axis=1).sum() if len(gt_positions) > 1 else 0.0
    print(f"  GT path length in the interval: {gt_path:.2f} m")
    if vio is not None:
        print(f"  VIO {VIO_TOPIC}: {rate_summary(vio[0])}")
    print(f"  Frames of main.py ({image_topic}, subsample {subsample}): {rate_summary(frame_stamps, 'images')}")
    if estimate is not None:
        est_stamps = np.round(estimate[:, 0] * 1e9).astype(np.int64)
        print(f"  {args.name}: {rate_summary(est_stamps)}")

    if not args.no_checks:
        checks.summary()
    if estimate is None:
        print(
            "\nRun MASt3R-Fusion on the interval (from the repository root; data.h5 and graph.pkl "
            "are written to the current folder). Check 'V-I successfully initialized!' and "
            f"'g,s:' (|g| = {GRAVITY}, s > 0) in the log:\n"
            f"  python main.py --dataset {args.bag} --config {args.config} --calib {calib_path} "
            f"--start_from {start_from} --end_at {end_at} --result_path {args.output_dir / 'result.txt'} "
            "--save_h5 --no-viz\n"
            "Then add the estimate:\n"
            f"  python scripts/prepare_rpg_eval.py {args.bag} {args.output_dir} --config {args.config} "
            f"--time_reference {args.time_reference}"
            + (f" --start {args.start}" if args.start is not None else "")
            + (f" --end {args.end}" if args.end is not None else "")
            + f" --estimate {args.output_dir / 'result.txt'}"
        )


if __name__ == "__main__":
    main()
