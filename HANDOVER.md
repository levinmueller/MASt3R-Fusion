# Handover: MASt3R-Fusion + lunar DUNE-MASt3R on the real rover data

Goal: run MASt3R-Fusion (V+I, lunar gravity) with the LoRA-refined DUNE-MASt3R model on the
rover bags, and evaluate the trajectory with rpg_trajectory_evaluation against the GT, the
same way as dune_slam (`dune_slam/scripts/prepare_rpg_eval.py`). This file lists what has
been verified from the code and what can only be checked on this machine with the data.
Check each item, and report the numbers rather than just "ok".

## Already verified from the code (no need to redo)

- Gravity is 1.62 m/s² everywhere: `global_opt.py`, `vio_utils.py`, `main_global_optimization.py`.
- Timestamps: images (`RosbagDataset` / `timestamps.txt`), IMU (`rosbag_utils.load_imu` /
  `imu.csv`) and `result.txt` all use header stamps in seconds (float64). `--imu_dt` is added
  to the IMU only.
- `Tic` is the pose of the camera in the IMU frame (`wTc = wTb · Tic`), i.e.
  `T_MAST_IMU_CAMERA_LEFT`. `CAMERA_LEFT` is an OpenCV optical frame. The camera looks
  forward, 30° below horizontal. MAST_IMU is mounted on its side (IMU z = BASE −y), which
  the VINS-style VI init handles.
- Undistortion (`Intrinsics.from_calib`) keeps the camera orientation. The intrinsics are
  rescaled with the same crop/resize as the frames, for 448 px / patch 14 too.
- DUNE integration (commit 4f910bc): `DuneMASt3R` provides everything mast3r_fusion calls
  (`_encode_image`, `_decoder`, `_downstream_head`). Patch size, feature dim (768), input
  size and ImageNet normalization come from `get_model_spec()`. No 512 / 16 / 1024 is left
  in the code path. Retrieval maps the DUNE tokens to MASt3R space with the DUNE projector of
  `model.realm.base_checkpoint`.
- REALM loads `pretrained_head` with `strict=True` (key `model_state_dict`) and
  `dune_checkpoint` with `strict=True` (key `model`). A wrong or unmerged checkpoint fails
  loudly instead of being ignored.

## Fixed transforms (from the recording's TF)

```
T_BASE_MAST_IMU         t = [0.24339151277612778, 0.004104999999999997, 1.3275548974081373]
                        q_xyzw = [-0.34681054294555325, -0.6129418219188458, 0.6172985213992183, -0.350666944154928]
T_MAST_IMU_CAMERA_LEFT  t = [0.004542881608781625, 0.08637154930966295, -0.10116439694352483]   (= Tic)
                        q_xyzw = [-0.4986637537868743, -0.5026015311182185, -0.49345739516285964, 0.5051989318435773]
```

Check them against `/tf_static` of the real bags (`tf2_echo BASE MAST_IMU`,
`tf2_echo MAST_IMU CAMERA_LEFT`). The real rover may differ from the sim.

## 1. Model: plugging in the refined checkpoint

1. Split the merged checkpoint (it must contain `dune_backbone.*`, `mast3r.*` and possibly `norm.*`):
   `python scripts/split_dune_mast3r.py checkpoints/<refined>.pth`
   (needs `checkpoints/dune_vitbase14_448_paper.pth` as the template).
   - It should print "The encoder is identical to ..." because the encoder was frozen. A
     warning there means the retrieval projector no longer matches the encoder.
   - If LoRA was not merged before saving (keys containing `lora_` / `base_layer`), the split
     works but REALM's strict load fails. Merge first (`merge_and_unload()`), then split again.
   - The same split was already done for dune_slam
     (`refined_test_chkpt_mast3r-slam_{encoder,head}.pth`). Reuse those files if they come
     from the same checkpoint.
2. In the run config, set `model.realm.dune_checkpoint` and `model.realm.pretrained_head` to
   the split files. `model.realm.head` must match the "MASt3R model" string the script prints.
3. Set `model.img_size` to the resolution the model was refined at (448 or 504, a multiple
   of 14), and `model.square: True` for the 1024×1024 navcam. With `square: False` (the
   default in `config/model_dune.yaml`), square images are center-cropped to 4:3 (448×336),
   which drops 25% of the vertical field of view. dune_slam uses `square: True`.
4. In the log, check "Head loaded from: <your head file>" and
   "RGB encoder loaded from: <your encoder file>".

## 2. Config

Do not use `config/dune_rosbag.yaml` as is: it inherits `config/base_euroc.yaml`, i.e. the
EuRoC ADIS16448 IMU noise. Write a config such as:

```yaml
inherit: ["<rover base config>", "config/model_dune.yaml", "config/rosbag.yaml"]
model: {img_size: ..., square: True, realm: {dune_checkpoint: ..., pretrained_head: ...}}
dataset: {subsample: 1, image_topic: "/navcam/left/synced/image_raw", imu_topic: "/vn100/vectornav/imu"}
```

The rover base config is `transformer_encoder_visual_odometry/config/mast3r_fusion_base_rover.yaml`
(VN-100 noise, `subsample: 1`). Its `imu_format: euroc` is overridden by `rosbag.yaml`.
Replace the noise values if the real IMU differs from the simulated VN-100.

For `--calib`, use the `<out>/calib.yaml` that `scripts/prepare_rpg_eval.py` writes: `Tic` in
the quaternion form above, without `calibration`, so `main.py` reads the intrinsics from
`/navcam/left/synced/camera_info`. Its `distortion_model` must be `plumb_bob`,
`rational_polynomial` or empty; the script checks this.

Pass the same `--config` to `main.py`, `main_loop.py` and `main_global_optimization.py`.
The h5 features are 768-dim DUNE tokens.

`config/dune_euroc.yaml` is broken: it inherits `rosbag.yaml`, so `imu_format: rosbag` makes
it read the EuRoC CSV as a bag. Use `dune_tiny_euroc.yaml`, or drop `rosbag.yaml` from it.

## 3. Data checks (the code cannot show these: do them on the bag)

`scripts/prepare_rpg_eval.py` (section 4) runs checks 1–5 automatically and prints a
PASS / WARN / FAIL summary. Run it first, and report its summary. Do not run MASt3R-Fusion
until every FAIL is resolved.

1. **IMU frame.** `header.frame_id` of `/vn100/vectornav/imu` must be `MAST_IMU`. If it is
   another frame (e.g. `vectornav`, an NED body frame), Tic is wrong and VI init still "succeeds".
2. **Accelerometer at rest.** In the stationary part before the rover first moves, the mean
   accel must equal `R_world_imu^T · [0, 0, +1.62]`, with
   `R_world_imu = R_world_base(GT) · R_BASE_MAST_IMU`. On level ground that is about
   **(−1.39, −0.83, 0.01) m/s²**. This checks at once the IMU frame, specific-force sign,
   lunar magnitude (not 9.81, not gravity-removed), and that the GT world is z-up (needed for
   rpg `posyaw`). Also report the mean gyro at rest (bias) and the IMU rate and maximum gap
   (gaps > 0.1 s make MASt3R-Fusion switch to loose IMU noise).
3. **Time sync.** Cross-correlate |gyro| with the GT angular rate (`/darts_hifi/odom`) to
   estimate the IMU–GT offset. It should be about 0. A camera offset cannot be measured
   this way: confirm that the "synced" image stamps are capture times on the IMU clock.
4. **GT rate.** rpg associates within 0.02 s, so the GT needs ≳ 50 Hz.
5. **Image/IMU coverage.** The IMU must extend past the last image (`IMUPool.get_records`
   raises an IndexError otherwise). With the whole bag this holds unless the IMU stops early.

## 4. Running and evaluating: `scripts/prepare_rpg_eval.py`

Run it from the repository root, with the same `--config` as `main.py` (the image and IMU
topics come from it):

```bash
# 1. Interval, calib.yaml (Tic), GT + VIO rpg folders, checks. Prints the main.py command
python scripts/prepare_rpg_eval.py <bag> <out> --config config/<run>.yaml --time_reference motion_onset --end 300
# 2. The printed command: main.py --dataset <bag> --calib <out>/calib.yaml --start_from i0 --end_at i1 ...
# 3. Add the estimate (result.txt, or the main_global_optimization.py result)
python scripts/prepare_rpg_eval.py <bag> <out> --config config/<run>.yaml --time_reference motion_onset --end 300 \
    --estimate <out>/result.txt
# 4. rpg: python scripts/analyze_trajectory_single.py <out>/mast3r_fusion   (and <out>/vio)
```

- **What the script does.**
  - `motion_onset` starts at the last image before the GT moves > 0.1 m. VI init happens at
    the 7th keyframe no matter how much excitation there is, so a long stationary start hurts.
  - The interval ends before the last IMU sample.
  - `--start_from` / `--end_at` are indices of the image topic, the same way `RosbagDataset`
    numbers them. The script passes an explicit `--end_at`, because the default −1 drops the
    last image.
- **The VI init.** In the `main.py` log, check `V-I successfully initialized!` and `g,s:`
  (|g| ≈ 1.62, s > 0). `enable_ms` is set even when the init fails.
- **The `--estimate` conversion.** The script follows `evaluation/evaluate_euroc.py`:
  - it drops the `result.txt` rows before the 7th keyframe (pre-VI-init, not metric);
  - it keeps the last row per timestamp and normalizes the quaternions;
  - the alignment is `posyaw`.
  After frame 100, the non-keyframe rows are IMU predictions from the last keyframe.
  `--keyframes_only` evaluates only the keyframes, for comparison.
- **The interval follows the estimate.** With `--estimate`, the interval (VIO included) is cut
  to the time span of the estimate. The `vio/` folder is rewritten on each run, so run rpg on
  `vio/` after the pass whose time span you want for the comparison.
- **If the gyro check reports an IMU–GT time offset** and the images are on the GT clock, pass
  the `--imu_dt` it prints to `main.py` (`main_global_optimization.py` too). If the images are
  on the IMU clock instead, leave it at 0 and note the offset.
- **Things the script cannot see:**
  - the transforms themselves: compare `T_BASE_MAST_IMU` / `T_MAST_IMU_CAMERA_LEFT` at the top
    of the script with `/tf_static` of the real bags;
  - the image exposure time relative to the IMU;
  - whether the model resolution (`model.img_size`) matches the one the checkpoint was refined at.
- **Tested so far** only on a synthetic ROS2 bag, with an IMU in MAST_IMU, lunar gravity, a
  30 ms IMU offset and a fake `result.txt`. It recovered the expected accel, the +30 ms
  offset, the motion-onset image and the pre-init cut, and rpg gave ~0 error. It has not run
  on a real bag yet, nor together with `main.py` (no GPU on the machine it was written on).
