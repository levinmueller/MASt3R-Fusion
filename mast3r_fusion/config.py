import re
import yaml

config = {}


def load_config(path="config/base.yaml", is_parent=False):
    # from https://stackoverflow.com/questions/30458977/yaml-loads-5e-6-as-string-and-not-a-number
    loader = yaml.SafeLoader
    loader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            """^(?:
                [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                |\\.[0-9_]+(?:[eE][-+][0-9]+)?
                |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
                |[-+]?\\.(?:inf|Inf|INF)
                |\\.(?:nan|NaN|NAN))$""",
            re.X,
        ),
        list("-+0123456789."),
    )

    with open(path, "r") as f:
        cfg = yaml.load(f, Loader=loader)
    inherit = cfg.get("inherit")
    # One parent or a list of them, the later ones override the earlier ones
    cfg_parent = dict()
    if inherit is not None:
        for parent in [inherit] if isinstance(inherit, str) else inherit:
            cfg_parent = merge_config(cfg_parent, load_config(parent, is_parent=True))
    cfg = merge_config(cfg_parent, cfg)
    if is_parent:
        return cfg

    # update the global config only once at the child node
    set_global_config(cfg)


def merge_config(dict1, dict2):
    for k, v in dict2.items():
        if k not in dict1:
            dict1[k] = dict()
        if isinstance(v, dict):
            merge_config(dict1[k], v)
        else:
            dict1[k] = v
    return dict1


def set_global_config(cfg):
    global config
    config.update(cfg)
    return config


def get_Tic(calib, path=""):
    """Camera to IMU transform (4x4) of a calibration file: Tic is either the 4x4
    matrix or a translation with a quaternion (rotation of the camera frame in the
    IMU frame), as quaternion_xyzw or quaternion_wxyz"""
    import numpy as np
    from scipy.spatial.transform import Rotation

    Tic = calib.get("Tic")
    if Tic is None:
        raise ValueError(f"Set Tic (camera to IMU transform) in {path}")
    if not isinstance(Tic, dict):
        Tic = np.array(Tic, dtype=np.float64)
        if Tic.shape != (4, 4):
            raise ValueError(f"Tic in {path} has to be a 4x4 matrix, got {Tic.shape}")
        return Tic
    unknown = set(Tic) - {"translation", "quaternion_xyzw", "quaternion_wxyz"}
    if unknown or "translation" not in Tic or ("quaternion_xyzw" in Tic) == ("quaternion_wxyz" in Tic):
        raise ValueError(
            f"Tic in {path} needs translation: [x, y, z] and one of "
            "quaternion_xyzw: [qx, qy, qz, qw], quaternion_wxyz: [qw, qx, qy, qz]"
        )
    t = np.array(Tic["translation"], dtype=np.float64)
    if "quaternion_xyzw" in Tic:
        q = np.array(Tic["quaternion_xyzw"], dtype=np.float64)
    else:
        q = np.roll(np.array(Tic["quaternion_wxyz"], dtype=np.float64), -1)
    if t.shape != (3,) or q.shape != (4,):
        raise ValueError(f"Tic in {path}: translation has 3 values, the quaternion 4")
    if abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError(f"Tic in {path}: the quaternion is not normalized (norm {np.linalg.norm(q):.4f})")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q).as_matrix()  # scipy: x, y, z, w
    T[:3, 3] = t
    return T
