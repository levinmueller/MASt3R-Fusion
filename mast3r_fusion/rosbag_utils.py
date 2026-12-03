"""ROS1 (.bag) / ROS2 (.db3, .mcap or bag folder) bags, read with rosbags (no ROS
installation needed): pip install rosbags"""
import pathlib

import numpy as np
from natsort import natsorted

IMAGE_TYPES = ["sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"]
IMU_TYPES = ["sensor_msgs/msg/Imu"]


def is_rosbag(path):
    path = str(path).rstrip("/")
    return (
        path.split(".")[-1] in ["bag", "db3", "mcap"]
        or (pathlib.Path(path) / "metadata.yaml").is_file()
    )


def open_bag(path):
    try:
        from rosbags.highlevel import AnyReader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as e:
        raise ImportError("Reading ROS bags needs rosbags: pip install rosbags") from e

    bag = pathlib.Path(str(path).rstrip("/"))
    # ROS2 storage files are read from the bag folder (with the metadata.yaml
    # and possibly other split files) if there is one, otherwise on their own
    if bag.suffix in [".db3", ".mcap"] and (bag.parent / "metadata.yaml").is_file():
        bag = bag.parent
    reader = AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE))
    reader.open()
    return reader


def find_connections(reader, msgtypes, topic=None, avoid=()):
    """Connections of the given topic, or of the first topic (natural order) with
    one of the message types, preferring the ones without the avoid substrings"""
    connections = [c for c in reader.connections if c.msgtype in msgtypes]
    if topic is not None:
        connections = [c for c in connections if c.topic == topic]
        if not connections:
            raise ValueError(f"Topic {topic} ({', '.join(msgtypes)}) not found in the bag")
        return connections
    topics = natsorted({c.topic for c in connections})
    topics = [t for t in topics if not any(a in t for a in avoid)] or topics
    if len(topics) > 1:
        print(f"[Warning] Several topics {topics}, using {topics[0]}")
    return [c for c in connections if c.topic == topics[0]] if topics else []


def header_stamp(raw, t_bag):
    """Header stamp [s] of a serialized message that starts with a std_msgs/Header"""
    # (sec, nsec), after the seq (ROS1) / encapsulation (CDR)
    sec, nsec = np.frombuffer(raw, "<u4", 2, 4)
    # Fall back to the recording time for unstamped messages
    return float(sec) + nsec * 1e-9 if sec > 0 else t_bag * 1e-9


def load_imu(path, topic=None):
    """IMU measurements of a bag as Nx7 [t (s), gyro (rad/s), accel (m/s^2)], with
    the header stamps (the clock of the image timestamps of RosbagDataset)"""
    reader = open_bag(path)
    connections = find_connections(reader, IMU_TYPES, topic)
    if not connections:
        raise ValueError(f"No sensor_msgs/Imu topic found in {path}")
    data = []
    for connection, t_bag, raw in reader.messages(connections=connections):
        msg = reader.deserialize(raw, connection.msgtype)
        w, a = msg.angular_velocity, msg.linear_acceleration
        data.append([header_stamp(raw, t_bag), w.x, w.y, w.z, a.x, a.y, a.z])
    reader.close()
    data = np.array(data, dtype=np.float64)
    data = data[np.argsort(data[:, 0], kind="stable")]
    # The IMU pool needs strictly increasing times
    keep = np.concatenate([[True], np.diff(data[:, 0]) > 0])
    if not keep.all():
        print(f"[Warning] Dropped {(~keep).sum()} IMU messages with repeated stamps")
    data = data[keep]
    print(
        f"IMU: {len(data)} messages from {connections[0].topic}, "
        f"{data[0, 0]:.3f} - {data[-1, 0]:.3f} s"
    )
    return data
