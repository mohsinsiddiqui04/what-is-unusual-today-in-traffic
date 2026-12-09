"""Tests of the point-cloud model (traffic_anomaly.pointcloud) on synthetic data only."""
import struct

import numpy as np
import pytest

from traffic_anomaly import pointcloud as pc


def lidar_payload(frame_id=7, first_column=32, range_units=1000, status=1):
    """One synthetic RNG15_RFL8_NIR8 payload: 16 columns, every pixel with the same range (bit 15 set on purpose)."""
    head = bytearray(32)
    struct.pack_into("<H", head, 2, frame_id)
    body = b"".join(struct.pack("<QHH", 0, first_column + c, status) + struct.pack("<HBB", range_units | 0x8000, 9, 9) * 128
                    for c in range(16))
    return bytes(head) + body + bytes(32)


def test_packet_parsing_masks_the_flag_bit_and_drops_invalid_columns():
    fid, columns, ranges = pc.parse_lidar_payload(lidar_payload())
    assert fid == 7 and list(columns) == list(range(32, 48)) and ranges.shape == (16, 128) and (ranges == 1000).all()
    assert len(pc.parse_lidar_payload(lidar_payload(status=0))[1]) == 0
    with pytest.raises(ValueError):
        pc.parse_lidar_payload(b"short")


def udp_record(t, port, payload):
    """One classic-pcap record: Ethernet + IPv4 + UDP + payload."""
    udp = struct.pack(">HHHH", 1, port, 8 + len(payload), 0) + payload
    ip = bytearray(20)
    ip[0], ip[9] = 0x45, 17
    frame = bytes(12) + b"\x08\x00" + bytes(ip) + udp
    return struct.pack("<IIII", int(t), int(round((t % 1) * 1e6)), len(frame), len(frame)) + frame


def test_read_ranges_leaves_out_partial_frames_and_other_ports(tmp_path):
    path = tmp_path / "x.pcap"
    records = [udp_record(100.0 + 0.1 * k, 9000, lidar_payload(frame_id=k, range_units=100 + k)) for k in range(6)]
    records.insert(2, udp_record(100.15, 9500, b"other"))
    path.write_bytes(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1) + b"".join(records))
    before = path.read_bytes()
    ranges, times = pc.read_ranges(path, duration_s=10)
    assert ranges.shape == (4, pc.H, pc.W) and times[0] == pytest.approx(100.1)          # first and last frame dropped
    assert ranges[0, 0, 32] == 101 and ranges[0, 0, 0] == 0
    assert path.read_bytes() == before                                                  # read only


def flat_meta():
    """Metadata with all beams level and no offsets: easy to compute by hand."""
    identity = np.eye(4).ravel().tolist()
    return {"beam_intrinsics": {"beam_altitude_angles": [0.0] * 128, "beam_azimuth_angles": [0.0] * 128,
                                "beam_to_lidar_transform": identity},
            "lidar_intrinsics": {"lidar_to_sensor_transform": identity}}


def test_lut_geometry_and_extrinsic():
    p = pc.Lut(flat_meta()).points(np.full((pc.H, pc.W), 10.0, np.float32))
    assert p[0, 0] == pytest.approx([10, 0, 0], abs=1e-4)
    assert p[0, pc.W // 4] == pytest.approx([0, -10, 0], abs=1e-4)                     # the encoder turns clockwise
    quarter = dict(p_x=1.0, p_y=2.0, p_z=3.0, q_w=np.cos(np.pi / 4), q_x=0.0, q_y=0.0, q_z=np.sin(np.pi / 4))
    lut = pc.Lut(flat_meta(), pc.transform_matrix(quarter))
    assert lut.points(np.full((pc.H, pc.W), 10.0, np.float32))[0, 0] == pytest.approx([1, 12, 3], abs=1e-4)
    assert lut.sensor_position == pytest.approx([1, 2, 3])


def test_static_background_ignores_a_passing_object_and_unstable_pixels():
    frames = np.full((20, pc.H, pc.W), 2500, np.uint16)                                 # 20 m everywhere
    frames[:6, 10, 100] = 625                                                           # something passes at 5 m
    frames[:, 11, 100] = np.arange(20) * 100 + 500                                      # leaves in the wind: never stable
    frames[:18, 12, 100] = 0                                                            # return in 2 of 20 frames only
    bg = pc.static_background(frames)
    assert bg[10, 100] == pytest.approx(20.0) and bg[11, 100] == 0 and bg[12, 100] == 0 and bg[0, 0] == pytest.approx(20.0)


def test_static_background_skips_removed_returns():
    frames = np.full((10, pc.H, pc.W), 2500, np.uint16)
    frames[:8, 5, 5] = 625                                                              # a car standing 8 of 10 frames
    removed = np.zeros(frames.shape, bool)
    assert pc.static_background(frames, removed)[5, 5] == pytest.approx(5.0)            # untracked: it looks static
    removed[:8, 5, 5] = True                                                            # tracked: cut out first
    assert pc.static_background(frames, removed, min_share=0.2)[5, 5] == pytest.approx(20.0)


def test_in_boxes_follows_the_heading():
    box = np.array([[0.0, 0.0, 1.0, 90.0, 4.0, 2.0, 2.0, 5.0]])                        # 4 m long, pointing along +y
    points = np.array([[0.0, 1.8, 1.0], [1.8, 0.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.1]])
    assert list(pc.in_boxes(points, box, 0.0)) == [True, False, False, True]
    assert list(pc.in_boxes(points, box, 0.0, min_above_bottom=0.3)) == [True, False, False, False]


def test_plane_and_local_ground():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-20, 20, (4000, 2))
    z = 0.02 * xy[:, 0] + 0.5 + rng.normal(0, 0.01, 4000)
    z[:800] += rng.uniform(1, 4, 800)                                                   # things standing on the road
    coef, inliers = pc.fit_plane(np.c_[xy, z])
    assert coef == pytest.approx([0.02, 0.0, 0.5], abs=0.005) and not inliers[:800].any()
    ground = pc.local_ground(np.c_[xy, z], coef)
    assert float(ground(np.array([5.0]), np.array([5.0]))[0]) == pytest.approx(0.6, abs=0.04)


def scan_line(height):
    """A straight line of points every 8 cm with the given height as a function of x."""
    x = np.arange(0, 6, 0.08)
    return np.c_[x, np.zeros_like(x), height(x)]


def test_curb_step_found_but_not_slope_or_wall():
    found = lambda f: pc._steps_along(scan_line(f), np.ones(75, bool))[0]
    steps = found(lambda x: np.where(x > 3.0, 0.12, 0.0))
    assert len(steps) == 1 and steps[0][0] == pytest.approx(3.0, abs=0.1)
    assert not found(lambda x: 0.05 * x)                                                # a 5 % slope is not a step
    assert not found(lambda x: np.where(x > 3.0, 0.60, 0.0))                            # too high for a curb
    assert not found(lambda x: np.where(x > 3.0, 0.02, 0.0))                            # too low


def test_line_clusters_drop_single_noise_edges():
    line = np.c_[np.linspace(0, 5, 30), np.zeros(30), np.zeros(30)]
    speck = np.array([[20.0, 20.0, 0.0]] * 8)
    kept = pc.line_clusters(np.r_[line, speck])
    assert len(kept) == 1 and len(kept[0]) == 30


def test_pole_and_wall_found_and_tree_crown_is_no_wall():
    rng = np.random.default_rng(2)
    pole_h = np.linspace(0.5, 4.0, 60)
    pole = np.c_[rng.normal(0, 0.03, 60), rng.normal(0, 0.03, 60), pole_h]
    wx, wz = np.meshgrid(np.arange(10, 20, 0.2), np.arange(0.5, 5, 0.3))
    wall = np.c_[wx.ravel(), np.full(wx.size, 10.0) + rng.normal(0, 0.03, wx.size), wz.ravel()]
    crown = np.c_[rng.uniform(-30, -20, 3000), rng.uniform(-30, -20, 3000), rng.uniform(2, 6, 3000)]
    pts = np.r_[pole, wall, crown]
    poles, walls = pc.vertical_structures(pts, pts[:, 2])
    assert len(poles) == 1 and abs(poles[0]["x"]) < 0.2 and poles[0]["height_m"] == pytest.approx(4.0, abs=0.1)
    assert len(walls) == 1 and walls[0]["length_m"] == pytest.approx(9.8, abs=0.5) and walls[0]["y0"] == pytest.approx(10, abs=0.1)
