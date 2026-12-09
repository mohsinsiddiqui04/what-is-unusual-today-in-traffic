"""Tests for traffic_anomaly.reid_chains (MERGE_REID_CHAINS): the rules on a tracks table, and the whole option through BOTH readers
(Ouster JSON lines and the 21-Oct lists) with small synthetic files. Default is OFF."""
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from traffic_anomaly import config, feature_matrix as fm, loader, reid_chains as rc


@pytest.fixture(autouse=True, scope="module")
def _no_frame_fix():
    """The synthetic logs here are stamped in the old-frame period of 29 Oct, but their positions are made up and belong to no
    world frame, so the frame fix (on by default; tested in test_frame_fix.py) is switched off for this whole file, also for
    tables that module-wide fixtures build."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "OUSTER_FRAME_FIX", False)
        yield

S = 1_000_000


def tracks_table(rows):
    """Tracks table from (uid, class, t_start_s, t_end_s, x0, y0, x1, y1)."""
    df = pd.DataFrame(rows, columns=["track_uid", "dominant_class", "t0", "t1", "first_x", "first_y", "last_x", "last_y"])
    df["first_ts_us"], df["last_ts_us"] = (df.t0 * S).astype("int64"), (df.t1 * S).astype("int64")
    df["duration_s"] = df.t1 - df.t0
    df["n_observations"] = (df.duration_s * 10).astype(int) + 1
    df["track_id"], df["segment_id"], df["source"], df["in_stray_segment"] = 1, 0, "t", False
    df["is_short"] = df.duration_s < config.SHORT_TRACK_S
    flag, cand = loader._flag_reid(df)
    df["is_possible_reid"], df["reid_candidate_prev_id"] = flag, cand
    return df.drop(columns=["t0", "t1"])


def test_default_is_off():
    assert config.MERGE_REID_CHAINS is False


def test_a_piece_that_continues_within_1_s_and_3_m_joins_its_predecessor():
    tr = tracks_table([("0_1", "VEHICLE", 0, 5, 0, 0, 50, 0), ("0_2", "VEHICLE", 5.3, 10, 52, 0, 100, 0)])        # 0.3 s and 2 m after
    links, info = rc.find_links(tr)
    assert links == {"0_2": "0_1"}
    merged = rc.merge_tracks_table(tr, rc.chain_roots(tr, links))
    assert len(merged) == 1
    r = merged.iloc[0]
    assert r.track_uid == "0_1" and r.duration_s == pytest.approx(10.0) and (r.first_x, r.last_x) == (0, 100) and not r.is_possible_reid and not r.is_short
    assert r.n_observations == tr.n_observations.sum()


def test_too_late_or_too_far_is_no_link():
    assert rc.find_links(tracks_table([("a", "VEHICLE", 0, 5, 0, 0, 50, 0), ("b", "VEHICLE", 6.5, 10, 52, 0, 90, 0)]))[0] == {}   # 1.5 s later
    assert rc.find_links(tracks_table([("a", "VEHICLE", 0, 5, 0, 0, 50, 0), ("b", "VEHICLE", 5.3, 10, 54, 0, 90, 0)]))[0] == {}   # 4 m away


def test_classes_must_match_unless_unknown():
    person_then_car = tracks_table([("a", "PERSON", 0, 5, 0, 0, 5, 0), ("b", "VEHICLE", 5.2, 10, 5.5, 0, 50, 0)])
    links, info = rc.find_links(person_then_car)
    assert links == {} and info["rejected_class_mismatch"] == 1
    unknown_then_car = tracks_table([("a", "UNKNOWN", 0, 5, 0, 0, 5, 0), ("b", "VEHICLE", 5.2, 10, 5.5, 0, 50, 0)])
    links, _ = rc.find_links(unknown_then_car)
    merged = rc.merge_tracks_table(unknown_then_car, rc.chain_roots(unknown_then_car, links))
    assert links == {"b": "a"} and merged.iloc[0].dominant_class == "VEHICLE"                              # UNKNOWN never wins the class


def test_stationary_blips_never_link_in_either_direction():
    # a standing flicker of 0.4 s (moves 0.2 m) right after a real track, and right before one
    tr = tracks_table([("real1", "VEHICLE", 0, 5, 0, 0, 50, 0), ("blip", "VEHICLE", 5.2, 5.6, 50.5, 0, 50.7, 0), ("real2", "VEHICLE", 5.9, 12, 51, 0, 99, 0)])
    links, info = rc.find_links(tr)
    assert info["stationary_blips"] == 1 and "blip" not in links and "blip" not in links.values()
    assert links == {"real2": "real1"}                                                                       # the real pieces still join: 0.9 s and 1 m apart
    merged = rc.merge_tracks_table(tr, rc.chain_roots(tr, links))
    assert set(merged.track_uid) == {"real1", "blip"} and bool(merged.set_index("track_uid").loc["blip", "is_short"])      # the blip stays a separate short track


def test_both_ids_in_the_same_frame_is_no_hand_over():
    tr = tracks_table([("a", "VEHICLE", 0, 5, 0, 0, 50, 0), ("b", "VEHICLE", 5.0, 10, 51, 0, 90, 0)])        # b starts in the very frame in which a ends
    links, info = rc.find_links(tr)
    assert links == {} and info["rejected_same_frame"] == 1


def test_a_predecessor_continues_as_one_road_user_only():
    # two tracks start right after 'a': the closer one gets the link, the other stays alone
    tr = tracks_table([("a", "VEHICLE", 0, 5, 0, 0, 50, 0), ("near", "VEHICLE", 5.2, 10, 50.5, 0, 90, 0), ("far", "VEHICLE", 5.4, 10, 52.5, 1, 90, 1)])
    links, info = rc.find_links(tr)
    assert links == {"near": "a"} and info["rejected_predecessor_taken"] == 1


def test_chain_of_three_and_short_pieces_make_a_long_track():
    tr = tracks_table([("a", "VEHICLE", 0, 0.8, 0, 0, 8, 0), ("b", "VEHICLE", 1.0, 1.8, 9, 0, 17, 0), ("c", "VEHICLE", 2.0, 2.8, 18, 0, 26, 0)])
    assert tr.is_short.all()                                                                                 # each piece alone is "short": excluded by the features
    links, _ = rc.find_links(tr)
    merged = rc.merge_tracks_table(tr, rc.chain_roots(tr, links))
    assert links == {"b": "a", "c": "b"} and len(merged) == 1 and not merged.iloc[0].is_short and merged.iloc[0].duration_s == pytest.approx(2.8)
    pieces = rc.pieces_table(tr, rc.chain_roots(tr, links))
    assert list(pieces.piece_uid) == ["a", "b", "c"] and list(pieces.piece_no) == [1, 2, 3] and set(pieces.chain_uid) == {"a"} and set(pieces.n_pieces) == {3}


# ---- the option through the real readers ----------------------------------------------------------------------------------------------------------
T0_US = 1_793_257_500_000_000          # 2026-10-29 07:05:00 UTC


def car_frames(split_s=40.0, total_s=130.0):
    """A car on y = 0.5 driving along +x at 5 m/s for 130 s; its id changes from 1 to 2 at ``split_s`` (a re-ID: 0.3 s without data, 1 m jump: 2.5 m in all,
    inside the 3 m of the loader's rule, which compares with the LAST position without extrapolating).
    A person walks along y = 20 with ONE id the whole time. Yields (t_s, [(id, class, x, y)])."""
    for k in range(int(total_s * 10)):
        t = k / 10
        objs = [(9, "PERSON", 0.5 + 1.4 * t, 20.0)]
        if t < split_s:
            objs.append((1, "VEHICLE", 5 * t, 0.5))
        elif t >= split_s + 0.3:
            objs.append((2, "VEHICLE", 5 * t + 1.0, 0.5))
        yield t, objs


def write_ouster(path):
    lines = []
    for t, objs in car_frames():
        ts = T0_US + int(t * S)
        os_ = [{"id": i, "classification": c, "classification_confidence": 0.9, "position": {"x": x, "y": y, "z": 0.5}, "velocity": {"x": 5 if c == "VEHICLE" else 1.4, "y": 0, "z": 0},
                "heading": 0.0, "dimensions": {"length": 4.5, "width": 1.8, "height": 1.5}} for i, c, x, y in objs]
        lines.append(json.dumps({"timestamp": ts, "frame_count": len(lines), "objects": os_}, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n")
    return path


def write_agg(path):
    names = {"VEHICLE": "Car", "PERSON": "Pedestrian"}
    frames = []
    for t, objs in car_frames():
        ms = T0_US // 1000 + int(t * 1000)
        frames.append({"frame_timestamp": {"seconds": ms // 1000, "nanosec": (ms % 1000) * 1_000_000}, "objects": [
            {"track_id": i, "class_name": names[c], "score": 1.0, "bounding_box": {"position": {"x": x, "y": y, "z": 0.0}, "yaw": 0.0, "scale": {"x": 4.5, "y": 1.8, "z": 1.5}},
             "velocity": {"x": 5 if c == "VEHICLE" else 1.4, "y": 0.0}} for i, c, x, y in objs]})
    path.write_text(json.dumps({"intersection_id": "k305", "topic": "object_list", "aggregation_minutes": 5, "frames": frames}, separators=(",", ":")))
    return path


@pytest.fixture(scope="module", params=["ouster", "aggregated"])
def source_file(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(request.param)
    return (write_ouster(d / "object_list+occupations.log.2026-10-29_07-10-00.000") if request.param == "ouster" else write_agg(d / "k305_object_list_2026-10-29_08-05_to_08-09.json")), request.param


def build(source_file, tmp_path_factory, merge):
    return fm.build_dataset([source_file[0]], tmp_path_factory.mktemp("t") / "tables", merge_reid_chains=merge)


def test_off_by_default_leaves_the_pieces_separate_and_writes_no_extra_file(source_file, tmp_path_factory):
    out = build(source_file, tmp_path_factory, None)                                                         # None = config default = off
    tr = loader.load_tracks(data_dir=out).set_index("track_uid")
    assert len(tr) == 3 and tr.is_possible_reid.sum() == 1 and not (out / rc.PIECES_FILE).exists()           # car piece 1, car piece 2 (flagged), the person


def test_on_merges_the_car_pieces_in_both_readers(source_file, tmp_path_factory):
    out = build(source_file, tmp_path_factory, True)
    tr = loader.load_tracks(data_dir=out).set_index("track_uid")
    assert len(tr) == 2                                                                                      # the car is ONE track now, the person is unchanged
    car = tr[tr.dominant_class == "VEHICLE"].iloc[0]
    assert car.duration_s == pytest.approx(129.9, abs=0.2) and not car.is_possible_reid and not car.is_short
    obs = loader.load_objects(columns=["ts_us", "track_uid", "pos_x"], data_dir=out)
    mine = obs[obs.track_uid == car.name].sort_values("ts_us")
    assert len(mine) == len(obs) - (obs.track_uid != car.name).sum() and obs.track_uid.nunique() == 2         # every observation of the car now carries the chain's uid
    assert mine.ts_us.is_monotonic_increasing and mine.ts_us.is_unique                                        # no duplicates, in time order
    assert mine.pos_x.diff().dropna().max() < 3.5                                                              # the cut is the biggest step: 0.3 s at 5 m/s + 1 m
    pieces = pq.read_table(out / rc.PIECES_FILE).to_pandas().sort_values(["chain_uid", "piece_no"])
    chain = pieces[pieces.n_pieces == 2]
    assert len(chain) == 2 and list(chain.piece_no) == [1, 2] and chain.first_ts_us.iloc[1] > chain.last_ts_us.iloc[0]      # where the cut was, in time order
    assert loader.load_tracks(data_dir=out).track_uid.is_unique


def test_the_matrix_sees_the_merged_car_only_when_the_option_is_on(source_file, tmp_path_factory):
    """Both pieces are 40 s and 90 s long, so volume does not change here; the check is that the pipeline runs on merged tables and the zone code finds ONE car."""
    from traffic_anomaly import zones, zone_features as zf
    from conftest import make_zoneset
    zs = make_zoneset({2: (20, -2, 400, 3)})                                                                  # the car passes lane 2 once, across the id change
    pose = dict(yaw_deg=0.0, offset_x_m=0.0, offset_y_m=0.0, mirrored=False, provisional=False)
    for merge, expected in ((False, 1), (True, 1)):
        out = build(source_file, tmp_path_factory, merge)
        m, ev, info, excl, det = fm.build_matrix(out, window_minutes=1, zs=zs, pose=pose)
        assert m.loc[~m.is_low_coverage, "volume_total"].sum() == expected


# ---- the note in the summary ------------------------------------------------------------------------------------------------------------------------
def test_summary_says_lower_bounds_when_the_option_is_off_and_merged_when_on(tmp_path):
    src = write_agg(tmp_path / "k305_object_list_2026-10-29_08-05_to_08-09.json")
    for merge, word in ((False, "LOWER BOUNDS"), (True, "MERGED")):
        res = fm.run_files([src], 1, tmp_path / f"out_{merge}", merge_reid_chains=merge)
        summary = json.loads(res["written"]["summary"].read_text())
        assert summary["merge_reid_chains"] is merge and word in summary["notes"]["fragmentation"] and word in res["notes"]["fragmentation"]
    off = json.loads((tmp_path / "out_False").rglob("*_summary.json").__next__().read_text())
    assert "config.MERGE_REID_CHAINS" in off["notes"]["fragmentation"]                                        # tells how to switch it on
