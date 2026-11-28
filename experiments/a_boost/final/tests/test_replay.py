"""Small hand-checked cases for the Task C replay rules. Run: python tests/test_replay.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from replay import replay_station  # noqa: E402

W = np.array([1.0, 2.0, 10.0])      # weights
C = np.array([0, 0, 1])             # feeder 2 is critical
D = np.full((3, 24), 2.0)           # every feeder wants 2 MW every hour


def run(shed, avail, **kw):
    return replay_station(D, shed, avail, W, C, detail=True)


def test_no_shed_enough_supply():
    r = run(np.zeros((3, 24)), np.full(24, 6.0))
    assert r["total"] == 0


def test_rule2_overload_costs_everyone():
    avail = np.full(24, 6.0); avail[5] = 5.9            # 6 MW needed at hour 5
    r = run(np.zeros((3, 24)), avail)
    assert r["overload"] == 2 * (1 + 2 + 10)            # all three charged, critical too


def test_rule1_shed_cost():
    shed = np.zeros((3, 24)); shed[0, 5] = 1
    avail = np.full(24, 6.0); avail[5] = 4.0
    avail[6] = 6.5                                      # room for the pick-up (2 x 1.12) at hour 6
    r = run(shed, avail)
    assert r["total"] == 2 * 1.0                        # feeder 0 off one hour, no overload
    avail[6] = 6.0                                      # no room: pick-up overloads the station
    assert run(shed, avail)["overload"] == 2 * 13


def test_rule3_pickup_causes_overload():
    shed = np.zeros((3, 24)); shed[0, 5] = shed[0, 6] = 1     # off 2 hours, back at hour 7
    avail = np.full(24, 6.0); avail[5] = avail[6] = 4.0
    # hour 7 draw = 2*1.24 + 2 + 2 = 6.48 > 6 -> overload
    r = run(shed, avail)
    assert abs(r["overload"] - 2 * 13) < 1e-9
    avail[7] = 6.5
    r = run(shed, avail)
    assert r["overload"] == 0


def test_rule4_critical_ignored_and_charged():
    shed = np.zeros((3, 24)); shed[2, 3] = 1
    r = run(shed, np.full(24, 6.0))
    assert r["critical"] == 30 and r["shed"] == 0


def test_rule5_and_6_penalties():
    shed = np.zeros((3, 24)); shed[0, 0:3] = 1          # 3 in a row -> 1 extra
    r = run(shed, np.full(24, 6.0))
    assert r["run"] == 15 and r["daily"] == 0
    shed = np.zeros((3, 24)); shed[0, [0, 1, 4, 5, 8, 9, 12, 13]] = 1    # 8 hours, runs of 2
    r = run(shed, np.full(24, 6.0))
    assert r["daily"] == 2 * 15 and r["run"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all replay tests passed")
