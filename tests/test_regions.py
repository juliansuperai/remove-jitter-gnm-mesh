"""Region independence, motion protection and units. No model or video needed."""
import unittest

import numpy as np

import Remove_Jitter_GNM as j


def sequence():
    raw = np.zeros((32, j.N, 3), dtype=np.float64)
    for ids, x in zip(j.EYES, (-31, 31)):
        raw[:, ids, 0] = x
    for top, bottom in j.LIDS:
        raw[:, top, 1] = 4
        raw[:, bottom, 1] = -4
    raw[:, j.LIPS, 1] = -67
    # One cluster in the center of each zone, including both sides.
    points = [(0, 45), (-32, 15), (32, 15), (-32, 0), (32, 0),
              (0, -30), (0, -113), (-46, -52), (46, -52)]
    clusters = np.arange(90).reshape(-1, 10)
    for ids, point in zip(clusters, points):
        raw[:, ids, :2] = point
        raw[16, ids, 2] = .6
    raw[:, 90:657, 2] = -100
    xy = np.zeros((len(raw), 729, 2))
    xy[:, -1, 0] = 100
    track = dict(landmarks=xy, landmark_indices=np.r_[0:657, j.LIPS[:72]],
                 sigma=np.full(xy.shape[:2], .3))
    return raw, track, clusters


class RegionTests(unittest.TestCase):
    def test_local_noise_with_reliable_lips(self):
        raw, track, clusters = sequence()
        classic = j.stabilize(raw, local=True)
        for n, ids in enumerate(clusters):
            with self.subTest(region=n):
                track["sigma"][:, ids] = 3
                auto = j.stabilize(raw, local=True, tracking=track)
                track["sigma"][:, ids] = .3
                self.assertLess(auto[16, ids[0], 2], classic[16, ids[0], 2])
                others = np.delete(clusters, n, axis=0).ravel()
                np.testing.assert_array_equal(auto[:, others], classic[:, others])

    def test_lip_noise_does_not_spread(self):
        raw, track, clusters = sequence()
        raw[16, j.LIPS, 2] = 4
        track["sigma"][:, -72:] = 3
        classic = j.stabilize(raw, local=True)
        auto = j.stabilize(raw, local=True, tracking=track)
        np.testing.assert_array_equal(auto[:, clusters], classic[:, clusters])
        self.assertLess(auto[16, j.LIPS[0], 2], classic[16, j.LIPS[0], 2])

    def test_blink_and_gaze_jump(self):
        raw, track, _ = sequence()
        track["sigma"][:] = 3
        top, _ = j.LIDS[0]
        raw[12, top, 1] = -4
        raw[20:, j.EYES[1], 0] += 3
        classic = j.stabilize(raw, local=True)
        auto = j.stabilize(raw, local=True, tracking=track)
        np.testing.assert_array_equal(auto[11:14, top], classic[11:14, top])
        np.testing.assert_array_equal(auto[18:22, j.EYES[1]], classic[18:22, j.EYES[1]])

    def test_masks_and_scaling(self):
        raw, track, _ = sequence()
        _, regions = j.face_regions(raw[0], 1)
        total = sum(m for _, m, _, _ in regions)
        self.assertTrue(np.all((0 <= total) & (total <= 1.000001)))
        np.testing.assert_array_equal(total[j.SKULL], 0)
        track["sigma"][:] = 1.4
        expected = j.stabilize(raw, local=True, tracking=track)
        track["landmarks"] *= 2
        track["sigma"] *= 2
        got = j.stabilize(raw / 1000, local=True, tracking=track)
        np.testing.assert_allclose(got * 1000, expected, atol=1e-8)
