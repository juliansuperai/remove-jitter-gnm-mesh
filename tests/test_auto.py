"""Synthetic checks for the standalone script: python -m unittest discover -s tests"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import Remove_Jitter_GNM as jitter


def sample(count=16):
    rest = np.zeros((jitter.N, 3), dtype=np.float32)
    for ids, x in zip(jitter.EYES, (-31, 31)):
        rest[ids, 0] = x
    for upper, lower in jitter.LIDS:
        rest[upper, 1] = 4
        rest[lower, 1] = -4
    rest[jitter.LIPS, 1] = -65
    frames = np.repeat(rest[None], count, axis=0)
    frames[count // 2, jitter.LIPS, 1] += 8
    frames[2, jitter.LIDS[0][0], 1] = -4
    xy = np.zeros((count, 729, 2), dtype=np.float32)
    xy[:, -1, 0] = 100
    ids = np.r_[jitter.LIPS[:72], np.arange(657)]
    return frames, dict(landmarks=xy, sigma=np.full(xy.shape[:2], 2.0), landmark_indices=ids)


class AutoTests(unittest.TestCase):
    def test_isolated_landmark_does_not_change_smoothing(self):
        raw, track = sample()
        x = track["landmarks"][:, :, 0]
        x[:] = np.linspace(0, 100, x.shape[1])
        expected = jitter.stabilize(raw, local=True, tracking=track)
        x[:8, 300] = -10000
        x[8:, 300] = 10000
        np.testing.assert_array_equal(jitter.stabilize(raw, local=True, tracking=track), expected)
        np.testing.assert_array_equal(jitter.face_width(x), 100)

    def test_tracking_rate(self):
        raw, track = sample()
        track["fps"] = 60
        with self.assertRaisesRegex(ValueError, "Tracking FPS"):
            jitter.stabilize(raw, 24, tracking=track)
        np.testing.assert_array_equal(jitter.stabilize(raw, tracking=track, local=True),
                                      jitter.stabilize(raw, 60, tracking=track, local=True))
        self.assertEqual(jitter.frame_rate(24000 / 1001, np.float32(23.976)), 24000 / 1001)
        with self.assertRaises(ValueError):
            jitter.frame_rate(24, 24000 / 1001)

    def test_cli_tracking_rate_mismatch(self):
        raw, track = sample()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            np.savez(d / "mesh.npz", vertices=raw, fps=24)
            np.savez(d / "track.npz", **track, fps=60)
            cmd = [sys.executable, jitter.__file__, "mesh.npz", "--local", "--tracking", "track.npz"]
            result = subprocess.run(cmd, cwd=tmp, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Tracking FPS (60) does not match mesh FPS (24)", result.stderr)
            self.assertFalse((d / "mesh_stabilized.npz").exists())

    def test_cli_tracking_rate_fallback(self):
        raw, track = sample()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            np.savez(d / "mesh.npz", vertices=raw)
            np.savez(d / "track.npz", **track, fps=60)
            cmd = [sys.executable, jitter.__file__, "mesh.npz", "--local", "--tracking", "track.npz"]
            subprocess.run(cmd, cwd=tmp, check=True, capture_output=True)
            with np.load(d / "mesh_stabilized.npz") as result:
                self.assertEqual(result["fps"], 60)
                np.testing.assert_array_equal(result["vertices"],
                                              jitter.stabilize(raw, 60, local=True, tracking=track))

    def test_reliable_track_and_classic(self):
        raw, track = sample()
        original = jitter.stabilize(raw, local=True)
        classic = jitter.stabilize(raw, local=True, tracking=track, mode="classic")
        np.testing.assert_array_equal(classic, original)
        track["sigma"][:, :72] = .5
        np.testing.assert_array_equal(jitter.stabilize(raw, local=True, tracking=track), original)

    def test_lip_spike_and_blink(self):
        raw, track = sample()
        before = raw.copy()
        auto = jitter.stabilize(raw, local=True, tracking=track)
        classic = jitter.stabilize(raw, local=True)
        self.assertLess(auto[8, jitter.LIPS[0], 1], classic[8, jitter.LIPS[0], 1])
        for ids in (*jitter.EYES, jitter.SKULL, *jitter.LIDS[0], *jitter.LIDS[1]):
            np.testing.assert_array_equal(auto[:, ids], classic[:, ids])
        np.testing.assert_array_equal(raw, before)

    def test_neutral_and_scale(self):
        raw, track = sample()
        seq = np.concatenate([raw[:1], raw])
        kwargs = dict(local=True, neutral_first=True, tracking=track)
        result = jitter.stabilize(seq, **kwargs)
        np.testing.assert_array_equal(seq[0], result[0])
        track["landmarks"] *= 3
        track["sigma"] *= 3
        np.testing.assert_array_equal(result, jitter.stabilize(seq, **kwargs))
        np.testing.assert_array_equal(seq, jitter.stabilize(seq, strength=0, **kwargs))

    def test_no_block_boundary_artifact(self):
        raw, track = sample(256)
        got = jitter.stabilize(raw, tracking=track, local=True)
        y = got[:, jitter.LIPS[0], 1]
        np.testing.assert_allclose(y[125:128], y[131:128:-1], atol=1e-5)

    def test_invalid_tracking(self):
        raw, track = sample()
        for bad in (dict(sigma=track["sigma"][:-1]), dict(sigma=-track["sigma"]),
                    dict(landmarks=track["landmarks"] * np.nan),
                    dict(landmarks=track["landmarks"] * 0),
                    dict(landmark_indices=np.zeros(729, dtype=int))):
            with self.assertRaises(ValueError):
                jitter.stabilize(raw, local=True, tracking={**track, **bad})

    def test_cli_embedded_and_sidecar(self):
        raw, track = sample()
        script = Path(jitter.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            np.savez(dest / "in.npz", vertices=raw, **track)
            np.save(dest / "raw.npy", raw)
            np.savez(dest / "tracking.npz", xy=track["landmarks"],
                     sigma=track["sigma"][..., None], landmark_indices=track["landmark_indices"])
            for args in (["in.npz"], ["raw.npy", "--tracking", "tracking.npz"]):
                subprocess.run([sys.executable, str(script), "--local", *args],
                               cwd=tmp, capture_output=True, check=True)
            with np.load(dest / "in_stabilized.npz") as archive:
                expected = jitter.stabilize(raw, local=True, tracking=track)
                np.testing.assert_array_equal(archive["vertices"], expected)
                np.testing.assert_array_equal(np.load(dest / "raw_stabilized.npy"), expected)


if __name__ == "__main__":
    unittest.main()
