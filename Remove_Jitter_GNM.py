#!/usr/bin/env python3
"""Remove Jitter GNM Mesh — offline temporal smoothing for GNM Head sequences."""
import argparse
import os
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

# Zero-based landmarks for the original 17,821-vertex Head order (v3, v4, OpenXR Head v4).
N = 17821
LIDS = ((slice(12245, 12250), slice(12231, 12236)),
        (slice(6116, 6122), slice(6103, 6108)))  # subject's right, left
LEFT_PUPIL = np.r_[12664:12710:9, 12665:12711:9, 12668:12714:9,
                   12761:12777:3, 12826:12851]
PUPILS = (np.sort(LEFT_PUPIL) + 385, np.sort(LEFT_PUPIL))
EYES = (np.r_[12851:13236, 17435:17821], np.r_[12466:12851, 17049:17435])
LIPS = np.r_[4564:4700, 5155:5159, 10692:10828, 11283:11287,
             12270:12273, 12275:12277, 12280:12283, 12284:12286]
ORAL = np.r_[LIPS, 5668:5864, 11796:11992, 12264:12266, 12277:12279,
             12344, 12347:12351, 12375:12380, 13236:17049]
SKULL = [9874, 3746, 12355, 7780, 1652, 8836, 2708, 12455, 7754, 1626, 12464]


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def smooth(x, sigma, rate):
    return gaussian_filter1d(x, sigma * rate, axis=0, mode="reflect")


def polar(m):
    """Closest proper rotation, including for batched 3x3 matrices."""
    u, _, vt = np.linalg.svd(m)
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def head_motion(frames, rate, mm):
    """Fit each skull to frame zero. Filter rotation and travel separately."""
    anchors = frames[:, SKULL].astype(np.float64)
    center = anchors.mean(axis=1, keepdims=True)
    anchors -= center
    rot = polar(anchors.transpose(0, 2, 1) @ anchors[0])
    # Use a fixed face basis, even for a clip starting in three-quarter view.
    right, left = (frames[0, ids].mean(0) for ids in EYES)
    x = left - right
    y = frames[0, 12355] - (left + right) / 2
    z = np.cross(x, y)
    if np.linalg.norm(z) * mm**2 < 1:
        raise ValueError("Invalid head axes. Check vertex order.")
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    rot = rot @ np.stack((x, np.cross(z, x), z), axis=1)
    speed = np.linalg.norm(np.gradient(smooth(rot, 1.3, rate), axis=0), axis=(1, 2))
    degrees = np.rad2deg(speed / np.sqrt(2)) * rate
    travel = np.linalg.norm(np.gradient(smooth(center, 1.3, rate), axis=0), axis=(1, 2))
    activity = np.maximum((degrees - .24) / .50, (travel * mm * rate - .42) / .98)
    # Keep tracking through brief turnarounds instead of treating them as rest.
    active = maximum_filter1d(ease(activity), 2 * max(1, round(2 * rate)) + 1)
    w = smooth(active, 1, rate)[:, None, None]
    size = min(max(5, 2 * round(3.5 * rate) + 1), len(frames) - (len(frames) + 1) % 2)

    def blend(a):
        # Local cubic regression preserves smooth travel and does not reflect
        # the trajectory at clip boundaries when the head is moving.
        tracking = savgol_filter(a, size, 3, axis=0) if size >= 5 else a
        return smooth(a, 2.35, rate) * (1 - w) + tracking * w

    return center, rot, blend(center), polar(blend(rot))


def weights(frames, rest, mm, rate, has_neutral):
    """Detect blinks, gaze changes and lip motion without any sidecar tracks."""
    radius = max(1, round(rate))

    def gate(delta, low, high):
        peak = np.maximum(np.r_[delta, 0], np.r_[0, delta]) * rate
        return maximum_filter1d(ease((peak - low) / (high - low)), 2 * radius + 1)

    eye_activity = []
    cuts = []
    for (top, bottom), pupil in zip(LIDS, PUPILS):
        gap = frames[:, top, 1].mean(1) - frames[:, bottom, 1].mean(1)
        ref = rest[top, 1].mean() - rest[bottom, 1].mean()
        if not has_neutral or ref * mm < 2:
            ref = max(np.percentile(gap, 75), 4 / mm)
        change = np.abs(np.diff(gap / ref))
        blink = gate(change, .036, .133)
        # Do not average across a jump larger than half the open-eye gap.
        # The original calibrated filter used only its motion gate. Without
        # a neutral reference, guard against averaging across abrupt blinks.
        cuts.append([] if has_neutral else np.flatnonzero(change > .5) + 1)
        gaze = frames[:, pupil].mean(axis=1)
        look = gate(np.linalg.norm(np.diff(gaze, axis=0), axis=1) * mm, .38, 1.05)
        eye_activity.append(np.maximum(blink, look))

    lips = smooth(frames[:, LIPS], .8, rate)
    speed = np.linalg.norm(np.diff(lips, axis=0), axis=2) * mm
    # Lip speed belongs to the arrival frame, unlike the two-sided eye gate.
    lip_speed = np.percentile(speed, 85, axis=1) * rate
    peak = maximum_filter1d(np.r_[lip_speed[0], lip_speed], 2 * radius + 1)
    mouth = smooth(ease((peak - .5) / 1.35), .8, rate)
    eye_center = rest[np.r_[EYES[0], EYES[1]]].mean(0)
    if np.linalg.norm(eye_center) * mm < .001:
        eye_center = 0  # centered head space, ignore floating point roundoff
    x, y, _ = ((rest - eye_center) * mm).T
    right = ease((14 - x) / 28)
    eye = ease((32 - abs(y)) / 15) * ease((56 - abs(x)) / 14) * ease((abs(x) - 3) / 10)
    eye[EYES[0]] = eye[EYES[1]] = 1
    oral = ease((-y - 14) / 18)
    oral[ORAL] = 1
    controls = [(mouth, oral), (eye_activity[0], eye * right), (eye_activity[1], eye * (1 - right))]
    return controls, cuts


def smooth_block(delta, rate, regions, cuts):
    """Reflect at abrupt lid transitions, only on the affected side."""
    baseline = smooth(delta, 1.78, rate)
    result = baseline.copy()
    for region, edges in zip(regions, cuts):
        active = region > 0
        if not len(edges) or not active.any():
            continue
        bounds = np.r_[0, edges, len(delta)]
        for start, stop in zip(bounds[:-1], bounds[1:]):
            segment = slice(start, stop)
            filtered = smooth(delta[segment, active], 1.78, rate)
            correction = filtered - baseline[segment, active]
            result[segment, active] += correction * region[active, None]
    return result


def stabilize(vertices, fps=30, *, local=False, neutral_first=False, strength=1.0):
    """Return a new array. Input: float (frames, 17821, 3), native GNM order."""
    v = np.asarray(vertices)
    if v.ndim != 3 or v.shape[1:] != (N, 3) or v.dtype.kind != 'f' or v.dtype.itemsize not in (4, 8):
        raise ValueError("Expected float32/64 GNM Head vertices (T, 17821, 3).")
    if not 1 <= fps <= 240 or not 0 <= strength <= 1:
        raise ValueError("Expected 1–240 fps and strength between 0 and 1.")
    offset = int(neutral_first)
    frames = v[offset:]
    if len(frames) < 3 or not np.isfinite(v).all():
        raise ValueError("Need at least three finite animation frames and no missing values.")
    if strength == 0:
        return v.copy()
    rate = fps / 30
    # The eyes must be compact and separate. A vertex count alone cannot
    # detect every reorder, but this also catches most shuffled exports.
    eyes = [v[0, idx].astype(np.float64) for idx in EYES]
    ipd = np.linalg.norm(eyes[1].mean(0) - eyes[0].mean(0))
    if not ipd > 0 or max(np.linalg.norm(e.std(0)) for e in eyes) > .48 * ipd:
        raise ValueError("Invalid GNM eye spacing. Keep the original vertex order.")
    # Prefer native m/cm/mm. Approximate other uniform scales by eye spacing.
    mm = next((s for s in (1, 10, 1000) if 30 < ipd * s < 100), 62.0 / ipd)
    if local:
        aligned = frames
    else:
        center, rot, filtered_center, filtered_rot = head_motion(frames, rate, mm)
        aligned = np.empty_like(frames)
        for i in range(len(frames)):
            aligned[i] = (frames[i] - center[i]) @ rot[i]
    # In posed mode do not use an unaligned leading neutral as a local reference.
    known = local and neutral_first
    rest = v[0] if known else aligned[0]
    controls, cuts = weights(aligned, rest, mm, rate, known)
    out = v.copy()
    block = max(1, min(2048, 600000 // len(frames)))
    for i in range(0, N, block):
        sl = slice(i, i + block)
        delta = aligned[:, sl] - rest[sl]
        raw_weight = np.maximum.reduce([t[:, None] * region[sl] for t, region in controls])
        b = raw_weight.astype(v.dtype)[..., None]
        regions = [region[sl] for _, region in controls[1:]]
        filtered = smooth_block(delta, rate, regions, cuts)
        result = rest[sl] + filtered * (1 - b) + delta * b
        if not local:
            result = result @ filtered_rot.transpose(0, 2, 1) + filtered_center
        if strength < 1:
            result = frames[:, sl] + strength * (result - frames[:, sl])
        out[offset:, sl] = result
    if not np.isfinite(out).all():
        raise ValueError("Non-finite result; no file written.")
    return out


def decode(params, path, local):
    """Optional: evaluate a single-person export of Google's GNM fitter."""
    if path is None:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        cache = Path(os.environ.get("GNM_CACHE_DIR") or root / "gnm" / "models")
        path = cache / "v4_0" / "gnm_head.npz"
    if not path or not path.is_file():
        raise ValueError("Parameter input needs --model pointing to the matching local GNM Head model.")
    from gnm.shape import gnm_numpy
    model = gnm_numpy.GNM.from_custom_file(str(path))
    dims = model.identity_dim, model.expression_dim
    if model.num_vertices != N or dims not in ((253, 383), (126, 68)):
        raise ValueError("Expected GNM Head v3/v4 or OpenXR Head v4, not Body.")
    expr = np.squeeze(params["expression"])
    if expr.ndim != 2 or expr.shape[1] != dims[1] or len(expr) < 3:
        raise ValueError(f"Expected one person's expression array (T,{dims[1]}), T >= 3.")
    n = len(expr)
    ids = np.broadcast_to(np.squeeze(params["identity"]), (n, dims[0]))
    rot = np.broadcast_to(np.squeeze(params["rotations"]), (n, 4, 3)).copy()
    trans = np.broadcast_to(np.squeeze(params.get("translation", np.zeros(3, np.float32))), (n, 3))
    if "joints" in params and list(params["joints"]) != list(model.joint_names):
        raise ValueError("Joint order does not match the local model.")
    if local:
        rot[:, :2] = 0
        trans = np.zeros_like(trans)
    vertices = np.empty((n, N, 3), dtype=np.float32)
    for i in range(0, n, 16):
        sl = slice(i, i + 16)
        vertices[sl] = model(identity=ids[sl], expression=expr[sl],
                             rotations=rot[sl], translation=trans[sl])
    return dict(vertices=vertices, quads=model.quads, triangles=model.triangles)


def obj_sequence(folder):
    """Read one OBJ per frame without reindexing or joining vertices."""
    def order(path):
        return [int(s) if s.isdigit() else s.casefold() for s in re.split(r"([0-9]+)", path.name)]

    files = sorted((p for p in folder.iterdir() if p.suffix.lower() == ".obj"), key=order)
    if len(files) < 3:
        raise ValueError("Expected a folder with at least three OBJ frames.")
    frames = np.empty((len(files), N, 3), dtype=np.float64)
    for t, path in enumerate(files):
        if t and order(path) == order(files[t - 1]):
            raise ValueError(f"Ambiguous OBJ frame order at {path.name}.")
        points, faces = [], []
        with path.open("rb") as source:
            for line in source:
                parts = line.partition(b"#")[0].split()
                if parts[:1] == [b"v"]:
                    points.append(parts[1:4])
                elif parts[:1] == [b"f"]:
                    faces.append(tuple(c.split(b"/", 1)[0] for c in parts[1:]))
        if len(points) != N or any(len(pt) != 3 for pt in points):
            raise ValueError(f"Expected {N} GNM vertices in {path.name}.")
        if t == 0:
            topology = faces
        elif faces != topology:
            raise ValueError(f"Face order or connectivity changed in {path.name}.")
        frames[t] = points
    return files, frames


def save_objs(folder, files, frames):
    """Change vertex positions only. Never write to the original directory."""
    folder.mkdir()
    for path, points in zip(files, frames):
        with path.open("rb") as src, (folder / path.name).open("xb") as dest:
            index = 0
            for line in src:
                if line.split(None, 1)[:1] == [b"v"]:
                    coords = b"%.15g %.15g %.15g" % tuple(points[index])
                    body, marker, comment = line.partition(b"#")
                    tail = body.split()[4:]
                    line = b" ".join([b"v", coords, *tail])
                    line += b" #" + comment if marker else b"\n"
                    index += 1
                dest.write(line)


def vertex_key(data):
    """Find one animated vertex array without relying on a project key name."""
    candidates = [k for k, v in data.items() if v.ndim >= 3 and v.shape[-2:] == (N, 3)]
    if len(candidates) > 1:
        raise ValueError("Ambiguous archive: keep just one animated GNM vertex array.")
    return candidates[0] if candidates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="GNM .npy, .npz or a folder of OBJ frames")
    parser.add_argument("-o", "--output", type=Path, help="New file of the same type or new directory")
    parser.add_argument("--model", type=Path, help="Matching local GNM Head weights for parameters")
    parser.add_argument("--fps", type=float, help="Override archive FPS (fallback: 30)")
    parser.add_argument("--strength", type=float, default=1, help="0 bypass, 1 full filter")
    parser.add_argument("--local", action="store_true", help="Head-local GNM axes; skip pose smoothing")
    parser.add_argument("--neutral-first", action="store_true", help="Skip a prepended rest mesh")
    args = parser.parse_args()
    src = args.input
    if not src.exists():
        parser.error(f"Input not found: {src}")
    if src.is_dir():
        src = src.resolve()
        ext = "obj"
        dst = args.output or src.with_name(src.name + "_stabilized")
    else:
        ext = src.suffix.lower()
        dst = args.output or src.with_name(src.stem + "_stabilized" + src.suffix)
        if ext not in (".npz", ".npy") or dst.suffix.lower() != ext:
            parser.error("Use a .npy, .npz or an OBJ directory. A video is not a mesh.")
    if dst.exists():
        parser.error(f"Refusing to overwrite {dst}")
    try:
        if ext == "obj":
            files, frames = obj_sequence(src)
            data = {"vertices": frames}
        elif ext == ".npy":
            data = {"vertices": np.load(src, mmap_mode="r", allow_pickle=False)}
        else:
            with np.load(src, allow_pickle=False) as archive:
                data = dict(archive)
        fps = args.fps if args.fps is not None else float(np.asarray(data.get("fps", 30)).item())
        key = vertex_key(data)
        if key is None:
            if not {"identity", "expression", "rotations"} <= data.keys():
                raise ValueError("Expected a GNM (T, 17821, 3) sequence or fitted parameters.")
            if args.neutral_first:
                raise ValueError("--neutral-first is only for vertex sequences.")
            data = decode(data, args.model, args.local)
            key = "vertices"
        shape = data[key].shape
        clean = stabilize(np.squeeze(data[key]), fps, local=args.local,
                          neutral_first=args.neutral_first, strength=args.strength)
        data[key] = clean.reshape(shape)
        if "file" in data or "allow_pickle" in data:
            raise ValueError("Reserved NPZ key: file or allow_pickle.")
        data["fps"] = fps
        if ext == "obj":
            save_objs(dst, files, clean)
        else:
            with dst.open("xb") as f:
                try:
                    if ext == ".npy":
                        np.save(f, data[key], allow_pickle=False)
                    else:
                        np.savez(f, **data)
                except BaseException:
                    f.close()
                    dst.unlink(missing_ok=True)
                    raise
        print(f"Saved {dst} | {len(clean) - int(args.neutral_first)} frames at {fps:g} fps")
    except (OSError, ValueError, ImportError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
