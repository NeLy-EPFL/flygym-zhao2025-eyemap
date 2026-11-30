"""Build `compound_eye.npz` from Zhao et al. 2025's measured ommatidia.

    uv run scripts/build_eyemap.py --mesh-dir DIR --rigging-config PATH \
        --vision-config PATH [--reference PATH]

Zhao et al. (Nature 2025) mapped every lens and optical axis of a fly's eyes by
micro-CT (`reiserlab/eyemap_T4`, GPL-3.0). This script takes fly 20240701's left eye
(857 lenses, with hexagonal lattice coordinates (p, q) and lens diameters) and:

1. Fits the lenses onto NeuroMechFly `rev2026`'s left eye mesh, in the head frame: a
   rotation, shift and scale on the signed distance to the eye surface, with a
   constant offset (lens centers sit a little under the cornea). The fit starts
   from one that keeps Zhao's head axes (a pitch, x/z shift and scale). The lenses
   are then projected onto the surface and the optical axes turned with the fit.
2. Mirrors the left eye for the right one (a y-flip in the eye frame, as flygym
   mirrors the right eye mesh).
3. Rasterizes the ommatidia into each eye camera's fisheye-corrected image (as
   flygym's `Retina` computes it): each pixel goes to the ommatidium whose optical
   axis is nearest to the pixel's viewing direction, if within half the acceptance
   angle.

The camera settings and orientations come from `data/vision_settings.yaml`; flygym's
`vision.yaml` is only read to report what its current settings would cover.
Downloaded data are cached in `.cache/zhao2025/`.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import rdata
import trimesh
import tyro
import yaml
from flygym.vision.retina import Retina
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
REPO = "reiserlab/eyemap_T4"
COMMIT = "99d2a43123db636cedb55af9ff31a59657e7d17e"
FILES = {
    "20240701.RData": (
        "8408447f8c5798fbc6d751de79ef4983d08c342a500c9a55b2a3b4b38d92deec"
    ),
    "20240701_nb.RData": (
        "3d4e34ff61ae7066fce7e18a0e229d7dfbab75ab8b6ab8c64a4017470428c049"
    ),
    "20240701_dia.RData": (
        "518ae0a32234c17960cf4af056c4cea9f41da6fc04ebc7f0a48522ee990e8ebc"
    ),
}
SPACING_UM = 16.7  # Median distance between neighboring lenses
SETTING_KEYS = (
    "fovy_per_eye",
    "raw_img_height_px",
    "raw_img_width_px",
    "num_ommatidia_per_eye",
    "fisheye_distortion_coefficient",
    "fisheye_zoom",
)
PALE_FRACTION = 0.3
SEED = 0


@dataclass
class Args:
    mesh_dir: Path
    """Folder with the `rev2026` fullsize meshes (`l_eye.stl`, `c_head.stl`)."""
    rigging_config: Path
    """flygym's `neuromechfly_rev2026/rigging.yaml` (the eye's pose on the head)."""
    vision_config: Path
    """flygym's `neuromechfly_rev2026/vision.yaml`, to compare settings with."""
    settings: Path = ROOT / "data/vision_settings.yaml"
    """Camera settings to build the map for."""
    reference: Path | None = None
    """Optional `ommatidia.npz` from `neuromechfly-model` to compare lenses with."""
    acceptance_angle: float = 5.0
    """Pixels farther than half this angle (deg) from every optical axis are
    background."""
    cache_dir: Path = ROOT / ".cache/zhao2025"
    output: Path = ROOT / "src/flygym_zhao2025_eyemap/data/compound_eye.npz"


def fetch(cache_dir: Path) -> None:
    """Download Zhao et al.'s files for fly 20240701 and verify their checksums."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = cache_dir / name
        if not path.exists():
            url = (
                f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/microCT/{name}"
            )
            with urlopen(url, timeout=60) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{path}: checksum differs from {REPO}@{COMMIT[:7]}")


def by_index(a) -> np.ndarray:
    """Rows of an R table whose first column is the per-eye 1-based lens index."""
    a = np.asarray(a, float)
    a = a[np.argsort(a[:, 0])]
    assert np.array_equal(a[:, 0], np.arange(1, len(a) + 1))
    return a[:, 1:]


def left_eye(cache_dir: Path):
    """Fly 20240701's left eye in lens order: lens centers (um, Zhao's head frame:
    x anterior, y left, z dorsal), outward optical axes, (p, q) and diameters (um).

    The R file keeps cones and axes in cone order: `ucl[k]` runs from `cone[k]` to
    `lens[i_match[k]]`.
    """
    d = rdata.read_rda(cache_dir / "20240701.RData")
    lens = np.asarray(d["lens"])
    inv = np.argsort(np.asarray(d["i_match"]).astype(int) - 1)
    cone, axis = np.asarray(d["cone"])[inv], np.asarray(d["ucl_rot_sm"])[inv]
    u = lens - cone
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    assert np.allclose((u * np.asarray(d["ucl"])[inv]).sum(1), 1)
    left = np.asarray(d["ind_left_lens"], bool)
    pq = by_index(rdata.read_rda(cache_dir / "20240701_nb.RData")["ind_xy_left"])
    dia = by_index(rdata.read_rda(cache_dir / "20240701_dia.RData")["ind_dia_left"])
    axis = axis[left] / np.linalg.norm(axis[left], axis=1, keepdims=True)
    return lens[left], axis, pq.astype(int), dia[:, 0]


def signed_distance(mesh: trimesh.Trimesh, x: np.ndarray) -> np.ndarray:
    """Signed distance from points to a closed mesh (positive outside)."""
    closest, _, face = trimesh.proximity.closest_point(mesh, x)
    return np.einsum("ij,ij->i", x - closest, mesh.face_normals[face])


def similarity(p, free: bool):
    """(R, t, s) from parameters: a rotation vector, shift (mm) and scale if `free`,
    else a pitch, x/z shift and scale."""
    if free:
        return Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6], p[6]
    return Rotation.from_euler("y", p[0]).as_matrix(), np.array([p[1], 0, p[2]]), p[3]


def fit(lens: np.ndarray, eye: trimesh.Trimesh):
    """Head-aligned fit (multi-start over pitch), then the free one from it. The last
    parameter of each is the offset (mm)."""

    def residual(p, free):
        R, t, s = similarity(p[:-1], free)
        return signed_distance(eye, s * lens @ R.T + t) - p[-1]

    # Start: flygym PR #310's fit of the same lenses to flygym's wangchen2023 head
    aligned = min(
        (
            least_squares(
                residual,
                [np.radians(2.37) + d, 0.245, 0.031, 1.0, 0.0],
                args=(False,),
                x_scale="jac",
            )
            for d in (-0.15, -0.075, 0.0, 0.075, 0.15)
        ),
        key=lambda r: r.cost,
    )
    a = aligned.x
    x0 = [0.0, a[0], 0.0, a[1], 0.0, a[2], a[3], a[4]]
    free = least_squares(residual, x0, args=(True,), x_scale="jac")
    return aligned, free


def load_mesh(path: Path, T: np.ndarray | None = None) -> trimesh.Trimesh:
    """A mesh in mm (flygym's STLs are in m), transformed by `T` if given."""
    m = trimesh.load(path, process=False)
    v = m.vertices * 1e3
    if T is not None:
        v = v @ T[:3, :3].T + T[:3, 3]
    return trimesh.Trimesh(v, m.faces, process=False)


def eye_to_head(rigging_config: Path) -> np.ndarray:
    """The `l_eye` frame's pose in the `c_head` frame (4 x 4, mm)."""
    rig = yaml.safe_load(rigging_config.read_text())
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(rig["l_eye"]["quat"], scalar_first=True).as_matrix()
    T[:3, 3] = rig["l_eye"]["pos"]
    return T


def fit_lenses(args: Args):
    """Lenses (mm) and optical axes on the `rev2026` left eye, in the eye frame, plus
    (p, q), diameters and a fit report."""
    fetch(args.cache_dir)
    lens_um, axis, pq, dia = left_eye(args.cache_dir)
    lens0 = lens_um * 1e-3
    T = eye_to_head(args.rigging_config)
    eye = load_mesh(args.mesh_dir / "l_eye.stl", T)
    aligned, free = fit(lens0, eye)
    R, t, s = similarity(free.x[:-1], True)
    lens = trimesh.proximity.closest_point(eye, s * lens0 @ R.T + t)[0]
    axis = axis @ R.T

    # Coverage: the visible cornea (eye vertices outside the head, facing out)
    head = load_mesh(args.mesh_dir / "c_head.stl")
    cornea = trimesh.Trimesh(eye.vertices, eye.faces)  # Merged, for vertex normals
    out = (signed_distance(head, cornea.vertices) > 0.002) & (
        cornea.vertex_normals[:, 1] > -0.2
    )
    Ra, ta, sa = similarity(aligned.x[:-1], False)
    gaps = {
        name: cKDTree(P).query(cornea.vertices[out])[0] * 1e3
        for name, P in (("aligned", sa * lens0 @ Ra.T + ta), ("free", lens))
    }
    res = np.abs(free.fun) * 1e3
    report = {
        "rotation_deg_xyz": Rotation.from_matrix(R).as_euler("xyz", degrees=True),
        "shift_um": t * 1e3,
        "scale": s,
        "offset_um": free.x[-1] * 1e3,
        "residual_um_median_p95": (np.median(res), np.percentile(res, 95)),
        "cornea_beyond_one_facet": {
            k: round(float(np.mean(g > SPACING_UM)), 3) for k, g in gaps.items()
        },
        "head_aligned_pitch_deg_scale": (np.degrees(aligned.x[0]), aligned.x[3]),
    }
    Ti = np.linalg.inv(T)
    return lens @ Ti[:3, :3].T + Ti[:3, 3], axis @ Ti[:3, :3].T, pq, dia, report


def compare_with_reference(path: Path, lens: np.ndarray, axis: np.ndarray) -> None:
    """Print how far the lenses are from `neuromechfly-model`'s, before and after a
    rigid alignment (its head was recentered for flygym by about 1 um and 0.3 deg)."""
    ref = np.load(path)
    rl, ra = ref["l_eye/lens"], ref["l_eye/axis"]
    d = np.linalg.norm(lens - rl, axis=1) * 1e3
    ang = np.degrees(np.arccos(np.clip((axis * ra).sum(1), -1, 1)))
    # Kabsch alignment of the reference lenses onto ours
    mr, ml = rl.mean(0), lens.mean(0)
    U, _, Vt = np.linalg.svd((rl - mr).T @ (lens - ml))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ S @ Vt).T
    da = np.linalg.norm((rl - mr) @ R.T + ml - lens, axis=1) * 1e3
    rot = np.degrees(Rotation.from_matrix(R).magnitude())
    print(
        f"vs reference: lens distance median {np.median(d):.1f} um, "
        f"p95 {np.percentile(d, 95):.1f} um; axis angle median {np.median(ang):.2f} "
        f"deg, max {ang.max():.2f} deg; after a rigid alignment "
        f"({rot:.2f} deg, {np.linalg.norm(ml - mr) * 1e3:.1f} um): median "
        f"{np.median(da):.1f} um, p95 {np.percentile(da, 95):.1f} um"
    )


def camera_rotation(config: dict, eye: str) -> np.ndarray:
    """The eye camera's rotation in its eye frame, from a `vision.yaml`-like config.
    Columns: the camera's x (image right), y (image up) and z (backward) axes.
    flygym's MJCF uses extrinsic `XYZ` Euler angles, which is scipy's lowercase
    `xyz`."""
    euler = config["sensors"][f"{eye}_cam"]["orientation"]
    return Rotation.from_euler("xyz", euler).as_matrix()


def to_raw_image(d_cam: np.ndarray, s: dict) -> np.ndarray:
    """Camera-frame directions to normalized raw image coordinates (row, col), in
    [-1, 1] inside the image, row down and col right. NaN behind the camera."""
    tan = np.tan(np.radians(s["fovy_per_eye"]) / 2)
    aspect = s["raw_img_width_px"] / s["raw_img_height_px"]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = d_cam[:, 0] / -d_cam[:, 2], d_cam[:, 1] / -d_cam[:, 2]
    rc = np.stack([-y / tan, x / (tan * aspect)], axis=1)
    rc[d_cam[:, 2] >= 0] = np.nan
    return rc


def to_corrected_image(d_cam: np.ndarray, s: dict) -> np.ndarray:
    """Camera-frame directions to pixel coordinates (row, col) in flygym's
    fisheye-corrected image, inverting `Retina._make_fisheye_lookup` (continuous,
    ignoring its rounding). NaN where no corrected pixel sees the direction."""
    k, zoom = s["fisheye_distortion_coefficient"], s["fisheye_zoom"]
    src = to_raw_image(d_cam, s)
    r = np.linalg.norm(src, axis=1)
    # Solve dst / (1 - k dst^2) = r for the smaller root (the map's monotone branch)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(r > 0, (np.sqrt(1 + 4 * k * r**2) - 1) / (2 * k * r), 0)
        dst = src * np.where(r > 0, rho / r, 0)[:, None]
    size = np.array([s["raw_img_height_px"], s["raw_img_width_px"]])
    px = (dst * zoom + 1) * size / 2
    bad = (np.abs(src) > 1).any(1) | (np.abs(dst * zoom) > 1).any(1)
    px[bad | np.isnan(src).any(1)] = np.nan
    return px


def pixel_directions(s: dict) -> np.ndarray:
    """Camera-frame unit viewing direction of each fisheye-corrected pixel, (H, W, 3),
    from the raw pixel it samples; NaN where it samples nothing. Pixels beyond the
    pole of the distortion (where it wraps around to the other side of the raw
    image) are also NaN."""
    h, w = s["raw_img_height_px"], s["raw_img_width_px"]
    k, zoom = s["fisheye_distortion_coefficient"], s["fisheye_zoom"]
    lookup = Retina._make_fisheye_lookup(h, w, zoom, k)
    dst_row = (2 * np.arange(h) - h) / h / zoom
    dst_col = (2 * np.arange(w) - w) / w / zoom
    wrapped = 1 - k * (dst_row[:, None] ** 2 + dst_col[None] ** 2) <= 0
    lookup[wrapped.ravel()] = -1
    row, col = np.divmod(lookup, w)
    tan = np.tan(np.radians(s["fovy_per_eye"]) / 2)
    x = (2 * (col + 0.5) / w - 1) * tan * w / h
    y = -(2 * (row + 0.5) / h - 1) * tan
    d = np.stack([x, y, -np.ones_like(x)], axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[lookup < 0] = np.nan
    return d.reshape(h, w, 3)


def coverage(axis_cam: np.ndarray, s: dict, label: str) -> np.ndarray:
    """Print and return which optical axes the corrected image sees."""
    px = to_corrected_image(axis_cam, s)
    inside = ~np.isnan(px).any(1)
    h, w = s["raw_img_height_px"], s["raw_img_width_px"]
    dirs = pixel_directions(s).reshape(-1, 3)
    dirs = dirs[~np.isnan(dirs).any(1)]
    fwd = np.degrees(np.arccos(-dirs[:, 2]))
    elev = np.degrees(np.arcsin(dirs[:, 1]))
    azim = np.degrees(np.arctan2(dirs[:, 0], -dirs[:, 2]))
    res = np.degrees(2 * np.tan(np.radians(s["fovy_per_eye"]) / 2) / h)
    print(
        f"{label}: {inside.sum()}/{len(inside)} axes inside; image sees azimuth "
        f"{azim.min():.0f}..{azim.max():.0f} deg, elevation {elev.min():.0f}.."
        f"{elev.max():.0f} deg, up to {fwd.max():.0f} deg off-center; "
        f"{res:.2f} deg per raw pixel at the center; {len(dirs) / (h * w):.0%} of "
        "corrected pixels used"
    )
    return inside


def build_map(axis_cam: np.ndarray, s: dict, acceptance_angle: float) -> np.ndarray:
    """Id map (H, W): each pixel takes the id (1-based) of the nearest optical axis,
    if within half the acceptance angle; else 0."""
    dirs = pixel_directions(s)
    flat = dirs.reshape(-1, 3)
    valid = ~np.isnan(flat).any(1)
    dist, idx = cKDTree(axis_cam).query(flat[valid])
    ang = 2 * np.degrees(np.arcsin(np.clip(dist / 2, 0, 1)))
    ids = np.zeros(len(flat), np.int16)
    ids[np.flatnonzero(valid)] = np.where(ang <= acceptance_angle / 2, idx + 1, 0)
    return ids.reshape(dirs.shape[:2])


def pale_mask(n: int) -> np.ndarray:
    """A fixed random mask with 30% pale and 70% yellow ommatidia, built as in
    flygym's `scripts/dev/gen_compound_eye.py`."""
    mask = np.zeros(n, bool)
    mask[: int(n * PALE_FRACTION)] = True
    np.random.RandomState(SEED).shuffle(mask)
    return mask


def main(args: Args) -> None:
    lens, axis, pq, dia, report = fit_lenses(args)
    for k, v in report.items():
        print(f"{k}: {np.round(v, 3) if not isinstance(v, dict) else v}")
    if args.reference is not None:
        compare_with_reference(args.reference, lens, axis)

    vision = yaml.safe_load(args.vision_config.read_text())
    settings = yaml.safe_load(args.settings.read_text())
    if settings["num_ommatidia_per_eye"] != len(lens):
        raise ValueError(f"{args.settings}: expected {len(lens)} ommatidia per eye")
    flip = np.diag([1.0, -1.0, 1.0])
    mirrored = flip @ camera_rotation(settings, "l_eye") @ np.diag([-1.0, 1.0, 1.0])
    if not np.allclose(mirrored, camera_rotation(settings, "r_eye"), atol=1e-4):
        raise ValueError(f"{args.settings}: the right camera must mirror the left one")

    out = {
        "pale_mask": pale_mask(len(lens)),
        "pq": pq,
        "dia": dia,
        "acceptance_angle": np.float64(args.acceptance_angle),
    }
    out.update({k: np.asarray(settings[k]) for k in SETTING_KEYS})
    for eye, L, A in (("l_eye", lens, axis), ("r_eye", lens @ flip, axis @ flip)):
        axis_cam = A @ camera_rotation(settings, eye)
        coverage(A @ camera_rotation(vision, eye), vision, f"{eye}, flygym's settings")
        coverage(axis_cam, settings, f"{eye}, {args.settings.name}")
        ids = build_map(axis_cam, settings, args.acceptance_angle)
        counts = np.bincount(ids.ravel(), minlength=len(L) + 1)[1:]
        if (counts == 0).any():
            empty = np.flatnonzero(counts == 0) + 1
            raise ValueError(f"{eye}: ommatidia {empty} own no pixel")
        p5, p50, p95 = np.percentile(counts, [5, 50, 95])
        print(
            f"{eye}: pixels per ommatidium min {counts.min()}, p5 {p5:.0f}, median "
            f"{p50:.0f}, p95 {p95:.0f}, max {counts.max()}; {(ids > 0).mean():.0%} "
            "of the image"
        )
        out["ommatidia_id_map" + ("" if eye == "l_eye" else "_right")] = ids
        out[f"{eye}/lens"], out[f"{eye}/axis"] = L, A
        out[f"{eye}/camera_orientation"] = np.asarray(
            settings["sensors"][f"{eye}_cam"]["orientation"]
        )
    same = out["ommatidia_id_map"][:, ::-1] == out["ommatidia_id_map_right"]
    print(f"right map vs mirrored left map: {1 - same.mean():.2%} of pixels differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
