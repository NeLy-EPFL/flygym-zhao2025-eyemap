"""Compound-eye map for flygym's NeuroMechFly `rev2026` body, built from the
ommatidia measured by Zhao et al. 2025."""

from pathlib import Path

import numpy as np

__all__ = ["EYE_MAP_PATH", "load"]
__version__ = "0.1.0"

# The eye map file, which flygym's `Retina` reads directly (its `eye_map_path`)
EYE_MAP_PATH = Path(__file__).parent / "data/compound_eye.npz"


def load() -> dict[str, np.ndarray]:
    """Load the eye map, the lens table and the camera settings it was built for.

    Returns:
        A dict of arrays. In flygym's `compound_eye.npz` format:

        - `ommatidia_id_map`: (H, W) ommatidium id (1 to 857) of each pixel of the
          left eye camera's fisheye-corrected image; 0 is background.
        - `pale_mask`: (857,) bool, True for pale and False for yellow ommatidia.

        Also:

        - `ommatidia_id_map_right`: the same for the right eye camera. It is about
          `ommatidia_id_map[:, ::-1]` (the right camera mirrors the left one), up to
          one pixel at cell borders.
        - `l_eye/lens`, `r_eye/lens`: (857, 3) lens centers in mm, and `l_eye/axis`,
          `r_eye/axis`: (857, 3) unit optical axes, in each eye's body frame. Row `i`
          is ommatidium id `i + 1`.
        - `pq`: (857, 2) int hexagonal lattice coordinates, the same for both eyes.
        - `dia`: (857,) lens diameters in um; NaN where not measured.
        - The camera settings the map was built for, named as in flygym's
          `vision.yaml`: `fovy_per_eye`, `raw_img_height_px`, `raw_img_width_px`,
          `num_ommatidia_per_eye`, `fisheye_distortion_coefficient`, `fisheye_zoom`,
          and `l_eye/camera_orientation`, `r_eye/camera_orientation` (the eye
          cameras' `orientation`).
        - `acceptance_angle`: deg; pixels farther than half of it from every optical
          axis are background.
    """
    with np.load(EYE_MAP_PATH) as data:
        return {k: data[k] for k in data.files}
