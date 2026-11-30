# flygym-zhao2025-eyemap

A compound-eye map for [flygym](https://github.com/NeLy-EPFL/flygym)'s NeuroMechFly `rev2026` body, built from the 857 ommatidia per eye that Zhao et al. (2025) measured by micro-CT. It tells flygym's `Retina` which pixels of each eye camera's image each ommatidium sees, and comes with the lens table it was built from (lens positions, optical axes, hexagonal lattice coordinates and lens diameters, in NeuroMechFly's eye frames).

## Install

```sh
pip install "flygym[zhao2025-eyemap]"
```

or `pip install flygym-zhao2025-eyemap` on its own. The package only depends on NumPy and does not import flygym.

## Use

In flygym, select the map when creating the fly; the retina of the simulation then has 857 ommatidia per eye:

```python
from flygym.compose.fly import NeuroMechFly

fly = NeuroMechFly(body_version="rev2026", eye_map="zhao2025")
```

flygym checks that the fly's eye camera settings match those the map was built for. To read the map and lens table directly:

```python
import flygym_zhao2025_eyemap

eyemap = flygym_zhao2025_eyemap.load()
eyemap["ommatidia_id_map"]  # (1024, 1024) int16, ids 1 to 857, 0 = background
eyemap["pale_mask"]  # (857,) bool, True = pale, False = yellow
```

`EYE_MAP_PATH` is the path of the underlying `.npz` file. `load()` returns a dict of arrays: the id maps for the left and right eye cameras (`ommatidia_id_map`, `ommatidia_id_map_right`), the pale/yellow mask, the lens table (`l_eye/lens`, `l_eye/axis`, `r_eye/lens`, `r_eye/axis`, `pq`, `dia`) and the camera settings the map was built for, named as in flygym's `vision.yaml`. See its docstring for details. The map only fits eye cameras with exactly these settings (see `data/vision_settings.yaml`).

## License

GPL-3.0-only, see [LICENSE](LICENSE). The map and lens table are derived from Zhao et al.'s data, which are released under GPL-3.0. This is why they live in this separate, optional package rather than in flygym itself (Apache-2.0): installing flygym alone does not pull in any GPL-licensed files.

## Citation

If you use this eye map, please cite the work it is built from:

- Zhao, A., Gruntman, E., Nern, A., Iyer, N., Rogers, E. M., Koskela, S., Siwanowicz, I., Dreher, M., Flynn, M. A., Laughland, C., Ludwig, H., Thomson, A., Moran, C., Gezahegn, B., Bock, D. D., & Reiser, M. B. (2025). Eye structure shapes neuron function in *Drosophila* motion vision. *Nature*, 646, 135–142. [doi:10.1038/s41586-025-09276-5](https://doi.org/10.1038/s41586-025-09276-5). Data and code: [reiserlab/eyemap_T4](https://github.com/reiserlab/eyemap_T4).
- Wang-Chen, S., Stimpfling, V. A., Lam, T. K. C., Özdil, P. G., Genoud, L., Hurtak, F., & Ramdya, P. (2024). NeuroMechFly v2: simulating embodied sensorimotor control in adult *Drosophila*. *Nature Methods*, 21, 2353–2362. [doi:10.1038/s41592-024-02497-y](https://doi.org/10.1038/s41592-024-02497-y).

The approach (one camera per eye, each ommatidium sampling the image around its measured optical axis) follows the closed flygym pull request [#310](https://github.com/NeLy-EPFL/flygym/pull/310) by et22, which first brought Zhao et al.'s eye into flygym.

## How the map was built

`scripts/build_eyemap.py`:

1. Downloads fly 20240701 (`20240701.RData`, `20240701_nb.RData`, `20240701_dia.RData`) from `reiserlab/eyemap_T4` at commit `99d2a43` and checks their SHA-256 sums.
2. Fits the left eye's 857 lens centers onto the `rev2026` left eye mesh, in the head frame: a rotation, shift and scale that minimize the signed distance of the lenses to the eye surface, less a constant offset (lens centers sit a little under the cornea). The fit starts from one that keeps Zhao et al.'s head axes (a pitch, an x/z shift and a scale). The lenses end up 2.3 µm (median) and 6.9 µm (95th percentile) from the surface, and 4% of the visible cornea is more than one facet (16.7 µm) from a lens. The lenses are then moved onto the surface, and the optical axes turned with the fit.
3. Mirrors the left eye for the right one (a y-flip in the eye frame, as flygym mirrors the right eye mesh).
4. Assigns each pixel of each eye camera's fisheye-corrected image (as flygym's `Retina` computes it) to the ommatidium whose optical axis is nearest to the pixel's viewing direction, if within 2.5° (half of a 5° acceptance angle). Each ommatidium gets 259 to 1047 pixels (median 719).
5. Picks pale and yellow ommatidia at random (30% pale, fixed seed), as for flygym's default eye map; Zhao et al. do not record the types.

The optical axes span 172°, more than flygym's earlier eye cameras saw (157°, which missed 61 ommatidia). The settings in `data/vision_settings.yaml` see all of them with one perspective camera per eye: a 172° field of view on a 1024 × 1024 image, cameras turned by 5.25° to the center of the eye's field, and a fisheye correction that gives every degree about the same number of pixels. The file explains each value.

## Rebuild

With [uv](https://docs.astral.sh/uv/), from a clone of this repository and a flygym checkout that has the `rev2026` body:

```sh
uv sync
uv run scripts/build_eyemap.py \
    --mesh-dir ~/.cache/flygym_assets/neuromechfly_rev2026_fullsize_meshes_<version> \
    --rigging-config <flygym>/src/flygym/assets/model/neuromechfly_rev2026/rigging.yaml \
    --vision-config <flygym>/src/flygym/assets/model/neuromechfly_rev2026/vision.yaml
```

This writes `src/flygym_zhao2025_eyemap/data/compound_eye.npz` and prints the fit and coverage statistics. `uv run scripts/build_eyemap.py --help` lists the other options (camera settings file, acceptance angle, output path).
