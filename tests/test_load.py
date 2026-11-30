import numpy as np

import flygym_zhao2025_eyemap


def test_map_matches_lens_table_and_settings():
    d = flygym_zhao2025_eyemap.load()
    n = int(d["num_ommatidia_per_eye"])
    shape = (int(d["raw_img_height_px"]), int(d["raw_img_width_px"]))
    # flygym's Retina counts ommatidia from the unique ids, so each must own a pixel
    for key in ("ommatidia_id_map", "ommatidia_id_map_right"):
        assert d[key].shape == shape
        assert np.array_equal(np.unique(d[key]), np.arange(n + 1))
    assert d["pale_mask"].shape == (n,)
    for eye in ("l_eye", "r_eye"):
        assert d[f"{eye}/lens"].shape == d[f"{eye}/axis"].shape == (n, 3)
        assert np.allclose(np.linalg.norm(d[f"{eye}/axis"], axis=1), 1)
