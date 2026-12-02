import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roi_detection import RoiMeasurer


def measurer():
    return RoiMeasurer("dir", "movie.tif", "rois.zip", "out.csv", 1)


def naive(flat_frame, masks):
    """What the per-ROI loop computed, one ROI at a time."""
    rows = []
    for mask in masks:
        pixels = flat_frame[np.flatnonzero(mask)].astype(float)
        if pixels.size == 0:
            rows.append((0, 0, 0, 0))
        else:
            rows.append((pixels.size, round(float(np.mean(pixels)), 3),
                         round(float(np.min(pixels)), 3), round(float(np.max(pixels)), 3)))
    return rows


def test_measure_frame_matches_per_roi_measurement():
    rng = np.random.default_rng(3)
    shape = (40, 50)
    rois = [
        SimpleNamespace(name="rect", roitype=1, top=2, bottom=9, left=3, right=11),
        SimpleNamespace(name="empty", roitype=1, top=5, bottom=5, left=5, right=5),
        SimpleNamespace(name="oval", roitype=2, top=10, bottom=20, left=10, right=20),
        SimpleNamespace(name="one_pixel", roitype=1, top=30, bottom=31, left=30, right=31),
        SimpleNamespace(name="oval_small", roitype=2, top=25, bottom=31, left=2, right=8),
    ]
    m = measurer()
    masks = [m.roi_to_mask(roi, shape) for roi in rois]
    plan = m.measurement_plan(rois, shape)

    for dtype in (np.uint8, np.uint16, np.float32):
        if dtype is np.float32:
            frame = (rng.random(shape) * 1000).astype(dtype)
        else:
            frame = rng.integers(0, np.iinfo(dtype).max, size=shape, dtype=dtype)
        flat = frame.ravel()
        areas, means, mins, maxs = m.measure_frame(flat, plan)
        assert list(zip(areas, means, mins, maxs)) == naive(flat, masks), dtype


def test_measure_frame_handles_rois_without_pixels():
    """An ROI with no pixels reports a plain integer 0, not 0.0."""
    rois = [SimpleNamespace(name="empty", roitype=1, top=0, bottom=0, left=0, right=0)]
    m = measurer()
    plan = m.measurement_plan(rois, (5, 5))
    areas, means, mins, maxs = m.measure_frame(np.arange(25, dtype=np.uint16), plan)
    assert (areas, means, mins, maxs) == ([0], [0], [0], [0])
    assert [str(v) for v in means + mins + maxs] == ["0", "0", "0"]


def test_round3_rounds_exactly_as_round():
    """Values sitting on a .0005 boundary must not drift when rounded in bulk."""
    rng = np.random.default_rng(5)
    scaled = rng.integers(-10**6, 10**6, size=20000)
    values = np.concatenate([
        (scaled + 0.5) / 1000.0,                       # exact boundaries
        np.nextafter((scaled + 0.5) / 1000.0, np.inf),  # a hair above
        rng.integers(0, 65536 * 16, size=20000) / 16.0,  # means over 16 pixels
        rng.random(20000) * 1e5,
    ])
    assert RoiMeasurer.round3(values) == [round(float(v), 3) for v in values]
