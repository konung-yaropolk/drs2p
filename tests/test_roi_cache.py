import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roi_detection import RoiMeasurer


def test_roi_measurements_and_masks_are_cached(tmp_path):
    frames = np.arange(3 * 6 * 7, dtype=np.uint16).reshape(3, 6, 7)
    tifffile.imwrite(tmp_path / "movie.tif", frames, photometric="minisblack")
    rois = [
        SimpleNamespace(name="rectangle", roitype=1, top=1, bottom=4, left=2, right=6),
        SimpleNamespace(name="empty", roitype=1, top=0, bottom=0, left=0, right=0),
    ]
    measurer = RoiMeasurer(str(tmp_path), "movie.tif", "unused.zip", str(tmp_path / "out.csv"), 1)
    with patch.object(measurer, "load_rois", return_value=rois), patch.object(
        measurer, "roi_to_mask", wraps=measurer.roi_to_mask
    ) as mask_spy:
        measurer.run()
    assert mask_spy.call_count == len(rois)

    with (tmp_path / "out.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["", "Area(rectangle)", "Mean(rectangle)", "Min(rectangle)", "Max(rectangle)",
                       "Area(empty)", "Mean(empty)", "Min(empty)", "Max(empty)"]
    for i, frame in enumerate(frames):
        pixels = frame[1:4, 2:6].astype(float)
        assert rows[i + 1] == [str(i + 1), str(pixels.size), str(round(float(pixels.mean()), 3)),
                                str(round(float(pixels.min()), 3)), str(round(float(pixels.max()), 3)),
                                "0", "0", "0", "0"]
