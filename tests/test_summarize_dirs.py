import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize


MATCHING = [
    # (folder name, instance, condition suffix)
    ("2024_10_15_Field_10_registered_Control.csv_CALCULATIONS_auto__Control",
     "2024_10_15", "_Control"),
    ("2024_10_15_slice1_cell2_registered.csv_CALCULATIONS_auto__Strychnine",
     "2024_10_15", "_Strychnine"),
    ("2024_10_16_M1_FOV3_registered.csv_CALCULATIONS_auto_",
     "2024_10_16_M1", ""),
    ("2024_10_17_M2_bouton-set-4_CALCULATIONS_auto__CNQX_20uM",
     "2024_10_17_M2", "_CNQX_20uM"),
    ("2024_10_18_CALCULATIONS_auto__Control", "2024_10_18", "_Control"),
    ("2024_10_19_M11_CALCULATIONS_auto_", "2024_10_19_M11", ""),
    # the last CALCULATIONS_auto_ is the separator
    ("2024_10_20_a_CALCULATIONS_auto__X_CALCULATIONS_auto__Y", "2024_10_20", "_Y"),
]

NOT_MATCHING = [
    "2024_10_15_Field_10.csv_CALCULATIONS_manual__Control",  # not the auto pipeline
    "notes_2024_10_15_Field_1_CALCULATIONS_auto_",           # date must start the name
    "outputs_2024_10_15",
    "summary_2024_10_15_Control.xlsx",
]


@pytest.mark.parametrize("name,instance,suffix", MATCHING)
def test_calculation_folders_need_no_field_in_the_name(name, instance, suffix):
    match = summarize.DIR_RE.match(name)
    assert match is not None, name
    assert (match.group(1), match.group(2)) == (instance, suffix)


@pytest.mark.parametrize("name", NOT_MATCHING)
def test_other_folders_are_still_ignored(name):
    assert summarize.DIR_RE.match(name) is None, name


def test_source_token_keeps_the_movie_name_whatever_it_is():
    name = "2024_10_16_M1_FOV3_registered_Control.csv_CALCULATIONS_auto__Strychnine"
    match = summarize.DIR_RE.match(name)
    token = summarize.source_token(name, match.group(1), match.group(2))
    assert token == "FOV3_registered_Control.csv"
    # the trigger label on the CSV is not part of the acquisition's identity
    assert summarize.acquisition_key(token, ["Control", "Strychnine"]) == "FOV3_registered"
