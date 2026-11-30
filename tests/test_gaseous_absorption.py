#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Absorption cross-sections of O3 and NO2 (get_absorption)
"""

import numpy as np
import pytest

from eotools.gaseous_absorption import get_absorption, header_length


def test_header_length(tmp_path):
    # quoted text spanning several lines in the header, as in k_no2.txt (a
    # fixed number of rows to skip was interpreted differently by pandas 2
    # and 3)
    f = tmp_path / "test.txt"
    f.write_text(
        "\n"
        "/begin_header\n"
        '! "a quoted reference\n'
        '! over two lines,"\n'
        "/fields=wavelength,no2\n"
        "/end_header\n"
        "200.00 4.00218E-19\n"
        "201.00 4.42980E-19\n"
    )
    assert header_length(f) == 6


def test_header_length_missing(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("200.00 4.00218E-19\n")
    with pytest.raises(ValueError):
        header_length(f)


@pytest.mark.parametrize("gas,nwav", [("no2", 2251), ("o3", 2352)])
def test_get_absorption(gas, nwav):
    k = get_absorption(gas)
    assert k.dims == ("wav",)
    assert len(k) == nwav
    # the data start at 200 nm (no header line read as data, no data line
    # skipped), with increasing wavelengths
    assert k.wav.values[0] == 200.
    assert (np.diff(k.wav.values) > 0).all()
    assert np.isfinite(k.values).all()
    assert k.wav.attrs["units"] == "nm"


def test_get_absorption_unknown():
    with pytest.raises(FileNotFoundError):
        get_absorption("xx")
