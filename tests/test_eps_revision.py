"""EPS estimate percent changes, including a negative prior estimate."""

import math

from spm.data.fundamentals import eps_revision


def test_ordinary_cut_stays_negative():
    assert math.isclose(eps_revision(3.60, 4.00, positive_base=True), -0.10)


def test_negative_prior_estimate_is_missing():
    assert eps_revision(-2.0, -1.0, positive_base=True) is None
    assert eps_revision(-0.5, -1.0, positive_base=True) is None


def test_zero_prior_estimate_is_missing():
    assert eps_revision(1.0, 0.0, positive_base=True) is None


def test_other_windows_still_divide_by_a_negative_base():
    assert math.isclose(eps_revision(-2.0, -1.0), 1.0)
