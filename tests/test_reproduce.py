from __future__ import annotations

import numpy as np

from cp_phenotype import reproduce


def test_fresh_clusters_take_the_published_letter_they_overlap_most() -> None:
    published = np.array(["A"] * 4 + ["B"] * 2 + ["C"] * 3)
    fresh = np.array([2] * 4 + [0] * 2 + [1] * 3)
    assert reproduce.match_letters(fresh, published).tolist() == published.tolist()


def test_extra_fresh_clusters_get_new_letters() -> None:
    published = np.array(["A"] * 4 + ["B"] * 2)
    fresh = np.array([0, 0, 0, 1, 2, 2])
    assert reproduce.match_letters(fresh, published).tolist() == ["A", "A", "A", "C", "B", "B"]
