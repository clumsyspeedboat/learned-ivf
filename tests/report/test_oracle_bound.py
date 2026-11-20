"""Perfect-router bound: greedy set cover on toy partitions with known answers."""
from __future__ import annotations

import numpy as np

from report.oracle_bound import csr_from_labels, oracle


def test_single_list_partition_costs_the_list_sizes():
    # points 0-5 in list 0 (6 points), 6-8 in list 1 (3 points); true neighbours of the query: 0,1,2,3,4,5,6,7,8,0
    ids, lst, sizes = csr_from_labels(np.array([0] * 6 + [1] * 3))
    gt = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 8]])
    assert oracle(ids, lst, sizes, gt, 10)[0] == 9           # both lists: 6 + 3 postings
    assert oracle(ids, lst, sizes, gt, 9)[0] == 9            # 9 of 10 still needs list 1 (j=6,7,8,9 are in list 1)


def test_cheapest_list_first_and_copies_help():
    # list 0 holds points 0..3 (cost 4), list 1 holds point 4 only (cost 1); with a copy of point 4 in list 0 the
    # oracle needs no second list.
    ids = np.array([0, 1, 2, 3, 4])
    lst = np.array([0, 0, 0, 0, 1])
    sizes = np.array([4, 1])
    gt = np.array([[0, 1, 2, 3, 4]])
    assert oracle(ids, lst, sizes, gt, 5)[0] == 5
    ids2, lst2, sizes2 = np.array([0, 1, 2, 3, 4, 4]), np.array([0, 0, 0, 0, 1, 0]), np.array([5, 1])
    assert oracle(ids2, lst2, sizes2, gt, 5)[0] == 5          # one list of 5 postings covers all
    assert oracle(ids2, lst2, sizes2, gt, 4)[0] == 5          # 4 of 5: the 5-posting list is still the cheapest cover
    ids3, lst3, sizes3 = csr_from_labels(np.array([0, 0, 1, 1, 1]))
    assert oracle(ids3, lst3, sizes3, np.array([[0, 1, 2, 3, 4]]), 2)[0] == 2  # best ratio: the 2-point list


def test_legacy_slug_is_derived_from_the_legacy_id_map():
    from report.oracle_bound import slug_of

    assert slug_of("legacy:LIVF+PQ").endswith("rivf-pq") and slug_of("legacy:LIVF+PQ").startswith("l")
    assert slug_of("legacy:LIVF+PQ") != slug_of("LIVF+PQ")
    assert slug_of("georecipe-pq") == "georecipe-pq" and slug_of("Grid-K-near-cent-fix") == "grid-k-near-cent-fix"
