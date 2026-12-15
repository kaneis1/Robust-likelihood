"""Week of 15 Dec (docs/week_dec15_plan.md): bin widths, outlier tags, references, negation units, augmentation."""

from __future__ import annotations

import math
import random

import pytest


def test_bin_widths_follow_the_frozen_rule_and_w1_is_six_bins():
    from robust_likelihood.multiwoz.dec_binning import centres_for, edges_for, scheme
    from robust_likelihood.multiwoz.typv0 import centres

    assert edges_for(1.0) == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert scheme(1.0)["centres"] == centres((-2.0, -1.0, 0.0, 1.0, 2.0)) == [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    assert edges_for(3.0) == [0.0] and centres_for([0.0], 3.0) == [-1.5, 1.5]
    assert edges_for(2.0) == [-2.0, 0.0, 2.0] and centres_for(edges_for(2.0), 2.0) == [-3.0, -1.0, 1.0, 3.0]
    assert len(edges_for(0.1)) == 41 and len(edges_for(0.25)) == 17
    shifted = scheme(0.5, 0.2)
    assert shifted["edges"][0] == pytest.approx(-1.8) and shifted["centres"][0] == pytest.approx(-2.05)


def test_tv_flip_is_the_zero_one_flip_without_ties_and_splits_tie_mass():
    from robust_likelihood.multiwoz.dec_binning import category, top_set, tv_flip

    assert tv_flip(frozenset({0}), frozenset({1})) == 1.0
    assert tv_flip(frozenset({0}), frozenset({0})) == 0.0
    assert tv_flip(frozenset({0}), frozenset({0, 1})) == pytest.approx(0.5)
    assert tv_flip(frozenset({0, 1}), frozenset({2, 3})) == pytest.approx(1.0)
    assert top_set([1.0, 3.0, 3.0]) == frozenset({1, 2})
    assert category(frozenset({0}), frozenset({1})) == "edge"
    assert category(frozenset({0}), frozenset({0, 1})) == "tie"
    assert category(frozenset({0, 1}), frozenset({2})) == "both"


def test_edge_probability_is_the_random_offset_expectation():
    from robust_likelihood.multiwoz.dec_binning import edge_probability, edges_for

    edges = edges_for(1.0)
    assert edge_probability(0.1, 0.4, 1.0, edges) == pytest.approx(0.3)
    assert edge_probability(0.0, 1.5, 1.0, edges) == pytest.approx(1.0)
    assert edge_probability(5.0, 5.5, 1.0, edges) == 0.0  # beyond every edge, whatever the offset
    rng = random.Random(0)
    low, high, width = -0.3, 0.45, 0.5
    shifted = edges_for(width)
    hits = 0
    for _ in range(20000):
        offset = rng.uniform(0, width)
        hits += any(low < edge + offset <= high for edge in shifted)
    assert edge_probability(low, high, width, shifted) == pytest.approx(hits / 20000, abs=0.02)


def test_outlier_tags_read_negations_typos_and_other_domains():
    from robust_likelihood.clips.perturb import NEGATIONS
    from robust_likelihood.multiwoz.dec_outliers import OTHER_DOMAIN, hyp_class, natural_typo, negates

    assert negates("I don't care about the price.", NEGATIONS) and not negates("Indian food please", NEGATIONS)
    lexicon = frozenset({"i", "want", "a", "cheap", "restaurant", "restuarant", "food"})
    assert natural_typo("I want a cheap restuarant", lexicon)  # in the lexicon, but a known misspelling
    assert natural_typo("I want a chaep restaurant", lexicon) and not natural_typo("I want a cheap restaurant", lexicon)
    assert OTHER_DOMAIN.search("I also need a taxi") and not OTHER_DOMAIN.search("I need a restaurant")
    assert [hyp_class(key) for key in ("G|expl", "minus:food|impl", "broad|impl", "ctrl:contra", "ctrl:tie2")] == [
        "G", "minus", "broad", "contra", "tie"]


def test_enrichment_ratio_compares_the_top_share_with_the_overall_share():
    from robust_likelihood.multiwoz.claim1 import ItemBoot
    from robust_likelihood.multiwoz.dec_outliers import enrichment, jaccard

    pairs = [(f"i{n}", "G|impl") for n in range(10)]
    tags = {pair: ({"x"} if n < 2 else set()) for n, pair in enumerate(pairs)}
    found = enrichment(pairs, set(pairs[:2]), tags, ItemBoot([item for item, _ in pairs], 50, 1))
    assert found["x"]["share_top"] == 1.0 and found["x"]["share_all"] == 0.2 and found["x"]["ratio"] == 5.0
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5 and math.isclose(jaccard(set(), set()), 0.0)
