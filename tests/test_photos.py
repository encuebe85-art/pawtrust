"""The photo detector finds altered copies and leaves new photos alone."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from pawtrust.photos.alter import ALTERATIONS
from pawtrust.photos.evaluate import evaluate_scores
from pawtrust.photos.signatures import cosine_max, hamming_min, phash_pair


def scene(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (640, 480), tuple(int(x) for x in rng.integers(0, 255, 3)))
    d = ImageDraw.Draw(im)
    for _ in range(8):
        x, y = int(rng.integers(0, 600)), int(rng.integers(0, 440))
        d.ellipse((x, y, x + int(rng.integers(60, 300)), y + int(rng.integers(60, 300))),
                  fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return im


@pytest.fixture(scope="module")
def gallery():
    return [scene(i) for i in range(40)]


def test_every_alteration_returns_an_image(gallery):
    rng = np.random.default_rng(0)
    for name, fn in ALTERATIONS.items():
        out = fn(gallery[0], rng)
        assert isinstance(out, Image.Image) and out.size[0] > 10, name


def test_phash_matches_easy_copies(gallery):
    g = np.array([phash_pair(im)[0] for im in gallery], dtype=np.uint64)
    rng = np.random.default_rng(1)
    for name in ("mirror", "jpeg_low", "downscale"):
        q = np.array([phash_pair(ALTERATIONS[name](gallery[5], rng))], dtype=np.uint64)
        d, i = hamming_min(q, g)
        assert i[0] == 5 and d[0] <= 10, name


def test_hamming_of_identical_is_zero():
    h = np.array([np.uint64(123456789)], dtype=np.uint64)
    d, i = hamming_min(h, h)
    assert d[0] == 0 and i[0] == 0


def test_cosine_max_finds_same_vector():
    rng = np.random.default_rng(2)
    g = rng.normal(size=(20, 8)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    s, i = cosine_max(g[[3, 7]], g)
    assert list(i) == [3, 7] and np.allclose(s, 1, atol=1e-5)


def test_threshold_keeps_false_alarms_near_target():
    rng = np.random.default_rng(3)
    neg_c, neg_t = rng.integers(20, 40, 500), rng.integers(20, 40, 500)
    pos = rng.integers(0, 15, 100)
    res = evaluate_scores(pos, np.zeros(100, int), np.zeros(100, int), np.array(["x"] * 100), neg_c, neg_t,
                          higher_is_match=False)
    assert res["recall_all"] == 1.0 and res["false_alarm_rate_test"] <= 0.05


def test_near_pairs_finds_planted_duplicates():
    from pawtrust.photos.dedupe import near_pairs
    rng = np.random.default_rng(4)
    h = rng.integers(0, 2**63, size=500, dtype=np.int64).astype(np.uint64)
    h[10] = h[3]                                   # identical
    h[20] = h[7] ^ np.uint64(0b101)                # 2 bits apart
    pairs = {(i, j): d for i, j, d in near_pairs(h, 3)}
    assert pairs.get((3, 10)) == 0 and pairs.get((7, 20)) == 2


def test_corroboration_groups():
    import pandas as pd
    from pawtrust.photos.corroborate import corroborate
    pets = pd.DataFrame({
        "PetID": ["a", "b", "c", "d", "e", "f"], "Name": ["Milo", "Milo", "Kitty", "Rex", "Bob", "Tom"],
        "Type": [1, 1, 2, 1, 1, 1], "Age": [6] * 6, "Gender": [1, 1, 1, 1, 1, 2], "State": [1] * 6,
        "Quantity": [1] * 6, "Description": [None] * 6})
    pairs = pd.DataFrame({"pet_a": ["a", "c", "e"], "pet_b": ["b", "d", "f"], "kind": ["different_rescuers"] * 3})
    g = corroborate(pairs, pets)["group"].tolist()
    assert g == ["likely_cross_posting", "contradictory", "contradictory"]
