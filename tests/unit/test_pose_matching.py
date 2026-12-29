"""Feature extraction, matching and track selection, on images and descriptors with known answers."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from d2m.pose.features import (
    calibrate_initial_fov_from_equator,
    extract_cross_lens_equator_matches,
    extract_rootsift,
    match_features_mutual,
    select_balanced_tracks,
    select_stratified_tracks,
)

pytestmark = pytest.mark.unit

SIZE = 512
FOV_DEG = 194.0
FOCAL = SIZE / 2 / math.radians(FOV_DEG / 2)
CENTRE = (SIZE - 1) / 2
# The bottom lens is the top one turned half way about its x axis.
BOTTOM_FROM_TOP = np.diag([1.0, -1.0, -1.0])


@pytest.fixture(scope="module")
def fisheye_pair() -> tuple[np.ndarray, np.ndarray]:
    """Both lenses looking at the same distant panorama, through an ideal lens of FOV_DEG."""
    noise = np.random.default_rng(3).integers(0, 255, (128, 256, 3), dtype=np.uint8)
    panorama = cv2.resize(noise, (2048, 1024), interpolation=cv2.INTER_CUBIC)
    v, u = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    x, y = u - CENTRE, v - CENTRE
    r = np.maximum(np.hypot(x, y), 1e-9)
    theta = r / FOCAL
    lens = np.stack([x / r * np.sin(theta), y / r * np.sin(theta), np.cos(theta)], -1)
    images = []
    for to_top in (np.eye(3), BOTTOM_FROM_TOP.T):
        d = lens @ to_top.T
        lon = (np.arctan2(d[..., 1], d[..., 0]) / (2 * math.pi) % 1.0) * 2047
        lat = np.arccos(np.clip(d[..., 2], -1, 1)) / math.pi * 1023
        images.append(cv2.remap(panorama, lon.astype(np.float32), lat.astype(np.float32), cv2.INTER_LINEAR))
    return images[0], images[1]


def test_rootsift_stays_in_the_lens_circle_and_outside_the_mask(fisheye_pair) -> None:
    mask = np.ones((SIZE, SIZE), dtype=bool)
    mask[:, : SIZE // 2] = False
    uv, bearings, desc = extract_rootsift(fisheye_pair[0], f=FOCAL, max_features=500, custom_mask=mask)
    assert len(uv) > 100
    assert np.hypot(*(uv - CENTRE).T).max() <= 0.94 * SIZE / 2 + 1
    assert uv[:, 0].min() >= SIZE // 2 - 1
    np.testing.assert_allclose(np.linalg.norm(bearings, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-4)
    angle = np.arccos(np.clip(bearings[:, 2], -1, 1))
    np.testing.assert_allclose(angle * FOCAL, np.hypot(*(uv - CENTRE).T), atol=0.01)


def test_rootsift_on_a_blank_image_finds_nothing() -> None:
    uv, bearings, desc = extract_rootsift(np.zeros((64, 64), np.uint8))
    assert uv.shape == (0, 2) and bearings.shape == (0, 3) and desc.shape == (0, 128)


def test_matching_recovers_a_shuffle_and_rejects_ambiguity() -> None:
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(size=(60, 128))).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    order = rng.permutation(60)
    i, j = match_features_mutual(a, a[order])
    assert len(i) == 60
    np.testing.assert_array_equal(order[j], i)
    twice = np.concatenate([a, a[:1]])  # feature 0 now has two equally good partners
    i, _ = match_features_mutual(a, twice)
    assert sorted(i) == list(range(1, 60))
    assert len(match_features_mutual(a[:1], a)[0]) == 0


def test_field_of_view_is_found_from_the_overlap(fisheye_pair) -> None:
    fov, shift = calibrate_initial_fov_from_equator([fisheye_pair], BOTTOM_FROM_TOP)
    assert fov == pytest.approx(FOV_DEG, abs=0.75)
    assert shift < 2.0
    assert calibrate_initial_fov_from_equator([], BOTTOM_FROM_TOP) == (195.0, 0.0)


def test_cross_lens_matches_point_the_same_way(fisheye_pair) -> None:
    lens = {"f": FOCAL, "cx": CENTRE, "cy": CENTRE}
    matches = extract_cross_lens_equator_matches([(4, *fisheye_pair)], BOTTOM_FROM_TOP, lens, lens, SIZE)
    assert len(matches) > 20
    assert {m[0] for m in matches} == {4}
    uv = np.array([m[1:] for m in matches])

    def rays(p: np.ndarray) -> np.ndarray:
        d = p - CENTRE
        r = np.linalg.norm(d, axis=1, keepdims=True)
        return np.concatenate([d / r * np.sin(r / FOCAL), np.cos(r / FOCAL)], 1)

    cosine = (rays(uv[:, :2]) @ BOTTOM_FROM_TOP.T * rays(uv[:, 2:])).sum(1)
    assert np.degrees(np.median(np.arccos(np.clip(cosine, -1, 1)))) < 0.5
    assert extract_cross_lens_equator_matches([], BOTTOM_FROM_TOP, lens, lens, SIZE) == []


def _track(keyframe: int, lens: int, length: int) -> list[tuple[int, int, float, float]]:
    return [(keyframe + i, lens, 0.0, 0.0) for i in range(length)]


def test_stratified_selection_covers_weak_keyframes_first() -> None:
    crowded = [_track(0, 0, 6) for _ in range(100)]
    lonely = [_track(8, 1, 2) for _ in range(5)]
    chosen = select_stratified_tracks(crowded + lonely, 10, max_tracks=20, min_obs_per_cam=10)
    assert len(chosen) == 20
    assert sum(t[0][0] == 8 for t in chosen) == 5
    assert select_stratified_tracks([], 10) == []


def test_balanced_selection_keeps_every_time_and_lens() -> None:
    tracks = [_track(kf, lens, 2 + i) for lens in (1, 0) for kf in range(5) for i in range(10)]
    chosen = select_balanced_tracks(tracks, 20)
    assert {(t[0][0], t[0][1]) for t in chosen} == {(kf, lens) for kf in range(5) for lens in (0, 1)}
    assert min(len(t) for t in chosen) == 10  # the longest two of each group
    assert select_balanced_tracks(tracks, 0) == []
    assert select_balanced_tracks(tracks, 1000) == tracks
