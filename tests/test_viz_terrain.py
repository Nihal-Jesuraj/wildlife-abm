"""Tests of wildlife.viz.terrain, the pixel-art renderer. Pure NumPy: no Streamlit, no browser.

What matters: the picture must be a faithful, deterministic function of the model's arrays (habitat decides
forest versus grass, animals become dots in the right cell, the origin is the lower-left corner), and
painting it must not touch any of the model's random streams.
"""
import io

import numpy as np
import pytest

pytest.importorskip("wildlife.viz.terrain")        # src/wildlife/viz/ deleted -> skip, do not fail

from conftest import make  # noqa: E402
from wildlife.viz import state, terrain  # noqa: E402

S = terrain.SCALE
P = terrain.PALETTE


def rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)])


def block(img, x, y, pad=0):
    """Pixels of park cell (x, y) (origin lower-left) in a row-0-is-top picture, optionally padded by cells."""
    h = img.shape[0] // S
    r0, r1 = max((h - 1 - y - pad) * S, 0), (h - y + pad) * S
    c0, c1 = max((x - pad) * S, 0), (x + 1 + pad) * S
    return img[r0:r1, c0:c1]


def count_close(img, colour, tol=14):
    return int((np.abs(img[..., :3].astype(int) - rgb(colour)).max(axis=-1) <= tol).sum())


def longest_run(mask):
    """Longest run of consecutive True pixels along any row or column."""
    best = 0
    for arr in (mask, mask.T):
        for row in arr:
            n = 0
            for value in row:
                n = n + 1 if value else 0
                best = max(best, n)
    return best


@pytest.fixture(scope="module")
def park():
    m = make(seed=0)
    return m, terrain.paint_terrain(m.habitat, m.params.station, m.params.entry_points, 0)


# ------------------------------------------------------------------------------------ static terrain
def test_shape_dtype_and_determinism(park):
    m, img = park
    assert img.shape == (40 * S, 40 * S, 3) and img.dtype == np.uint8
    again = terrain.paint_terrain(m.habitat, m.params.station, m.params.entry_points, 0)
    assert np.array_equal(img, again)
    other = terrain.paint_terrain(m.habitat, m.params.station, m.params.entry_points, 1)
    assert not np.array_equal(img, other)                         # a different seed paints a different valley


def test_painting_never_touches_the_models_random_streams():
    a, b = make(seed=3, policy="hot"), make(seed=3, policy="hot")
    for _ in range(3):
        terrain.paint_terrain(a.habitat, a.params.station, a.params.entry_points, 3)      # only `a` is painted
        terrain.terrain_uri(a.habitat, a.params.station, a.params.entry_points, 3)
    for _ in range(140):
        a.step()
        b.step()
    for name in ("env", "animal", "arrival", "poacher", "ranger"):
        assert getattr(a.streams, name).random() == getattr(b.streams, name).random(), name
    assert state.history(a).N.tolist() == state.history(b).N.tolist()


def test_land_cover_follows_habitat_quality(park):
    m, img = park
    hab = np.asarray(m.habitat)

    def mean_rgb(mask):
        return np.mean([block(img, x, y).reshape(-1, 3).mean(axis=0) for x, y in zip(*np.nonzero(mask))], axis=0)

    high, low = mean_rgb(hab > 0.85), mean_rgb(hab < 0.02)
    assert high.sum() < low.sum() - 150                            # forest is much darker than dry grass / rock
    assert high[1] > high[0] + 8 and high[1] > high[2] + 18        # and green
    assert low[0] > low[2] + 20                                    # golden or grey ground (never blue / green)


def test_palette_is_at_most_40_colours_and_the_picture_uses_only_them(park):
    _, img = park
    hexes = set()
    for value in P.values():
        hexes.update(value if isinstance(value, list) else [value])
    assert len(hexes) <= 40
    palette = {tuple(rgb(h)) for h in hexes}
    used = {tuple(int(v) for v in c) for c in np.unique(img.reshape(-1, 3), axis=0)}
    assert used <= palette and len(used) >= 20


def test_land_cover_proportions_and_habitat_correlation():
    for seed in (0, 1, 2):
        m = make(seed=seed)
        cm = terrain.class_map(m.habitat, seed, m.params.station)
        assert cm.shape == m.habitat.shape
        share = {name: float((cm == k).mean()) for k, name in enumerate(terrain.CLASS_NAMES)}
        assert 0.30 <= share["forest"] <= 0.45, share
        assert 0.08 <= share["cliff"] <= 0.15, share
        assert share["field"] <= 0.30, share
        assert 0.10 <= share["meadow"] <= 0.35, share
        corr = np.corrcoef((cm == terrain.FOREST).ravel(), np.asarray(m.habitat).ravel())[0, 1]
        assert corr > 0.5, (seed, corr)


def test_forest_edge_is_not_a_straight_axis_aligned_line():
    """The longest straight forest-to-non-forest edge on the full 360px map (excluding outer frame) is <= 1.5 cells."""
    for seed in (0, 1, 2):
        m = make(seed=seed)
        d = terrain._composition(m.habitat, seed, m.params.station)
        f = terrain._crop(d["forest"], d)
        hb_in = f[1:, :] & ~f[:-1, :]
        hb_out = ~f[1:, :] & f[:-1, :]
        vb_in = (f[:, 1:] & ~f[:, :-1]).T
        vb_out = (~f[:, 1:] & f[:, :-1]).T
        best = max(longest_run(hb_in), longest_run(hb_out), longest_run(vb_in), longest_run(vb_out))
        assert best <= int(1.5 * S), (seed, best)


def test_field_parcels_vary_in_size_and_only_some_are_striped():
    for seed in (0, 1):
        m = make(seed=seed)
        areas = terrain.parcel_areas(m.habitat, seed, m.params.station)
        assert len(areas) >= 40
        assert areas.std() / areas.mean() >= 0.5
        d = terrain._composition(m.habitat, seed, m.params.station)
        assert 0.25 <= float(d["stripe"].mean()) <= 0.55
    lum = [0.299 * rgb(c)[0] + 0.587 * rgb(c)[1] + 0.114 * rgb(c)[2] for c in P["gold"]]
    for light, dark in zip(lum[1:4], lum[0:3]):
        assert abs(light - dark) / max(light, dark) <= 0.12


def test_origin_is_lower_left_station_and_gates_are_where_the_model_says(park):
    m, img = park
    sx, sy = m.params.station
    roof = sum(count_close(block(img, sx, sy, pad=1), c, 10) for c in (P["roof"], P["roof_hi"], P["roof_lo"]))
    assert roof >= 20                                             # the red-roofed station sits on the station cell
    assert count_close(img[: 3 * S], P["roof"], 10) == 0           # and nowhere else near the top edge
    gate = lambda part: sum(count_close(part, c, 10) for c in (P["wood"], P["wood_hi"]))
    h = img.shape[0]
    assert gate(img[h - 2 * S:, 18 * S:22 * S]) > 0                # entry (20, 0): bottom centre (y grows upwards)
    assert gate(img[:2 * S, 18 * S:22 * S]) > 0                    # entry (20, 39): top centre
    assert gate(img[18 * S:22 * S, :2 * S]) > 0                    # entry (0, 20): left middle
    assert gate(img[18 * S:22 * S, -2 * S:]) > 0                   # entry (39, 20): right middle
    assert gate(img[8 * S:12 * S, 8 * S:12 * S]) == 0              # not in the middle of the park


def test_trails_connect_the_entries_to_the_station(park):
    _, img = park
    assert count_close(img, P["trail"], 6) > 600                   # dirt trail pixels exist (4 winding paths)
    left_mid = img[19 * S:21 * S, 2 * S:6 * S]                     # near the west entry the trail is on the way in
    assert count_close(left_mid, P["trail"], 18) + count_close(left_mid, P["trail_edge"], 18) > 0


def test_terrain_uri_is_cached_and_is_a_png(park):
    m, _ = park
    a = terrain.terrain_uri(m.habitat, m.params.station, m.params.entry_points, 0)
    b = terrain.terrain_uri(m.habitat.copy(), m.params.station, m.params.entry_points, 0)
    assert a is b and a.startswith("data:image/png;base64,")      # SAME object: an unchanged widget value is never re-sent
    assert terrain.terrain_uri(m.habitat, m.params.station, m.params.entry_points, 1) != a
    assert len(a) > 40_000


def test_png_encoder_roundtrip_rgb_and_rgba():
    import matplotlib.image as mpimg
    rng = np.random.default_rng(0)
    for ch in (3, 4):
        arr = rng.integers(0, 256, size=(40, 40, ch), dtype=np.uint8)
        data = terrain.png_bytes(arr)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        back = mpimg.imread(io.BytesIO(data), format="png")
        assert back.shape[2] == ch and np.array_equal(np.rint(back * 255).astype(np.uint8), arr)
    with pytest.raises(ValueError):
        terrain.png_bytes(np.zeros((4, 4, 2), np.uint8))


# ------------------------------------------------------------------------------------ dynamic layer
def zero_layers():
    return {"habitat": np.zeros((40, 40)), "animals": np.zeros((40, 40), np.int64), "risk": np.zeros((40, 40)),
            "threat": np.zeros((40, 40)), "visits": np.zeros((40, 40), np.int64), "kills": np.zeros((40, 40), np.int64)}


NO_OVERLAYS = terrain.OverlayFlags(False, False, False, False, False)


def test_dynamic_layer_is_transparent_when_there_is_nothing_to_draw():
    img = terrain.paint_dynamic(zero_layers(), terrain.OverlayFlags())
    assert img.shape == (40 * S, 40 * S, 4) and img.dtype == np.uint8 and img[..., 3].max() == 0


def test_animals_are_dots_in_their_own_cell_and_origin_is_lower_left():
    L = zero_layers()
    L["animals"][3, 7] = 2
    img = terrain.paint_dynamic(L, NO_OVERLAYS)
    rows, cols = np.nonzero(img[..., 3])
    assert len(rows) >= 6
    assert rows.min() >= (39 - 7) * S and rows.max() < (40 - 7) * S      # y = 7 counts up from the bottom
    assert cols.min() >= 3 * S and cols.max() < 4 * S
    assert count_close(img, P["animal"], 4) >= 6                         # light body dots
    assert np.array_equal(img, terrain.paint_dynamic(L, NO_OVERLAYS))    # herds do not jitter between frames


def test_animal_is_a_7x5_outlined_deer_with_two_mirrored_variants():
    L = zero_layers()
    L["animals"][10, 10] = 1
    img = terrain.paint_dynamic(L, NO_OVERLAYS)
    opaque = img[..., 3] == 255
    rows, cols = np.nonzero(opaque)
    assert rows.max() - rows.min() + 1 == 5 and cols.max() - cols.min() + 1 == 7
    assert count_close(img, P["animal"], 4) >= 6
    assert count_close(img, P["animal_shadow"], 4) >= 4
    assert count_close(img, P["animal_rump"], 4) >= 1

    cells = [(x, y) for x in range(40) for y in range(40)]
    right = [c for c in cells if terrain._hash2(np.array([c[0]]), np.array([c[1]]), 41)[0] < 0.5]
    left = [c for c in cells if terrain._hash2(np.array([c[0]]), np.array([c[1]]), 41)[0] >= 0.5]

    def sprite(cell):
        layers = zero_layers()
        layers["animals"][cell] = 1
        m = terrain.paint_dynamic(layers, NO_OVERLAYS)[..., 3] == 255
        r, c = np.nonzero(m)
        return m[r.min():r.max() + 1, c.min():c.max() + 1]

    a, b = sprite(right[0]), sprite(left[0])
    assert np.array_equal(a, b[:, ::-1])                              # the second variant is the mirror image


def test_animal_sprites_are_capped_per_cell_and_stay_inside_cells(park):
    L = zero_layers()
    L["animals"][10, 10] = 50
    img = terrain.paint_dynamic(L, NO_OVERLAYS)
    assert 0 < int((img[..., 3] == 255).sum()) <= terrain.MAX_SPRITES * 7 * 5
    assert 0 < int((img[..., 3] > 0).sum()) <= terrain.MAX_SPRITES * 7 * 5 + 80
    m, _ = park
    for _ in range(30):
        m.step()
    real = state.layers(m)
    img = terrain.paint_dynamic(real, NO_OVERLAYS)
    rows, cols = np.nonzero(img[..., 3])
    cell_x, cell_y = cols // S, 39 - rows // S
    assert (real["animals"][cell_x, cell_y] > 0).all()                   # every dot belongs to a populated cell


def test_overlays_tint_their_cells_and_stay_local():
    L = zero_layers()
    L["risk"][5, 5] = 2.0
    L["kills"][8, 2] = 3
    img = terrain.paint_dynamic(L, terrain.OverlayFlags(risk=True, kills=True, detection=False))
    r = block(img, 5, 5)
    mid = S // 2
    assert r[mid, mid, 3] > 100                                          # the risk field is strongest at the cell centre
    alpha = r[mid, mid, 3] / 255.0                                       # stored premultiplied: un-blend to check the hue
    assert np.abs(r[mid, mid, :3].astype(float) / alpha - rgb(P["risk"])).max() <= 30
    k = block(img, 8, 2)
    assert (k[..., 3] == 255).sum() >= 9                                 # a small opaque cross marks the kill site
    assert count_close(k, P["kills"], 2) >= 9
    # smooth overlays bleed a little into the neighbours but never across the park
    assert img[: 20 * S, :, 3].max() == 0                                # nothing in the far half
    assert img[:, : 2 * S, 3].max() == 0 and img[:, 12 * S:, 3].max() == 0
    assert img[..., 3].sum() < 2 * S * S * 255                           # and stay compact
    off = terrain.paint_dynamic(L, NO_OVERLAYS)
    assert off[..., 3].max() == 0
    L["visits"][1, 1] = 5
    L["threat"][2, 2] = 1.0
    both = terrain.paint_dynamic(L, terrain.OverlayFlags(threat=True, visits=True, kills=False, detection=False))
    assert block(both, 1, 1)[mid, mid, 3] > 60 and block(both, 2, 2)[mid, mid, 3] > 100


def test_overlays_are_banded_and_dithered_not_smooth():
    L = zero_layers()
    L["risk"][10, 10] = 1.0
    L["risk"][11, 10] = 0.6
    img = terrain.paint_dynamic(L, terrain.OverlayFlags(risk=True, kills=False, detection=False))
    levels = np.unique(img[..., 3])
    assert 2 <= int((levels > 0).sum()) <= 8                          # a handful of hard bands
    assert np.all(np.diff(np.sort(levels)) % 16 == 0)                 # quantised, never a smooth gradient


def test_kill_cross_is_drawn_above_deer_and_shows_digit_for_3_plus():
    L = zero_layers()
    L["animals"][12, 12] = 6
    L["kills"][12, 12] = 4
    img = terrain.paint_dynamic(L, terrain.OverlayFlags(False, False, False, False, True))
    k = block(img, 12, 12)
    assert count_close(k, P["kills"], 2) >= 9
    assert count_close(k, P["cream"], 2) >= 10


def test_marker_wcag_contrast_ratios_against_median_land_classes():
    from wildlife.viz import symbols

    def rel_lum(hex_c):
        h = hex_c.lstrip("#")
        vals = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def wcag(c1, c2):
        l1, l2 = rel_lum(c1), rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    medians = {
        "forest": P["forest"][2],
        "meadow": P["meadow"][2],
        "field": P["gold"][1],
        "rock": P["rock"][2],
        "water": P["water"],
    }
    ring_dark = symbols.SVG_COLOURS["ring_dark"]
    ring_cream = symbols.SVG_COLOURS["ring_cream"]
    for lc in medians.values():
        assert max(wcag(ring_dark, lc), wcag(ring_cream, lc)) >= 3.0
        assert max(wcag(P["animal"], lc), wcag(P["animal_shadow"], lc)) >= 2.0
    for key in ("SEARCH", "HUNT", "FLEE", "team", "evidence", "kill"):
        assert wcag(symbols.SVG_COLOURS[key], ring_dark) >= 3.0


def test_per_frame_layer_is_far_smaller_than_the_static_terrain(park):
    m, img = park
    for _ in range(40):
        m.step()
    dyn = terrain.png_bytes(terrain.paint_dynamic(state.layers(m), terrain.OverlayFlags(True, True, True, True, True)))
    static = terrain.png_bytes(img)
    assert len(dyn) < 40_000 and len(dyn) < len(static) / 3          # the heavy picture is sent once, the light one per frame
