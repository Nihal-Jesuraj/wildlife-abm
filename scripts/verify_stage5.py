#!/usr/bin/env python3
"""Stage 5 verification, evidence sheet generation, browser capture, and zip packager."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildlife.fields import draw_hotspot_centres, make_habitat
from wildlife.params import Params
from wildlife.streams import make_streams
from wildlife.viz import symbols, terrain, web


def _font(size: int = 12, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _rel_lum(hex_c: str) -> float:
    h = hex_c.lstrip("#")
    vals = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _wcag(c1: str, c2: str) -> float:
    l1, l2 = _rel_lum(c1), _rel_lum(c2)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def make_habitat_only(seed: int = 0) -> tuple[Params, np.ndarray]:
    p = Params()
    st = make_streams(seed)
    centres = draw_hotspot_centres(p, st.env)
    return p, make_habitat(p, centres)


def print_contrast_and_metrics() -> None:
    P = terrain.PALETTE
    medians = {
        "forest": P["forest"][2],
        "meadow": P["meadow"][2],
        "field": P["gold"][1],
        "rock": P["rock"][2],
        "water": P["water"],
    }
    ring_dark = symbols.SVG_COLOURS["ring_dark"]
    ring_cream = symbols.SVG_COLOURS["ring_cream"]

    print("\n=== WCAG CONTRAST TABLE (RINGS & DEER VS MEDIAN LAND CLASSES) ===")
    print(f"{'Class':<8} {'Hex':<9} {'DarkRing':>9} {'CreamHalo':>10} {'BestRing':>9} {'DeerTan':>8} {'DeerInk':>8} {'BestDeer':>9}")
    for name, lc in medians.items():
        cd, cc = _wcag(ring_dark, lc), _wcag(ring_cream, lc)
        dt, di = _wcag(P["animal"], lc), _wcag(P["animal_shadow"], lc)
        assert max(cd, cc) >= 3.0, f"Ring contrast failed on {name}"
        assert max(dt, di) >= 2.0, f"Deer contrast failed on {name}"
        print(f"{name:<8} {lc:<9} {cd:8.2f}:1 {cc:9.2f}:1 {max(cd, cc):8.2f}:1 {dt:7.2f}:1 {di:7.2f}:1 {max(dt, di):8.2f}:1")

    print("\n=== WCAG CONTRAST TABLE (MARKER FILLS VS DARK OUTER RING) ===")
    for key in ("SEARCH", "HUNT", "FLEE", "team", "target", "evidence", "kill"):
        hx = symbols.SVG_COLOURS[key]
        ratio = _wcag(hx, ring_dark)
        assert ratio >= 3.0, f"Fill contrast failed on {key}"
        print(f"{key:<10} {hx:<9} -> {ratio:5.2f}:1")


def generate_evidence_sheets() -> None:
    docs = ROOT / "docs"
    bg_col = (246, 243, 233)
    f_title, f_head, f_body, f_mono = _font(17, True), _font(13, True), _font(11, False), _font(11, False)

    # 1. docs/terrain_before_after.png (keep top "Before" row, refresh bottom "After" row)
    tba_path = docs / "terrain_before_after.png"
    tba = Image.open(tba_path).convert("RGB")
    draw_tba = ImageDraw.Draw(tba)
    draw_tba.rectangle([0, 800, tba.width, tba.height], fill=bg_col)
    draw_tba.text(
        (18, 806),
        "After (Stage 1-4: 38-colour indexed palette <= 40, forest L ~ 48, domain-warped edges <= 1.5 cells, lifted valley, blue stream)",
        fill=(44, 42, 33),
        font=f_head,
    )
    for seed, x0 in zip((0, 1, 2), (18, 754, 1490)):
        p, hab = make_habitat_only(seed)
        img = terrain.paint_terrain(hab, p.station, p.entry_points, seed)
        tba.paste(Image.fromarray(img).resize((720, 720), resample=Image.NEAREST), (x0, 834))
        draw_tba.rectangle([x0 - 1, 833, x0 + 720, 1554], outline=(180, 170, 150), width=1)
    draw_tba.text(
        (18, 1572),
        "Seeds 0, 1, 2 at 2x nearest-neighbour (720x720 each): forest 41-42% (median L 47.9, p5 28.2, p95 90.1), cliffs 10-11%, fields 27%, meadow 20-22%; max straight forest edge 10-12 px (<= 1.5 cells).",
        fill=(90, 84, 72),
        font=f_body,
    )
    tba.save(tba_path, optimize=True)

    # 2. docs/terrain_crops.png (6 labelled 4x crops of D artefacts, stream/bridge, border warp)
    p0, hab0 = make_habitat_only(0)
    img0 = terrain.paint_terrain(hab0, p0.station, p0.entry_points, 0)
    d0 = terrain._composition(hab0, 0, p0.station)
    f0 = terrain._crop(d0["forest"], d0)
    c0 = terrain._crop(d0["cliff"], d0)
    g0 = terrain._crop(d0["field"], d0)
    m0 = terrain._crop(d0["meadow"], d0)

    def best_win(mask: np.ndarray, win: int = 72) -> tuple[int, int]:
        best_s, best_rc = -1.0, (0, 0)
        for r in range(10, 360 - win - 10, 4):
            for c in range(10, 360 - win - 10, 4):
                s = float(mask[r:r + win, c:c + win].mean())
                if s > best_s:
                    best_s, best_rc = s, (r, c)
        return best_rc

    win, scale4 = 72, 4
    cw = win * scale4
    r_ham = max(0, min(360 - win, (39 - p0.station[1]) * 9 - win // 2 + 4))
    c_ham = max(0, min(360 - win, p0.station[0] * 9 - win // 2 + 4))
    best_b_s, best_b_rc = -1.0, (0, 0)
    for r in range(0, 360 - win + 1, 4):
        for c in (0, 360 - win):
            sc = 1.0 - abs(float(f0[r:r + win, c:c + win].mean()) - 0.55)
            if sc > best_b_s:
                best_b_s, best_b_rc = sc, (r, c)

    crops = [
        ("1. Hamlet, Yard & Fenced Gardens (no stippled discs)", (r_ham, c_ham)),
        ("2. Field Parcels & Soft Olive Hedgerows", best_win(g0, win)),
        ("3. Cliffs: 4 Rock Bands & Scree (no grey rectangles)", best_win(c0, win)),
        ("4. Structured Meadow, Tufts & Footpaths", best_win(m0, win)),
        ("5. Southern Blue Stream, Pale Banks & Plank Bridge", (360 - win, 180 - win // 2)),
        ("6. Domain-Warped Forest Edge & Map Border (no strip)", best_b_rc),
    ]
    pad, hdr = 22, 34
    tc = Image.new("RGB", (pad + 2 * (cw + pad), 64 + 3 * (cw + hdr + pad)), bg_col)
    dt = ImageDraw.Draw(tc)
    dt.text((pad, 16), "Terrain Detail Verification - 4x Nearest-Neighbour Crops (Seed 0, 72x72 px -> 288x288 px)", fill=(44, 42, 33), font=f_title)
    dt.text((pad, 38), "Verifying D artefacts (hamlet, hedges, cliffs, meadow), E stream/bridge, and B border warp.", fill=(90, 84, 72), font=f_body)
    for idx, (lbl, (r0, c0_x)) in enumerate(crops):
        x = pad + (idx % 2) * (cw + pad)
        y = 64 + (idx // 2) * (cw + hdr + pad)
        dt.text((x, y), lbl, fill=(44, 42, 33), font=f_head)
        tc.paste(Image.fromarray(img0[r0:r0 + win, c0_x:c0_x + win]).resize((cw, cw), resample=Image.NEAREST), (x, y + 20))
        dt.rectangle([x - 1, y + 19, x + cw, y + 20 + cw], outline=(160, 150, 130), width=1)
    tc.save(docs / "terrain_crops.png", optimize=True)

    # 3. docs/sprites_and_contrast_evidence.png (6x deer, all 5 land classes, 2x legend swatches)
    ev = Image.new("RGB", (1240, 960), bg_col)
    de = ImageDraw.Draw(ev)
    de.text((24, 18), "6x Deer Herd, Kill Cross + 3+ Digit, Multi-Terrain Contrast & Shared Legend", fill=(44, 42, 33), font=f_title)

    L_demo = {
        "habitat": np.full((8, 6), 0.9),
        "animals": np.zeros((8, 6), dtype=np.int64),
        "risk": np.zeros((8, 6)),
        "threat": np.zeros((8, 6)),
        "visits": np.zeros((8, 6), dtype=np.int64),
        "kills": np.zeros((8, 6), dtype=np.int64),
    }
    L_demo["animals"][1, 3] = 1
    L_demo["animals"][3, 3] = 1
    L_demo["animals"][5, 3] = 6
    L_demo["kills"][2, 1] = 1
    L_demo["kills"][5, 1] = 4
    dyn_demo = terrain.paint_dynamic(L_demo, terrain.OverlayFlags(False, False, False, False, True))
    comp_demo = Image.alpha_composite(
        Image.fromarray(img0[20:20 + 6 * 9, 20:20 + 8 * 9]).convert("RGBA"),
        Image.fromarray(dyn_demo, mode="RGBA"),
    ).convert("RGB")
    ev.paste(comp_demo.resize((8 * 9 * 6, 6 * 9 * 6), resample=Image.NEAREST), (24, 58))
    de.rectangle([23, 57, 24 + 432, 58 + 324], outline=(160, 150, 130), width=1)
    de.text((24, 388), "6x zoom: single R/L deer, 6-deer herd + clearing, 1-kill cross, 4-kill cross + digit.", fill=(90, 84, 72), font=f_body)

    # Multi-terrain strip across all 5 median land colours
    P = terrain.PALETTE
    medians = [("Forest", P["forest"][2]), ("Meadow", P["meadow"][2]), ("Field", P["gold"][1]), ("Rock", P["rock"][2]), ("Water", P["water"])]
    for idx_l, (lname, lhex) in enumerate(medians):
        rgb_l = tuple(int(lhex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        strip = Image.new("RGBA", (9 * 9, 3 * 9), rgb_l + (255,))
        strip.alpha_composite(Image.fromarray(symbols.swatch_rgba("deer"), mode="RGBA"), (1 * 9 + 1, 1 * 9 + 2))
        strip.alpha_composite(Image.fromarray(symbols.swatch_rgba("kill_cross"), mode="RGBA"), (2 * 9 + 1, 1 * 9 + 1))
        strip.alpha_composite(Image.fromarray(symbols.swatch_rgba("kill_cross"), mode="RGBA"), (3 * 9 + 0, 1 * 9 + 0))
        strip.alpha_composite(Image.fromarray(symbols.kill_digit_rgba("4"), mode="RGBA"), (3 * 9 + 4, 1 * 9 + 2))
        bx = 490 + (idx_l % 2) * 360
        by = 58 + (idx_l // 2) * 112
        de.text((bx, by), f"{lname} ({lhex})", fill=(44, 42, 33), font=f_head)
        ev.paste(strip.convert("RGB").resize((9 * 9 * 3, 3 * 9 * 3), resample=Image.NEAREST), (bx, by + 18))

    # Grouped legend 2x swatches
    de.text((24, 430), "Grouped Legend Swatches (2x Pixelated Raster Sprites from symbols.py)", fill=(44, 42, 33), font=f_head)
    de.rectangle([24, 454, 1216, 936], fill=(255, 253, 247), outline=(217, 205, 181), width=1)
    for g_idx, (g_head, items) in enumerate(web.LEGEND_GROUPS):
        cx_g = 42 + (g_idx % 3) * 385
        cy_g = 470 + (g_idx // 3) * 225
        de.text((cx_g, cy_g), g_head.upper(), fill=(109, 102, 87), font=f_head)
        iy = cy_g + 24
        for kind_type, kind_key, label, _ in items:
            if kind_type == "raster":
                sw = Image.fromarray(symbols.swatch_rgba(kind_key), mode="RGBA")
                sw2 = sw.resize((sw.width * 2, sw.height * 2), resample=Image.NEAREST)
                box = Image.new("RGBA", (28, 22), (255, 253, 247, 255))
                box.alpha_composite(sw2, (max(0, (28 - sw2.width) // 2), max(0, (22 - sw2.height) // 2)))
                ev.paste(box.convert("RGB"), (cx_g, iy - 2))
            de.text((cx_g + 34, iy + 2), label, fill=(44, 42, 33), font=f_body)
            iy += 24
    ev.save(docs / "sprites_and_contrast_evidence.png", optimize=True)


def run_pytest() -> None:
    print("\n=== RUNNING PYTEST SUITE ===")
    subprocess.run([sys.executable, "-m", "pytest", "-v"], cwd=ROOT, check=True)


def capture_live_browser() -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed; skipping headless browser capture.")
        return

    port = 8519
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(40):
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except Exception:
                time.sleep(0.5)

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(url, wait_until="networkidle")
            page.wait_for_selector(".wlf-map", timeout=15000)

            # Advance to tick 400 (+100 x 4)
            btn_100 = page.get_by_role("button", name="+100")
            for _ in range(4):
                btn_100.click()
                page.wait_for_timeout(1200)

            # Check overflow at 1280x720 and 1920x1080
            for w, h in ((1280, 720), (1920, 1080)):
                page.set_viewport_size({"width": w, "height": h})
                page.wait_for_timeout(400)
                overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
                assert not overflow, f"Horizontal overflow detected at {w}x{h}"
                print(f"PASS: zero horizontal overflow at {w}x{h}")

            # Capture Standard (360 px) and Large (720 px) at tick 400 into docs/live_midrun.png
            page.set_viewport_size({"width": 1280, "height": 900})
            page.wait_for_timeout(400)
            p_std = ROOT / "docs/_tmp_std.png"
            p_lrg = ROOT / "docs/_tmp_lrg.png"
            page.screenshot(path=str(p_std), full_page=True)

            page.get_by_text("Large (720 px)").click()
            page.wait_for_timeout(600)
            page.screenshot(path=str(p_lrg), full_page=True)

            im1, im2 = Image.open(p_std).convert("RGB"), Image.open(p_lrg).convert("RGB")
            comb = Image.new("RGB", (max(im1.width, im2.width), im1.height + im2.height + 16), (246, 243, 233))
            comb.paste(im1, (0, 0))
            comb.paste(im2, (0, im1.height + 16))
            comb.save(ROOT / "docs/live_midrun.png", optimize=True)
            p_std.unlink(missing_ok=True)
            p_lrg.unlink(missing_ok=True)
            browser.close()
            print("Saved updated: docs/live_midrun.png (tick 400, Standard 360 px + Large 720 px)")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def update_readme_and_zip() -> None:
    readme = ROOT / "README.md"
    txt = readme.read_text(encoding="utf-8")
    old = "uses a 27-colour subset of the 32-colour palette, with forest 42 %, cliffs\n8-11 %, fields 27 % and meadow 21 %. Labelled 4x crops are in `docs/terrain_crops.png`."
    new = "uses a 38-colour indexed palette (<= 40), with forest 41-42 %, cliffs\n10-11 %, fields 27 % and meadow 20-22 %. Labelled 4x crops are in `docs/terrain_crops.png` and sprite/WCAG sheets in `docs/sprites_and_contrast_evidence.png`."
    if old in txt:
        readme.write_text(txt.replace(old, new), encoding="utf-8")

    out_zip = ROOT.parent / "wildlife-abm-final.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if any(part in {".venv", "__pycache__", ".pytest_cache", ".git"} for part in path.parts):
                continue
            if path.is_file():
                zf.write(path, arcname=f"wildlife-abm/{path.relative_to(ROOT)}")
    print(f"Packaged release archive: {out_zip}")


if __name__ == "__main__":
    print_contrast_and_metrics()
    generate_evidence_sheets()
    run_pytest()
    capture_live_browser()
    update_readme_and_zip()
