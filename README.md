# Wildlife Conservation using MESA Agents

Poacher learning vs ranger patrol policies in a synthetic park: a Mesa agent-based comparison.
Implementation of *course project plan v3* (`mesa==3.5.4`, Python >= 3.12, NumPy, pandas, matplotlib).
Section numbers (§) refer to that plan.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock        # pinned; project code never imports SciPy
pip install -e .
python -m pytest                        # 48 core tests, about 70 s (warnings are errors) + 35 viz-state/terrain tests;
                                        # the 29 Streamlit tests run only if the `viz` extra is installed (else skipped)
```

The live visualisation is optional and has its own install line, see [Live visualisation](#live-visualisation).

## Layout (§6.4)

```
src/wildlife/
  params.py     Params dataclass: every parameter of §3.3 with unit and default
  streams.py    five random streams per seed: env, animal, arrival, poacher, ranger (§4.3)
  fields.py     habitat, hotspot placement, deposit operator, entropy (NumPy only)
  agents.py     Animal, Poacher (state machine), RangerTeam      <- Mesa calls live here and in model.py
  policies.py   four patrol policies behind one interface + registry (Strategy pattern)
  model.py      ParkModel: set-up, tick order of §3.4, counters, DataCollector, invariants
  metrics.py    P, A, S, entropies, diagnostics (rho needs the paired B0 run: computed in analysis)
  runner.py     importable single-run helper (multiprocessing 'spawn' safe)
  viz/          OPTIONAL live visualisation; deleting this folder changes nothing else
    state.py    ParkModel -> NumPy arrays / lists / small dataclasses (no Streamlit; unit-tested)
    symbols.py  single canonical sprite & SVG marker registry shared by terrain, map and legend
    terrain.py  the pixel-art painting of the park from the habitat grid (pure NumPy; unit-tested)
    web.py      the Streamlit app: shared renderers + the Live page (only file with the UI framework)
    compare.py  stretch: two models, same seed, side by side (common random numbers)
experiments/
  configs.py    E0/B0/E1/E2/E3/S/A1 grids (2,430 confirmatory runs at N = 50) + pilot (420 runs)
  run.py        resumable parallel runner -> results/<exp>/<cell>__s<seed>.json (+ .npz)
  calibrate.py  C-b..C-e diagnostics with the plan's decision rules, on pilot seeds 1000-1019
  contrasts.py  loading + the four pre-specified contrasts C1-C4
  stats.py      t constants (fixed), bootstrap, verdict rule, pilot-rule n
  analysis.py   every table and figure from stored results only
tests/          verification: §5.1 groups, T-CRN1-3, reproducibility, Mesa API smoke test (M0); test_viz_*.py for viz/
```

## Workflow (§6.5 / §9)

```bash
python -m experiments.run --time                      # Week 2: time full runs, apply the N = 50 / 25 rule
python -m experiments.calibrate --stage b,c,d,e       # Weeks 3-4: calibration on pilot seeds 1000-1019
#   tune with --set key=value (p_arrival, max_poachers, p_kill, quota; lam, delta_R; tau), at most two rounds
#   then freeze: write experiments/calibrated_params.json, git tag, commit docs/analysis_plan.md
python -m experiments.run --exp all --seeds 50        # M6: B0, E1, E2, E3, S, A1 (resumable)
python -m experiments.analysis                        # M7: one command regenerates tables + figures
```

`calibrated_params.json` is a plain JSON dict of overrides of the defaults, e.g. `{"max_poachers": 8}`.
It does not exist yet: nothing is frozen. Sensitivity `p_arrival` settings are computed from it (x0.5, x1.5).

## Live visualisation

A browser app built with **Streamlit** that watches one `ParkModel` run: a painted pixel-art park map with
overlays, live counters, and time-series. It only calls `model.step()` and reads attributes (the state layer
is tested to leave every array and random stream bit-identical to a plain `ParkModel.run()`), so it cannot
change a result. `src/wildlife/viz/` can be deleted without touching the model, the experiments or the tests,
and the core install never imports or needs Streamlit.

**Install** (the extra adds only `streamlit`; the map itself is NumPy plus the standard library):

```bash
pip install -r requirements.lock && pip install -e .            # core only: no Streamlit, 48 + 29 tests
pip install -e ".[viz]"                                          # core + live visualisation (floating versions)
pip install -r requirements-viz.lock && pip install -e . --no-deps   # core + viz, the exact tested versions
```

**Run** (from the repository root; Streamlit opens http://localhost:8501):

```bash
streamlit run src/wildlife/viz/web.py
```

Use `--server.port 8765 --server.headless true` for a fixed port without a browser. Pick **Live** or
**Compare** at the top of the sidebar. The same file serves both pages; there is no second command.

**What you see.** A playback row (**▶ Play / ❚❚ Pause**, **Step**, **Reset**) and a **Map size** selector (**Standard 360 px** two-column layout, or **Large 720 px** stacked layout) above the **park map** with its compact overlay chips underneath, the **counters** card (whose *at a glance* strip reports occupied cells, team coverage, evidence, last kill tick & 50-tick kills, and poacher modes), the **time-series** card, the grouped **Legend** card (using the exact same 2× pixelated sprites and vector glyphs as the map), and an **About this run** expander. Panels have a fluid width and a fixed maximum height only where it matters (the time-series); nothing overflows at 1280×720 or 1920×1080. The app opens in a warm daylight theme (forest green, field gold, cream cards).

![The app at tick 400](docs/live_midrun.png)

*Mid-run screenshot: tick 400 (evaluation phase), hot-spot policy, learning ON, detection and kill-site overlays on.
The map is painted at one screen pixel per painted pixel; the panels around it are live Streamlit elements.*

**Controls.** **Play** starts a Streamlit fragment timer that refreshes about 6.7 times per second;
**Ticks per frame** (1 to 25, in the sidebar) sets how many `model.step()` calls each refresh performs, so it
is the speed control. **Pause** stops the timer, **Step** advances exactly one tick and **Reset** rebuilds the
model. The run stops at tick B + T = 1100. **Parameters apply on Reset** (the sidebar's *Apply & reset run*
button, or the Reset button): patrol policy (`ran / fix / hot / ada`), poacher learning ON/OFF (OFF forces
lambda = 0), `n_teams` (0 to 6), seed (integer >= 0; anything else falls back to 0), `p_detect`, `p_arrival`,
`max_poachers`, `tau` (only used by `ada`). Everything else comes from the `Params` defaults, overlaid by
`experiments/calibrated_params.json` when it exists (loaded with `experiments.configs.load_base`; if that fails
the app starts from the defaults and says so in the legend card). The five **overlay switches** (risk R, threat
T, detection radius, team occupancy, kill sites) sit under the map and act at once, also while
paused.

**Speed.** At the defaults (one tick per frame, ~6.7 frames/s) a full run takes about 2.7 minutes. Raise
**Ticks per frame** to go faster: 5 gives about 33 ticks/s and a full run in about 33 s. The timer only
refreshes while the page is open; the run is deterministic, so the same seed and parameters always give the
same trajectory.

**The look.** The park is painted as a pixel-art aerial valley from `model.habitat`, using an indexed
38-colour palette (<= 40 entries; the picture is always exactly those muted colours, never a smooth gradient). The
composition is fixed per seed: forest on 30-45 % of the park (the high-quality cells around the hotspots, with
domain-warped boundaries so no edge runs straight for more than 1.5 cells),
grey cliffs on 8-15 % hugging the forest, golden/yellow-green field parcels on at most 30 %, and calm structured meadow for the
rest. Cliffs are 3-4 hard rock bands with a dark lower outline and a little scree; fields are irregular
parcels with soft dark-olive hedgerows and trees, and only about 40 % of them carry crop rows (the rows stay within 12 % luminance of
the parcel); parcels are smaller near the village and larger away from it. The whole scene is hill-shaded
from the upper left, with lower-right cast shadows, and painted on a padded canvas then cropped so nothing
clips at the edge. A blue stream with pale banks and a wooden plank bridge runs along the southern edge (scenery only),
a small hamlet of cottages with yards and garden plots surrounds the red-roofed ranger station, and dirt trails connect each of the four 11 x 9 wooden entry gates to the
station. Forest, meadow and field classes follow the habitat grid; **the parcel shapes, hedgerows, rock,
stream, bridge, cottages, trees and trails are scenery** drawn from a small local random generator seeded with the
park seed (a seed always paints the same valley, the two panes of compare mode share it, and no model random
stream is touched). Each animal is a 7 x 5 outlined warm-tan deer with a cream rump (two mirrored variants,
herds facing mostly the same way, up to 8 per cell, over a bare olive-brown clearing). The painted terrain is installed once as a CSS background on
the map element, outside the auto-refreshing fragment, so the PNG crosses the websocket once per park;
each frame sends only a small transparent PNG (animals, overlays, crimson kill crosses) plus the vector markers. Risk, threat and
occupancy are hard-banded and ordered-dithered rather than smooth; kill sites draw a bold 7 x 7 crimson "x" with a 1 px cream outline (plus a digit for 3+ kills) above all layers.

![Terrain before/after](docs/terrain_before_after.png)

*Terrain third pass on seeds 0/1/2: the old renderer (top) used 1,800+ colours and fields covered 76 % of the
park; the new renderer (bottom) uses a 38-colour indexed palette (<= 40), with forest 41-42 %, cliffs
10-11 %, fields 27 % and meadow 20-22 %. Labelled 4x crops are in `docs/terrain_crops.png` and sprite/WCAG sheets in `docs/sprites_and_contrast_evidence.png`.*

**Colour legend** (also in the legend card).

| Item | Look |
|---|---|
| habitat quality | forest = high, meadow = medium, open fields = poor; rock, stream, bridge, hedgerows, trails and cottages are scenery only |
| animal | 7 x 5 outlined tan deer with cream rump, two mirrored variants, herds over a bare clearing |
| poacher, SEARCH / HUNT / FLEE | orange (magnifier) / red (reticle) / purple (double chevron) circle with dark outer ring and cream inner halo |
| ranger team | blue square with its index, dark outer rim and cream inner halo; dashed blue line with arrowhead and ring = target |
| detection radius | outline-only dashed square around each team (no fill): the cells with Chebyshev distance <= `r_detect` |
| evidence item | yellow diamond with dark/cream outline and a glint |
| station / entry points | red-roofed station with cottages / 11 x 9 wooden gates (hover for the cell) |
| risk map R (poachers' memory) | crimson banded, ordered-dithered heat map (switch) |
| threat map T (rangers' memory) | cyan banded, ordered-dithered heat map (switch) |
| team occupancy (`visits`) | pale yellow banded, ordered-dithered heat map, log-scaled to the current maximum (switch) |
| kill sites | crimson tint plus a bold 7 x 7 crimson "x" with cream outline above all layers (3+ shows digit) |
| time-series | animals N, cumulative kills P, arrests A, active poachers, one y-axis each; grey = burn-in, dashed line = tick B + 1 = 101 |

The map is drawn with the origin (0, 0) at the lower left, as in the model. **Compare mode** adds a second map
and an audit of the common-random-numbers design (same habitat and hotspots, same initial animals, same
animals during burn-in, same proposed arrivals, and the first tick at which N differs); policy A is blue, B orange.

**Remote machine or Codespaces.** Start the server so it is reachable and forward the port:

```bash
streamlit run src/wildlife/viz/web.py --server.address 0.0.0.0 --server.port 8765 --server.headless true
```

In a Codespace, open the *Ports* tab (the port is normally forwarded automatically) and open the forwarded
address; the default private visibility is enough for you. Over SSH use `ssh -L 8765:localhost:8765 user@host`
(then the server can stay on `localhost`) and browse to http://localhost:8765. Streamlit bundles its front-end
assets in the wheel, so the server needs no CDN access after the install.

**Live app:** <https://wildlife-abm.streamlit.app> (Streamlit Community Cloud; it sleeps after a period of
inactivity and wakes on the next visit).

**Deploy on Streamlit Community Cloud.** Push the repository, then at
[share.streamlit.io](https://share.streamlit.io) choose **Create app → Deploy a public app from GitHub**, pick
`Nihal-Jesuraj/wildlife-abm`, branch `main`, main file `src/wildlife/viz/web.py`, and Python **3.12** under
*Advanced settings*. The root `requirements.txt` installs the tested viz lock and the local package
(`-r requirements-viz.lock` plus `-e .`), so there is nothing else to configure. The app is served at
`https://<app-name>.streamlit.app` and sleeps after a period of inactivity.

**Deploy in a container.** The app is a normal Streamlit server, so any container host will run it:

```bash
docker build -t wildlife-abm .                        # image from this checkout
docker run --rm -p 7860:7860 wildlife-abm              # then open http://localhost:7860
```

The image runs `streamlit run src/wildlife/viz/web.py --server.address 0.0.0.0 --server.port $PORT
--server.headless true`; the health endpoint is `/_stcore/health`. The public demo can run on a Hugging Face
Docker Space (port 7860). `deploy/push_space.py` uploads the `Dockerfile`, `.streamlit/`, `src/` and the two
lock files plus the Space README (`deploy/hf-space/README.md`, which carries the `sdk: docker` frontmatter),
then waits for the build:

```bash
hf auth login                       # once
python deploy/push_space.py         # upload and wait; --no-wait to skip waiting
```

**Free always-on hosts.** `render.yaml` is a Render Blueprint for a free Docker web service: connect the
repository in Render, it reads the file, and the service sleeps after ~15 idle minutes and wakes on the next
request. The image honours `$PORT`, so the same `Dockerfile` works on Render, Fly, Cloud Run or a plain VPS
without changes. (Docker Spaces on Hugging Face's free tier now require a PRO plan; static Spaces cannot run a
Python server.)

Nothing in the core package or its 48 tests depends on any of these files.

**Notes.** (1) The visualisation is now plain Streamlit: no `mesa.visualization`, no `SolaraViz`, no Vuetify
front-end and no `make_space_component` (which Mesa 3.5.4 deprecates with a `FutureWarning`, an error under
this repository's pytest settings). (2) The map, counters and time-series are ordinary HTML/PNG blocks built
from pure string functions in `web.py`; the tests exercise those functions directly and also run the real app
headlessly with `streamlit.testing.v1.AppTest`. (3) The terrain is emitted as a CSS background outside the
auto-refreshing fragment, so an unchanged park is never re-sent; the per-frame payload is the small dynamic
PNG plus the SVG marker layer. (4) The theme is set in `.streamlit/config.toml` (light, forest green, cream),
and the same palette is repeated in `APP_CSS` for the cards.

## Interpretation choices (where the plan is silent or ambiguous)

Please confirm or change these; none affects the structure of the plan.

1. **SEARCH -> FLEE** (quota or `t_max` reached) is a transition step: the poacher does not move that tick, matching the explicit "no movement" of SEARCH -> HUNT. FLEE movement starts next tick.
2. **HUNT timing:** SEARCH -> HUNT sets `hunt_left = t_hunt` and does not move; each later tick decrements it; the kill roll happens when it reaches 0 (so a hunt costs `t_hunt + 1` ticks including the transition tick).
3. **Pull toward prey:** one target animal is drawn uniformly among the *nearest* animals within `r_see`; a neighbour gets weight `pull` if it strictly reduces `d_inf` to that animal.
4. **Detection that does not lead to arrest** (outside `r_arrest`, or arrest roll failed) switches the poacher to FLEE and still deposits on both maps.
5. **`r_excl = 0` means exclusion off** (teams may coincide), as the plan states, not "exclude only the identical cell".
6. A poacher that starts FLEE standing on an entry cell escapes immediately; otherwise it moves one Chebyshev step toward the nearest entry (ties: lowest index) and escapes on arrival.
7. Detection rolls are drawn only for poachers within `r_detect`, arrest rolls only within `r_arrest`; all on the ranger stream, so they cannot disturb the animal or poacher streams.
8. **Animals:** a fixed number of uniforms per animal-step; an animal that dies does not reproduce; newborns appear in a neighbour of the parent's post-move cell and act next tick (Mesa's `shuffle_do` iterates a snapshot).
9. **Cap-hit fraction** is measured at the end of each tick in W; blocked arrivals are also counted separately.
10. `H_visit` counts a team's occupied cell once per tick before it moves; both entropies pool all teams.
11. DataCollector row `i` corresponds to tick `t = i + 1`.
12. Added beyond the plan (no effect on any random stream): per-run kill-site map and final animal map, used for pattern check Q4 and the heatmaps.

## Status of what was verified while building (this machine: 1 core, Python 3.12.3, Mesa 3.5.4)

- 48 tests pass, including exact-identity tests T-CRN1-3, single-process vs `spawn` pool identity, per-tick invariants for all four policies over full runs, limiting cases, and the animals-only equilibrium (N0 in {50, 200, 350}, 25 seeds each, within 10% of N* = 200).
- This resolves two items the plan left as `[U]`: `shuffle_do` is reproducible under `rng=s` (also across processes), and one full 1,100-tick run takes about 0.6 s (so 2,430 runs are about 25 minutes on one core).
- Experiment grid sizes equal the plan's: B0 50, E1 400, E2 800, E3 200, S 880, A1 100. The pilot is **420** runs (the plan budgeted about 300): E1 + E3 + E2 at n = 1 and 6 + zero-ranger, 20 seeds each. Use `--stage` to run fewer.
- The analysis pipeline was run end to end on a reduced dry run (15 seeds, exploratory parameters, one sensitivity setting). Those numbers are pipeline checks, not results, and are not stored in this package.

- Live visualisation: 35 state-layer and terrain tests (no Streamlit) and 29 Streamlit tests (the pure HTML
  renderers plus headless `AppTest` runs of the real app, Live and Compare) pass; the app was also driven in
  headless Chromium (Play, Pause, Step, Reset, deep-linked policy and seed, both pages) with no browser or
  server errors. The terrain tests assert the <= 40-colour (38-colour) palette, forest 30-45 %, cliffs 8-15 %, fields
  <= 30 %, `corr(forest, habitat) > 0.5`, parcel-area CV >= 0.5, straight forest edges under 1.5 cells, the
  7 x 5 deer and the banded overlays. The 48 core tests are unchanged and pass without the `viz` extra.

## Not included

`docs/` writing deliverables (ODD text, literature notes, frozen analysis plan, calibration report, viva notes), the report and slides. `calibrate.py` measures and applies the decision rules; the tuning decisions and the freeze are yours.
