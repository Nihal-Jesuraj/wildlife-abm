# wildlife-abm

Poacher learning vs ranger patrol policies in a synthetic park: a Mesa agent-based comparison.
Implementation of *course project plan v3* (`mesa==3.5.4`, Python >= 3.12, NumPy, pandas, matplotlib).
Section numbers (§) refer to that plan.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock        # pinned; project code never imports SciPy
pip install -e .
python -m pytest                        # 48 core tests, about 70 s (warnings are errors) + 29 viz-state/terrain tests;
                                        # the 34 Solara tests run only if the `viz` extra is installed (else skipped)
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
    state.py    ParkModel -> NumPy arrays / lists / small dataclasses (no Solara; unit-tested)
    terrain.py  the pixel-art painting of the park from the habitat grid (pure NumPy; unit-tested)
    web.py      the Solara app on Mesa's SolaraViz (only file with the SolaraViz wiring)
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

A browser app on Mesa's `SolaraViz` that watches one `ParkModel` run: park map with overlays, counters, and
time-series. It only calls `model.step()` and reads attributes (the state layer is tested to leave every
array and random stream bit-identical to a plain `ParkModel.run()`), so it cannot change a result.
`src/wildlife/viz/` can be deleted without touching the model, the experiments or the tests, and the core
install never imports or needs Solara.

**Install** (the extra adds `solara`, `altair`, `networkx`, `starlette`; see the note below on why `networkx`):

```bash
pip install -r requirements.lock && pip install -e .            # core only: no Solara, 48 + 29 tests
pip install -e ".[viz]"                                          # core + live visualisation (floating versions)
pip install -r requirements-viz.lock && pip install -e . --no-deps   # core + viz, the exact tested versions
```

**Run** (from the repository root; opens http://localhost:8765, `--no-open` suppresses the browser):

```bash
solara run src/wildlife/viz/web.py          # one model
solara run src/wildlife/viz/compare.py      # two models, same seed, different policies, in lockstep
```

**What you see.** Four panels in SolaraViz's grid: the **park map** (top left), the **counters** (top right),
the **time-series** (bottom left) and the **legend card** (bottom right). The five overlay switches live in a
rail to the right of the map, next to what they change; the counters card also carries an *at a glance* strip
(occupied cells, team coverage, evidence, kill sites and the poachers' current modes). Every panel has a fixed
height and a fluid width, so nothing is clipped at any window size (checked from 1280 x 720 to 2560 x 1300);
panels can still be dragged and resized. The "This website runs on Solara" badge is switched off, the app opens
in a warm daylight theme (forest green, field gold, cream cards) and the toolbar toggle still switches to a dark
version of the same palette.

![The app at tick 400](docs/live_midrun.png)

*Mid-run screenshot: tick 400 (evaluation phase), hot-spot policy, learning ON, risk and kill-site overlays on.
The map is painted at one screen pixel per painted pixel; the panels around it are live components.*

**Controls.** *Reset / ▶ / ❚❚ / Step* are SolaraViz's own buttons (Step = one tick). *Play Interval (ms)* is the
pause before each frame and *Render Interval (steps)* the number of ticks per frame: together they are the
speed control. The run stops at tick B + T = 1100 (Reset starts a new one). **Parameters apply on Reset**
(a new `ParkModel` is built from them): patrol policy (`ran / fix / hot / ada`), poacher learning ON/OFF
(OFF forces lambda = 0), `n_teams` (0 to 6), seed (integer >= 0; anything else falls back to 0), `p_detect`,
`p_arrival`, `max_poachers`, `tau` (only used by `ada`). Everything else comes from the `Params` defaults,
overlaid by `experiments/calibrated_params.json` when it exists (loaded with `experiments.configs.load_base`;
if that fails the app starts from the defaults and says so in the legend card). The five **overlay switches**
(risk R, threat T, detection radius, team occupancy, kill sites) are in the rail beside the map and act at
once, also while paused. A slider shows its value only while its thumb is held down; the counters panel
always shows the values of the running model.

**Speed.** At the defaults (Play Interval 50 ms, Render Interval 1) the app runs about 13 ticks/s on a 1-core
machine, so a full run takes about 80 s. To go faster **raise Render Interval** (5 gave about 75 ticks/s there).
Do not lower Play Interval below about 50 ms while Render Interval is 1: Solara's renderer can then abort with
`RuntimeError: Too many renders triggered` (reproduced at 21, 11 and 1 ms); reload the page if it happens.
Leave *Use Threads* unchecked.

**The look.** The park is painted as a pixel-art aerial valley from `model.habitat`: dense conifer forest on
the high-quality cells (around the hotspots), meadow on the slopes, a patchwork of golden and green field
parcels with hedgerows and crop rows where quality is poor, hill-shaded grey rock outcrops on the steep rim, a
stream with a wooden bridge along the southern edge, a small hamlet of cottages around the red-roofed ranger
station, and dirt trails from each of the four entry gates to the station. Forest, meadow and field colours are
the habitat grid (the same numbers as before, now painted); **the parcel shapes, hedgerows, rock, stream,
cottages, trees and trails are scenery** drawn from a small local random generator seeded with the park seed (a
seed always paints the same valley, the two panes of compare mode share it, and no model random stream is
touched). Each animal is a small cream sprite in its cell (up to 8 per cell, then the cell just looks full). The
painted terrain is sent to the browser once; each frame sends only a small transparent layer (animals, overlays)
and the vector markers. Risk, threat and occupancy are drawn as smooth, contour-lined fields rather than blocks;
kill sites are a dark tint plus a small cross, so a site still reads as a place.

**Colour legend** (also in the legend card).

| Item | Look |
|---|---|
| habitat quality | forest = high, meadow = medium, golden/green field parcels = poor; rock, stream, trails and cottages are scenery only |
| animal | cream sprite with a dark shadow, one per animal, up to 8 per cell |
| poacher, SEARCH / HUNT / FLEE | orange / red (larger) / purple circle with a white halo and dark rim; hover for id, kills this trip, cell |
| ranger team | blue square with its index; dashed blue line and ring = its current target |
| detection radius | dashed white square around each team: the cells with Chebyshev distance <= `r_detect` |
| evidence item | yellow diamond |
| station / entry points | red-roofed station with cottages / wooden gates (hover for the cell) |
| risk map R (poachers' memory) | crimson heat map with contour lines (switch) |
| threat map T (rangers' memory) | cyan heat map with contour lines (switch) |
| team occupancy (`visits`) | pale yellow heat map, log-scaled to the current maximum (switch) |
| kill sites | dark red tint plus a small cross on each kill cell (switch) |
| time-series | animals N, cumulative kills P, arrests A, active poachers, one y-axis each; grey = burn-in, dashed line = tick B + 1 = 101 |

The map is drawn with the origin (0, 0) at the lower left, as in the model. **Compare mode** adds a second map
and an audit of the common-random-numbers design (same habitat and hotspots, same initial animals, same
animals during burn-in, same proposed arrivals, and the first tick at which N differs); policy A is blue, B orange.

**Remote machine or Codespaces.** Start the server so it is reachable and forward the port:

```bash
solara run src/wildlife/viz/web.py --host 0.0.0.0 --port 8765 --no-open
```

In a Codespace, open the *Ports* tab (the port is normally forwarded automatically) and open the forwarded
address; the default private visibility is enough for you. Over SSH use `ssh -L 8765:localhost:8765 user@host`
(then the server can stay on `localhost`) and browse to http://localhost:8765. (Neither remote route was tested here.) Solara downloads its front-end files from cdn.jsdelivr.net the first time they are
needed, so the *server* needs internet access once; on a locked-down machine install Solara's bundled copy
instead: `pip install solara-assets2==1.1.0` (the same files, offline; tested with this app, not part of the extra).

**Deploy.** The app is a normal Solara server, so any container host will run it:

```bash
docker build -t wildlife-abm .                        # image from this checkout
docker run --rm -p 7860:7860 wildlife-abm              # then open http://localhost:7860
```

The public demo runs on a Hugging Face Docker Space (port 7860). `deploy/push_space.py` uploads the `Dockerfile`,
`src/` and the two lock files plus the Space README (`deploy/hf-space/README.md`, which carries the
`sdk: docker` frontmatter), then waits for the build:

```bash
hf auth login                       # once
python deploy/push_space.py         # upload and wait; --no-wait to skip waiting
```

**Free always-on hosts.** `render.yaml` is a Render Blueprint for a free Docker web service: connect the
repository in Render, it reads the file, and the service sleeps after ~15 idle minutes and wakes on the next
request. The image honours `$PORT`, so the same `Dockerfile` works on Render, Fly, Cloud Run or a plain VPS
without changes. (Docker Spaces on Hugging Face's free tier now require a PRO plan; static Spaces cannot run a
Solara kernel.)

Nothing in the core package or its 48 tests depends on any of these files.

**Notes.** (1) `import mesa.visualization` needs `networkx`, which Mesa 3.5.4's own `viz` extra does not list,
so the extra here adds it (checked: an environment built from Mesa's list fails on import). (2) Mesa 3.5.4's
`make_space_component` is deprecated (a `FutureWarning`, an error under this repository's pytest settings) and
cannot draw the NumPy overlays, agent modes or target lines, and `make_plot_component` uses one y-axis for all
series, so the panels are custom components. (3) SolaraViz's tab is always titled "Page 0". (4) The palette is
set through `solara.lab.theme` with the Vuetify 3 colour names (`primary`, `secondary`, `background`, `surface`,
`error`, `info`, `success`, `warning`); `accent` no longer exists in Vuetify 3, so it is not touched. The app
forces the light theme at start, and both the light and dark palettes are styled. The badge is hidden with
Solara's own `theme.show_banner` setting.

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

- Live visualisation: 29 state-layer and terrain tests (no Solara) and 34 Solara tests (headless rendering of every component
  and of a `SolaraViz` page) pass; the app was also driven in headless Chromium (Play, Pause, Step, Reset, policy and seed, overlay
  switches, both pages) with no browser or server errors. The 48 core tests are unchanged and pass without the `viz` extra.

## Not included

`docs/` writing deliverables (ODD text, literature notes, frozen analysis plan, calibration report, viva notes), the report and slides. `calibrate.py` measures and applies the decision rules; the tuning decisions and the freeze are yours.
