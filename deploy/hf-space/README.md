---
title: Wildlife ABM
emoji: 🦌
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Poacher learning vs ranger patrol policies, live
---

# Wildlife ABM — live visualisation

A browser app on Mesa's `SolaraViz` that watches one `ParkModel` run: a painted pixel-art
park map with overlays, live counters and time-series.

The Space carries the app itself (`Dockerfile`, `src/` and the pinned lock files), so it builds
without any other repository. The project README in the source repository documents the model,
the experiments and every part of the visualisation.

The app only calls `model.step()` and reads attributes, so watching a run cannot change it.

**Controls.** `Reset` restarts the run; `▶` plays and pauses; `Step` advances one tick. The
parameters above the grid (patrol policy, learning, teams, detection and arrival probabilities,
seed) apply on the next reset. The overlay switches sit in the rail beside the map.
