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

This Space builds the project straight from its public GitHub repository
([Nihal-Jesuraj/wildlife-abm](https://github.com/Nihal-Jesuraj/wildlife-abm)), so the code and the
deployment never drift apart. The repository README documents the model, the experiments and the
visualisation.

The app only calls `model.step()` and reads attributes, so watching a run cannot change it.
