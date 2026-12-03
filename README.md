# Provably safe collision avoidance for a satellite swarm on real ESA conjunction data

MAE 598 Multi-Robot Systems, final project (topic cell: goal-oriented motion x discovery).

An 8-satellite formation keeps its goal slots with a cooperative LQR law; a quadratic-program safety filter
with control barrier functions (a reserve-augmented zero-effort-miss barrier against the debris, and pairwise
braking-distance barriers between satellites) keeps every member's collision probability and every
inter-satellite distance within limits. All conjunctions, covariances, update times and space-weather values
are real (ESA Kelvins Collision Avoidance Challenge); only the satellite bus is synthetic.

## Deliverables

| What | Where |
|---|---|
| Report | submitted separately (not part of this repository) |
| Infographic | `figures/fig00_infographic_hifi.png` |
| Figures used in the report, simulation snapshots | `figures/` |
| Simulation videos (V1-V5 of the report) | `videos/` |
| Every number quoted in the report | `report/numbers.json`, `results/summary.json` |
| Verified reference list | `report/references_verified.md` |
| Raw results (pickles, logs) | `results/` |
| Real ESA conjunction data, the two test sets | `data/kelvins/` |

![Infographic](figures/fig00_infographic_hifi.png)

## Layout

```
swarmcam/            the model and controller (importable package)
  kelvins.py         parsing/filtering of the real CDM data set
  conjunction.py     encounter-plane geometry, collision probability (Foster / Alfano), Pc bound
  relmotion.py       Hill-Clohessy-Wiltshire dynamics, frames
  forces.py          J2-J6 + C22/S22 gravity, NRLMSIS 2.1 drag, SRP with shadow, Sun/Moon
  spacecraft.py      synthetic bus: thrusters (pulse modulator, errors), Kalman-filter navigation
  plant.py           HCW truth model and high-fidelity truth model
  control.py         cooperative LQR + CBF-QP safety filter (debris and pairwise barriers)
  sim.py             closed-loop simulation of one real event
scripts/
  01_validate_pc.py        recompute Pc of every real CDM and compare with ESA's value
  02_validate_propagator.py integrator / force-model checks
  03_screen_events.py      which real events threaten the formation (HCW slots)
  04_hillclimb.py          design sweeps (stages A-F)
  05_screen_hifi.py        the same screening with high-fidelity slots
  06_run_experiments.py    all alert events x controller variants, both plants
  07_showcase.py           fully logged runs of single events
  08_verify_theory.py      numerical checks of Lemma 1, Lemma 2, Theorem 2, Proposition 3
  10_figures_event.py, 10_figures_exp.py, 13_infographic.py   figures
  11_videos.py             videos and snapshot sheets
  12_report_numbers.py     every number quoted in the report -> report/numbers.json
  tune_nominal.py, run_one.py   LQR weight sweep and single-run helper used during development
data/kelvins/
  train_data.zip           the ESA data set as downloaded (unmodified)
  events_selected.pkl      HCW test set (129 alert events), written by 03_screen_events.py
  events_selected_hifi.pkl high-fidelity test set (116 alert events), written by 05_screen_hifi.py
results/
  exp_linear.pkl, exp_hifi.pkl   all alert events x controller variants (Table 2, Figs. 7-9, 11)
  hillclimb.pkl, hillclimb_*.log design sweeps (Fig. 3)
  show_<plant>_<event>_<variant>.pkl   fully logged runs behind Figs. 1, 4-6, 10 and the videos
  screen*.pkl, pc_validation.npz, propagator_validation.pkl, theory_checks.pkl   screening and checks
```

## Reproducing

Python 3.12+ with the packages in `requirements.txt`. Unzip `data/kelvins/train_data.zip` in place; it
gives `data/kelvins/train_data.csv` (234 MB, above GitHub's file limit, which is why only the archive is
tracked). `01_validate_pc.py` then builds the event cache `data/kelvins/events.pkl` that the other scripts
read, and the high-fidelity reference trajectories are cached in `results/ref_cache/` on first use.
Run everything from the project root:

```
python scripts/01_validate_pc.py
python scripts/02_validate_propagator.py
python scripts/03_screen_events.py
python scripts/08_verify_theory.py
python scripts/04_hillclimb.py 32 linear A      # then B, C, D, E, F
python scripts/05_screen_hifi.py 1e-6 20        # ~1 h on 20 cores
python scripts/06_run_experiments.py linear 20
python scripts/06_run_experiments.py hifi 20    # ~1.5 h on 20 cores
python scripts/07_showcase.py hifi <event_id> none,independent,rigid,stab_real
python scripts/07_showcase.py linear <event_id> none_compact,indep_compact,indep_compact_nopair
python scripts/10_figures_exp.py
python scripts/10_figures_event.py hifi <event_id>
python scripts/11_videos.py dodge hifi <event_id> independent
python scripts/11_videos.py pair linear <event_id>
python scripts/12_report_numbers.py <event_id>
python scripts/13_infographic.py hifi <event_id>
```

The event shown in the report is 3061; the other videos use events 7303, 283 and 3098.

`results/exp_hifi_brake025.pkl` is the archived first high-fidelity experiment (pairwise braking
acceleration 0.5 instead of 0.8 of the thrust limit). It is kept only as the evidence for hill-climb
stage G in Section IV.B; reproduce it with
`python scripts/06_run_experiments.py hifi 20 0 '{"brake_frac":0.25}' brake025`.

## Data

`data/kelvins/train_data.zip` is the training set of the ESA Collision Avoidance Challenge
(https://kelvins.esa.int/collision-avoidance-challenge/data/), redistributed unmodified. The data set is
published by the European Space Agency under the Creative Commons Attribution 4.0 International licence
(doi:10.5281/zenodo.4463683) and described in Uriot et al., "Spacecraft collision avoidance challenge:
Design and results of a machine learning competition," *Astrodynamics* 6(2), 2022.

## Sources of algorithms used in the code

- Collision probability in the encounter plane: Foster & Estes (1992), Alfano (2005).
- HCW state-transition matrix: Clohessy & Wiltshire (1960).
- Force model and low-precision Sun/Moon ephemerides: Montenbruck & Gill, *Satellite Orbits* (2000).
- Atmospheric density: NRLMSIS 2.1 through the `pymsis` package (Emmert et al. 2021; Lucas).
- Pairwise braking-distance barrier: Borrmann et al. (2015), Wang, Ames & Egerstedt (2017).
- Cooperative LQR gain design: Zhang, Lewis & Das (2011).
- QP solver: OSQP (Stellato et al. 2020).

Full citations are in the report. The project was developed with an AI coding assistant (see the
disclosure in Section IV.G of the report).
