# RL-FEM: Learning Where to Refine a Thermal Finite-Element Model

**A reinforcement-learning policy that chooses the mesh of each part of an assembly before a
thermal FEM solve: much cheaper than a uniform fine mesh, with the same pass/fail verdict on every
component.**

Course project for IFT 6162, Université de Montréal / Mila (Fall 2026).
Fares Haddar · Karamba Touré · Sofiane Moumni

> Copy of the group repository [hadFares/RL-FEM](https://github.com/hadFares/RL-FEM), with its full history.

## Overview

**Industrial context.** In thermal simulation, the CAD model of an assembly is first *idealized*:
for each part, an analyst decides how much detail to keep (fine mesh, coarse mesh, shell, single
lumped node, ...). Too coarse and the result is wrong; too fine and the solve is slow. This step
is largely manual and repeated for every design variant. A good idealization keeps detail only
where it changes the engineering decision: *does any component exceed its critical temperature?*

**What this repository does.** It is a **proof of concept on a simplified 2D benchmark**: thin
plates carrying heat-dissipating components, cooled by air, with one mesh size to choose per
plate. A policy trained with reinforcement learning (best: a graph neural network over the plate
contacts) picks all mesh sizes in one shot, **without running any solve to decide**. The next step is 3D CAD
assemblies with richer idealization choices.

**Main result.** On 100 unseen test assemblies (10–12 plates, up to 5¹² ≈ 244 million mesh
combinations each), the best policy recovers **64% of the achievable gain** (vs 37% for the best
hand-written rule, beaten on **86 of 100** assemblies), cuts the estimated solver cost **~20×**
compared with the fine mesh (×5 in wall-clock time, meshing included), and **misses none of the
180 components that actually overheat**.

## 1. The benchmark problem

![A test assembly meshed at 1 mm and its temperature field](figures/v3/affiche/en/probleme_1mm.png)

**Assemblies.** Each assembly is generated from a seed: 10 to 12 rectangular plates joined edge to
edge in a 100 × 100 mm square, made of 12 materials from plastics (k ≈ 0.2 W/m·K) to copper
(k ≈ 390 W/m·K), carrying 2 to 8 components (2–10 mm, 0.05–3 W), each with its own critical
temperature, 15 to 40 K above ambient.

**Physics.** Steady-state conduction in thin plates with convection on both faces,

$$-\nabla\cdot(k\,e\,\nabla T) + 2\,h(s)\,(T - T_\infty) = q ,$$

with conductivity $k$, thickness $e$ and component power density $q$. The air flows in a random
direction and the heat transfer coefficient decays along it like a laminar boundary layer,
$h(s) = h_0\,(1 + s/s_0)^{-1/2}$. Component power is distributed exactly over the triangles it
overlaps, so a coarse mesh smears the source: this is the error to be measured.

**Discretization.** Each plate gets one of five levels: **1 mm** (the reference, about 6,500
nodes in total), **2 mm**, **4 mm**, **8 mm**, or **one node** (the coarsest mesh possible).
Conforming meshes are built with Gmsh, P1 finite elements with scikit-fem.

## 2. The reward

Each mesh choice $a$ is solved once, compared with the 1 mm reference ($f$; $g$ is the chosen
mesh) and scored by

$$r(a) = -\big(\text{Cost}(a) + \beta\,\text{Err}(a) + \gamma\,\text{Thresh}(a)\big), \qquad \beta = 10,\ \gamma = 30 .$$

- **Cost** $= (N/N_f)^{3/2}$, with $N$ nodes ($N_f$ for the reference): the usual scaling of a 2D
  sparse direct solver. A fixed proxy rather than wall-clock time, so the reward is not noisy.
- **Err**: gap $\lvert T_f - T_g \rvert$ averaged over each plate, then over plates, divided by the
  maximum temperature rise. Fidelity of the whole field.
- **Thresh**: fidelity of the **engineering verdict**. Each component $j$ has a smooth danger level
  $S_j(T) = \sigma\big((T - T_{\text{crit},j} + 5\,\text{K}) / 2\,\text{K}\big)$ at its maximum
  temperature $M_j$, and $\text{Thresh} = \frac{1}{m}\sum_j \lvert S_j(M^g_j) - S_j(M^f_j) \rvert$
  is large when the chosen mesh and the reference disagree on whether a component is near or above
  its critical temperature.

Without Cost, the fine mesh would always win; Err gives a signal everywhere, while Thresh focuses
the penalty where the decision is at stake. The weights were set on separate calibration
assemblies by a rule fixed in advance (Thresh must carry at least a third of the achievable gain).

## 3. Reinforcement-learning formulation

- **One decision per assembly** (contextual bandit): the policy outputs one of 5 levels per plate
  from a per-plate categorical distribution, then a single solve gives the reward.
- **State.** Every plate is described by the same 24 physical features (geometry, material,
  components and power density, local convection, margin to the critical temperature). The two
  learned policies differ in how they see the neighbours:
  - the **GNN** reads the contact graph (plates as nodes, edges weighted by contact length) and
    learns by message passing how neighbouring plates interact;
  - the **per-plate MLP** decides for each plate on its own, with 5 hand-crafted neighbourhood
    features instead of the graph (distance to the nearest plate carrying a component, power and
    danger level of the neighbours, contact-weighted conductance of the neighbours).
- **Training:** PPO on 2,000 generated assemblies, 8 sampled mesh choices for each of 16
  assemblies per iteration, solves in parallel and cached. CPU only: PPO from scratch takes
  43 minutes on a 12-core machine.
- **Why RL:** optimal choices are expensive labels (about 1,900 solves per assembly), whereas the
  reward of a sampled choice needs one solve.
- **Data hygiene:** training, calibration (all tuning) and test sets are disjoint; the test set was
  never used for any choice.

## 4. Methods compared

| Method | How it chooses the mesh | Solves |
| --- | --- | --- |
| All at 2 mm | Best uniform mesh (0% on the results scale). | 1 |
| Heuristic H1 | Rule: 2 mm on plates with a component, 4 mm on their neighbours, 8 mm elsewhere. | 1 |
| Planner | Greedy refinement from 8 mm everywhere, estimating the benefit of each step without the fine solution. | 20 |
| Per-plate MLP | One small network applied to each plate, with 5 hand-crafted neighbourhood features; PPO. | 1 |
| GNN, PPO only | Residual message-passing network (3 layers, 64 units, LayerNorm), PPO from scratch. | 1 |
| **GNN, teacher + PPO** | Same network, pre-trained to imitate a cheap teacher, then fine-tuned with PPO. | 1 |
| Oracle | Multi-start greedy descent with the true reward (needs the fine solution); 100% on the scale. Matches exhaustive search to 99.96% on 5-plate assemblies. | ≈ 1,900 |

The **one-step teacher** starts from 2 mm everywhere and gives every plate its best single level
change, all applied together: about 46 solves per assembly, offline, for 88% of the oracle's gain.

## 5. Results

100 test assemblies, all methods solved on the same machine. *Share of the gain*: 0% for 2 mm
everywhere, 100% for the oracle.

![Share of the achievable gain recovered by each method on 100 unseen test assemblies](figures/v3/affiche/en/part_de_la_marge.png)

![Cost reduction and missed overheatings per method](figures/v3/affiche/en/cout_securite.png)

- **All learned policies beat the best hand-written rule.** With the same training, the GNN (58%)
  beats the per-plate MLP (49%): the graph helps. Teacher pre-training lifts the GNN to 64%.
- **Searching without the reference does not pay here:** the planner's 20 solves cost more than
  its search gains.
- **Cost is a proxy:** the median solve takes 0.13 s with the GNN's mesh vs 0.69 s with the fine
  mesh (×5), because meshing has a fixed cost.
- **Generalization:** the MLP, trained on 10–12 plates, still beats H1 on assemblies of 13–15
  plates (−0.129 vs −0.149).

![Mesh levels chosen by H1, the GNN and the oracle on one test assembly](figures/v3/affiche/en/exemple_maillages.png)

H1 refines every plate that carries a component. The GNN, like the oracle, keeps 2 mm where
components sit 3–6 K from their critical temperature (fragile verdict) and a single node where one
exceeds it by 25 K (safe verdict): it refines **where the pass/fail decision is at stake**, which
is exactly what the threshold term rewards.

## 6. Lessons learned

- **Make the benchmark hard enough before training.** In the first versions (3–6 plates, 3 mesh
  levels), a coarse mesh everywhere was nearly optimal. The current version was accepted only after
  a pass criterion measured before any training: the best simple rule captures only 24–26% of the
  oracle's gain on calibration data.
- **Check that the network can represent a known rule.** A first GNN (11 tanh layers, no residual
  connections) saturated and never learned (−86%); it could not even imitate rule H1. A 3-layer
  residual network imitates H1 perfectly and, with the *same* PPO settings, learns from scratch.

## 7. Limitations and next steps

**Limitations.** One training seed per network and 100 test assemblies: the gaps between the GNNs
and the MLP are of the order of the standard error. 2D geometry, linear steady-state physics, and a
single idealization choice (the mesh size of each plate).

**Next steps.** 3D CAD assemblies, where a solve takes minutes to hours; richer idealization
actions (defeaturing, solid-to-shell, lumping parts, contact conductances); radiation and transient
loads; assemblies of hundreds of parts, where the graph formulation scales naturally.

## 8. Getting started

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/); a CPU is enough.

```bash
git clone https://github.com/hadFares/RL-FEM.git
cd RL-FEM
uv sync                                  # PyTorch, scikit-fem, Gmsh, ...
uv run pytest -q                         # 77 tests, about 1 minute
uv run python plots/v3_exemple.py 1      # figures/v3/exemple_assemblage.png, a few seconds
```

On minimal Linux images, Gmsh needs a few system libraries (e.g. `libglu1-mesa`, `libxrender1`,
`libxcursor1`, `libxft2`, `libxinerama1`).

**Reproducing the experiments.** Options are in French (`--dossier`: output folder, `--graine`:
seed). Models and results are versioned in `results/`; solver caches are not, so a fresh clone
first recomputes the fine references and the test oracle (about an hour on a 12-core CPU).

| Step | Command |
| --- | --- |
| Teacher labels, pre-training | `uv run python src/learning/imitation_complete.py cibles --un-pas --n 2000 --dossier results/v3/professeur_un_pas`, then `... apprentissage --dossier results/v3/professeur_un_pas --pertes dure,douce:0.003,regret` |
| GNN, PPO fine-tuning | `uv run python src/learning/train.py --init results/v3/professeur_un_pas/model.pt --ecart-init 0.1 --sans-relance --lr 1e-4 --iterations 2000 --budget-minutes 70 --dossier results/v3/ppo_ft` |
| GNN, PPO from scratch | `uv run python src/learning/train.py --sans-relance --iterations 3000 --budget-minutes 43 --dossier results/v3/ppo_residuelle` |
| Per-plate MLP | `uv run python src/learning/train_mlp.py --graine 1` |
| Test-set evaluation | `uv run python src/evaluation/evaluate.py --departs 1,2,3 --gnn ppo_ft=results/v3/ppo_ft/model_meilleur.pt` |

```text
src/
  problem/      assembly generator, Gmsh meshing, heat equation, reward
  baselines/    oracle, exhaustive search, H1/H2 rules, planner, calibration
  learning/     contact graph, GNN and MLP policies, PPO, training, teacher imitation
  evaluation/   test-set evaluation, MLP generalization, benchmark
scripts/, plots/   experiments and figures      tests/     unit tests
results/, figures/ models, metrics, figures     docs/      design notes and reports (French)
affiche/           poster (PDF and LaTeX)
```

## Team

- **Fares Haddar**: problem formulation, simulation environment and reward, oracle, GNN and PPO.
- **Karamba Touré**: per-plate MLP policy, benchmark, project website.
- **Sofiane Moumni**: planner, final comparison, poster.

Project website: <https://hadfares.github.io/RL-FEM/> · Poster:
[affiche/poster_projet_RL.pdf](affiche/poster_projet_RL.pdf)
