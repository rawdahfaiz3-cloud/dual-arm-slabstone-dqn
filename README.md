# Learning Force-Guided Dual-Arm Slabstone Installation

**Double DQN with Prioritized Experience Replay for TSI Pose Adjustment**

A simulation-based robotics project investigating force-guided pose adjustment for installing a rigid slab using two UR10 robotic arms. The project combines a Python contact-physics environment, a Double Deep Q-Network (Double DQN), and RoboDK integration.

> **Project status:** Research/course-project prototype. Results are from simulation and software evaluation; no physical-robot installation experiment is claimed.

## Overview

Installing a rigid slab against a wall requires more than reaching a target position. Small pose errors and contact forces can affect whether the slab is seated correctly. This project explores whether force/torque feedback from two sensors can guide small translational and rotational adjustments during the final installation stage.

The workflow has three phases:

1. **Approach and grasp:** Two UR10 arms move to their assigned grasp targets and establish a vacuum-suction grasp.
2. **Cooperative transport:** The arms transport the slab toward the installation location.
3. **Force-guided adjustment:** A Double DQN policy observes the two force/torque sensor readings and selects discrete pose adjustments.

The first two phases are robotic integration workflows. The learned policy is used for the final adjustment stage.

## System and method

### Simulated setup

- Two UR10 robotic arms
- Vacuum-suction grasping
- Rigid slab: **0.50 × 0.50 × 0.05 m**
- Initial wall gap: **0.040 m**
- A **3 × 3** array of unilateral spring-contact points
- Spring stiffness: **250 N/m**
- Two six-axis force/torque sensor readings

The supplied simulation configuration uses zero damping.

### Contact model

For contact point \(i\), the face advance is represented as:

\[
\Delta z + R_x y_i - R_y x_i
\]

Penetration is calculated as:

\[
\max(0,\ \text{face advance} - \text{gap})
\]

The unilateral springs generate contact force only when penetration is positive. The left, right, and centreline contact contributions are assigned to the two sensor readings by the project’s sensor model.

### Policy state and actions

The policy receives **12 values**: six force/torque components from the left sensor and six from the right sensor.

- Force components are scaled by dividing by **100**.
- Torque components are scaled by dividing by **25**.

The discrete action space contains seven actions:

- `NO_OP`
- `MOVE_PLUS_Z`
- `MOVE_MINUS_Z`
- `ROTATE_PLUS_X`
- `ROTATE_MINUS_X`
- `ROTATE_PLUS_Y`
- `ROTATE_MINUS_Y`

The configured increments are **0.005 m** for translation and **0.5°** for rotation. The adjustment horizon is **30 steps**, with configured limits of **0.085 m** translation and **8°** rotation.

### Learning method

The implementation uses:

- Double DQN with online and target Q-networks
- Prioritized Experience Replay
- Importance-sampling weights
- Smooth L1 loss
- Adam optimization
- Gradient clipping at 10

The network architecture is:

**12 inputs → 64 → 64 → 32 → 7 outputs**

The supplied V3 checkpoint records an optimizer learning rate of **0.0005**. A general source configuration contains **0.0003**; the complete V3 training configuration was not fully recovered, so these values should not be treated as interchangeable.

## Results

The following results are from the supplied project logs and evaluation records. The original experiment and V3 are separate runs.

### V3 training

| Metric | Result |
|---|---:|
| Training episodes | 1,000 |
| Successful episodes | 774 / 1,000 |
| Training success rate | 77.4% |
| First successful episode | 11 |
| Successes in final 100 episodes | 99 / 100 |
| Final-100 average steps | 14.05 |
| Final-100 average return | 1.119944 |
| Final epsilon | 0.05 |

### V3 evaluation

| Evaluation condition | Successes | Success rate | Average steps | Average return |
|---|---:|---:|---:|---:|
| Nominal | 200 / 200 | 100% | 13.00 | 1.143813 |
| Randomized | 161 / 200 | 80.5% | 16.545 | 0.704614 |

All 39 randomized failures reached the 30-step limit. The randomized result indicates that robustness remains an area for improvement.

The supplied source code and V3 checkpoint reproduced all 400 nominal and randomized evaluation rows within floating-point tolerance. This is a reproduction of the supplied evaluation, not an additional independent experiment.

### Historical original DQN experiment

| Metric | Result |
|---|---:|
| Training episodes | 60,000 |
| Successful training episodes | 0 / 60,000 |
| Mean return | -0.984225 |
| Mean episode length | 29.925 steps |
| Nominal evaluation | 0 / 200 |
| Randomized evaluation | 0 / 200 |

The original experiment is included as historical comparison only. It should not be combined with V3 results.

### RoboDK demonstration

The latest recorded RoboDK workflow reported:

- All six individual approach, grasp, and installation targets passed their reachability preflight checks.
- Both grasp-position errors were **0.000 mm**.
- The slab was attached to `LeftSuctionTCP` without a position jump.
- Cooperative transport completed.
- Collision checking was enabled.
- The installation contact condition was reached at **step 13**.
- Final Z translation was **0.065 m**.
- Both final Fz readings were **−28.125 N**.
- The macro reported success with reward **+1.0**.

**Important limitation:** The recorded action sequence contains 13 consecutive `MOVE_PLUS_Z` actions. It demonstrates checkpoint-connected execution and successful contact-condition completion, but does not establish that the RoboDK run demonstrated diverse learned corrective actions. Identical copies of the action CSV are one recorded sequence, not independent demonstrations.

The individual `MoveL_Test` checks do not by themselves prove that every simultaneous dual-arm movement is mutually collision-free.

## Repository structure

The structure below is a suggested layout. Adjust it to match the files actually committed:

```text
dual-arm-slabstone-dqn/
├── README.md
├── src/
│   └── slabstone/
├── robodk_macros/
├── tests/
├── models/
├── results/
│   ├── training/
│   ├── evaluation/
│   └── figures/
├── docs/
│   ├── report.pdf
│   └── presentation.pdf
└── requirements.txt
```

Do not commit virtual environments, temporary files, private data, or large generated artefacts unnecessarily. Consider using Git LFS or release assets for large model checkpoints and videos.

## Getting started

These instructions reflect the project’s recorded Python import setup. Confirm the dependencies and RoboDK installation requirements against the repository before publishing.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd dual-arm-slabstone-dqn
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If a verified `requirements.txt` is included:

```bash
python -m pip install -r requirements.txt
```

### 4. Set the Python import path

From the repository root:

```bash
export PYTHONPATH="$PWD/src"
```

### 5. Run the software tests

```bash
PYTHONPATH=src python -m pytest tests -v
```

The recorded test run completed with **8 passed**. Re-run the tests after installation to confirm the result in your own environment.

### 6. Run the RoboDK workflow

The following commands are the recorded workflow. They require a correctly configured RoboDK station, the project files, and the referenced checkpoint:

```bash
python robodk_macros/check_station.py
python robodk_macros/run_dual_arm_demo.py
arch -arm64 python robodk_macros/run_dqn_adjustment.py \
  --policy dqn \
  --model results/sanity_v3/dqn_v3.pt \
  --max-steps 30
```

On Apple Silicon, `arch -arm64` was used for the DQN RoboDK macro in the recorded setup. Your Python, RoboDK, and package versions may require adjustments.

## Reproducibility and evidence

Before treating the results as independently reproducible, make sure the repository includes:

- The exact source code used for the V3 evaluation
- The V3 checkpoint, if its size and licence permit distribution
- The training and evaluation CSV files
- The configuration used for the reported experiment
- Software dependency versions
- The RoboDK station file, if it can legally and technically be shared
- A short demonstration video and representative screenshots

Keep original-DQN and V3 artefacts clearly separated. Do not present duplicate files as independent runs.

## Limitations and future work

Current limitations include:

1. The supplied V3 evidence represents one training run; multi-seed statistics are not available.
2. Randomized evaluation achieved 80.5% success, leaving 39 failures out of 200 trials.
3. The recorded RoboDK action trace contains only `MOVE_PLUS_Z`; varied learned corrections in RoboDK remain to be demonstrated.
4. Individual motion preflight checks do not establish complete simultaneous dual-arm collision safety.
5. The spring-contact model is a simulation approximation.
6. No physical-robot installation experiment has been reported.
7. The complete V3 training configuration was not fully recovered.

Future work should investigate randomized failures, evaluate multiple training seeds, test more varied policy actions in RoboDK, strengthen synchronized dual-arm collision verification, improve contact-model fidelity, and eventually conduct hardware-in-the-loop or physical-robot experiments.

## Citation

If you use or build on this project, cite the repository using its published GitHub URL and release/version once available. Add the full bibliographic details of the project’s source paper and any external methods or software cited in the final report. Do not add unverified references.

## Author and project context

Developed as an **Industrial Robot Technology course project**. The work focuses on the intersection of reinforcement learning, force-guided manipulation, contact modelling, and dual-arm robotic simulation.

---

**Before making this repository public:** review the source files and station assets for credentials, personal information, third-party files, and licence restrictions. Replace `<YOUR_REPOSITORY_URL>` after creating the GitHub repository, and verify the setup instructions on a clean environment.
