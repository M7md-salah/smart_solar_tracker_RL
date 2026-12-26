<div align="center">

# Smart Solar Tracker with Reinforcement Learning

**Maximizing net solar energy through error-based Q-Learning, with Sim-to-Real C++ export for ESP32**

[[https://colab.research.google.com/assets/colab-badge.svg]](https://colab.research.google.com/github/M7md-salah/smart_solar_tracker_RL/blob/main/Smart_Solar_Tracker_Rl.ipynb)
[https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white]
[https://img.shields.io/badge/Gymnasium-Custom%20Env-FF6F00]
[https://img.shields.io/badge/Algorithm-Tabular%20Q--Learning-2E7D32]
[https://img.shields.io/badge/Deploy-ESP32%20%2F%20C%2B%2B-E7352C?logo=espressif&logoColor=white]

</div>

---

## Why This Project?

Fixed solar panels lose significant generation in the morning and late afternoon, while naive LDR trackers waste actuator power continuously chasing the sun even through cloudy periods.

This project solves that **net-energy optimization problem** from first principles using **Reinforcement Learning (`Q-Learning`)** inside a custom **Gymnasium** environment—and bridges simulation to hardware by compiling the learned policy into a **50-byte C++ lookup table (`RL_POLICY[25][2]`)** ready for **ESP32 / Arduino**.

---

## System Architecture (Sim-to-Real Pipeline)

```mermaid
flowchart LR
    A["Custom Gymnasium Env\n(Sun + Cosine Law + Clouds)"] --> B["State Reduction\nerror = panel - sun\n(50 states total)"]
    B --> C["Tabular Q-Learning\n20,000 Episodes\nDecayed Epsilon-Greedy"]
    C --> D["Benchmark Evaluation\n500 Identical Days\nFixed vs Greedy vs RL"]
    C --> E["C++ Policy Export\nesp32_rl_policy.h\n(50 bytes RAM)"]
    E --> F["Future Hardware\nESP32 + Dual LDR + Servo"]
```

---

## Verified Benchmark Results (500 Simulated Days)

All three controllers were evaluated on the **exact same 500 weather sequences** (`move_cost = 0.15`, `sunny = 100%`, `cloudy = 20%`) for a fair engineering comparison:

| Controller | Avg Net Energy / Day | Solar Generated | Motor Cost | Avg Moves / Day | vs. Fixed Panel |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed Panel (`90°`) | `5.23` | `5.23` | `0.00` | `0.0` | Baseline |
| Greedy LDR Tracker | `7.02` | `8.82` | `1.80` | `12.0` | `+34.2%` |
| **RL Q-Learning Agent** | **`7.02`** | **`8.82`** | **`1.80`** | **`12.0`** | **`+34.2%`** |

[solar_tracker_results.png]

> **Key Engineering Finding:** Without any hardcoded `if/else` tracking rules, the Q-Learning agent discovered the optimal solar tracking policy purely from net-energy rewards, beating the fixed `90°` panel by **+34.2%**. Increasing `move_cost` (e.g., `0.35` for heavier actuators) pushes the RL agent to learn energy-saving pauses during cloudy hours.

---

## Control-Theory Insight: State Reduction

A naive formulation storing absolute panel angle, sun angle, and weather produces:

```text
13 panel angles × 13 sun angles × 2 weather states = 338 states
```

Because solar output depends only on the **angular alignment error** (just like the error signal $e(t)$ in a PID controller), the state space collapses to:

```text
error_idx = (panel_idx - sun_idx) + 12    →  0..24  (25 states)
weather   = 0 (Sunny) | 1 (Cloudy)        →  2 states
Total     = 25 × 2 = 50 states  (7× smaller, faster convergence)
```

---

## Physics & Reward Model

The panel moves between `13` discrete positions (`0°` to `180°` in `15°` steps) with mechanical limit clamping (`0° ≤ θ ≤ 180°`).

```text
net_energy   = solar_energy - motor_energy
solar_energy = irradiance × max(0, cos(panel_angle - sun_angle))
motor_energy = move_cost  (only when the panel actually moves)
```

Weather transitions follow a realistic two-state Markov chain so clouds occur in continuous intervals rather than random flickering.

---

## Q-Learning Configuration

| Parameter | Value | Purpose |
| :--- | :---: | :--- |
| Episodes | `20,000` | Full policy convergence |
| Discount factor (`γ`) | `0.95` | Balances current vs. future energy |
| Exploration (`ε`) | `1.0 → 0.05` (`×0.9997`) | Explore early, exploit later |
| Learning rate (`α`) | `0.20 → 0.02` (linear decay) | Fast start, stable convergence |
| Q-table shape | `(25, 2, 3)` | 150 total entries |

---

## Embedded Deployment Ready (`esp32_rl_policy.h`)

The trained Q-table is stripped down to a `const uint8_t RL_POLICY[25][2]` lookup table (**50 bytes**). On an **ESP32 / Arduino**, real-time control executes in a single array lookup with zero neural network overhead:

```cpp
// Actions: 0 = Move Left (-15°), 1 = Stay (0°), 2 = Move Right (+15°)
uint8_t action = RL_POLICY[error_idx][weather];
if (action == 0) angle -= 15;
else if (action == 2) angle += 15;
angle = constrain(angle, 0, 180);
servo.write(angle);
```

---

## Run It Yourself

### Option 1: Google Colab (Recommended)

Click the **Open in Colab** badge at the top of this page and select **Runtime → Run all**.

### Option 2: Local Machine

```bash
git clone [https://github.com/M7md-salah/smart_solar_tracker_RL.git](https://github.com/M7md-salah/smart_solar_tracker_RL.git)
cd smart_solar_tracker_RL
python -m pip install --upgrade gymnasium numpy matplotlib
jupyter notebook Smart_Solar_Tracker_Rl.ipynb
```

---

## Project Structure

```text
smart_solar_tracker_RL/
├── Smart_Solar_Tracker_Rl.ipynb   # Full training, evaluation & export notebook
├── solar_tracker_results.png      # Verified 3-panel results chart
├── esp32_rl_policy.h              # Auto-generated C++ policy (50 bytes)
├── certificate.jpg                # DataCamp completion proof
└── README.md
```

---

## Verified Credential

Completed **Reinforcement Learning with Gymnasium in Python** on **DataCamp** (4 hours — December 26, 2026 | Certificate `#51531607`).

[certificate.jpg]

---

## Roadmap

- [x] Custom `SmartSolarTrackerEnv` with cosine irradiance & Markov clouds
- [x] Error-based state reduction (`338 → 50` states)
- [x] Tabular Q-Learning benchmarked against Fixed & Greedy LDR baselines
- [x] C++ header export (`esp32_rl_policy.h`)
- [ ] Hardware integration: ESP32 + dual LDR sensors + servo + small solar panel
- [ ] Continuous-angle Deep RL comparison (`DQN` / `PPO`)

---

## Author

**Mohamed Salah Al Dien Mohamed** — Mechatronics Engineering Student
- GitHub: [@M7md-salah](https://github.com/M7md-salah)
