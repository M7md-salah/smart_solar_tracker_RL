# Smart Solar Tracker with Reinforcement Learning

**Maximizing net solar energy through error-based Q-Learning, with Sim-to-Real C++ export for ESP32**

&lt;p align=&quot;left&quot;&gt;
  &lt;a href=&quot;https://colab.research.google.com/github/M7md-salah/smart_solar_tracker_RL/blob/main/Smart_Solar_Tracker_Rl.ipynb&quot;&gt;
    &lt;img src=&quot;https://colab.research.google.com/assets/colab-badge.svg&quot; alt=&quot;Open In Colab&quot; /&gt;
  &lt;/a&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Python-3.x-3776AB?logo=python&amp;logoColor=white&quot; alt=&quot;Python&quot; /&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Gymnasium-Custom%20Env-FF6F00&quot; alt=&quot;Gymnasium&quot; /&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Algorithm-Tabular%20Q--Learning-2E7D32&quot; alt=&quot;Q-Learning&quot; /&gt;
  &lt;img src=&quot;https://img.shields.io/badge/Deploy-ESP32%20%2F%20C%2B%2B-E7352C?logo=espressif&amp;logoColor=white&quot; alt=&quot;ESP32&quot; /&gt;
&lt;/p&gt;

---

## Why This Project?

Fixed solar panels lose significant generation in the morning and late afternoon, while naive LDR trackers waste actuator power continuously chasing the sun even through cloudy periods.

This project solves that **net-energy optimization problem** from first principles using **Reinforcement Learning (`Q-Learning`)** inside a custom **Gymnasium** environment—and bridges simulation to hardware by compiling the learned policy into a **50-byte C++ lookup table** (`RL_POLICY[25][2]`) ready for **ESP32 / Arduino**.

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

All three controllers were evaluated on the **exact same 500 weather sequences** ($c_{\text{move}} = 0.15$, $I_{\text{sunny}} = 1.0$, $I_{\text{cloudy}} = 0.20$) for a fair engineering comparison:

| Controller | Avg Net Energy / Day | Solar Generated | Motor Cost | Avg Moves / Day | vs. Fixed Panel |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed Panel ($90^\circ$) | `5.23` | `5.23` | `0.00` | `0.0` | Baseline |
| Greedy LDR Tracker | `7.02` | `8.82` | `1.80` | `12.0` | `+34.2%` |
| **RL Q-Learning Agent** | **`7.02`** | **`8.82`** | **`1.80`** | **`12.0`** | **`+34.2%`** |

&lt;p align=&quot;center&quot;&gt;
  &lt;img src=&quot;./solar_tracker_results.png&quot; alt=&quot;Smart Solar Tracker RL Results&quot; width=&quot;95%&quot; /&gt;
&lt;/p&gt;

> **Key Engineering Finding:** Without any hardcoded `if/else` tracking rules, the Q-Learning agent discovered the optimal solar tracking policy purely from net-energy rewards, beating the fixed $90^\circ$ panel by **+34.2%**. Increasing $c_{\text{move}}$ (e.g., to $0.35$ for heavier actuators) pushes the RL agent to learn energy-saving pauses during cloudy hours.

---

## Mathematical Formulation

### 1. Control-Theory Insight: State Reduction

A naive formulation storing absolute panel angle, sun angle, and weather yields:

$$|\mathcal{S}_{\text{naive}}| = 13 \times 13 \times 2 = 338 \text{ states}$$

Because solar irradiance depends only on the **angular alignment error**—identical to the error signal $e(t)$ in a PID controller—the state space collapses cleanly to:

$$e = i_{\text{panel}} - i_{\text{sun}} \in \{-12, \dots, 12\}$$

$$i_{\text{error}} = e + 12 \in \{0, \dots, 24\}, \qquad w \in \{0\text{ (Sunny)},\ 1\text{ (Cloudy)}\}$$

$$|\mathcal{S}| = 25 \times 2 = 50 \text{ states} \quad (\approx 7\times \text{ smaller, faster convergence})$$

### 2. Physics & Reward Function

The panel operates across $13$ discrete angles ($\theta_{\text{panel}} \in \{0^\circ, 15^\circ, \dots, 180^\circ\}$) with mechanical limit clamping ($0^\circ \le \theta_{\text{panel}} \le 180^\circ$):

$$r_t = E_{\text{solar}} - E_{\text{motor}}$$

$$E_{\text{solar}} = I_{\text{sun}}(w_t) \cdot \max\!\bigl(0,\ \cos(\theta_{\text{panel}} - \theta_{\text{sun}})\bigr)$$

$$E_{\text{motor}} = \begin{cases} c_{\text{move}}, & \text{if panel actually moved} \\ 0, & \text{otherwise} \end{cases}$$

Weather transitions follow a two-state Markov chain ($P(\text{S} \to \text{C}) = 0.18$, $P(\text{C} \to \text{S}) = 0.25$) so clouds occur in continuous, realistic intervals.

### 3. Q-Learning Update Rule

At each step $t$, the agent updates its Q-table of shape $(25 \times 2 \times 3)$ using:

$$Q(s_t, a_t) \leftarrow (1 - \alpha)\,Q(s_t, a_t) + \alpha \Bigl[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') \Bigr]$$

---

## Training Configuration

| Parameter | Symbol | Value | Purpose |
| :--- | :---: | :---: | :--- |
| Episodes | $N$ | `20,000` | Full policy convergence |
| Discount factor | $\gamma$ | `0.95` | Balances immediate vs. future energy |
| Exploration rate | $\varepsilon$ | $1.0 \to 0.05$ ($\times 0.9997$) | Explore early, exploit later |
| Learning rate | $\alpha$ | $0.20 \to 0.02$ | Fast start, stable convergence |
| Action space | $\mathcal{A}$ | $\{0, 1, 2\}$ | Left ($-15^\circ$), Stay ($0^\circ$), Right ($+15^\circ$) |

---

## Embedded Deployment Ready (`esp32_rl_policy.h`)

The trained Q-table is compiled into a compact `const uint8_t RL_POLICY[25][2]` lookup table (**50 bytes**). On an **ESP32 / Arduino**, real-time inference runs in a single array lookup with zero neural network overhead:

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
git clone https://github.com/M7md-salah/smart_solar_tracker_RL.git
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

&lt;p align=&quot;center&quot;&gt;
  &lt;img src=&quot;./certificate.jpg&quot; alt=&quot;DataCamp Statement of Accomplishment&quot; width=&quot;75%&quot; /&gt;
&lt;/p&gt;

---

## Roadmap

- [x] Custom `SmartSolarTrackerEnv` with cosine irradiance & Markov clouds
- [x] Error-based state reduction ($338 \to 50$ states)
- [x] Tabular Q-Learning benchmarked against Fixed & Greedy LDR baselines
- [x] C++ header export (`esp32_rl_policy.h`)
- [ ] Hardware integration: ESP32 + dual LDR sensors + servo + small solar panel
- [ ] Continuous-angle Deep RL comparison (`DQN` / `PPO`)

---

## Author & Connect

**Mohamed Salah Al Dien Mohamed** — Mechatronics Engineering Student

&lt;p align=&quot;left&quot;&gt;
  &lt;a href=&quot;https://www.linkedin.com/in/mohamed-salah-aldein-556441262&quot;&gt;
    &lt;img src=&quot;https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&amp;logoColor=white&quot; alt=&quot;LinkedIn&quot; /&gt;
  &lt;/a&gt;
  &amp;nbsp;
  &lt;a href=&quot;https://github.com/M7md-salah&quot;&gt;
    &lt;img src=&quot;https://img.shields.io/badge/GitHub-M7md--salah-181717?logo=github&amp;logoColor=white&quot; alt=&quot;GitHub&quot; /&gt;
  &lt;/a&gt;
&lt;/p&gt;

- LinkedIn: https://www.linkedin.com/in/mohamed-salah-aldein-556441262
- GitHub: https://github.com/M7md-salah
