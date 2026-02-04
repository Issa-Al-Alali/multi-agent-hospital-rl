# SmartTriage-Ensemble 🏥🤖

> **Robust Hospital Resource Management via Multi-Algorithm Reinforcement Learning**

**SmartTriage-Ensemble** is an advanced Reinforcement Learning (RL) project designed to solve the complex problem of hospital patient triage and resource allocation during high-stress scenarios. Unlike traditional single-agent approaches, this project leverages a **Ensemble Strategy** combining **PPO, A2C, and DQN** agents to ensure robust, life-saving decision making.

## 🌟 Key Features

- **Multi-Algorithm Core**: Trains three distinct RL champions:
  - **PPO** (Proximal Policy Optimization) - The stable baseline.
  - **A2C** (Advantage Actor Critic) - The adaptive explorer.
  - **DQN** (Deep Q-Network) - The crisis manager (uses Experience Replay).
- **Advanced Ensembling**:
  - **🗳️ Voting Ensemble**: Aggregates decisions via majority vote for stability.
  - **🧠 Stacking Ensemble**: A trained Meta-Learner (PPO) that learns _which_ agent to trust based on the specific hospital state.
- **Live Visualization**: A Pygame-based real-time rendering engine to watch agents manage the ER.
- **Custom Environment**: `SimpleHospitalEnv` simulates patient arrival, severity degradation, and bed resource constraints (General vs. ICU).

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- `gymnasium`, `stable-baselines3`, `pygame`, `numpy`, `pandas`, `matplotlib`

### Installation

```bash
git clone https://github.com/YourUsername/SmartTriage-Ensemble.git
cd SmartTriage-Ensemble
pip install -r requirements.txt
```

## 🛠️ Usage

### 1. Train the Agents

Train all three base models (PPO, A2C, DQN) and the Stacking Meta-Learner in one go:

```bash
python train_agents.py
```

### 2. Live Visualization

Watch the agents learn and act in real-time (slower, but cool to watch):

```bash
python train_agents.py --visual
```

### 3. Evaluate & Compare

Run a comprehensive benchmark to see who saves the most lives:

```bash
python evaluate.py
```

_Output: Generates `results.csv` and `comparison.png`._

## 📂 Project Structure

- `hospital_env.py`: The custom Gym environment (logic + rendering).
- `train_agents.py`: Unified training pipeline for Base Agents + Meta-Learner.
- `evaluate.py`: Benchmarking script for all models.
- `ensemble_voting.py`: Logic for Majority Voting.
- `ensemble_stacking.py`: Inference logic for the Stacking Meta-Learner.
- `visualize.py`: Generates performance plots.