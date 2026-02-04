from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.callbacks import BaseCallback
from hospital_env import SimpleHospitalEnv
import gymnasium as gym
import numpy as np
import os
import sys

class RenderCallback(BaseCallback):
    """
    Callback that renders the environment during training.
    """
    def __init__(self, verbose=0):
        super(RenderCallback, self).__init__(verbose)

    def _on_step(self) -> bool:
        # Render the environment
        try:
            self.training_env.env_method("render")
        except Exception:
            # Fallback for non-vectorized env
            self.training_env.render()
        return True

def train_algorithm(algo_class, algo_name, timesteps=50000, visual=False):
    """Train a specific RL algorithm"""
    print(f"\n{'='*50}")
    print(f"Training {algo_name}..." + (" (VISUAL MODE)" if visual else ""))
    print(f"{'='*50}\n")
    
    env = SimpleHospitalEnv(
        reward_type='utilitarian', 
        render_mode='human' if visual else None
    )
    
    if algo_name == 'DQN':
        model = algo_class(
            'MultiInputPolicy',
            env,
            verbose=1,
            learning_rate=0.0001, # Lower LR for DQN usually better
            buffer_size=10000,
        )
    else:
        model = algo_class(
            'MultiInputPolicy',
            env,
            verbose=1,
            learning_rate=0.0003,
            n_steps=1024 if algo_name == 'PPO' else 5, # A2C uses 5
        )
    
    callbacks = [RenderCallback()] if visual else []
    
    try:
        model.learn(total_timesteps=timesteps, callback=callbacks)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current progress...")
    
    os.makedirs('models', exist_ok=True)
    model.save(f'models/{algo_name}_agent')
    print(f"✓ Saved {algo_name} agent\n")

# --- Stacking Meta-Learner ---
from gymnasium import spaces

class StackingEnv(gym.Env):
    """
    A Meta-Environment where the action is to choose WHICH agent should act.
    Action 0: Trust PPO
    Action 1: Trust A2C
    Action 2: Trust DQN
    """
    def __init__(self):
        super().__init__()
        self.env = SimpleHospitalEnv(reward_type='utilitarian')
        self.observation_space = self.env.observation_space
        self.action_space = spaces.Discrete(3)
        
        print("Loading base models for stacking...")
        try:
            self.agents = [
                PPO.load('models/PPO_agent'),
                A2C.load('models/A2C_agent'),
                DQN.load('models/DQN_agent')
            ]
        except Exception as e:
            print("! Error loading base models. Train them first.")
            raise e

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed)

    def step(self, action_idx):
        selected_agent = self.agents[action_idx]
        obs = self.env._get_obs() # Current state
        sub_action, _ = selected_agent.predict(obs, deterministic=True)
        return self.env.step(sub_action)

def train_stacking():
    print(f"\n{'='*50}")
    print("Training Stacking Meta-Learner...")
    print(f"{'='*50}\n")
    
    env = StackingEnv()
    model = PPO('MultiInputPolicy', env, verbose=1, learning_rate=0.0003, n_steps=2048)
    
    model.learn(total_timesteps=30000)
    
    model.save('models/stacking_meta_agent')
    print("✓ Saved stacking meta-agent")

if __name__ == "__main__":
    visual_mode = False
    if len(sys.argv) > 1 and sys.argv[1] == '--visual':
        visual_mode = True
        print("Visual mode enabled! (Expect slower training)")
    
    train_algorithm(PPO, 'PPO', timesteps=50000, visual=visual_mode)
    train_algorithm(A2C, 'A2C', timesteps=50000, visual=visual_mode)
    train_algorithm(DQN, 'DQN', timesteps=50000, visual=visual_mode)
    
    # Train stacking agent after base agents are done
    if not visual_mode: 
        train_stacking()