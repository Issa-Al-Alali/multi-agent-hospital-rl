# train_agents.py
from stable_baselines3 import PPO
from hospital_env import SimpleHospitalEnv
import os

def train_agent(reward_type, timesteps=50000):
    """Train one specialist agent"""
    print(f"\n{'='*50}")
    print(f"Training {reward_type} agent...")
    print(f"{'='*50}\n")
    
    env = SimpleHospitalEnv(reward_type=reward_type)
    
    model = PPO(
        'MultiInputPolicy',
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=1024,
        batch_size=64,
    )
    
    model.learn(total_timesteps=timesteps)
    
    os.makedirs('models', exist_ok=True)
    model.save(f'models/{reward_type}_agent')
    print(f"✓ Saved {reward_type} agent\n")

if __name__ == "__main__":
    # Train all three
    train_agent('utilitarian', timesteps=50000)
    train_agent('egalitarian', timesteps=50000)
    train_agent('efficient', timesteps=50000)