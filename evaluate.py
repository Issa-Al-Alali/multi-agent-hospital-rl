# evaluate.py
from hospital_env import SimpleHospitalEnv
from ensemble_voting import VotingEnsemble
from ensemble_stacking import StackingEnsemble
from stable_baselines3 import PPO, A2C, DQN
import numpy as np

def test_agent(agent, agent_name, num_episodes=20):
    """Test an agent and return metrics"""
    env = SimpleHospitalEnv(reward_type='utilitarian')
    
    all_deaths = []
    all_saved = []
    all_waiting = []
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            
            obs, _, done, _, info = env.step(action)
        
        all_deaths.append(info['deaths'])
        all_saved.append(info['saved'])
        all_waiting.append(info['waiting'])
    
    return {
        'Agent': agent_name,
        'Avg Deaths': np.mean(all_deaths),
        'Avg Saved': np.mean(all_saved),
        'Survival Rate': np.mean(all_saved) / (np.mean(all_saved) + np.mean(all_deaths)) * 100,
        'Avg Queue': np.mean(all_waiting)
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("EVALUATING ALL AGENTS")
    print("="*60 + "\n")
    
    # Load agents
    try:
        ppo_agent = PPO.load('models/PPO_agent')
        a2c_agent = A2C.load('models/A2C_agent')
        dqn_agent = DQN.load('models/DQN_agent')
        voting_ens = VotingEnsemble()
        stacking_ens = StackingEnsemble()
    except Exception as e:
        print(f"Error loading models: {e}")
        exit()
    
    # Test each
    results = []
    for agent, name in [
        (ppo_agent, 'PPO'),
        (a2c_agent, 'A2C'),
        (dqn_agent, 'DQN'),
        (voting_ens, 'VotingEnsemble'),
        (stacking_ens, 'StackingEnsemble')
    ]:
        print(f"Testing {name}...")
        result = test_agent(agent, name)
        results.append(result)
    
    # Print results
    import pandas as pd
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    print("\n")
    
    df.to_csv('results.csv', index=False)
    print("✓ Saved to results.csv")