from stable_baselines3 import PPO, A2C, DQN
import numpy as np

class StackingEnsemble:
    """
    Uses a trained Meta-Learner (PPO) to select the best agent for the current state.
    """
    
    def __init__(self):
        print("Loading stacking base models...")
        self.agents = [
            PPO.load('models/PPO_agent'),
            A2C.load('models/A2C_agent'),
            DQN.load('models/DQN_agent')
        ]
        
        print("Loading stacking meta-learner...")
        try:
            self.p_selector = PPO.load('models/stacking_meta_agent')
            print("✓ Stacking Ensemble loaded")
        except:
            print("! Error: Meta-Agent not found. Run train_stacking.py first.")
            self.p_selector = None

    def predict(self, observation, deterministic=True):
        if self.p_selector is None:
            return self.agents[0].predict(observation, deterministic=True)
            
        # 1. Ask the Boss (Meta-Agent) who to trust
        agent_idx, _ = self.p_selector.predict(observation, deterministic=True)
        
        # 2. Ask the Chosen Agent for the actual action
        selected_agent = self.agents[int(agent_idx)]
        action, _ = selected_agent.predict(observation, deterministic=deterministic)
        
        return action, None 
