from stable_baselines3 import PPO, A2C, DQN
from collections import Counter
import numpy as np

class VotingEnsemble:
    """
    Combines PPO, A2C, and DQN using majority voting.
    """
    
    def __init__(self):
        print("Loading ensemble models...")
        self.models = {
            'PPO': PPO.load('models/PPO_agent'),
            'A2C': A2C.load('models/A2C_agent'),
            'DQN': DQN.load('models/DQN_agent')
        }
        print("✓ Ensemble loaded")
    
    def predict(self, observation, deterministic=True):
        votes = []
        
        # Collect votes from all agents
        for name, model in self.models.items():
            action, _ = model.predict(observation, deterministic=deterministic)
            votes.append(int(action))
            # print(f"  {name} voted: {action}") # Debug
        
        # Majority Vote
        counts = Counter(votes)
        action, count = counts.most_common(1)[0]
        
        # Tie-breaking: If 3 different votes (1, 1, 1 split), default to PPO (usually most robust)
        if count == 1: 
            action = votes[0] # PPO is index 0
            
        return action, None 
