# ensemble.py
from stable_baselines3 import PPO
import numpy as np

class SimpleEnsemble:
    """Switch between agents based on crisis level"""
    
    def __init__(self):
        # Load trained agents
        self.agents = {
            'utilitarian': PPO.load('models/utilitarian_agent'),
            'egalitarian': PPO.load('models/egalitarian_agent'),
            'efficient': PPO.load('models/efficient_agent')
        }
    
    def predict(self, observation):
        """Choose agent based on crisis level"""
        crisis = observation['crisis_level']
        
        # Simple switching rule:
        if crisis == 1:  # Calm - be fair
            agent = self.agents['egalitarian']
        elif crisis == 2:  # Busy - be efficient
            agent = self.agents['efficient']
        else:  # Overwhelmed - save most lives
            agent = self.agents['utilitarian']
        
        action, _ = agent.predict(observation, deterministic=True)
        return action, agent