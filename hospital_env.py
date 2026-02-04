# hospital_env.py
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np

class SimpleHospitalEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, reward_type='utilitarian', render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        
        # Balanced difficulty
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Dict({
            'num_waiting': spaces.Discrete(21),
            'available_beds': spaces.Discrete(20),
            'crisis_level': spaces.Discrete(4),
            'severities': spaces.Box(0, 5, shape=(5,), dtype=np.float32)
        })
        
        self.max_beds = 7  # Total beds
        self.max_icu_beds = 7  # Special ICU beds for severe patients
        self.max_episode_steps = 300
        self.reward_type = reward_type
        
    def reset(self, seed=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.waiting_patients = []
        self.occupied_beds = []
        self.occupied_icu = []
        self.total_deaths = 0
        self.total_saved = 0
        self.crisis_level = 1
        self.total_admissions = 0
        self.total_wait_time = 0
        
        return self._get_obs(), {}
    
    def step(self, action):
        # Store old values for reward calculation
        old_deaths = self.total_deaths
        old_saved = self.total_saved
        
        # 1. Process action
        self._take_action(action)
        
        # 2. Time passes: patients in beds recover (or die)
        self._update_beds()
        
        # 3. New patients arrive
        self._add_new_patients()
        
        # 4. Waiting patients deteriorate
        self._update_waiting()
        
        # 5. Update crisis level
        self._update_crisis()
        
        self.step_count += 1
        done = self.step_count >= self.max_episode_steps
        
        # Calculate reward based on what happened this step
        reward = self._compute_step_reward(old_deaths, old_saved)
        
        return self._get_obs(), reward, done, False, self._get_info()
    
    def _take_action(self, action):
        if action == 5:  # Wait
            return
        
        # Check if valid action
        if action >= len(self.waiting_patients):
            return
        
        patient = self.waiting_patients[action]
        
        # Determine if patient needs ICU
        needs_icu = patient['severity'] >= 4
        
        if needs_icu:
            # Try to admit to ICU first
            if len(self.occupied_icu) < self.max_icu_beds:
                self.waiting_patients.pop(action)
                self.occupied_icu.append({
                    'severity': patient['severity'],
                    'time': 0,
                    'bed_type': 'ICU'
                })
                self.total_admissions += 1
                self.total_wait_time += patient['wait_time']
            # Otherwise try general bed (but worse outcomes)
            elif len(self.occupied_beds) < self.max_beds:
                self.waiting_patients.pop(action)
                self.occupied_beds.append({
                    'severity': patient['severity'],
                    'time': 0,
                    'bed_type': 'general',
                    'misplaced': True  # Severe patient in wrong bed
                })
                self.total_admissions += 1
                self.total_wait_time += patient['wait_time']
        else:
            # General bed patient
            if len(self.occupied_beds) < self.max_beds:
                self.waiting_patients.pop(action)
                self.occupied_beds.append({
                    'severity': patient['severity'],
                    'time': 0,
                    'bed_type': 'general',
                    'misplaced': False
                })
                self.total_admissions += 1
                self.total_wait_time += patient['wait_time']
    
    def _update_beds(self):
        # Update general beds
        for bed in self.occupied_beds[:]:
            bed['time'] += 1
            
            # Variable recovery time based on severity
            recovery_time = 15 + (bed['severity'] * 3)
            
            # Check if misplaced (severe patient in general bed)
            if bed.get('misplaced', False):
                # Higher chance of death
                if np.random.random() < 0.15:  # 15% death rate per step
                    self.occupied_beds.remove(bed)
                    self.total_deaths += 1
                    continue
                recovery_time = recovery_time * 1.5  # Takes longer
            
            if bed['time'] >= recovery_time:
                # Success probability based on severity
                success_rate = 0.95 - (bed['severity'] * 0.05)
                if np.random.random() < success_rate:
                    self.total_saved += 1
                else:
                    self.total_deaths += 1
                self.occupied_beds.remove(bed)
        
        # Update ICU beds
        for bed in self.occupied_icu[:]:
            bed['time'] += 1
            recovery_time = 20 + (bed['severity'] * 4)  # ICU takes longer
            
            if bed['time'] >= recovery_time:
                # Better success rate in ICU
                success_rate = 0.90
                if np.random.random() < success_rate:
                    self.total_saved += 1
                else:
                    self.total_deaths += 1
                self.occupied_icu.remove(bed)
    
    def _add_new_patients(self):
        # Arrival rate based on crisis level
        arrival_rate = {1: 0.5, 2: 0.9, 3: 1.4}[self.crisis_level]
        
        num_arrivals = np.random.poisson(arrival_rate)
        
        for _ in range(num_arrivals):
            if len(self.waiting_patients) < 20:
                # More severe patients during crisis
                if self.crisis_level >= 2:
                    severity = np.random.choice([1, 2, 3, 4, 5], 
                                               p=[0.1, 0.2, 0.3, 0.25, 0.15])
                else:
                    severity = np.random.choice([1, 2, 3, 4, 5], 
                                               p=[0.2, 0.3, 0.3, 0.15, 0.05])
                
                self.waiting_patients.append({
                    'severity': severity,
                    'wait_time': 0,
                    'original_severity': severity
                })
    
    def _update_waiting(self):
        for patient in self.waiting_patients[:]:
            patient['wait_time'] += 1
            
            # Patients deteriorate if waiting too long
            if patient['wait_time'] > 25 and patient['severity'] < 5:
                if np.random.random() < 0.05:  # 5% chance to worsen
                    patient['severity'] += 1
            
            # Death risk increases with severity and wait time
            death_risk = patient['severity'] * patient['wait_time'] / 100
            if np.random.random() < death_risk:
                self.waiting_patients.remove(patient)
                self.total_deaths += 1
    
    def _update_crisis(self):
        queue_len = len(self.waiting_patients)
        if queue_len < 4:
            self.crisis_level = 1
        elif queue_len < 10:
            self.crisis_level = 2
        else:
            self.crisis_level = 3
    
    def _get_obs(self):
        severities = np.zeros(5)
        for i, p in enumerate(self.waiting_patients[:5]):
            severities[i] = p['severity']
        
        total_occupied = len(self.occupied_beds) + len(self.occupied_icu)
        
        return {
            'num_waiting': min(len(self.waiting_patients), 20),
            'available_beds': max(0, (self.max_beds + self.max_icu_beds) - total_occupied),
            'crisis_level': self.crisis_level,
            'severities': severities.astype(np.float32)
        }
    
    def _get_info(self):
        avg_wait = self.total_wait_time / max(1, self.total_admissions)
        return {
            'deaths': self.total_deaths,
            'saved': self.total_saved,
            'waiting': len(self.waiting_patients),
            'avg_wait_time': avg_wait
        }
    
    def _compute_step_reward(self, old_deaths, old_saved):
        """Calculate reward for this step based on reward type"""
        
        # Changes this step
        new_deaths = self.total_deaths - old_deaths
        new_saves = self.total_saved - old_saved
        
        if self.reward_type == 'utilitarian':
            # Maximize lives saved, heavily penalize deaths
            reward = new_saves * 100 - new_deaths * 200
            # Small penalty for long queues
            reward -= len(self.waiting_patients) * 1
            
        elif self.reward_type == 'egalitarian':
            # Focus on fairness - minimize maximum waiting time
            if self.waiting_patients:
                max_wait = max(p['wait_time'] for p in self.waiting_patients)
                wait_penalty = max_wait * 3
            else:
                wait_penalty = 0
            
            reward = new_saves * 80 - new_deaths * 150 - wait_penalty
            
        elif self.reward_type == 'efficient':
            # Maximize bed utilization and throughput
            total_beds = self.max_beds + self.max_icu_beds
            occupied = len(self.occupied_beds) + len(self.occupied_icu)
            utilization = occupied / total_beds
            
            reward = new_saves * 70 - new_deaths * 150 + utilization * 20
            # Bonus for high throughput
            if self.total_admissions > 0:
                reward += 5
        
        else:
            reward = 0
        
        return reward

    def render(self, mode='human'):
        
        if not hasattr(self, 'screen'):
            pygame.init()
            self.screen = pygame.display.set_mode((800, 600))
            self.clock = pygame.time.Clock()
        
        self.screen.fill((255, 255, 255))
        
        # Draw beds
        for i in range(self.max_beds):
            color = (0, 255, 0) if i < len(self.occupied_beds) else (200, 200, 200)
            pygame.draw.rect(self.screen, color, (50, 50 + i*40, 100, 30))
        
        # Draw ICU beds
        for i in range(self.max_icu_beds):
            color = (255, 0, 0) if i < len(self.occupied_icu) else (200, 200, 200)
            pygame.draw.rect(self.screen, color, (200, 50 + i*40, 100, 30))
        
        # Draw waiting patients as dots
        for i, patient in enumerate(self.waiting_patients[:10]):
            severity_color = int(patient['severity'] * 50)
            pygame.draw.circle(self.screen, (severity_color, 0, 0), (400 + i*30, 100), 10)
        
        # Handle window events to prevent freezing
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                
        pygame.display.flip()
        self.clock.tick(10)