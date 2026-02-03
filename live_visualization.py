# live_visualization.py
from hospital_env import SimpleHospitalEnv
from ensemble import SimpleEnsemble
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import numpy as np

class HospitalVisualizer:
    def __init__(self, env, agent, agent_name):
        self.env = env
        self.agent = agent
        self.agent_name = agent_name
        
        # Data tracking
        self.deaths_history = deque(maxlen=300)
        self.saves_history = deque(maxlen=300)
        self.queue_history = deque(maxlen=300)
        self.beds_history = deque(maxlen=300)
        self.crisis_history = deque(maxlen=300)
        
        # Initialize plot
        self.fig, self.axes = plt.subplots(2, 2, figsize=(14, 10))
        self.fig.suptitle(f'Hospital Simulation - {agent_name}', fontsize=16, fontweight='bold')
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    def init_plot(self):
        """Initialize the plot elements"""
        
        # Plot 1: Cumulative Outcomes
        self.axes[0, 0].set_title('Cumulative Patient Outcomes', fontweight='bold')
        self.axes[0, 0].set_xlabel('Time Step')
        self.axes[0, 0].set_ylabel('Count')
        self.axes[0, 0].grid(True, alpha=0.3)
        self.line_saves, = self.axes[0, 0].plot([], [], 'g-', linewidth=2, label='Saved')
        self.line_deaths, = self.axes[0, 0].plot([], [], 'r-', linewidth=2, label='Deaths')
        self.axes[0, 0].legend()
        
        # Plot 2: Queue Length
        self.axes[0, 1].set_title('Waiting Queue Length', fontweight='bold')
        self.axes[0, 1].set_xlabel('Time Step')
        self.axes[0, 1].set_ylabel('Patients Waiting')
        self.axes[0, 1].grid(True, alpha=0.3)
        self.line_queue, = self.axes[0, 1].plot([], [], 'b-', linewidth=2)
        
        # Plot 3: Bed Occupancy
        self.axes[1, 0].set_title('Bed Occupancy', fontweight='bold')
        self.axes[1, 0].set_xlabel('Time Step')
        self.axes[1, 0].set_ylabel('Occupied Beds')
        self.axes[1, 0].grid(True, alpha=0.3)
        total_beds = self.env.max_beds + self.env.max_icu_beds
        self.axes[1, 0].axhline(y=total_beds, color='r', linestyle='--', label='Capacity', alpha=0.5)
        self.line_beds, = self.axes[1, 0].plot([], [], 'purple', linewidth=2, label='Occupied')
        self.axes[1, 0].legend()
        
        # Plot 4: Crisis Level
        self.axes[1, 1].set_title('Crisis Level Over Time', fontweight='bold')
        self.axes[1, 1].set_xlabel('Time Step')
        self.axes[1, 1].set_ylabel('Crisis Level')
        self.axes[1, 1].set_ylim(0.5, 3.5)
        self.axes[1, 1].set_yticks([1, 2, 3])
        self.axes[1, 1].set_yticklabels(['Calm', 'Busy', 'Crisis'])
        self.axes[1, 1].grid(True, alpha=0.3)
        self.line_crisis, = self.axes[1, 1].plot([], [], 'orange', linewidth=2)
        
        return (self.line_saves, self.line_deaths, self.line_queue, 
                self.line_beds, self.line_crisis)
    
    def update_plot(self, frame):
        """Update plot with new data"""
        
        if frame == 0:
            self.obs, _ = self.env.reset()
            self.done = False
            self.step_count = 0
        
        if not self.done:
            # Agent takes action
            action, _ = self.agent.predict(self.obs, deterministic=True)
            self.obs, _, self.done, _, info = self.env.step(action)
            
            # Record data
            self.deaths_history.append(info['deaths'])
            self.saves_history.append(info['saved'])
            self.queue_history.append(info['waiting'])
            occupied = len(self.env.occupied_beds) + len(self.env.occupied_icu)
            self.beds_history.append(occupied)
            self.crisis_history.append(self.env.crisis_level)
            
            self.step_count += 1
            
            # Update plots
            x_data = list(range(len(self.deaths_history)))
            
            self.line_saves.set_data(x_data, list(self.saves_history))
            self.line_deaths.set_data(x_data, list(self.deaths_history))
            self.line_queue.set_data(x_data, list(self.queue_history))
            self.line_beds.set_data(x_data, list(self.beds_history))
            self.line_crisis.set_data(x_data, list(self.crisis_history))
            
            # Adjust axis limits
            for ax in self.axes.flat:
                ax.relim()
                ax.autoscale_view()
            
            # Update title with current stats
            if info['saved'] + info['deaths'] > 0:
                survival_rate = info['saved'] / (info['saved'] + info['deaths']) * 100
            else:
                survival_rate = 0
            
            self.fig.suptitle(
                f"{self.agent_name} - Step {self.step_count}/300 | "
                f"Saved: {info['saved']} | Deaths: {info['deaths']} | "
                f"Survival: {survival_rate:.1f}%",
                fontsize=14, fontweight='bold'
            )
        
        return (self.line_saves, self.line_deaths, self.line_queue, 
                self.line_beds, self.line_crisis)
    
    def animate(self):
        """Start the animation"""
        anim = animation.FuncAnimation(
            self.fig, self.update_plot, init_func=self.init_plot,
            frames=300, interval=50, blit=True, repeat=False
        )
        plt.show()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\nUsage: python live_visualization.py [utilitarian|egalitarian|efficient|ensemble]")
        sys.exit(1)
    
    agent_type = sys.argv[1].lower()
    
    # Load agent
    if agent_type == 'ensemble':
        agent = SimpleEnsemble()
        agent_name = "ENSEMBLE"
    else:
        agent = PPO.load(f'models/{agent_type}_agent')
        agent_name = agent_type.upper()
    
    # Create environment
    env = SimpleHospitalEnv('utilitarian')
    
    # Create and run visualization
    visualizer = HospitalVisualizer(env, agent, agent_name)
    visualizer.animate()