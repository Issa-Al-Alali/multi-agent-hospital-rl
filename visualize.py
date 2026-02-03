# visualize.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def create_charts():
    df = pd.read_csv('results.csv')
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Chart 1: Survival Rate
    axes[0].bar(df['Agent'], df['Survival Rate'], color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4'])
    axes[0].set_ylabel('Survival Rate (%)')
    axes[0].set_title('Survival Rate by Agent')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Chart 2: Deaths
    axes[1].bar(df['Agent'], df['Avg Deaths'], color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4'])
    axes[1].set_ylabel('Average Deaths')
    axes[1].set_title('Deaths per Episode')
    axes[1].tick_params(axis='x', rotation=45)
    
    # Chart 3: Queue Length
    axes[2].bar(df['Agent'], df['Avg Queue'], color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4'])
    axes[2].set_ylabel('Average Queue Length')
    axes[2].set_title('Patient Queue Size')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=300)
    print("✓ Saved comparison.png")
    plt.show()

if __name__ == "__main__":
    create_charts()