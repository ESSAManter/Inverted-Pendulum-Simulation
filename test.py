import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import numpy as np


class RealTimePlotter:
    def __init__(self, max_points=1000, title="Real-time Plot", xlabel="Time", ylabel="State"):
        """
        Initialize real-time plotter
        
        Parameters:
        - max_points: Maximum number of points to display (older points are discarded)
        - title, xlabel, ylabel: Plot labels
        """
        self.max_points = max_points
        self.time_data = []
        self.state_data = []
        
        # Create figure and axis
        self.fig, self.ax = plt.subplots(figsize=(6, 3))
        self.line, = self.ax.plot([], [], 'b-', linewidth=2)
        
        # Set up plot
        self.ax.set_title(title)
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        self.ax.grid(True, alpha=0.3)
        
        # Enable interactive mode
        plt.ion()
        plt.show()
    
    def update(self, time_sample, state_sample):
        """
        Update plot with new data point
        
        Parameters:
        - time_sample: Current time value (scalar)
        - state_sample: Current state value (scalar or 1D array)
        """
        # Handle both scalar and array states
        if np.isscalar(state_sample):
            state_sample = [state_sample]
        
        # Add new data
        self.time_data.append(time_sample)
        self.state_data.append(state_sample)
        
        # Keep only the most recent points
        if len(self.time_data) > self.max_points:
            self.time_data = self.time_data[-self.max_points:]
            self.state_data = self.state_data[-self.max_points:]
        
        # Update plot data
        if len(np.array(self.state_data).shape) == 1:
            # Single state variable
            self.line.set_data(self.time_data, self.state_data)
        else:
            # Multiple state variables (plot first one, or modify as needed)
            self.line.set_data(self.time_data, [s[0] for s in self.state_data])
        
        # Auto-scale axes
        if len(self.time_data) > 1:
            self.ax.set_xlim(min(self.time_data), max(self.time_data))
            all_states = np.array(self.state_data).flatten()
            state_range = max(all_states) - min(all_states)
            margin = state_range * 0.1 if state_range > 0 else 0.1
            self.ax.set_ylim(min(all_states) - margin, max(all_states) + margin)
        
        # Redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def clear(self):
        """Clear the plot data"""
        self.time_data = []
        self.state_data = []
        self.line.set_data([], [])
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

# Simple function version (if you prefer a function over a class)
def create_realtime_plotter(max_points=1000, title="Real-time Plot", xlabel="Time", ylabel="State"):
    """
    Create a real-time plotting function
    
    Returns a function that takes (time_sample, state_sample) and plots them
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    line, = ax.plot([], [], 'b-', linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    
    time_data = []
    state_data = []
    
    plt.ion()
    plt.show()
    
    def plot_update(time_sample, state_sample):
        # Handle both scalar and array states
        if np.isscalar(state_sample):
            state_sample = [state_sample]
        
        time_data.append(time_sample)
        state_data.append(state_sample)
        
        # Keep only recent points
        if len(time_data) > max_points:
            time_data.pop(0)
            state_data.pop(0)
        
        # Update plot
        if len(np.array(state_data).shape) == 1:
            line.set_data(time_data, state_data)
        else:
            line.set_data(time_data, [s[0] for s in state_data])
        
        # Auto-scale
        if len(time_data) > 1:
            ax.set_xlim(min(time_data), max(time_data))
            all_states = np.array(state_data).flatten()
            state_range = max(all_states) - min(all_states)
            margin = state_range * 0.1 if state_range > 0 else 0.1
            ax.set_ylim(min(all_states) - margin, max(all_states) + margin)
        
        fig.canvas.draw()
        fig.canvas.flush_events()
    
    return plot_update

# Example usage for your inverted pendulum:
if __name__ == "__main__":
    # Method 1: Using the class
    plotter = RealTimePlotter(title="Pendulum Angle", ylabel="Theta (rad)")
    
    # In your simulation loop:
    # for t in time_steps:
    #     theta = get_pendulum_angle()
    #     plotter.update(t, theta)
    
    # Method 2: Using the function
    # plot_theta = create_realtime_plotter(title="Pendulum Angle", ylabel="Theta (rad)")
    # 
    # In your simulation loop:
    # for t in time_steps:
    #     theta = get_pendulum_angle()
    #     plot_theta(t, theta)
    
    # Demo with fake data
    import time
    for i in range(200):
        t = i * 0.1
        theta = np.pi + 0.5 * np.sin(t)  # Simulated pendulum angle
        plotter.update(t, theta)
        time.sleep(0.05)  # Simulate real-time