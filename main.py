import pygame
import numpy as np
import math
from stateSpace import get_pendulum_accelerations
from utilites.pid_controller import PIDController
from utilites.realtimeploter import RealTimePlotter


def saturation(A,max,min):
    
    if A> max:
        A=max
    elif A < min:
        A=min
    else:
        A=A
    return A    

# Alternative optimized version using cumulative sum for even better performance
class MovingAverageFilterOptimized:
    def __init__(self, N):
        """
        Optimized version using cumulative sum for constant-time updates.
        """
        self.N = N
        self.buffer = np.zeros((N, 4))
        self.cumulative_sum = np.zeros(4)
        self.index = 0
        self.count = 0
        
    def update(self, state_vector):
        """
        Update filter with new sample using cumulative sum approach.
        """
        # Subtract the value that will be overwritten (if buffer is full)
        if self.count >= self.N:
            self.cumulative_sum -= self.buffer[self.index]
        
        # Add the new value to cumulative sum
        self.cumulative_sum += state_vector
        
        # Store the new sample
        self.buffer[self.index] = state_vector
        self.index = (self.index + 1) % self.N
        self.count += 1
        
        # Calculate average
        valid_samples = min(self.count, self.N)
        return self.cumulative_sum / valid_samples

class InvertedPendulumSimulation:
    def __init__(self, width=1000, height=800):
        """Initialize the simulation"""
        # Display settings
        self.width = width
        self.height = height
        self.screen = None
        self.clock = None
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (255, 0, 0)
        self.BLUE = (0, 0, 255)
        self.GREEN = (0, 255, 0)
        self.ORANGE = (255, 165, 0)
        self.PURPLE = (128, 0, 128)
        
        # Physics parameters with damping
        self.physics_params = {
            'm1': 1.0,     # cart mass (kg)
            'm2': 0.5,      # pendulum mass (kg)
            'g': 9.81,     # gravity (m/s²)
            'l': 1.0,       # pendulum length (m)
            'b_cart': 1.5,  # cart damping coefficient (N·s/m)
            'b_pend': 0.001 # pendulum damping coefficient (N·m·s/rad)
        }
        
        # Visualization scaling
        self.pixels_per_meter = 150
        self.cart_width = 40
        self.cart_height = 40
        self.bob_radius = 15
        self.track_length_meters=4
        
        # Simulation state
        self.reset_simulation()
        
        # Simulation controls
        self.dt = 0.0167#0.001 #0.00833 #0.0167  # ~60 FPS
        self.simulation_speed = 1.0  # 1.0 = real-time, 2.0 = 2x speed
        self.paused = False #True #True #
        self.show_debug = True
        
        # Performance tracking
        self.frame_count = 0
        self.simulation_time = 0.0

        #pid controller 
        self.pendulumController=PIDController(1,0.9,0.7,0.02,self.dt,(-10,10),(-10,10))

        self.filter =MovingAverageFilterOptimized(4)

        #plots 
        #self.cartXplot=RealTimePlotter(10000, "cart x pos")
        
    
    def reset_simulation(self):
        """Reset simulation to initial state"""
        # Cart state (in meters)
        self.cart_x = 0.0           # position (m)
        self.cart_x_dot = 0.0       # velocity (m/s)
        
        # Pendulum state
        self.pendulum_theta = np.deg2rad(180) # slightly off upright (radians)
        self.pendulum_theta_dot = 0.0      # angular velocity (rad/s)
        
        # Applied force
        self.applied_force = 5.0
    
    def initialize_pygame(self):
        """Initialize Pygame components"""
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Inverted Pendulum Simulation with Damping")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)
    
    def handle_input(self):
        """Handle user input"""
        keys = pygame.key.get_pressed()
        
        # Reset simulation
        if keys[pygame.K_r]:
            self.reset_simulation()
        
        # Pause/resume
        if keys[pygame.K_SPACE]:
            self.paused = not self.paused
        
        # Toggle debug info
        if keys[pygame.K_d]:
            self.show_debug = not self.show_debug
        
        # Apply forces
        self.applied_force = 0.0
        if keys[pygame.K_LEFT]:
            self.applied_force = -50.0
        if keys[pygame.K_RIGHT]:
            self.applied_force = 50.0
    
    def adjust_damping(self):
        """Handle damping adjustment keys"""
        keys = pygame.key.get_pressed()
        
        # Cart damping controls
        if keys[pygame.K_c]:  # increase cart damping
            self.physics_params['b_cart'] = min(20.0, self.physics_params['b_cart'] + 0.5)
        if keys[pygame.K_v]:  # decrease cart damping
            self.physics_params['b_cart'] = max(0.0, self.physics_params['b_cart'] - 0.5)
        
        # Pendulum damping controls
        if keys[pygame.K_p]:  # increase pendulum damping
            self.physics_params['b_pend'] = min(2.0, self.physics_params['b_pend'] + 0.1)
        if keys[pygame.K_o]:  # decrease pendulum damping
            self.physics_params['b_pend'] = max(0.0, self.physics_params['b_pend'] - 0.1)
    
    def update_physics(self):
        """Update physics simulation"""
        if self.paused:
            return        
        
        # Current state
        angle_for_controller = self.pendulum_theta - np.pi
        angle_for_controller = ((angle_for_controller + np.pi) % (2 * np.pi)) - np.pi
        state = [self.cart_x, self.cart_x_dot, angle_for_controller , self.pendulum_theta_dot]
        stateArr= np.array(state)
        #K=np.array([0.0000,	-2.0001	,14.7401	,0.2601])
        K=np.array([0.0000,	-2.0001	,5.7401	,0.2601])
        #K=np.array([-0.2449,-2.7900,24.3099,5.7900])
        #K=np.array([-2.5996	,-6.6330	,47.6646	,13.6330])
        #K=np.array([-0.0308	,-2.1682	,18.0958	,3.1682])
        #K=np.array([-0.0002	,-2.0051	,15.0652	,1.0051])
        #Klqr=np.array([-1.0000	,-5.2288	,45.7400	,12.9076])
        #Klqr=np.array([-0.1000,	-3.1549	,38.1586	,10.5086])
        # Get accelerations
        try:
            # if not (self.cart_x <= -(self.track_length_meters/2) or self.cart_x >= (self.track_length_meters/2)) : 
            #     self.applied_force = self.pendulumController.update(180,np.rad2deg(self.pendulum_theta)-180)
            # else :
            #      self.applied_force= 0
            #self.pendulumController.update(self.track_length_meters/2,np.rad2deg(self.pendulum_theta)-180)
            #stateArr=self.filter.update(stateArr)
            self.applied_force = np.dot(stateArr,K)
            #self.applied_force = saturation(self.applied_force,10,-10)
            print(f"pendulum thete ={self.pendulum_theta}")
            accelerations = get_pendulum_accelerations(state, self.applied_force, self.physics_params)
            cart_x_ddot, pendulum_theta_ddot = accelerations
        except Exception as e:
            print(f"Physics error: {e}")
            cart_x_ddot, pendulum_theta_ddot = 0.0, 0.0
        
        # Apply simulation speed
        dt_effective = self.dt * self.simulation_speed
        
        # Update velocities (Euler integration)
        self.cart_x_dot += cart_x_ddot * dt_effective
        self.pendulum_theta_dot += pendulum_theta_ddot * dt_effective
        
        # Update positions
        self.cart_x += self.cart_x_dot * dt_effective
        self.pendulum_theta += self.pendulum_theta_dot * dt_effective
        #self.cartXplot.update(self.simulation_time,self.cart_x)
        #print(f"sample time = {self.simulation_time} , cart posation = {self.cart_x}")
        # Wrap angle to [-π, π]
        self.pendulum_theta = ((self.pendulum_theta + np.pi) % (2 * np.pi)) - np.pi
        
        # Update time
        self.simulation_time += dt_effective
    # def update_physics(self):
    #     """Update physics simulation using RK4 integration (compact version)"""
    #     if self.paused:
    #         return
        
    #     dt_effective = self.dt * self.simulation_speed
    #     state = np.array([self.cart_x, self.cart_x_dot, self.pendulum_theta, self.pendulum_theta_dot])
        
    #     def derivative(s):
    #         try:
    #             # if self.simulation_time > 2 and self.simulation_time <2.5:
    #             #     self.applied_force=
    #             # else:
    #             #     self.applied_force=0
    #             cart_ddot, pendulum_ddot = get_pendulum_accelerations(s.tolist(), self.applied_force, self.physics_params)
    #             return np.array([s[1], cart_ddot, s[3], pendulum_ddot])
    #         except Exception as e:
    #             print(f"Physics error: {e}")
    #             return np.array([s[1], 0.0, s[3], 0.0])
        
    #     # RK4 integration
    #     k1 = derivative(state)
    #     k2 = derivative(state + 0.5 * dt_effective * k1)
    #     k3 = derivative(state + 0.5 * dt_effective * k2)
    #     k4 = derivative(state + dt_effective * k3)
        
    #     state += (dt_effective / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
    #     # Update state variables
    #     self.cart_x, self.cart_x_dot, self.pendulum_theta, self.pendulum_theta_dot = state
        
    #     # Wrap angle to [-π, π]
    #     self.pendulum_theta = ((self.pendulum_theta + np.pi) % (2 * np.pi)) - np.pi
    #     self.simulation_time += dt_effective
    def handle_collisions(self):
        """Handle boundary collisions"""
        # Define track limits (in meters)
        self.track_length_meters = 4.0
        min_x = -self.track_length_meters / 2
        max_x = self.track_length_meters / 2
        
        # Check boundaries
        if self.cart_x < min_x:
            self.cart_x = min_x
            self.cart_x_dot = max(0, self.cart_x_dot)  # stop if moving left
        elif self.cart_x > max_x:
            self.cart_x = max_x
            self.cart_x_dot = min(0, self.cart_x_dot)  # stop if moving right
    
    def world_to_screen(self, x_meters, y_meters):
        """Convert world coordinates (meters) to screen coordinates (pixels)"""
        screen_x = self.width // 2 + int(x_meters * self.pixels_per_meter)
        screen_y = self.height // 2 - int(y_meters * self.pixels_per_meter)  # y increases downward
        return screen_x, screen_y
    
    def draw_track(self):
        """Draw the track"""
        track_y = self.height // 2
        track_length_pixels = int(4.0 * self.pixels_per_meter)  # 4 meters track
        start_x = (self.width - track_length_pixels) // 2
        end_x = start_x + track_length_pixels
        
        pygame.draw.line(self.screen, self.BLACK, 
                        (start_x, track_y), 
                        (end_x, track_y), 3)
    
    def draw_cart(self):
        """Draw the cart"""
        # Convert cart position to screen coordinates
        cart_screen_x, cart_screen_y = self.world_to_screen(self.cart_x, 0)
        
        # Create cart rectangle
        cart_rect = pygame.Rect(
            cart_screen_x - self.cart_width // 2,
            cart_screen_y - self.cart_height // 2,
            self.cart_width,
            self.cart_height
        )
        pygame.draw.rect(self.screen, self.BLUE, cart_rect)
        
        # Draw force indicator
        if abs(self.applied_force) > 0.1:
            force_length = int(self.applied_force * 0.5)
            start_pos = (cart_screen_x, cart_screen_y)
            end_pos = (cart_screen_x + force_length, cart_screen_y)
            color = self.GREEN if self.applied_force > 0 else self.ORANGE
            pygame.draw.line(self.screen, color, start_pos, end_pos, 3)
            pygame.draw.circle(self.screen, color, end_pos, 5)
    
    def draw_pendulum(self):
        """Draw the pendulum"""
        # Cart position (screen coordinates)
        cart_screen_x, cart_screen_y = self.world_to_screen(self.cart_x, 0)
        
        # Bob position relative to cart
        bob_offset_x = self.physics_params['l'] * math.sin(self.pendulum_theta)
        bob_offset_y = -self.physics_params['l'] * math.cos(self.pendulum_theta)  # negative because y down
        
        # Bob position (screen coordinates)
        bob_screen_x, bob_screen_y = self.world_to_screen(
            self.cart_x + bob_offset_x,
            bob_offset_y
        )
        
        # Draw rod
        pygame.draw.line(self.screen, self.BLACK, 
                        (cart_screen_x, cart_screen_y),
                        (bob_screen_x, bob_screen_y), 3)
        
        # Draw bob
        pygame.draw.circle(self.screen, self.RED, (bob_screen_x, bob_screen_y), self.bob_radius)
        
        # Draw velocity indicator on bob (optional)
        if abs(self.pendulum_theta_dot) > 0.1:
            vel_length = int(self.pendulum_theta_dot * 20)
            pygame.draw.line(self.screen, self.PURPLE,
                           (bob_screen_x, bob_screen_y),
                           (bob_screen_x + vel_length, bob_screen_y),
                           2)
    
    def draw_debug_info(self):
        """Draw debug information"""
        if not self.show_debug:
            return
        
        debug_lines = [
            f"Time: {self.simulation_time:.2f}s",
            f"FPS: {self.clock.get_fps():.1f}",
            f"Speed: {self.simulation_speed:.1f}x",
            f"Paused: {self.paused}",
            f"Cart X: {self.cart_x:.2f}m",
            f"Cart V: {self.cart_x_dot:.2f}m/s",
            f"Angle: {self.pendulum_theta:.1f}°",
            f"Ang Vel: {self.pendulum_theta_dot:.2f}rad/s",
            f"Force: {self.applied_force:.1f}N",
            "",
            f"Cart Damping: {self.physics_params['b_cart']:.1f} (C/V)",
            f"Pend Damping: {self.physics_params['b_pend']:.2f} (P/O)",
            "",
            "Controls:",
            "←→ : Apply force",
            "R : Reset",
            "SPACE : Pause/Resume",
            "D : Debug info",
            "+/- : Adjust speed",
            "C/V : Cart damping",
            "P/O : Pendulum damping"
        ]
        
        for i, line in enumerate(debug_lines):
            text = self.font.render(line, True, self.BLACK)
            self.screen.blit(text, (10, 10 + i * 25))
    
    def adjust_simulation_speed(self):
        """Handle speed adjustment keys"""
        keys = pygame.key.get_pressed()
        if keys[pygame.K_PLUS] or keys[pygame.K_EQUALS]:
            self.simulation_speed = min(10.0, self.simulation_speed + 0.1)
        if keys[pygame.K_MINUS]:
            self.simulation_speed = max(0.1, self.simulation_speed - 0.1)
    
    def run(self):
        """Main simulation loop"""
        if self.screen is None:
            self.initialize_pygame()
        
        running = True
        print("Inverted Pendulum Simulation with Damping")
        print("Controls:")
        print("  ← → : Apply force")
        print("  R : Reset simulation")
        print("  SPACE : Pause/Resume")
        print("  D : Toggle debug info")
        print("  +/- : Adjust simulation speed")
        print("  C/V : Increase/Decrease cart damping")
        print("  P/O : Increase/Decrease pendulum damping")
        print("  ESC : Quit")
        
        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            # Handle continuous input
            self.handle_input()
            self.adjust_simulation_speed()
            self.adjust_damping()
            
            # Update physics
            self.update_physics()
            self.handle_collisions()
            
            # Draw everything
            self.screen.fill(self.WHITE)
            self.draw_track()
            self.draw_cart()
            self.draw_pendulum()
            self.draw_debug_info()
            
            # Update display
            pygame.display.flip()
            self.clock.tick(60)
            self.frame_count += 1
        
        pygame.quit()

# Run the simulation
if __name__ == "__main__":
    sim = InvertedPendulumSimulation()
    try:
        sim.run()
    except Exception as e:
        print(f"Simulation error: {e}")
        pygame.quit()