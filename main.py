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
        self.dt = 0.0167 #0.001 #0.00833 #0.0167  # ~60 FPS
        self.simulation_speed = 1.0  # 1.0 = real-time, 2.0 = 2x speed
        self.paused = False #True #True #
        self.show_debug = True
        
        # Performance tracking
        self.frame_count = 0
        self.simulation_time = 0.0

        # PID controller for posation
        self.kp  = 17
        self.ki  =0.0
        self.kd  =3.5
        self.tua =0.02
        self.T   = self.dt
        self.PIDlimt= (-10,10)
        self.PIDintlimt=(-5,5)
        self.PIDpos=PIDController(self.kp,
                             self.ki,
                             self.kd,
                             self.tua,
                             self.T,
                             self.PIDlimt,
                             self.PIDintlimt) 
        self.setpoint=-1.0

        #flages
        '''
        if false the LQR controller and PID controller will be shut down 
        tagle it with the "T" key in keypord
        '''
        self.flagController=True 

    
    def reset_simulation(self):
        """Reset simulation to initial state"""
        # Cart state (in meters)
        self.cart_x = 0.0           # position (m)
        self.cart_x_dot = 0.0       # velocity (m/s)
        
        # Pendulum state
        self.pendulum_theta =np.pi-.3 # slightly off upright (radians)   np.pi - 0.1
        self.pendulum_theta_dot = 0.0      # angular velocity (rad/s)
        
        # Applied force
        self.applied_force = 0.0
    
    def initialize_pygame(self):
        """Initialize Pygame components"""
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Inverted Pendulum Simulation with Damping")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)


    def derivatives(self, state, force):
        """Compute time derivatives of the state"""
        x, x_dot, theta, theta_dot = state
        x_ddot, theta_ddot = get_pendulum_accelerations(state, force, self.physics_params)
        return np.array([x_dot, x_ddot, theta_dot, theta_ddot])

    def rk4_step(self, state, force, dt):
        """Runge-Kutta 4th order integration"""
        k1 = self.derivatives(state, force)
        k2 = self.derivatives(state + 0.5 * dt * k1, force)
        k3 = self.derivatives(state + 0.5 * dt * k2, force)
        k4 = self.derivatives(state + dt * k3, force)
        return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
    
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

        if keys[pygame.K_t]:
            self.flagController = not self.flagController
        
       
    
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


        if keys[pygame.K_RIGHT]:  # increase pendulum damping
            self.setpoint = self.setpoint + 0.5
        if keys[pygame.K_LEFT]:  # decrease pendulum damping
            self.setpoint = self.setpoint - 0.5
    def update_physics(self):
        """Update physics simulation using RK4 integration and LQR control"""
        if self.paused:
            return        

        # Build controller state (θ̃ = deviation around upright = θ - π)
        theta_tilde = self.pendulum_theta - np.pi
        # Wrap into (-π, π) for continuity
        theta_tilde = ((theta_tilde + np.pi) % (2 * np.pi)) - np.pi  

        ctrl_state = np.array([self.cart_x, self.cart_x_dot, theta_tilde, self.pendulum_theta_dot])

        # LQR control law (replace with your K)
        K = np.array([0, 25.413279, -128.687219, -40.005969])
        if self.flagController == True:
            self.applied_force = np.dot(K, ctrl_state) - self.PIDpos.update(self.setpoint,self.cart_x)
        else:
            self.applied_force =0
        self.applied_force=saturation(self.applied_force,10,-10)

        # Current state vector
        state = np.array([self.cart_x, self.cart_x_dot, self.pendulum_theta, self.pendulum_theta_dot])
        #print(f"θ={self.pendulum_theta:.2f}, θ_err={theta_tilde:.2f}, force={self.applied_force:.2f}")
        #print(f"self.cart_x={self.cart_x}, self.cart_x_dot={ self.cart_x_dot},self.pendulum_theta ={self.pendulum_theta}, self.pendulum_theta_dot = {self.pendulum_theta_dot}")

        # Effective timestep
        dt_effective = self.dt * self.simulation_speed

        # RK4 integration step
        new_state = self.rk4_step(state, self.applied_force, dt_effective)
        self.cart_x, self.cart_x_dot, self.pendulum_theta, self.pendulum_theta_dot = new_state

        # Wrap angle back to [0, 2π] for drawing
        self.pendulum_theta = self.pendulum_theta % (2 * np.pi)

        # Update time
        self.simulation_time += dt_effective

    # def update_physics(self):
    #     """Update physics simulation"""
    #     if self.paused:
    #         return        
    #     #theta_error= self.pendulum_theta - np.pi
    #     theta_error = (self.pendulum_theta  ) % (2 * np.pi) - np.pi
    #     stateArr= np.array( [self.cart_x, self.cart_x_dot,theta_error, self.pendulum_theta_dot] )
    #     state= np.array( [self.cart_x, self.cart_x_dot,self.pendulum_theta, self.pendulum_theta_dot] )
    #     print(f"θ={self.pendulum_theta:.2f}, θ_err={theta_error:.2f}, force={self.applied_force:.2f}")

    #     #K=np.array([-0.2449,-2.7900,24.3099,5.7900])
    #     #K=np.array([-1.1000,	-3.1549	,10.1586	,1.5086])
    #     #K=np.array([-0.001,	-10.0001	, -5.7401	,-2.2601])
    #     K=np.array([-0.000002, -1.500113, 14.849242, -10.394254])
    #     #K=np.array([-0.0941 ,  -3.0592,   37.1496   ,10.3718])


    #     # Get accelerations
    #     try:
    #         self.applied_force = np.dot(K,stateArr) 
    #         accelerations = get_pendulum_accelerations(state, self.applied_force, self.physics_params)
    #         cart_x_ddot, pendulum_theta_ddot = accelerations
    #     except Exception as e:
    #         print(f"Physics error: {e}")
    #         cart_x_ddot, pendulum_theta_ddot = 0.0, 0.0

    #     # Apply simulation speed
    #     dt_effective = self.dt * self.simulation_speed
    #     state = np.array([self.cart_x, self.cart_x_dot, self.pendulum_theta, self.pendulum_theta_dot])

    #     # RK4 step
    #     new_state = self.rk4_step(state, self.applied_force, dt_effective)

    #     # Unpack
    #     self.cart_x, self.cart_x_dot, self.pendulum_theta, self.pendulum_theta_dot = new_state

    #     # Wrap angle to [0, 2π]
    #     self.pendulum_theta = self.pendulum_theta % (2 * np.pi)
    #     # Wrap angle to [0, 2π]
    #     #self.pendulum_theta = ((self.pendulum_theta ) % (2 * np.pi)) 
    #     # Update time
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
            f"X setpoint: {self.setpoint:.1f}N",
            "",
            f"Cart Damping: {self.physics_params['b_cart']:.1f} (C/V)",
            f"Pend Damping: {self.physics_params['b_pend']:.2f} (P/O)",
            f"controller is :{self.flagController} (t)",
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
            #print(f"self.applied_force={self.applied_force}")
            #print(f"self.cart_x={self.cart_x}, self.cart_x_dot={ self.cart_x_dot},self.pendulum_theta ={self.pendulum_theta}, self.pendulum_theta_dot = {self.pendulum_theta_dot}")
            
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