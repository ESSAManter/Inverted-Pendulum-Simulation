import numpy as np
import sympy as sp

class InvertedPendulumModel:
    def __init__(self):
        """Initialize the symbolic model for inverted pendulum with damping"""
        self._setup_symbols()
        self._setup_equations()
        self._solve_equations()
        self._create_parametrized_functions()
    
    def _setup_symbols(self):
        """Define all symbolic variables"""
        # Physical parameters
        self.m1, self.m2, self.g, self.l = sp.symbols('m1 m2 g l')
        self.F = sp.symbols('F')
        
        # Damping parameters
        self.b_cart, self.b_pend = sp.symbols('b_cart b_pend')
        
        # State variables
        self.z1, self.z2, self.z3, self.z4 = sp.symbols('z1 z2 z3 z4')
        self.dz2, self.dz4 = sp.symbols('dz2 dz4')
  
    def _setup_equations(self):
        """Define the equations of motion with CORRECT damping"""
        # Equation 1: Force balance on cart (damping opposes velocity)
        self.eq1 = ((self.m1 + self.m2) * self.dz2+ 
                     self.b_cart * self.z2   +
                     self.m2 * self.l * self.dz4 * sp.cos(self.z3)-
                     self.m2 * self.l * (self.z4**2) * sp.sin(self.z3)- 
                     self.F )  # ✅ FIXED: z2 (velocity), not z1

        # Equation 2: Torque balance on pendulum (damping opposes angular velocity)
        self.eq2 =((self.m2*(self.l**2)*self.dz4)+ 
                  (self.m2*self.g*self.l*sp.sin(self.z3))+ 
                  (self.m2*self.l*self.dz2*sp.cos(self.z3))+ 
                  (self.b_pend * self.z4))
        # self.eq2 = (self.l * self.dz4 - 
        #            self.dz2 * sp.cos(self.z3) - 
        #            self.g * sp.sin(self.z3) - 
        #            self.b_pend * self.z4)  # ✅ FIXED: z4 (angular velocity), not z3
        
    # def _setup_equations(self):
    #     """Define the equations of motion with CORRECT damping"""
    #     # Equation 1: Force balance on cart (damping opposes velocity)
    #     self.eq1 = ((self.m1 + self.m2) * self.dz2 - 
    #                self.m2 * self.l * self.dz4 * sp.cos(self.z3) + 
    #                self.m2 * self.l * (self.z4**2) * sp.sin(self.z3) - 
    #                self.F - 
    #                self.b_cart * self.z2)  # ✅ FIXED: z2 (velocity), not z1

    #     # Equation 2: Torque balance on pendulum (damping opposes angular velocity)
    #     self.eq2 = (self.l * self.dz4 - 
    #                self.dz2 * sp.cos(self.z3) - 
    #                self.g * sp.sin(self.z3) - 
    #                self.b_pend * self.z4)  # ✅ FIXED: z4 (angular velocity), not z3
    
    def _solve_equations(self):
        """Solve for accelerations"""
        try:
            result = sp.solve([self.eq1, self.eq2], [self.dz2, self.dz4], dict=True)
            if not result:
                raise ValueError("Could not solve equations of motion")
            
            self.dz2_simple = sp.simplify(result[0][self.dz2])
            self.dz4_simple = sp.simplify(result[0][self.dz4])
            print("Equations solved successfully!")
            print(f"dz2: {self.dz2_simple}")
            print(f"dz4: {self.dz4_simple}")
        except Exception as e:
            print(f"Error solving equations: {e}")
            raise
    
    def _create_parametrized_functions(self):
        """Create efficient functions that take parameters as arguments"""
        try:
            # Create functions that accept all parameters
            self.dz2_func_param = sp.lambdify(
                [self.z1, self.z2, self.z3, self.z4, self.F, 
                 self.m1, self.m2, self.g, self.l, self.b_cart, self.b_pend], 
                self.dz2_simple, 
                'numpy'
            )
            self.dz4_func_param = sp.lambdify(
                [self.z1, self.z2, self.z3, self.z4, self.F,
                 self.m1, self.m2, self.g, self.l, self.b_cart, self.b_pend], 
                self.dz4_simple, 
                'numpy'
            )
            print("Functions created successfully!")
        except Exception as e:
            print(f"Error creating functions: {e}")
            raise
        
        # Default parameters
        self.default_params = {
            'm1': 1.0,     # cart mass (kg)
            'm2': 0.50,      # pendulum mass (kg)  
            'g': 9.81,      # gravity (m/s²) - POSITIVE
            'l': 1.0,       # pendulum length (m)
            'b_cart': 5.0,  # cart damping coefficient (N·s/m)
            'b_pend': 0.0,   # pendulum damping coefficient (N·m·s/rad)
            'Im'    : 0.006
        }
    
    def get_accelerations(self, state, force, params=None):
        """
        Calculate accelerations given current state and force
        """
        if params is None:
            params = self.default_params.copy()
               # Ensure damping parameters exist
            params.setdefault('b_cart', 0.0)
            params.setdefault('b_pend', 0.0)
        
     
        
        try:
            x, x_dot, theta, theta_dot = state
            
            # Debug print
            #print(f"State: x={x:.3f}, v={x_dot:.3f}, θ={theta:.3f}, ω={theta_dot:.3f}, F={force:.3f}")
            #print(f"Accelerations: x_ddot={x_ddot:.3f}, theta_ddot={theta_ddot:.3f}")
            # Use the pre-compiled function with all parameters
            x_ddot = self.dz2_func_param(
                x, x_dot, theta, theta_dot, force,
                params['m1'], params['m2'], params['g'], 
                params['l'], params['b_cart'], params['b_pend']
            )
            
            theta_ddot = float(self.dz4_func_param(
                x, x_dot, theta, theta_dot, force,
                params['m1'], params['m2'], params['g'], 
                params['l'], params['b_cart'], params['b_pend']
            ))
            
            #print(f"Accelerations: x_ddot={x_ddot:.3f}, theta_ddot={theta_ddot:.3f}")
            
            return [x_ddot, theta_ddot]
            
        except Exception as e:
            print(f"Error calculating accelerations: {e}")
            print(f"Params: {params}")
            return [0.0, 0.0]

# Global instance
model = InvertedPendulumModel()

def get_pendulum_accelerations(state, force, params=None):
    #print(state,force)
    return model.get_accelerations(state, force, params)


# Test the model when run directly
if __name__ == "__main__":
    print("Testing pendulum model...")
    test_state = [0.0, 0.0, 0.1, 0.0]  # x, x_dot, theta, theta_dot
    test_force = 0.0
    result = get_pendulum_accelerations(test_state, test_force)
    print(f"Test result: {result}")