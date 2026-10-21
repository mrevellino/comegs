from tudatpy.dynamics import environment_setup
from tudatpy.dynamics  import propagation_setup
from tudatpy.astro import frame_conversion
from tudatpy.constants import GRAVITATIONAL_CONSTANT

# import MPC interface
from tudatpy.data.mpc import BatchMPC

# import SBDB interface
from tudatpy.data.sbdb import SBDBquery

# import Horizons interface 
from tudatpy.data.horizons import HorizonsQuery

from tudatpy.dynamics import simulator

# other useful modules
import numpy as np
import datetime
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.cm as cm
import math
from astropy import units as u
from time import sleep
import os 

class Acceleration: 
    def __init__(self, A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end):
        self.A1 = np.array([A1])
        self.A2 = np.array([A2])
        self.A3 = np.array([A3])
        self.Dt = np.array([Dt])
        self.bodies = bodies 
        self.target = target
        self.code_horizons = code_horizons
        self.start = epoch_start
        self.end = epoch_end
        self.state_interpolator = None
        self._cached_value = None 

    def fake_comet_settings(self, current_time):
        bodies_to_create = [
            "Sun",
            "Mercury",
            "Venus",
            "Earth",
            "Moon",
            "Mars",
            "Ceres",
            "Vesta",
            "Jupiter",
            "Io",
            "Europa",
            "Ganymede",
            "Callisto",
            "Saturn",
            "Titan",
            "Uranus",
            "Neptune"]

        body_settings_fakecomet = environment_setup.get_default_body_settings(
            bodies_to_create, 'SSB', 'J2000')      

        body_settings_fakecomet.add_empty_settings('fake_comet')

        bodies_fakecomet = environment_setup.create_system_of_bodies(body_settings_fakecomet)
        # Define bodies that are propagated
        bodies_to_propagate_fakecomet = ["fake_comet"]
        # Define central bodies of propagation
        central_bodies_fakecomet = ["Sun"]

        accelerations = {
            "Sun": [
                propagation_setup.acceleration.point_mass_gravity(),
                propagation_setup.acceleration.relativistic_correction(use_schwarzschild=True),
            ],
            "Mercury": [propagation_setup.acceleration.point_mass_gravity()],
            "Venus": [propagation_setup.acceleration.point_mass_gravity()],
            "Earth": [
                propagation_setup.acceleration.point_mass_gravity(),
            ],
            "Moon": [propagation_setup.acceleration.point_mass_gravity()],

            "Mars": [propagation_setup.acceleration.point_mass_gravity()],

            "Ceres": [propagation_setup.acceleration.point_mass_gravity()],
            "Vesta": [propagation_setup.acceleration.point_mass_gravity()],

            "Jupiter": [propagation_setup.acceleration.spherical_harmonic_gravity(3,3)],
            "Io": [propagation_setup.acceleration.point_mass_gravity()],
            "Europa": [propagation_setup.acceleration.point_mass_gravity()],
            "Ganymede": [propagation_setup.acceleration.point_mass_gravity()],
            "Callisto": [propagation_setup.acceleration.point_mass_gravity()],

            "Saturn": [propagation_setup.acceleration.point_mass_gravity()],
            "Titan": [propagation_setup.acceleration.point_mass_gravity()],

            "Uranus": [propagation_setup.acceleration.point_mass_gravity()],
            "Neptune": [propagation_setup.acceleration.point_mass_gravity()],
        }

        # # For each asteroid + Pluto, Titania and Triton we create a point mass gravity.
        # asteroid_accelerations = {str(num):[propagation_setup.acceleration.point_mass_gravity()] for num in self.asteroids}
        # extra_accelerations = {str(num):[propagation_setup.acceleration.point_mass_gravity()] for num in self.extra_bodies}

        acceleration_settings_fakecomet = {"fake_comet" : {**accelerations}}

        acceleration_models_fakecomet = propagation_setup.create_acceleration_models(
            bodies_fakecomet,
            acceleration_settings_fakecomet,
            bodies_to_propagate_fakecomet,
            central_bodies_fakecomet)

        if self.Dt.item()< 0:
            initial_state_fakecomet = self.bodies.get(self.target).ephemeris.cartesian_state(self.end) - self.bodies.get("Sun").ephemeris.cartesian_state(self.end)
            termination_condition_fakecomet = propagation_setup.propagator.time_termination(self.end + abs(2*self.Dt.item()))
        
            integrator_settings_fakecomet = propagation_setup.integrator.runge_kutta_fixed_step(
                abs(float(self.Dt))/500, coefficient_set=propagation_setup.integrator.CoefficientSets.rkf_56
            )

            # Create propagation settings
            propagator_settings = propagation_setup.propagator.translational(
                ["Sun"],
                acceleration_models_fakecomet,
                ["fake_comet"],
                initial_state_fakecomet,
                self.end,
                integrator_settings_fakecomet,
                termination_condition_fakecomet,                
            )
            dynamics_simulator = simulator.create_dynamics_simulator(
                bodies_fakecomet, propagator_settings
            )

            # Extract the resulting state and dependent variable history and convert it to an ndarray
            states = dynamics_simulator.propagation_results.state_history

        elif self.Dt.item() > 0:
            initial_state_fakecomet = self.bodies.get(self.target).ephemeris.cartesian_state(self.start) - self.bodies.get("Sun").ephemeris.cartesian_state(self.start)
            termination_condition_fakecomet = propagation_setup.propagator.time_termination(self.start - abs(2*self.Dt.item()))
        
            integrator_settings_fakecomet = propagation_setup.integrator.runge_kutta_fixed_step(
               - abs(self.Dt.item())/500, coefficient_set=propagation_setup.integrator.CoefficientSets.rkf_56
            )

            # Create propagation settings
            propagator_settings = propagation_setup.propagator.translational(
                ["Sun"],
                acceleration_models_fakecomet,
                ["fake_comet"],
                initial_state_fakecomet,
                self.start,
                integrator_settings_fakecomet,
                termination_condition_fakecomet,                
            )
            dynamics_simulator = simulator.create_dynamics_simulator(
                bodies_fakecomet, propagator_settings
            )

            # Extract the resulting state and dependent variable history and convert it to an ndarray
            states = dynamics_simulator.propagation_results.state_history

        body_settings_fakecomet.get('fake_comet').ephemeris_settings = environment_setup.ephemeris.tabulated(
            states,
            'Sun', 
            'J2000')
        bodies_fakecomet = environment_setup.create_system_of_bodies(body_settings_fakecomet)

        # self.bodies_fakecomet = bodies_fakecomet
        # bodies_fakecomet = environment_setup.create_system_of_bodies(body_settings_fakecomet)

        return bodies_fakecomet    

    def get_cartesian_state(self, current_time):
        if self.Dt.item() != 0:
            if (self.start - 100) <= current_time <= (self.start + 100) or self._cached_value is None:
                self._cached_value = self.fake_comet_settings(current_time)
            try: 
                cartesian_state = self.bodies.get(self.target).ephemeris.cartesian_state(current_time = (current_time - self.Dt.item())) - self.bodies.get("Sun").ephemeris.cartesian_state(current_time = (current_time - self.Dt.item()))
            except:
                cartesian_state = self._cached_value.get('fake_comet').ephemeris.cartesian_state(current_time = (current_time - self.Dt.item()))
        else: 
           cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        return cartesian_state         

class MarsdenAcceleration(Acceleration): 
    def __init__(self, A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end)
        self.custom_values = np.array([A1, A2, A3])

    def compute_acc(self, current_time):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        r_au = helio_distance.to(u.au).value 

        alpha =  0.1112620426
        r0 = 2.808
        m = 2.15
        n = 5.093
        k = 4.6142

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        acc = np.array([self.A1.item() * g_r, self.A2.item()*g_r, self.A3[0].item()*g_r])
  
        # return the acceleration in the cartesian inertial frame instead of the rsw 
        acc_inertial = rotation_matrix @ acc.tolist() 

        return acc_inertial 
    
    # define function to compute separate partials fro A1, A2, A3 such that they can be estimated separately 
    def compute_A1_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value
        g_r = 0.1112620426*((r_au/2.808)**(-2.15))*((1+(r_au/2.808)**5.093)**(-4.6142))

        vector = np.array([g_r*R[0],  g_r*R[1], g_r*R[2]])

        return vector

    def compute_A2_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value
        g_r = 0.1112620426*((r_au/2.808)**(-2.15))*((1+(r_au/2.808)**5.093)**(-4.6142))

        vector = np.array([g_r*T[0],  g_r*T[1], g_r*T[2]])

        return vector

    def compute_A3_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value
        g_r = 0.1112620426*((r_au/2.808)**(-2.15))*((1+(r_au/2.808)**5.093)**(-4.6142))

        vector = np.array([g_r*N[0],  g_r*N[1], g_r*N[2]])

        return vector

    def compute_parameter_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])
        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value
        #rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        g_r = 0.1112620426*((r_au/2.808)**(-2.15))*((1+(r_au/2.808)**5.093)**(-4.6142))

        matrix = np.array([np.array([g_r*R[0],  g_r*T[0], g_r*N[0]]), np.array([g_r*R[1],  g_r*T[1], g_r*N[1]]), np.array([g_r*R[2],  g_r*T[2], g_r*N[2]])])

        return matrix 

    def compute_tau_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        r_au = helio_distance.to(u.au).value # this takes into account the time shift, so it is g(r(t-tau))

        alpha =  0.1112620426
        r0 = 2.808
        m = 2.15
        n = 5.093
        k = 4.6142

        # transform in au and au/day
        position = (cartesian_state[:3] * u.m).to_value(u.au)
        velocity = (cartesian_state[3:] * u.m / u.s).to_value(u.au / u.day)

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)
        r_prime = np.dot(position,velocity)/np.linalg.norm(position)
        dg_dtau = (g_r / r_au) * r_prime * (m + (k*n*(r_au/r0)**n)/(1 + (r_au/r0)**n)) / 86400

        acc =  np.array([self.A1.item()*dg_dtau, self.A2.item()*dg_dtau, self.A3.item()*dg_dtau])

        da_dtau = rotation_matrix @ acc

        return da_dtau 


    def get_A1(self):
        return self.A1

    def set_A1(self, A1):
        self.A1 = np.array([A1])

    def get_A2(self):
        return self.A2

    def set_A2(self, A2):
        self.A2 = np.array([A2])

    def get_A3(self):
        return self.A3

    def set_A3(self, A3):
        self.A3 = np.array([A3])

    def get_custom_parameters(self):
        return self.custom_values

    def set_custom_parameters(self, custom_parameters):
        self.custom_values = custom_parameters

    def get_tau(self):
        return self.Dt

    def set_tau(self, Dt):
        self.Dt = np.array([Dt])

class COMarsdenAcceleration(Acceleration): 
    def __init__(self, A1, A2, A3, bodies, target, code_horizons,Dt, epoch_start, epoch_end):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end)

    def compute_acc(self, current_time):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        r_au = helio_distance.to(u.au).value 

        alpha =  0.04083733261
        r0 = 5
        m = 2
        n = 3
        k = 2.6

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        acc = np.array([self.A1.item() * g_r, self.A2.item()*g_r, self.A3.item()*g_r])

        # return the acceleration in the cartesian inertial frame instead of the rsw 
        acc_inertial = rotation_matrix @ acc.tolist() 

        return acc_inertial 
    
    # define function to compute separate partials fro A1, A2, A3 such that they can be estimated separately 
    def compute_A1_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        alpha =  0.04083733261
        r0 = 5
        m = 2
        n = 3
        k = 2.6
        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        vector = np.array([g_r*R[0],  g_r*R[1], g_r*R[2]])

        return vector

    def compute_A2_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        alpha =  0.04083733261
        r0 = 5
        m = 2
        n = 3
        k = 2.6
        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        vector = np.array([g_r*T[0],  g_r*T[1], g_r*T[2]])

        return vector

    def compute_A3_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        alpha =  0.04083733261
        r0 = 5
        m = 2
        n = 3
        k = 2.6
        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        vector = np.array([g_r*N[0],  g_r*N[1], g_r*N[2]])

        return vector

    def compute_tau_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        r_au = helio_distance.to(u.au).value # this takes into account the time shift, so it is g(r(t-tau))

        alpha =  0.04083733261
        r0 = 5
        m = 2
        n = 3
        k = 2.6

        # transform in au and au/day
        position = (cartesian_state[:3] * u.m).to_value(u.au)
        velocity = (cartesian_state[3:] * u.m / u.s).to_value(u.au / u.day)

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)
        r_prime = np.dot(position,velocity)/np.linalg.norm(position)
        dg_dtau = (g_r / r_au) * r_prime * (m + (k*n*(r_au/r0)**n)/(1 + (r_au/r0)**n)) / 86400

        acc =  np.array([self.A1.item()*dg_dtau, self.A2.item()*dg_dtau, self.A3.item()*dg_dtau])

        da_dtau = rotation_matrix @ acc

        return da_dtau 


    def get_A1(self):
        return self.A1

    def set_A1(self, A1):
        self.A1 = np.array([A1])

    def get_A2(self):
        return self.A2

    def set_A2(self, A2):
        self.A2 = np.array([A2])

    def get_A3(self):
        return self.A3

    def set_A3(self, A3):
        self.A3 = np.array([A3])

    def get_tau(self):
        return self.Dt

    def set_tau(self, Dt):
        self.Dt = np.array([Dt])

class RevellinoAcceleration(Acceleration): 
    def __init__(self, A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end, n, r0):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end)
        self.n = np.array([n])
        self.r0 = np.array([r0]) 

    def compute_acc(self, current_time):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        r_au = helio_distance.to(u.au).value 

        r_0 = self.r0.item()
        n = self.n.item()
        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2))) 
        g_r = (1-S)*(1/r_au**n) + (S)*(np.exp(-r_au/(1e-2)))

        acc = np.array([self.A1.item() * g_r, self.A2.item()*g_r, self.A3.item()*g_r])

        # return the acceleration in the cartesian inertial frame instead of the rsw 
        acc_inertial = rotation_matrix @ acc.tolist() 

        return acc_inertial 
    
    # define function to compute separate partials fro A1, A2, A3 such that they can be estimated separately 
    def compute_A1_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        r_0 = self.r0.item()
        n = self.n.item()
        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2))) 
        g_r = (1-S)*(1/r_au**n) + (S)*(np.exp(-r_au/(1e-2)))

        vector = np.array([g_r*R[0],  g_r*R[1], g_r*R[2]])

        return vector

    def compute_A2_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        r_0 = self.r0.item()
        n = self.n.item()
        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2))) 
        g_r = (1-S)*(1/r_au**n) + (S)*(np.exp(-r_au/(1e-2)))

        vector = np.array([g_r*T[0],  g_r*T[1], g_r*T[2]])

        return vector

    def compute_A3_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        r_0 = self.r0.item()
        n = self.n.item()
        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2))) 
        g_r = (1-S)*(1/r_au**n) + (S)*(np.exp(-r_au/(1e-2)))

        vector = np.array([g_r*N[0],  g_r*N[1], g_r*N[2]])

        return vector

    # compute the partials of r0 to undersatnd the sublimating species 
    def compute_r0_partial(self, current_time, current_pos): 
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        r_au = helio_distance.to(u.au).value 

        r_0 = self.r0.item()
        n = self.n.item()

        dS_dr0 = - ((1e2)*np.exp((1e2)*(r_0-r_au))) / ((np.exp((1e2)*(r_0-r_au)) + 1)**2)
        dg_dr0 = (1/r_au**n)*(-dS_dr0) + dS_dr0*(np.exp(-r_au/(1e-2)))

        acc =  np.array([self.A1.item()*dg_dr0, self.A2.item()*dg_dr0, self.A3.item()*dg_dr0])

        da_dr0 = rotation_matrix @ acc

        return da_dr0 

    def compute_tau_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        r_au = helio_distance.to(u.au).value # this takes into account the time shift, so it is g(r(t-tau))

        r_0 = self.r0.item()
        n = self.n.item()
        k = 1e-2
        B = 1e-2

        # transform in au and au/day
        position = (cartesian_state[:3] * u.m).to_value(u.au)
        velocity = (cartesian_state[3:] * u.m / u.s).to_value(u.au / u.day)

        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2))) 
        r_prime = np.dot(position,velocity)/np.linalg.norm(position)

        dS_dr = (1/B)*S*(1-S)

        #dg_dr = ((-dS_dr*(1/r_au**n)) - (n*(r_au**(-n-1))*(1-S)))*(S*np.exp(-r_au/B)) + ((dS_dr*np.exp(-r_au/B)) - (S*np.exp(-r_au/B))/B)*(1-S)/(r_au**n)
        
        dg_dr = dS_dr*(np.exp(-r_au/B) - 1/r_au**n) - (n*(1-S)/(r_au**(n+1))) - (S/B)*np.exp(-r_au/B)

        dg_dtau =  (-r_prime * dg_dr) / 86400

        acc =  np.array([self.A1.item()*dg_dtau, self.A2.item()*dg_dtau, self.A3.item()*dg_dtau])

        da_dtau = rotation_matrix @ acc

        return da_dtau 

    def get_A1(self):
        return self.A1

    def set_A1(self, A1):
        self.A1 = np.array([A1])

    def get_A2(self):
        return self.A2

    def set_A2(self, A2):
        self.A2 = np.array([A2])

    def get_A3(self):
        return self.A3

    def set_A3(self, A3):
        self.A3 = np.array([A3])

    def get_custom_r0(self):
        return self.r0

    def set_custom_r0(self, estimated_r0):
        self.r0 = np.array([estimated_r0])

    def get_tau(self):
        return self.Dt

    def set_tau(self, Dt):
        self.Dt = np.array([Dt])

class MultiAcceleration(Acceleration):

    def __init__(self, A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end, element, r0_h2O, r0_CO2, r0_CO, C):
        
        super().__init__(A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end)

        self.element = element 
        self.r0_h2o = r0_h2O
        self.r0_co2 = r0_CO2      
        self.r0_co = r0_CO    
        self.C = np.array([C])

    def compute_acc(self, current_time):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        r_au = helio_distance.to(u.au).value 

        r0_h2o = float(self.r0_h2o)

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == 'CO':
            r0_sec = float(self.r0_co)
            n = 2
        else:
            print('NO ELEMENT MATCH')

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/(1e-2))) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/(1e-2))) 

        
        g_r = (1-S2)*((1-S1)*1/r_au**2.3 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/(1e-2)))


        acc = np.array([self.A1.item()*g_r, self.A2.item()*g_r, self.A3.item()*g_r])

        acc_inertial = rotation_matrix @ acc.tolist()

        return acc_inertial    

    # define function to compute separate partials fro A1, A2, A3 such that they can be estimated separately 
    def compute_A1_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value
        r0_h2o = float(self.r0_h2o)

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        
        g_r = (1-S2)*((1-S1)*1/r_au**2.3 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/1e-2))

        vector = np.array([g_r*R[0],  g_r*R[1], g_r*R[2]])

        return vector

    def compute_A2_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        r0_h2o = float(self.r0_h2o)

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        
        g_r = (1-S2)*((1-S1)*1/r_au**2.3 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/1e-2))

        vector = np.array([g_r*T[0],  g_r*T[1], g_r*T[2]])

        return vector

    def compute_A3_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        r0_h2o = float(self.r0_h2o)

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        
        g_r = (1-S2)*((1-S1)*1/r_au**2.3 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/1e-2))

        vector = np.array([g_r*N[0],  g_r*N[1], g_r*N[2]])

        return vector

    def compute_C_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        r_au = helio_distance.to(u.au).value 

        r0_h2o = float(self.r0_h2o)
        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 

        dg_dC = (1-S2) * S1* (1/(r_au**n))

        acc = np.array([self.A1.item()*dg_dC, self.A2.item()*dg_dC, self.A3.item()*dg_dC])
        da_dC = rotation_matrix @ acc.tolist()

        return da_dC

    def compute_tau_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        # transform in au and au/day
        position = (cartesian_state[:3] * u.m).to_value(u.au)
        velocity = (cartesian_state[3:] * u.m / u.s).to_value(u.au / u.day)
        r_prime = np.dot(position,velocity)/np.linalg.norm(position)

        r_au = helio_distance.to(u.au).value 
        r0_h2o = float(self.r0_h2o)

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == 'CO':
            r0_sec = float(self.r0_co)
            n = 2
        else:
            print('NO ELEMENT MATCH')

        C = self.C.item()
        B = 1e-2

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/(1e-2))) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/(1e-2))) 
        A = (1-S1)*1/r_au**2.3 + C*S1*1/r_au**n

        dS1_dr = (1/B)*S1*(1-S1)
        dS2_dr = (1/B)*S2*(1-S2)

        dA_dr = dS1_dr*(C*(r_au**(-n)) - r_au**(-2.3)) - 2.3*(1-S1)*(r_au**(-3.3)) - n*C*S1*(r_au**(-n-1))
        dg_dr = dS2_dr*(np.exp(-r_au/B) - A) + (1-S2)*dA_dr - (1/B)*S2*np.exp(-r_au/B)

        dg_dtau =  (-r_prime * dg_dr) / 86400

        acc =  np.array([self.A1.item()*dg_dtau, self.A2.item()*dg_dtau, self.A3.item()*dg_dtau])

        da_dtau = rotation_matrix @ acc

        return da_dtau 
 
    def get_A1(self):
        return self.A1

    def set_A1(self, A1):
        self.A1 = np.array([A1])

    def get_A2(self):
        return self.A2

    def set_A2(self, A2):
        self.A2 = np.array([A2])

    def get_A3(self):
        return self.A3

    def set_A3(self, A3):
        self.A3 = np.array([A3])

    def get_custom_C(self):
        return self.C

    def set_custom_C(self, estimated_C):
        self.C = np.array([estimated_C])    

    def get_tau(self):
        return self.Dt

    def set_tau(self, Dt):
        self.Dt = np.array([Dt])


class CustomMarsdenAcceleration(Acceleration): 
    def __init__(self, A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end, alpha, k, m, n, r0):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, bodies, target, code_horizons, Dt, epoch_start, epoch_end)
        self.custom_values = np.array([A1, A2, A3])
        self.alpha = alpha 
        self.k = k 
        self.m = m 
        self.n =n 
        self.r0 = r0

    def compute_acc(self, current_time):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        r_au = helio_distance.to(u.au).value 

        alpha =  self.alpha
        r0 = self.r0
        m = self.m
        n = self.n
        k = self.k

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        acc = np.array([self.A1.item() * g_r, self.A2.item()*g_r, self.A3[0].item()*g_r])
  
        # return the acceleration in the cartesian inertial frame instead of the rsw 
        acc_inertial = rotation_matrix @ acc.tolist() 

        return acc_inertial 
    
    # define function to compute separate partials fro A1, A2, A3 such that they can be estimated separately 
    def compute_A1_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        alpha =  self.alpha
        r0 = self.r0
        m = self.m
        n = self.n
        k = self.k

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        vector = np.array([g_r*R[0],  g_r*R[1], g_r*R[2]])

        return vector

    def compute_A2_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        alpha =  self.alpha
        r0 = self.r0
        m = self.m
        n = self.n
        k = self.k

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        vector = np.array([g_r*T[0],  g_r*T[1], g_r*T[2]])

        return vector

    def compute_A3_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])

        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value

        alpha =  self.alpha
        r0 = self.r0
        m = self.m
        n = self.n
        k = self.k

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        vector = np.array([g_r*N[0],  g_r*N[1], g_r*N[2]])

        return vector

    def compute_parameter_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        position = cartesian_state[:3]
        velocity = cartesian_state[3:]
        position_norm = np.linalg.norm(position)

        R = position/position_norm 
        h = np.cross(position, velocity)
        h_norm = np.linalg.norm(h)
        N = h/h_norm 
        T = np.cross(N, R)
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            position_norm = np.linalg.norm(cartesian_state[:3])
        r = position_norm * u.m
        # r is in meters, in the formula it has to be in au - use astropy for the conversion
        r_au = r.to(u.au).value
        #rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        alpha =  self.alpha
        r0 = self.r0
        m = self.m
        n = self.n
        k = self.k

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)

        matrix = np.array([np.array([g_r*R[0],  g_r*T[0], g_r*N[0]]), np.array([g_r*R[1],  g_r*T[1], g_r*N[1]]), np.array([g_r*R[2],  g_r*T[2], g_r*N[2]])])

        return matrix 

    def compute_tau_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        r_au = helio_distance.to(u.au).value # this takes into account the time shift, so it is g(r(t-tau))

        alpha =  self.alpha
        r0 = self.r0
        m = self.m
        n = self.n
        k = self.k

        # transform in au and au/day
        position = (cartesian_state[:3] * u.m).to_value(u.au)
        velocity = (cartesian_state[3:] * u.m / u.s).to_value(u.au / u.day)

        g_r = alpha*((r_au/r0)**(-m))*(1 + (r_au/r0)**n)**(-k)
        r_prime = np.dot(position,velocity)/np.linalg.norm(position)
        dg_dtau = (g_r / r_au) * r_prime * (m + (k*n*(r_au/r0)**n)/(1 + (r_au/r0)**n)) / 86400

        acc =  np.array([self.A1.item()*dg_dtau, self.A2.item()*dg_dtau, self.A3.item()*dg_dtau])

        da_dtau = rotation_matrix @ acc

        return da_dtau 


    def get_A1(self):
        return self.A1

    def set_A1(self, A1):
        self.A1 = np.array([A1])

    def get_A2(self):
        return self.A2

    def set_A2(self, A2):
        self.A2 = np.array([A2])

    def get_A3(self):
        return self.A3

    def set_A3(self, A3):
        self.A3 = np.array([A3])

    def get_custom_parameters(self):
        return self.custom_values

    def set_custom_parameters(self, custom_parameters):
        self.custom_values = custom_parameters

    def get_tau(self):
        return self.Dt

    def set_tau(self, Dt):
        self.Dt = np.array([Dt])
