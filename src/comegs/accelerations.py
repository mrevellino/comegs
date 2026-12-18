from tudatpy.dynamics import environment_setup
from tudatpy.dynamics  import propagation_setup
from tudatpy.astro import frame_conversion
from tudatpy.constants import GRAVITATIONAL_CONSTANT
from tudatpy.dynamics import simulator

# other useful modules
import warnings
import numpy as np
from astropy import units as u
from scipy.special import expit

AU_M = 149_597_870_700.0
SIGMA_SB = 5.670374419e-8
K_B = 1.380649e-23
S_SUN = 1361.0

def foo(value, bar):
    """Some function
    
    :param value: description
    :param bar: soooo
    """

class Acceleration: 
    """
    General acceleration class, parent class for the different implemented models. 

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: floa
    """
    def __init__(self, A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end):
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
        """
        Definition of the fake_comet body, which allows to retrieve the state of the comet at 
        past or future epochs, as needed when Dt is different from 0. 
        The creation of this body relies on a propagation of the current state to past or
        future epochs without the non gravitational acceelration, and is therefore an approximation 
        of the real position of the body. 

        This function is used internally by the different acceleration models implemented.
        """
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
                abs(float(self.Dt.item()))/500, coefficient_set=propagation_setup.integrator.CoefficientSets.rkf_56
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

        return bodies_fakecomet    

    def get_cartesian_state(self, current_time):
        """
        Function to retrieve the Sun-centric cartesian state of the body at the specified epoch. 
        If possible retrieves the state from the target body ephemerides. Othewise is the state 
        is in the future (due to Dt) retrieves the state from the fake_comet body epheemris, which 
        are downloaded from JPL Horizons.
        """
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
    """
    Definition of the Marsden acceleration model. 
    The acceleration in the RSW frame is (A1, A2, A3)*g(r), with r the heliocentric distance in au and
    g(r) = alpha*(r/r0)**(-m)*(1 + (r/r0)**n)**(-k).

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float

    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str

    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param model: "standard" (default, H2O-driven), "CO" (CO-driven), or a dict with the keys alpha, r0, m, n, k
    (all float) for a user-defined law
    :type model: str or dict
    """
    MODELS = {
        "standard": dict(alpha=0.1112620426, r0=2.808, m=2.15, n=5.093, k=4.6142),
        "CO": dict(alpha=0.04083733261, r0=5, m=2, n=3, k=2.6),
    }

    def __init__(self, A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end, model="standard"):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end)

        if isinstance(model, str):
            if model not in self.MODELS:
                raise ValueError(f"model must be one of {list(self.MODELS)} or a dict, got {model!r}")
            model = self.MODELS[model]
        self.alpha = model["alpha"]
        self.r0 = model["r0"]
        self.m = model["m"]
        self.n = model["n"]
        self.k = model["k"]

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

    def get_tau(self):
        return self.Dt

    def set_tau(self, Dt):
        self.Dt = np.array([Dt])

class COMarsdenAcceleration(MarsdenAcceleration): 
    """
    Deprecated: use MarsdenAcceleration(..., model="CO").
    Marsden acceleration with the CO-driven law.

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    """
    def __init__(self, A1, A2, A3, Dt,bodies, target, code_horizons, epoch_start, epoch_end):
        warnings.warn('COMarsdenAcceleration is deprecated and will be removed in a future release; '
                      'use MarsdenAcceleration(..., model="CO") instead.', DeprecationWarning, stacklevel=2)
        super().__init__(A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end, model="CO")

class RevellinoAcceleration(Acceleration): 
    """
    Definition of the Revellino acceleration model.
    The acceleration in the RSW frame is (A1, A2, A3)*g(r), with
    g(r) = (1 - S)*r**(-n) + S*exp(-r/B), with S = 1/(1 + exp(-(r - r0)/B)), r in au and B = 1e-2 au,
    i.e. a power law that is switched off at the distance r0.

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param n: exponent of the power law [-]
    :type n: float
    :param r0: distance at which the power law is switched off [au]
    :type r0: float
    """
    def __init__(self, A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end, n, r0):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end)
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
        
        dg_dr = dS_dr*(np.exp(-r_au/B) - 1/r_au**n) - (n*(1-S)/(r_au**(n+1))) - (S/B)*np.exp(-r_au/B)

        dg_dtau =  (-r_prime * dg_dr) / 86400

        acc =  np.array([self.A1.item()*dg_dtau, self.A2.item()*dg_dtau, self.A3.item()*dg_dtau])

        da_dtau = rotation_matrix @ acc

        return da_dtau

    def compute_n_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        
        r_au = helio_distance.to(u.au).value # this takes into account the time shift, so it is g(r(t-tau))

        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r_0 = self.r0_in
            n = self.n_in.item()
        else:
            r_0 = self.r0_out
            n = self.n_out.item()

        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2)))

        dg_dn = -(1-S) * np.log(r_au) * r_au**(-n)

        acc =  np.array([self.A1.item()*dg_dn, self.A2.item()*dg_dn, self.A3.item()*dg_dn])
        
        da_dn = rotation_matrix @ acc
        
        return da_dn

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

    def get_n(self):
        return self.n

    def set_n(self, n):
        self.n = np.array([n])

class MultiAcceleration(Acceleration):
    """
    Definition of the multi-volatile acceleration model (H2O + CO2 or CO).
    The acceleration in the RSW frame is (A1, A2, A3)*g(r), with
    g(r) = (1 - S2)*((1 - S1)*r**(-p) + C*S1*r**(-2)) + S2*exp(-r/B), with r in au and S1, S2 sigmoids of width B
    (as in RevellinoAcceleration) switching at the H2O distance and at the distance of the secondary volatile.
    Here p = 2.3 and B = 1e-2 au.

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param element: secondary volatile, either "CO2" or "CO"
    :type element: str
    :param r0_h2O: heliocentric distance at which the H2O term switches off [au]
    :type r0_h2O: float
    :param r0_CO2: heliocentric distance at which the CO2 term switches off [au]
    :type r0_CO2: float
    :param r0_CO: heliocentric distance at which the CO term switches off [au]
    :type r0_CO: float
    :param C: relative strength of the secondary-volatile term [-]
    :type C: float
    """

    def __init__(self, A1, A2, A3,  Dt, bodies, target, code_horizons,epoch_start, epoch_end, element, r0_h2O, r0_CO2, r0_CO, C):
        
        super().__init__(A1, A2, A3, Dt,  bodies, target, code_horizons, epoch_start, epoch_end)

        self.element = element 
        self.r0_h2o = np.array([r0_h2O])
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

        r0_h2o = self.r0_h2o.item()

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
        r0_h2o = self.r0_h2o.item()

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

        r0_h2o = self.r0_h2o.item()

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
        r0_h2o = self.r0_h2o.item()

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

        r0_h2o = self.r0_h2o.item()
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
        r0_h2o = self.r0_h2o.item()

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

    def compute_r0_partials(self, current_time, current_pos):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        r_au = helio_distance.to(u.au).value 

        r0_h2o = self.r0_h2o.item()
        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        C = self.C.item()

        dg_dr0h2o = (((1-S2)*S1*(1-S1))/(1e-2))*(1/r0_sec - C/r0_sec)

        acc = np.array([self.A1.item()*dg_dr0h2o, self.A2.item()*dg_dr0h2o, self.A3.item()*dg_dr0h2o])
        da_dr0h2o = rotation_matrix @ acc.tolist()       

        return da_dr0h2o 
 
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

    def get_r0h2o(self):
        return self.r0_h2o

    def set_r0h2o(self, r0_h2o):
        self.r0_h2o = np.array([r0_h2o])

class CustomMarsdenAcceleration(MarsdenAcceleration): 
    """
    Deprecated: use MarsdenAcceleration(..., model=dict(alpha=..., r0=..., m=..., n=..., k=...)).
    Marsden acceleration with the user-defined law g(r) = alpha*(r/r0)**(-m)*(1 + (r/r0)**n)**(-k).

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param alpha: normalisation of g(r) [-]
    :type alpha: float
    :param k: outer exponent of g(r) [-]
    :type k: float
    :param m: inner power-law exponent of g(r) [-]
    :type m: float
    :param n: exponent inside the bracket of g(r) [-]
    :type n: float
    :param r0: scale distance of g(r) [au]
    :type r0: float
    """
    def __init__(self, A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end, alpha, k, m, n, r0):
        warnings.warn('CustomMarsdenAcceleration is deprecated and will be removed in a future release; '
                      'use MarsdenAcceleration(..., model=dict(alpha=..., r0=..., m=..., n=..., k=...)) instead.',
                      DeprecationWarning, stacklevel=2)
        super().__init__(A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end,
                         model=dict(alpha=alpha, r0=r0, m=m, n=n, k=k))

class AsymmetricRevellinoAcceleration(Acceleration): 
    """
    Definition of the asymmetric Revellino acceleration model: same g(r) as RevellinoAcceleration, but with
    different (n, r0) before perihelion (heliocentric range rate < 0, 'in') and after it ('out').

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param n_in: power-law exponent before perihelion [-]
    :type n_in: float
    :param n_out: power-law exponent after perihelion [-]
    :type n_out: float
    :param r0_in: switch-off distance before perihelion [au]
    :type r0_in: float
    :param r0_out: switch-off distance after perihelion [au]
    :type r0_out: float
    """
    def __init__(self, A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end, n_in, n_out, r0_in, r0_out):
        # inheritance from the Acceleration class 
        super().__init__(A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end)
        self.n_in = np.array([n_in])
        self.n_out = np.array([n_out])
        self.r0_in = r0_in
        self.r0_out = r0_out 

    def compute_acc(self, current_time):
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state 
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        if self.Dt.item() != 0: 
            cartesian_state = self.get_cartesian_state(current_time)
            helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)

        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r_0 = self.r0_in
            n = self.n_in.item()
        else:
            r_0 = self.r0_out
            n = self.n_out.item()

        r_au = helio_distance.to(u.au).value 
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

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
                # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r_0 = self.r0_in
            n = self.n_in.item()
        else:
            r_0 = self.r0_out
            n = self.n_out.item()

        r_au = r.to(u.au).value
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

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
                # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r_0 = self.r0_in
            n = self.n_in.item()
        else:
            r_0 = self.r0_out
            n = self.n_out.item()

        r_au = r.to(u.au).value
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

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
                # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r_0 = self.r0_in
            n = self.n_in.item()
        else:
            r_0 = self.r0_out
            n = self.n_out.item()

        r_au = r.to(u.au).value
        S = 1 / (1 + np.exp(-(r_au - r_0)/(1e-2))) 
        g_r = (1-S)*(1/r_au**n) + (S)*(np.exp(-r_au/(1e-2)))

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

        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r_0 = self.r0_in
            n = self.n_in.item()
        else:
            r_0 = self.r0_out
            n = self.n_out.item()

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

    def _g_terms(self, current_time):
        #Return r_au, S, n, r_0, and whether the in-bound branch is active.
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)

        if self.Dt.item() != 0:
            cartesian_state = self.get_cartesian_state(current_time)

        pos, vel = cartesian_state[:3], cartesian_state[3:]
        r_au = (np.linalg.norm(pos) * u.m).to(u.au).value
        range_rate = np.dot(pos, vel) / np.linalg.norm(pos)

        inbound = range_rate < 0
        r_0 = self.r0_in if inbound else self.r0_out
        n = self.n_in.item() if inbound else self.n_out.item()

        S = 1 / (1 + np.exp(-(r_au - r_0) / 1e-2))
        return r_au, S, n, inbound, rotation_matrix

    def _dg_dn(self, current_time, want_inbound):
        r_au, S, n, inbound, rotation_matrix = self._g_terms(current_time)
        if inbound != want_inbound:
            return np.zeros(3)
        dg_dn = -(1 - S) * np.log(r_au) * r_au**(-n)
        acc = np.array([self.A1.item(), self.A2.item(), self.A3.item()]) * dg_dn
        return rotation_matrix @ acc

    def compute_n_in_partials(self, current_time, current_pos):
        return self._dg_dn(current_time, True)

    def compute_n_out_partials(self, current_time, current_pos):
        return self._dg_dn(current_time, False)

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

    def get_n_in(self):  
        return self.n_in
    
    def set_n_in(self, n): 
        self.n_in = np.array([n])

    def get_n_out(self): 
        return self.n_out
    
    def set_n_out(self, n): 
        self.n_out = np.array([n])

class PiecewiseRevellinoAcceleration(AsymmetricRevellinoAcceleration):
    """
    AsymmetricRevellinoAcceleration with piecewise-constant A1, A2, A3, r0 (inbound / outbound) and
    n (inbound / outbound).

    n_in only acts before perihelion and n_out only after it, so n_in_knots should all lie before perihelion
    and n_out_knots all after it. Otherwise some intervals contain no data for that branch, their partials
    are identically zero and the fit becomes singular.

    :param A_init: initial values (A1, A2, A3) [m/s^2]
    :type A_init: tuple of float
    :param knots: interior interval boundaries for A1/A2/A3, ascending, seconds since J2000 [sec]
    :type knots: list of float or numpy.ndarray
    :param r0_knots: interior boundaries for r0, default: `knots` [sec]
    :type r0_knots: list of float or numpy.ndarray, optional
    :param n_in_knots: interior boundaries for n_in, default: none (one value) [sec]
    :type n_in_knots: list of float or numpy.ndarray, optional
    :param n_out_knots: interior boundaries for n_out, default: none (one value) [sec]
    :type n_out_knots: list of float or numpy.ndarray, optional
    The remaining arguments are those of AsymmetricRevellinoAcceleration, without A1, A2, A3:
    bodies, target, code_horizons, Dt, epoch_start, epoch_end, n_in, n_out, r0_in, r0_out
    (n_in, n_out, r0_in and r0_out are the initial values of the piecewise arrays).
    """

    def __init__(self, A_init, knots, *args, r0_knots=None, n_in_knots=None, n_out_knots=None, **kwargs):
        super().__init__(A_init[0], A_init[1], A_init[2], *args, **kwargs)

        # piecewise A1, A2, A3
        self.knots = np.asarray(knots, dtype=float)
        self.n_int = len(self.knots) + 1
        self.A1_arr = np.full(self.n_int, float(np.squeeze(A_init[0])))
        self.A2_arr = np.full(self.n_int, float(np.squeeze(A_init[1])))
        self.A3_arr = np.full(self.n_int, float(np.squeeze(A_init[2])))

        # piecewise r0 (inbound / outbound), initialised from the values given to the parent
        self.r0_knots = self.knots if r0_knots is None else np.asarray(r0_knots, dtype=float)
        self.n_r0_int = len(self.r0_knots) + 1
        self.r0_in_arr = np.full(self.n_r0_int, float(np.squeeze(self.r0_in)))
        self.r0_out_arr = np.full(self.n_r0_int, float(np.squeeze(self.r0_out)))

        # piecewise n_in / n_out with their own knots, initialised from the values given to the parent
        self.n_in_knots = np.asarray([] if n_in_knots is None else n_in_knots, dtype=float)
        self.n_out_knots = np.asarray([] if n_out_knots is None else n_out_knots, dtype=float)
        self.n_n_in_int = len(self.n_in_knots) + 1
        self.n_n_out_int = len(self.n_out_knots) + 1
        self.n_in_arr = np.full(self.n_n_in_int, float(np.squeeze(self.n_in)))
        self.n_out_arr = np.full(self.n_n_out_int, float(np.squeeze(self.n_out)))

    # ------------------------------------------------------------------
    # activation: set the scalar parameters the parent class reads
    # ------------------------------------------------------------------
    def _activate(self, t):
        """Set A1, A2, A3, r0_in, r0_out, n_in, n_out to the values of the intervals containing t.
        Returns (A interval index, r0 interval index, n_in interval index, n_out interval index)."""
        i = int(np.searchsorted(self.knots, t, side="right"))
        self.A1 = np.array([self.A1_arr[i]])
        self.A2 = np.array([self.A2_arr[i]])
        self.A3 = np.array([self.A3_arr[i]])

        j = int(np.searchsorted(self.r0_knots, t, side="right"))
        self.r0_in = float(self.r0_in_arr[j])
        self.r0_out = float(self.r0_out_arr[j])

        k_in = int(np.searchsorted(self.n_in_knots, t, side="right"))
        k_out = int(np.searchsorted(self.n_out_knots, t, side="right"))
        self.n_in = np.array([self.n_in_arr[k_in]])
        self.n_out = np.array([self.n_out_arr[k_out]])
        return i, j, k_in, k_out

    # ------------------------------------------------------------------
    # overrides of the parent methods: activate the right interval, then defer to the parent
    # ------------------------------------------------------------------
    def compute_acc(self, current_time):
        self._activate(current_time)
        return super().compute_acc(current_time)

    def compute_tau_partials(self, current_time, current_pos):
        self._activate(current_time)      # tau partial depends on the active A1/A2/A3, r0 and n
        return super().compute_tau_partials(current_time, current_pos)

    # ------------------------------------------------------------------
    # partials w.r.t. the piecewise A parameters: 3 x N, only the active column is non-zero
    # ------------------------------------------------------------------
    def _pw(self, base, current_time, current_pos):
        i, *_ = self._activate(current_time)   # parent partials then use r0 and n of the current intervals
        out = np.zeros((3, self.n_int))
        out[:, i] = base(current_time, current_pos)
        return out

    def compute_A1_partials_pw(self, t, pos): return self._pw(super().compute_A1_partials, t, pos)
    def compute_A2_partials_pw(self, t, pos): return self._pw(super().compute_A2_partials, t, pos)
    def compute_A3_partials_pw(self, t, pos): return self._pw(super().compute_A3_partials, t, pos)

    # ------------------------------------------------------------------
    # shared helper: heliocentric distance, branch, S and the active r0 / n
    # ------------------------------------------------------------------
    def _g_terms(self, current_time):
        """Returns (rotation_matrix, r_au, inbound, r_0, n, S) for the active branch."""
        cartesian_state = self.bodies.get(self.target).state - self.bodies.get('Sun').state
        rotation_matrix = frame_conversion.rsw_to_inertial_rotation_matrix(cartesian_state)

        if self.Dt.item() != 0:
            cartesian_state = self.get_cartesian_state(current_time)

        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        r_norm = np.linalg.norm(pos)
        r_au = (r_norm * u.m).to(u.au).value

        # same branch logic as the parent class (strict inequality, as in compute_acc)
        range_rate = np.dot(pos, vel) / r_norm
        inbound = range_rate < 0
        if inbound:
            r_0 = float(np.squeeze(self.r0_in))
            n = float(np.squeeze(self.n_in))
        else:
            r_0 = float(np.squeeze(self.r0_out))
            n = float(np.squeeze(self.n_out))

        B = 1e-2
        S = 1 / (1 + np.exp(-(r_au - r_0) / B))
        return rotation_matrix, r_au, inbound, r_0, n, S

    # ------------------------------------------------------------------
    # partials w.r.t. the piecewise r0 parameters
    # ------------------------------------------------------------------
    def _r0_partial_vector(self, current_time):
        """Inertial-frame da/dr0 for the currently active r0 branch.
        Returns (vector, is_inbound)."""
        rotation_matrix, r_au, inbound, r_0, n, S = self._g_terms(current_time)
        B = 1e-2

        # g = (1 - S) r^-n + S exp(-r/B)  ->  dg/dr0 = dS/dr0 * (exp(-r/B) - r^-n)
        dS_dr0 = -(1 / B) * S * (1 - S)
        dg_dr0 = dS_dr0 * (np.exp(-r_au / B) - 1 / r_au**n)

        acc = np.array([self.A1.item() * dg_dr0,
                        self.A2.item() * dg_dr0,
                        self.A3.item() * dg_dr0])
        return rotation_matrix @ acc, inbound

    def _r0_pw(self, current_time, branch):
        _, j, *_ = self._activate(current_time)   # parameters of the active intervals
        vec, inbound = self._r0_partial_vector(current_time)
        out = np.zeros((3, self.n_r0_int))
        # r0_in only affects the inbound arc, r0_out only the outbound arc
        if (branch == "in") == inbound:
            out[:, j] = vec
        return out

    def compute_r0_in_partials_pw(self, t, pos):  return self._r0_pw(t, "in")
    def compute_r0_out_partials_pw(self, t, pos): return self._r0_pw(t, "out")

    # ------------------------------------------------------------------
    # partials w.r.t. the piecewise n parameters
    # ------------------------------------------------------------------
    def _n_partial_vector(self, current_time):
        """Inertial-frame da/dn for the currently active n branch.
        Returns (vector, is_inbound)."""
        rotation_matrix, r_au, inbound, r_0, n, S = self._g_terms(current_time)

        # g = (1 - S) r^-n + S exp(-r/B)  ->  dg/dn = -(1 - S) ln(r) r^-n
        dg_dn = -(1 - S) * np.log(r_au) * r_au**(-n)

        acc = np.array([self.A1.item() * dg_dn,
                        self.A2.item() * dg_dn,
                        self.A3.item() * dg_dn])
        return rotation_matrix @ acc, inbound

    def _n_pw(self, current_time, branch):
        _, _, k_in, k_out = self._activate(current_time)   # parameters of the active intervals
        vec, inbound = self._n_partial_vector(current_time)
        if branch == "in":
            out = np.zeros((3, self.n_n_in_int))
            k = k_in
        else:
            out = np.zeros((3, self.n_n_out_int))
            k = k_out
        # n_in only affects the inbound arc, n_out only the outbound arc
        if (branch == "in") == inbound:
            out[:, k] = vec
        return out

    def compute_n_in_partials_pw(self, t, pos):  return self._n_pw(t, "in")
    def compute_n_out_partials_pw(self, t, pos): return self._n_pw(t, "out")

    # ------------------------------------------------------------------
    # getters/setters for the vectors of length N
    # ------------------------------------------------------------------
    def get_A1_pw(self): return self.A1_arr.copy()
    def get_A2_pw(self): return self.A2_arr.copy()
    def get_A3_pw(self): return self.A3_arr.copy()
    def set_A1_pw(self, v): self.A1_arr = np.asarray(v, dtype=float).copy()
    def set_A2_pw(self, v): self.A2_arr = np.asarray(v, dtype=float).copy()
    def set_A3_pw(self, v): self.A3_arr = np.asarray(v, dtype=float).copy()

    def get_r0_in_pw(self): return self.r0_in_arr.copy()
    def get_r0_out_pw(self): return self.r0_out_arr.copy()
    def set_r0_in_pw(self, v): self.r0_in_arr = np.asarray(v, dtype=float).copy()
    def set_r0_out_pw(self, v): self.r0_out_arr = np.asarray(v, dtype=float).copy()

    def get_n_in_pw(self): return self.n_in_arr.copy()
    def get_n_out_pw(self): return self.n_out_arr.copy()
    def set_n_in_pw(self, v): self.n_in_arr = np.asarray(v, dtype=float).copy()
    def set_n_out_pw(self, v): self.n_out_arr = np.asarray(v, dtype=float).copy()

    # the parent's get_n / set_n are broken (and ambiguous with two n's), so disable them
    def get_n(self):
        raise NotImplementedError("Use get_n_in_pw / get_n_out_pw")

    def set_n(self, n):
        raise NotImplementedError("Use set_n_in_pw / set_n_out_pw")

class AsymmetricMultiAcceleration(Acceleration):
    """
    Multi-volatile acceleration model with p = 2 and B = 1e-2 au (see MultiAcceleration) and with different
    H2O switch-off distances before perihelion (range rate < 0, 'in') and after it ('out').

    :param A1: radial coefficient of the non-gravitational acceleration [m/s^2]
    :type A1: float
    :param A2: transverse coefficient of the non-gravitational acceleration [m/s^2]
    :type A2: float
    :param A3: normal coefficient of the non-gravitational acceleration [m/s^2]
    :type A3: float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param element: secondary volatile, either "CO2" or "CO"
    :type element: str
    :param r0_h2o_in: H2O switch-off distance before perihelion [au]
    :type r0_h2o_in: float
    :param r0_h2o_out: H2O switch-off distance after perihelion [au]
    :type r0_h2o_out: float
    :param r0_CO2: heliocentric distance at which the CO2 term switches off [au]
    :type r0_CO2: float
    :param r0_CO: heliocentric distance at which the CO term switches off [au]
    :type r0_CO: float
    :param C: relative strength of the secondary-volatile term [-]
    :type C: float
    """

    def __init__(self, A1, A2, A3, Dt, bodies, target, code_horizons, epoch_start, epoch_end, element, r0_h2o_in, r0_h2o_out, r0_CO2, r0_CO, C):
        
        super().__init__(A1, A2, A3, Dt,  bodies, target, code_horizons, epoch_start, epoch_end)

        self.element = element 
        self.r0_in = r0_h2o_in
        self.r0_out = r0_h2o_out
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

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r0_h2o = self.r0_in
        else:
            r0_h2o = self.r0_out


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

        
        g_r = (1-S2)*((1-S1)*1/r_au**2 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/(1e-2)))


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
        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r0_h2o = self.r0_in
        else:
            r0_h2o = self.r0_out

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        
        g_r = (1-S2)*((1-S1)*1/r_au**2 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/1e-2))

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

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r0_h2o = self.r0_in
        else:
            r0_h2o = self.r0_out

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        
        g_r = (1-S2)*((1-S1)*1/r_au**2 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/1e-2))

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
        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r0_h2o = self.r0_in
        else:
            r0_h2o = self.r0_out

        if self.element == 'CO2':
            r0_sec= float(self.r0_co2)
            n = 2
        elif self.element == "CO":
            r0_sec = float(self.r0_co)
            n = 2

        C = self.C.item()

        S1 = 1 / (1 + np.exp(-(r_au - r0_h2o)/1e-2)) 
        S2 = 1 / (1 + np.exp(-(r_au - r0_sec)/1e-2)) 
        
        g_r = (1-S2)*((1-S1)*1/r_au**2 + C*S1*1/r_au**n) + (S2)*(np.exp(-r_au/1e-2))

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

        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r0_h2o = self.r0_in
        else:
            r0_h2o = self.r0_out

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
        # define the heliocentric range rate to understand if the object is moving towards or away from the Sun
        pos = cartesian_state[:3]
        vel = cartesian_state[3:]
        range_rate = np.dot(pos, vel)/np.linalg.norm(pos)
        # asymmetry in the r0 value if comet is pre- or post-perihelion
        if range_rate < 0:
            r0_h2o = self.r0_in
        else:
            r0_h2o = self.r0_out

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
        A = (1-S1)*1/r_au**2 + C*S1*1/r_au**n

        dS1_dr = (1/B)*S1*(1-S1)
        dS2_dr = (1/B)*S2*(1-S2)

        dA_dr = dS1_dr*(C*(r_au**(-n)) - r_au**(-2)) - 2*(1-S1)*(r_au**(-3)) - n*C*S1*(r_au**(-n-1))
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

class PiecewiseMultiAcceleration(AsymmetricMultiAcceleration):
    """
    AsymmetricMultiAcceleration with piecewise-constant A1, A2, A3 and C.

    :param A_init: initial values (A1, A2, A3) [m/s^2]
    :type A_init: tuple of float
    :param Dt: time offset of the non-gravitational acceleration [sec]
    :type Dt: float
    :param knots: interior interval boundaries, ascending, seconds since J2000 [sec]
    :type knots: list of float or numpy.ndarray
    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param element: secondary volatile, either "CO2" or "CO"
    :type element: str
    :param r0_h2o_in: H2O switch-off distance before perihelion [au]
    :type r0_h2o_in: float
    :param r0_h2o_out: H2O switch-off distance after perihelion [au]
    :type r0_h2o_out: float
    :param r0_CO2: heliocentric distance at which the CO2 term switches off [au]
    :type r0_CO2: float
    :param r0_CO: heliocentric distance at which the CO term switches off [au]
    :type r0_CO: float
    :param C_init: initial value of C [-]
    :type C_init: float
    :param free: boolean mask per parameter ("A1", "A2", "A3", "C"), length n_int each, selecting the intervals that are
    estimated, e.g. {"A1": [False, True], "C": [True, False]}; missing keys: all intervals free
    :type free: dict of str to list of bool, optional
    """

    def __init__(self, A_init, Dt, knots, bodies, target, code_horizons,
                 epoch_start, epoch_end, element, r0_h2o_in, r0_h2o_out,
                 r0_CO2, r0_CO, C_init, free=None):
        # free: dict of boolean masks per parameter, length n_int each, e.g.
        #   {"A1": [False, True], "A2": [True, True], "A3": [True, False], "C": [False, True]}
        # missing keys -> all intervals free
        super().__init__(A_init[0], A_init[1], A_init[2], Dt, bodies, target, code_horizons,
                         epoch_start, epoch_end, element,
                         r0_h2o_in, r0_h2o_out, r0_CO2, r0_CO, C_init)
        self.knots = np.asarray(knots, dtype=float)
        self.n_int = len(self.knots) + 1

        self.arr = {
            "A1": np.full(self.n_int, float(A_init[0])),
            "A2": np.full(self.n_int, float(A_init[1])),
            "A3": np.full(self.n_int, float(A_init[2])),
            "C":  np.full(self.n_int, float(C_init)),
        }
        free = free or {}
        self.idx = {}   # interval indices that are free, per parameter
        for name in self.arr:
            mask = np.asarray(free.get(name, np.ones(self.n_int, dtype=bool)), dtype=bool)
            assert mask.shape == (self.n_int,), f"mask for {name} must have length {self.n_int}"
            self.idx[name] = np.flatnonzero(mask)
        self.n = {name: len(ix) for name, ix in self.idx.items()}
        self.nA1, self.nA2, self.nA3, self.nC = (self.n[k] for k in ("A1", "A2", "A3", "C"))

    def _activate(self, t):
        i = int(np.searchsorted(self.knots, t, side="right"))
        self.A1 = np.array([self.arr["A1"][i]])
        self.A2 = np.array([self.arr["A2"][i]])
        self.A3 = np.array([self.arr["A3"][i]])
        self.C  = np.array([self.arr["C"][i]])
        return i

    def compute_acc(self, t):
        self._activate(t)
        return super().compute_acc(t)

    def compute_tau_partials(self, t, pos):
        self._activate(t)
        return super().compute_tau_partials(t, pos)

    # partials: 3 x n_free, a non-zero column only if the active interval is free
    def _pw(self, name, base, t, pos):
        i = self._activate(t)
        out = np.zeros((3, self.n[name]))
        j = np.searchsorted(self.idx[name], i)
        if j < self.n[name] and self.idx[name][j] == i:
            out[:, j] = base(t, pos)
        return out

    # super() must be evaluated here, in the method body
    def compute_A1_partials_pw(self, t, pos): return self._pw("A1", super().compute_A1_partials, t, pos)
    def compute_A2_partials_pw(self, t, pos): return self._pw("A2", super().compute_A2_partials, t, pos)
    def compute_A3_partials_pw(self, t, pos): return self._pw("A3", super().compute_A3_partials, t, pos)
    def compute_C_partials_pw(self, t, pos):  return self._pw("C",  super().compute_C_partials,  t, pos)

    # getters / setters act only on the free entries
    def _get(self, name): return self.arr[name][self.idx[name]].copy()
    def _set(self, name, v): self.arr[name][self.idx[name]] = np.asarray(v, dtype=float)

    def get_A1_pw(self): return self._get("A1")
    def get_A2_pw(self): return self._get("A2")
    def get_A3_pw(self): return self._get("A3")
    def get_C_pw(self):  return self._get("C")
    def set_A1_pw(self, v): self._set("A1", v)
    def set_A2_pw(self, v): self._set("A2", v)
    def set_A3_pw(self, v): self._set("A3", v)
    def set_C_pw(self, v):  self._set("C", v)

class RadialThermophysicalAcceleration(Acceleration):
    """
    Solar-heating-driven recoil acceleration for a spherical comet. The surface temperature follows from the
    energy balance of each facet, the sublimation flux from the Hertz-Knudsen equation, and the recoil is
    integrated over the illuminated hemisphere with Gauss-Legendre quadrature.

    :param bodies: Tudat's system of bodies needed for the estimation
    :type bodies: tudatpy.dynamics.environment.SystemOfBodies
    :param target: ID of the estimated body
    :type target: str
    :param code_horizons: ID of the body in the JPL Horizons service, needed to retrieve this orbit
    :type code_horizons: str
    :param Dt: time offset of the acceleration [sec]; uses the base class's delayed-state behaviour
    :type Dt: float
    :param epoch_start: start epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_start: float
    :param epoch_end: end epoch of the estimation, in seconds since J2000 [sec]
    :type epoch_end: float
    :param radius_m: nucleus radius [m]; hold fixed or supply external constraints, orbit data alone
    generally cannot separate it from the activity scale
    :type radius_m: float
    :param bulk_density_kg_m3: nucleus bulk density [kg/m^3]; same remark as radius_m
    :type bulk_density_kg_m3: float
    :param activity_scale: dimensionless scale of the predicted recoil, default 1.0; the recommended
    orbit-fit parameter, it absorbs active-area fraction and other unresolved momentum-efficiency effects
    :type activity_scale: float
    :param albedo: Bond albedo in [0, 1), default 0.04
    :type albedo: float
    :param emissivity: thermal emissivity in (0, 1], default 0.9
    :type emissivity: float
    :param quadrature_order: Gauss-Legendre order over the illuminated hemisphere, at least 2, default 16
    :type quadrature_order: int
    :param gas: volatile species, "H2O" (default), "CO2" or "CO"; selects molecular mass, vapor-pressure
    law and latent heat from the table in the class
    :type gas: str
    """

    # Hard-coded approximate sublimation properties. Vapor pressure is
    # P_sat = A * exp(-B/T), in Pa, with T in K. These are commonly used
    # cometary fits based on Fanale & Salvail (1984, 1990).
    _GAS_PROPERTIES = {
        "H2O": {
            "molar_mass_kg_mol": 18.01528e-3,
            "vapor_pressure_A_pa": 3.56e12,
            "vapor_pressure_B_k": 6141.667,
            "latent_heat_j_kg": 2.83e6,
        },
        "CO2": {
            "molar_mass_kg_mol": 44.0095e-3,
            "vapor_pressure_A_pa": 1.23e12,
            "vapor_pressure_B_k": 3167.8,
            "latent_heat_j_kg": 5.98e5,
        },
        "CO": {
            "molar_mass_kg_mol": 28.0101e-3,
            "vapor_pressure_A_pa": 1.26e9,
            "vapor_pressure_B_k": 764.2,
            "latent_heat_j_kg": 2.27e5,
        },
    }

    # Shared SI constants.
    _AU_M = 149_597_870_700.0
    _S0 = 1361.0                   # solar irradiance at 1 au, W/m^2
    _SIGMA = 5.670374419e-8       # Stefan-Boltzmann constant
    _K_B = 1.380649e-23           # Boltzmann constant
    _R_GAS = 8.314462618          # universal gas constant
    _N_AVOGADRO = 6.02214076e23

    def __init__(
        self,
        bodies,
        target,
        code_horizons,
        Dt,
        epoch_start,
        epoch_end,
        radius_m,
        bulk_density_kg_m3,
        activity_scale=1.0,
        albedo=0.04,
        emissivity=0.9,
        quadrature_order=16,
        gas="H2O",
    ):
        super().__init__(0.0, 0.0, 0.0, bodies, target, code_horizons,
                         Dt, epoch_start, epoch_end)
        if radius_m <= 0 or bulk_density_kg_m3 <= 0:
            raise ValueError("radius and bulk density must be positive")
        if not 0.0 <= albedo < 1.0:
            raise ValueError("albedo must be in [0, 1)")
        if not 0.0 < emissivity <= 1.0:
            raise ValueError("emissivity must be in (0, 1]")
        if quadrature_order < 2:
            raise ValueError("quadrature_order must be at least 2")

        self.radius_m = float(radius_m)
        self.bulk_density_kg_m3 = float(bulk_density_kg_m3)
        gas_key = str(gas).strip().upper()
        if gas_key not in self._GAS_PROPERTIES:
            allowed = ", ".join(self._GAS_PROPERTIES)
            raise ValueError(f"gas must be one of: {allowed}")
        # Load only the selected species' parameters for subsequent calculations.
        self.gas = gas_key
        self._gas_properties = self._GAS_PROPERTIES[gas_key]
        self._molar_mass_kg_mol = self._gas_properties["molar_mass_kg_mol"]
        self._molecule_mass_kg = self._molar_mass_kg_mol / self._N_AVOGADRO
        self._vapor_pressure_A_pa = self._gas_properties["vapor_pressure_A_pa"]
        self._vapor_pressure_B_k = self._gas_properties["vapor_pressure_B_k"]
        self._latent_heat_j_kg = self._gas_properties["latent_heat_j_kg"]
        self.activity_scale = float(activity_scale)
        self.albedo = float(albedo)
        self.emissivity = float(emissivity)
        self.quadrature_order = int(quadrature_order)
        # Map Gauss-Legendre nodes and weights from [-1,1] to mu=cos(zenith) in [0,1].
        nodes, weights = np.polynomial.legendre.leggauss(self.quadrature_order)
        self._mu = 0.5 * (nodes + 1.0)
        self._weights = 0.5 * weights
        self.custom_values = np.array([self.activity_scale], dtype=float)

    def _saturation_vapor_pressure_pa(self, temperature_k):
        """Selected gas's approximate saturation vapor pressure, in Pa."""
        exponent = np.clip(
            -self._vapor_pressure_B_k / np.asarray(temperature_k), -745.0, 100.0
        )
        return self._vapor_pressure_A_pa * np.exp(exponent)

    def _mass_flux_kg_m2_s(self, temperature_k):
        """Hertz-Knudsen sublimation flux for the selected gas, kg m^-2 s^-1.

        This is the gas mass escaping per unit area per unit time, calculated as
        Z = P_sat * sqrt(molecule_mass / (2 * pi * k_B * T)).
        """
        p_sat = self._saturation_vapor_pressure_pa(temperature_k)
        return p_sat * np.sqrt(
            self._molecule_mass_kg / (2.0 * np.pi * self._K_B * temperature_k)
        )

    def _surface_temperature(self, absorbed_flux_w_m2):
        """Solve absorbed = thermal radiation + latent heat, vectorized by bisection."""
        low = np.full_like(absorbed_flux_w_m2, 20.0, dtype=float)
        high = np.full_like(absorbed_flux_w_m2, 400.0, dtype=float)
        for _ in range(48):
            mid = 0.5 * (low + high)
            emitted = (self.emissivity * self._SIGMA * mid**4
                       + self._latent_heat_j_kg * self._mass_flux_kg_m2_s(mid))
            below_solution = emitted < absorbed_flux_w_m2
            low = np.where(below_solution, mid, low)
            high = np.where(below_solution, high, mid)
        return 0.5 * (low + high)

    def _unit_scale_acceleration(self, current_time):
        """Acceleration in m/s^2 for activity_scale=1."""
        cartesian_state = self.get_cartesian_state(current_time)
        helio_distance = np.linalg.norm(cartesian_state[:3]) * u.m
        r_au = helio_distance.to(u.au).value 
        # mu is the cosine of solar zenith angle over the sunlit hemisphere.
        # a patch facing the Sun has mu near 1 and absorbs more sunlight.
        # a patch at the edge of the illuminated hemisphere has mu near 0.
        absorbed = ((1.0 - self.albedo) * self._S0 / r_au**2) * self._mu # this is the solar energy absorbed by a single surface patch
        temperature = self._surface_temperature(absorbed) # surface temeprature obtained by solving the surface energy balance, assuming no heat conduction
        mass_flux = self._mass_flux_kg_m2_s(temperature) # sublimation mass flux (from the Hertz-Knudsen equation)
        gas_speed = np.sqrt(
            8.0 * self._R_GAS * temperature / (np.pi * self._molar_mass_kg_mol)
        )

        # Integrate the recoil component along the Sun-comet line. For a sphere,
        # dA = 2*pi*R^2*dmu and nucleus mass = 4*pi*rho*R^3/3.
        integral = np.sum(self._weights * self._mu * mass_flux * gas_speed)
        acceleration_magnitude = (
            3.0 / (2.0 * self.bulk_density_kg_m3 * self.radius_m) * integral
        )
        # Gas is preferentially emitted toward the Sun; recoil points away.
        return acceleration_magnitude * cartesian_state[:3] / np.linalg.norm(cartesian_state[:3])

    def compute_acc(self, current_time):
        return self.activity_scale * self._unit_scale_acceleration(current_time)

    def compute_parameter_partials(self, current_time, current_pos=None):
        """Cartesian partials d(acc)/d(activity_scale), shape (3, 1)."""
        return self._unit_scale_acceleration(current_time).reshape(3, 1)

    def get_custom_parameters(self):
        return np.array([self.activity_scale], dtype=float)

    def set_custom_parameters(self, custom_parameters):
        values = np.asarray(custom_parameters, dtype=float).reshape(-1)
        if values.size != 1:
            raise ValueError("expected one parameter: activity_scale")
        self.activity_scale = float(values[0])
        self.custom_values = values.copy()

    def get_activity_scale(self):
        return np.array([self.activity_scale], dtype=np.float64)

    def set_activity_scale(self, value):
        self.activity_scale = float(np.asarray(value).reshape(-1)[0])