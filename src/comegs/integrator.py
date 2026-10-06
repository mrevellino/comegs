from tudatpy.dynamics import propagation_setup

class Integrator:
    def __init__(self,epoch_start,  epoch_end, central_bodies, bodies_to_propagate, acceleration_models, initial_guess):
        self.epoch_start = epoch_start
        self.epoch_end = epoch_end
        self.central_bodies = central_bodies 
        self.bodies_to_propagate = bodies_to_propagate 
        self.acceleration_models = acceleration_models 
        self.initial_guess = initial_guess 

    def variable_step_size(self, termination_condition, propagator, integrator_coeff, current_tol, abs_tol):
        integrator_settings = propagation_setup.integrator.runge_kutta_variable_step_size(
            1.0,
            integrator_coeff,
            0.01,
            1000000,
            current_tol,
            abs_tol)
        
        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=self.central_bodies,
            acceleration_models=self.acceleration_models,
            bodies_to_integrate=self.bodies_to_propagate,
            initial_states=self.initial_guess,
            initial_time=self.epoch_start,
            integrator_settings=integrator_settings,
            termination_settings=termination_condition,
            propagator=propagator,
        )

        return propagator_settings
    
    def fixed_step_size(self, termination_condition, propagator, integrator_coeff, step_size):
        integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step_size(
                step_size, integrator_coeff)

        # Create propagation settings
        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=self.central_bodies,
            acceleration_models=self.acceleration_models,
            bodies_to_integrate=self.bodies_to_propagate,
            initial_states=self.initial_guess,
            initial_time=self.epoch_start,
            integrator_settings=integrator_settings,
            termination_settings=termination_condition,
            propagator=propagator,
        )

        return propagator_settings
