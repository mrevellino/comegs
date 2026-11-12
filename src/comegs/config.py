from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.constants import GRAVITATIONAL_CONSTANT

# import Horizons interface 
from tudatpy.data.horizons import HorizonsQuery

# other useful modules
import numpy as np
import pandas as pd 
from pathlib import Path
from astropy.time import Time
from astropy import units as u
from astroquery.jplhorizons import HorizonsClass
from astropy.table import vstack
from astropy.coordinates import CartesianRepresentation,CartesianDifferential, SkyCoord, ICRS, FK5

current_dir = Path(__file__).resolve().parent
home_dir = current_dir.parent.parent.parent

class Configuration: 
    def __init__(self, config_dict, target, horizons_code, epoch_start, epoch_end):
        self.target = target 
        self.horizons_code = horizons_code 
        self.start = epoch_start 
        self.end = epoch_end 
        self.config = config_dict
        self.asteroids = None

    def system_of_bodies(self, simda_file_path, horizons_step_extra, horizons_step_target):

        global_frame_origin = self.config['frame']['global_frame_origin']
        global_frame_orientation = self.config['frame']['global_frame_orientation']
        
        # creation of bodies included in the yaml file 
        bodies_to_create = self.config['bodies']
        
        # create standard body settings 
        body_settings = environment_setup.get_default_body_settings(
            bodies_to_create, global_frame_origin, global_frame_orientation
        )

        # check if there is any body for which the barycenter is reqired instead of the standard body mass and location
        bodies_barycenter = self.config['bodies_barycenter']
        # if so then modify the settings of that body to have the settings relative to the barycenter instead
        if not bodies_barycenter == None:
            for el in bodies_barycenter:
                barycenter_name = f"{el} Barycenter"
                settings = body_settings.get(el)
                settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
                    global_frame_origin,
                    global_frame_orientation,
                    barycenter_name,
                )
                settings.gravity_field_settings = (
                    environment_setup.gravity_field.central_spice(barycenter_name)
                )            

        # transform the start and end epochs in UTC time strings 
        j2000_tdb = Time("2000-01-01T12:00:00", scale="tdb")
        start_tdb = (j2000_tdb + np.asarray(self.start - 120*86400) * u.s) 
        start_horizons = start_tdb.strftime("%Y-%m-%d %H:%M:%S")
        end_tdb = (j2000_tdb + np.asarray(self.end + 120*86400) * u.s).tdb
        end_horizons = end_tdb.strftime("%Y-%m-%d %H:%M:%S")


        # additional bodies not contained in standard spice kernels 
        extra_bodies = self.config['extra_bodies'].keys()
        extra_bodies_masses = self.config['extra_bodies'].values()

        for code, mass in zip(extra_bodies, extra_bodies_masses):
            body_settings.add_empty_settings(str(code))

            # define the ephemeris 
            # add ephemeris 
            step_min = horizons_step_extra        # make this as small as you like (whole minutes)
            max_rows = 50_000       # stay safely below the Horizons row limit per query

            t_start = Time(start_horizons)
            t_end = Time(end_horizons)
            step = step_min * u.min

            # total number of epochs in the requested interval
            n_total = int(np.floor(((t_end - t_start).to_value(u.min)) / step_min)) + 1

            fmt = "%Y-%m-%d %H:%M"
            chunks = []
            for first in range(0, n_total, max_rows):
                last = min(first + max_rows, n_total) - 1   # index of last epoch in this chunk
                t0 = t_start + first * step
                t1 = t_start + last * step

                query = HorizonsClass(
                    id=f"{code};",
                    location=f"@{global_frame_origin}",
                    epochs={
                        'start': t0.strftime(fmt),
                        'stop': t1.strftime(fmt),
                        'step': f'{step_min}m',
                    },
                )
                chunks.append(query.vectors(refplane='earth'))
            ephemerides = vstack(chunks)

            position_j2000_m = np.column_stack([
                (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m)
                for axis in ("x", "y", "z")
            ])

            velocity_j2000_m_s = np.column_stack([
                (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m / u.s)
                for axis in ("vx", "vy", "vz")
            ])

            states = np.column_stack((position_j2000_m, velocity_j2000_m_s))

            # transform the epochs in sec since J2000
            j2000_tdb = Time("2000-01-01T12:00:00", scale="tdb")
            times_tdb = Time(
                ephemerides["datetime_jd"].value,
                format="jd",
                scale="tdb",
            )
            epoch_seconds = (times_tdb - j2000_tdb).to_value(u.s)

            state_history = {
                float(epoch): state
                for epoch, state in zip(epoch_seconds, states)
            }
            
            # define ephemeris starting direclty form astroquery
            body_settings.get(str(code)).ephemeris_settings = environment_setup.ephemeris.tabulated( 
                state_history,
                global_frame_origin,
                global_frame_orientation)

            # define the gravity field settings 
            body_settings.get(str(code)).gravity_field_settings = (
                environment_setup.gravity_field.central(float(mass) * GRAVITATIONAL_CONSTANT)
            )

             
        # additional massive asteroids, with mass > than the minimum specified in the config file 
        min_asteroid_mass = float(self.config['asteroids']['min_mass'])
        simda = (
            pd.read_csv(simda_file_path)
            .iloc[18:] # the first 18 rows contain comets, which are omitted
            .assign(NUM=lambda x: np.int32(x.NUM))
            .query("(MASS > @min_asteroid_mass)") # filter relevant bodies
            .query("NUM != [50]") # remove a random asteroid with low mass just not to have this field empty (scared it might break)
            .loc[:, ["NUM", "DESIGNATION", "DIAM", "DYN", "MASS"]]
        )
        asteroids = simda.NUM.to_list()
        asteroids_masses = simda.MASS.to_list()
        self.asteroids = asteroids

        for code, mass in zip(asteroids, asteroids_masses):
            body_settings.add_empty_settings(str(code))

            # add ephemeris 
            step_min = horizons_step_extra         # <- make this as small as you like (whole minutes)
            max_rows = 50_000       # stay safely below the Horizons row limit per query

            t_start = Time(start_horizons)
            t_end = Time(end_horizons)
            step = step_min * u.min

            # total number of epochs in the requested interval
            n_total = int(np.floor(((t_end - t_start).to_value(u.min)) / step_min)) + 1

            fmt = "%Y-%m-%d %H:%M"
            chunks = []
            for first in range(0, n_total, max_rows):
                last = min(first + max_rows, n_total) - 1   # index of last epoch in this chunk
                t0 = t_start + first * step
                t1 = t_start + last * step

                query = HorizonsClass(
                    id=f"{code};",
                    location=f"@{global_frame_origin}",
                    epochs={
                        'start': t0.strftime(fmt),
                        'stop': t1.strftime(fmt),
                        'step': f'{step_min}m',
                    },
                )
                chunks.append(query.vectors(refplane='earth'))
            ephemerides = vstack(chunks)

            position_j2000_m = np.column_stack([
                (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m)
                for axis in ("x", "y", "z")
            ])

            velocity_j2000_m_s = np.column_stack([
                (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m / u.s)
                for axis in ("vx", "vy", "vz")
            ])

            states = np.column_stack((position_j2000_m, velocity_j2000_m_s))

            # transform the epochs in sec since J2000
            j2000_tdb = Time("2000-01-01T12:00:00", scale="tdb")
            times_tdb = Time(
                ephemerides["datetime_jd"].value,
                format="jd",
                scale="tdb",
            )
            epoch_seconds = (times_tdb - j2000_tdb).to_value(u.s)

            state_history = {
                float(epoch): state
                for epoch, state in zip(epoch_seconds, states)
            }
            
            # define ephemeris starting direclty form astroquery
            body_settings.get(str(code)).ephemeris_settings = environment_setup.ephemeris.tabulated( 
                state_history,
                global_frame_origin,
                global_frame_orientation)

            # define the gravity field settings 
            body_settings.get(str(code)).gravity_field_settings = (
                environment_setup.gravity_field.central(float(mass) * GRAVITATIONAL_CONSTANT)
            )


        # add the target (comet/interstellar object) and its ephemeris to the system of bodies 
        body_settings.add_empty_settings(str(self.target))
        step_min = horizons_step_target          # make this as small as you like (whole minutes)
        max_rows = 50_000       # stay safely below the Horizons row limit per query

        t_start = Time(start_horizons)
        t_end = Time(end_horizons)
        step = step_min * u.min

        # total number of epochs in the requested interval
        n_total = int(np.floor(((t_end - t_start).to_value(u.min)) / step_min)) + 1

        fmt = "%Y-%m-%d %H:%M"
        chunks = []
        for first in range(0, n_total, max_rows):
            last = min(first + max_rows, n_total) - 1   # index of last epoch in this chunk
            t0 = t_start + first * step
            t1 = t_start + last * step

            query = HorizonsClass(
                id=self.horizons_code,
                location=f"@{global_frame_origin}",
                epochs={
                    'start': t0.strftime(fmt),
                    'stop': t1.strftime(fmt),
                    'step': f'{step_min}m',
                },
            )
            chunks.append(query.vectors(refplane='earth'))
        ephemerides = vstack(chunks)

        position_j2000_m = np.column_stack([
            (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m)
            for axis in ("x", "y", "z")
        ])

        velocity_j2000_m_s = np.column_stack([
            (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m / u.s)
            for axis in ("vx", "vy", "vz")
        ])

        states = np.column_stack((position_j2000_m, velocity_j2000_m_s))

        # transform the epochs in sec since J2000
        j2000_tdb = Time("2000-01-01T12:00:00", scale="tdb")
        times_tdb = Time(
            ephemerides["datetime_jd"].value,
            format="jd",
            scale="tdb",
        )
        epoch_seconds = (times_tdb - j2000_tdb).to_value(u.s)

        state_history = {
            float(epoch): state
            for epoch, state in zip(epoch_seconds, states)
        }

        # define ephemeris starting direclty form astroquery
        body_settings.get(str(self.target)).ephemeris_settings = environment_setup.ephemeris.tabulated( 
            state_history,
            global_frame_origin,
            global_frame_orientation)   

        #eventual modifications / additions to the system of bodies - to be read from the config file 
        for setting_type in self.config['body_settings'].keys():
            for body, setting in self.config['body_settings'][setting_type].items():
                if setting_type == 'rotation_model':
                    body_settings.get(body).rotation_model_settings = exec(setting)
                elif setting_type == 'radiation_pressure_settings':
                    body_settings.get(body).radiation_pressure_target_settings = exec(setting)
                elif setting_type == 'gravitational_parameter': 
                    body_settings.get(body).gravity_field_settings.gravitational_parameter  = float(setting)#environment_setup.gravity_field.central(float(setting)) # this should be a float

        """
        # add Earth shape and gravity model, common to all cases 
        body_settings.get("Earth").shape_settings = (
            environment_setup.shape.oblate_spherical_spice()
        )

        body_settings.get("Earth").gravity_field_settings.associated_reference_frame = (
            "ITRS"
        )
        """

        # create the Bodies objects with all the updated and complete settings 
        bodies = environment_setup.create_system_of_bodies(body_settings)

        return bodies, body_settings

    def acceleration_model(self, nongrav_acc):

        function_mapping = {
           'propagation_setup.acceleration.point_mass_gravity()' : propagation_setup.acceleration.point_mass_gravity(),
           'propagation_setup.acceleration.relativistic_correction(use_schwarzschild=True)': propagation_setup.acceleration.relativistic_correction(use_schwarzschild=True),
           'propagation_setup.acceleration.spherical_harmonic_gravity(3,3)' : propagation_setup.acceleration.spherical_harmonic_gravity(3,3),
           'propagation_setup.acceleration.spherical_harmonic_gravity(6,6)' : propagation_setup.acceleration.spherical_harmonic_gravity(6,6),
           'propagation_setup.acceleration.custom_acceleration(nongrav_acc.compute_acc)' : propagation_setup.acceleration.custom_acceleration(nongrav_acc.compute_acc),
           'propagation_setup.acceleration.yarkovsky(0.0)' : propagation_setup.acceleration.yarkovsky(0.0)
        }

        if self.config is None: 
            self.config = self.read_file()

        accelerations = self.config['accelerations']
        for key, value in accelerations.items():
            accelerations[key] = [function_mapping.get(el) for el in value]

        extra_accelerations = {str(num):[propagation_setup.acceleration.point_mass_gravity()] for num in self.config['extra_bodies'].keys()}
        
        asteroid_accelerations = {str(num):[propagation_setup.acceleration.point_mass_gravity()] for num in self.asteroids} 

        acceleration_settings = {str(self.target) : {**accelerations,
                                            **asteroid_accelerations, 
                                            **extra_accelerations,                                                                                                   
                                        }}
        return acceleration_settings

    
    
    def system_of_bodies_deprectated(self, simda_file_path):
        
        global_frame_origin = self.config['frame']['global_frame_origin']
        global_frame_orientation = self.config['frame']['global_frame_orientation']
        
        # creation of bodies included in the yaml file 
        bodies_to_create = self.config['bodies']
        
        # create standard body settings 
        body_settings = environment_setup.get_default_body_settings(
            bodies_to_create, global_frame_origin, global_frame_orientation
        )

        # additional bodies not contained in standard spice kernels 
        extra_bodies = self.config['extra_bodies'].keys()
        extra_bodies_masses = self.config['extra_bodies'].values()
        extra_ephemeris = {}
        for code in extra_bodies:
            query = HorizonsQuery(
                query_id=f"{code}",
                location=f"@{global_frame_origin}",
                epoch_start=self.start - 12 * 31 * 86400,
                epoch_end=self.end + 12 * 31 * 86400,
                epoch_step=f"{int(360)}m",
                extended_query=True,
            )

            extra_ephemeris[code] = query.create_ephemeris_tabulated(
                frame_origin=global_frame_origin,
                frame_orientation=global_frame_orientation,
            )

        # additional massive asteroids, with mass > than the minimum specified in the config file 
        min_asteroid_mass = float(self.config['asteroids']['min_mass'])
        simda = (
            pd.read_csv(simda_file_path)
            .iloc[18:] # the first 18 rows contain comets, which are omitted
            .assign(NUM=lambda x: np.int32(x.NUM))
            .query("(MASS > @min_asteroid_mass)") # filter relevant bodies
            .query("NUM != [1, 4]") # remove Ceres and Vesta which are retrieved through spice kernel
            .loc[:, ["NUM", "DESIGNATION", "DIAM", "DYN", "MASS"]]
        )
        asteroids = simda.NUM.to_list()
        asteroids_masses = simda.MASS.to_list()
        self.asteroids = asteroids
        ast_ephemeris = {}
        for code in asteroids:
            query = HorizonsQuery(
                query_id=f"{code};",
                location=f"@{global_frame_origin}",
                epoch_start=self.start - 12 * 31 * 86400,
                epoch_end=self.end + 12 * 31 * 86400,
                epoch_step=f"{int(360)}m",
                extended_query=True,
            )

            ast_ephemeris[code] = query.create_ephemeris_tabulated(
                frame_origin=global_frame_origin,
                frame_orientation=global_frame_orientation,
            )

        # Add extra bodies and their ephemerides and gravity field to body settings
        for extra_code, extra_mass in zip(extra_bodies, extra_bodies_masses):
            body_settings.add_empty_settings(str(extra_code))
            body_settings.get(str(extra_code)).ephemeris_settings = extra_ephemeris[extra_code]
            body_settings.get(str(extra_code)).gravity_field_settings = (
                environment_setup.gravity_field.central(float(extra_mass) * GRAVITATIONAL_CONSTANT)
            )   

        # Add asteroids, their ephemerides and gravity field to body settings
        for asteroid_code, asteroid_mass in zip(asteroids, asteroids_masses):
            body_settings.add_empty_settings(str(asteroid_code))
            body_settings.get(str(asteroid_code)).ephemeris_settings = ast_ephemeris[asteroid_code]
            body_settings.get(str(asteroid_code)).gravity_field_settings = (
                environment_setup.gravity_field.central(asteroid_mass * GRAVITATIONAL_CONSTANT)
            )

        # add the target (comet/interstellar object) and its ephemeris to the system of bodies 
        body_settings.add_empty_settings(str(self.target))
        comet_ephemeris = {}
        query_comet = HorizonsQuery(
            query_id=self.horizons_code,
            location=f"@{global_frame_origin}",
            epoch_start=self.start - 24 * 31 * 86400,
            epoch_end=self.end + 24 * 31 * 86400,
            epoch_step=f"{int(360)}m",
            extended_query=True,
        )
        comet_ephemeris[str(self.target)] = query_comet.create_ephemeris_tabulated(
            frame_origin=global_frame_origin,
            frame_orientation=global_frame_orientation
        )
        body_settings.get(str(self.target)).ephemeris_settings = comet_ephemeris[str(self.target)]    

        #eventual modifications / additions to the system of bodies - to be read from the config file 
        for setting_type in self.config['body_settings'].keys():
            for body, setting in self.config['body_settings'][setting_type].items():
                if setting_type == 'rotation_model':
                    body_settings.get(body).rotation_model_settings = exec(setting)
                elif setting_type == 'radiation_pressure_settings':
                    body_settings.get(body).radiation_pressure_target_settings = exec(setting)
                elif setting_type == 'gravitational_parameter': 
                    body_settings.get(body).gravity_field_settings.gravitational_parameter  = float(setting)#environment_setup.gravity_field.central(float(setting)) # this should be a float

        # add Earth shape model, common to all cases 
        body_settings.get("Earth").shape_settings = (
            environment_setup.shape.oblate_spherical_spice()
        )

        # create the Bodies objects with all the updated and complete settings 
        bodies = environment_setup.create_system_of_bodies(body_settings)

        return bodies, body_settings
    

