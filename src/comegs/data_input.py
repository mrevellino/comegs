# Tudat imports for propagation and estimation
from tudatpy.dynamics import environment_setup
from tudatpy.estimation import observations
from tudatpy.estimation import observable_models_setup
from tudatpy.constants import GRAVITATIONAL_CONSTANT
from tudatpy.data.horizons import HorizonsQuery

# other useful modules
import numpy as np
from astropy.time import Time
from astropy.coordinates import (
    CartesianDifferential, CartesianRepresentation, FK5, ICRS
)
import pandas as pd 
from astropy.coordinates import SkyCoord
import astropy.units as u 

class Observations:
    def __init__(self, target, epoch_start, epoch_end,bodies):
        self.target = str(target)
        self.epoch_start = epoch_start
        self.epoch_end = epoch_end 
        self.bodies = bodies


    def station_definition(self, observatories_table):
        r_earth = self.bodies.get('Earth').shape_model.average_radius

        observatories_table = (
            observatories_table.assign(X=lambda x: x.cos * r_earth * np.cos(np.radians(x.Longitude)))
            .assign(Y=lambda x: x.cos * r_earth * np.sin(np.radians(x.Longitude)))
            .assign(Z=lambda x: x.sin * r_earth)
        )
    
        return observatories_table

    def load_obs_spacecraft(self, body_settings, file_name, observatories_table, satellite_codes, apply_weights: bool):

        df = pd.read_csv(f"{file_name}", sep="|")
        df.columns = df.columns.str.strip()

        observation_set_list = []
        obs_dict = {}

        # save the utc epochs 
        epochs_utc = Time(
            df["obsTime"].astype(str).str.rstrip("Z").tolist(),
            format="isot",
            scale="utc",
        )

        # create smaller dataframes for each station 
        df['stn'] = df['stn'].astype(str).str.strip()
        groups = {stn: group for stn, group in df.groupby('stn')}

        # loop over the stations dataframe 
        observation_settings_list = []
        for observatory, group in groups.items(): 
            # distinguish between ground and space observatories 
            # add ephemeris for each of the considered satellites and update the system of bodies 
            if observatory in satellite_codes: 
                state_history = {}
                print('satellite', observatory)
                for idx, row in group.iterrows():
                    if row['sys'] == 'ICRF_AU':
                        x = (float(row["pos1"]) * u.au).to(u.m).value
                        y = (float(row["pos2"]) * u.au).to(u.m).value
                        z = (float(row["pos3"]) * u.au).to(u.m).value
                        vx = (float(row["vel1"]) * u.au/u.day).to(u.m/u.s).value
                        vy = (float(row["vel2"]) * u.au/u.day).to(u.m/u.s).value
                        vz = (float(row["vel3"]) * u.au/u.day).to(u.m/u.s).value
                        state = [x, y, z, vx, vy, vz]
                        # the spacecraft state is given in ICRF; convert it to J2000
                        #state_icrf = CartesianRepresentation(x,y,z, differentials=CartesianDifferential (vx, vy, vz))
                        #state_j2000 = ICRS(state_icrf).transform_to(FK5(equinox=Time("J2000")))
                        #state = [
                        #    *state_j2000.cartesian.xyz.to_value(u.m),
                        #    *state_j2000.velocity.d_xyz.to_value(u.m/u.s),
                        #]
                    elif row['sys'] == 'ICRF_KM':
                        x = (float(row["pos1"]) * u.km).to(u.m).value
                        y = (float(row["pos2"]) * u.km).to(u.m).value
                        z = (float(row["pos3"]) * u.km).to(u.m).value
                        vx = (float(row["vel1"]) * u.km/u.s).to(u.m/u.s).value
                        vy = (float(row["vel2"]) * u.km/u.s).to(u.m/u.s).value
                        vz = (float(row["vel3"]) * u.km/u.s).to(u.m/u.s).value
                        state = [x, y, z, vx, vy, vz]

                    if "obsTime" in group.columns:
                        obs_time = str(row["obsTime"]).strip().rstrip("Z")
                        # Transform time in seconds after J2000 TDB
                        j2000 = Time("2000-01-01T12:00:00", scale="tdb")
                        t_utc = Time(obs_time, scale="utc")
                        t_tdb = t_utc.tdb
                        time_tdb = (t_tdb - j2000).to("s").value
                    else:
                        raise ValueError("There is no time reported for this observation")

                    state_history[time_tdb] = state
                
                # define the satellite ephemeris 
                frame_origin = "Earth"
                frame_orientation = "J2000"

                # if we have less than 6 points for the spacecraft position then ephemeris cannot be built in tudat; 
                # extract extra points from JPL Horizons
                if len(state_history.keys()) < 6: 
                    # relate the satellite obs code to their identification in JPL Horizons 
                    satellite_dict = {'250' :'-48', '339': '-143', '338':'-255', '332':'-28', '274':'-170'}
                    for i in range(7-len(state_history.keys())):
                        query_time = float(time_tdb) + i*10000
                        # retrieve the state directly wrt Horizons 
                        query_states = HorizonsQuery(
                                    query_id= satellite_dict[observatory],
                                    location="500@399", # positions as seen from Earth
                                    epoch_list = [query_time],
                                    extended_query=True,
                                    )
                        state_history[query_time] = np.array(query_states.cartesian(frame_orientation='J2000'))[0, 1:]

                # Create the tabulated ephemeris settings and add them to the body observatory
                body_settings.add_empty_settings(str(observatory))
                body_settings.get(str(observatory)).ephemeris_settings = environment_setup.ephemeris.tabulated(state_history,
                    frame_origin,
                    frame_orientation)

        self.bodies = environment_setup.create_system_of_bodies(body_settings)

        for observatory, group in groups.items(): 
            if "obsTime" in group.columns:
                obs_times = group["obsTime"].astype(str).str.strip().str.rstrip("Z").tolist()
                # transform time in seconds after J2000 TDB 
                j2000 = Time("2000-01-01T12:00:00", scale="tdb")
                t_utc = Time(obs_times, scale="utc")
                t_tdb = t_utc.tdb
                # Compute seconds after J2000 TDB
                times_tdb = (t_tdb - j2000).to("s").value
            else:
                raise ValueError("There is no time reported for this observation")

            angles_ICRF = [np.array([ra, dec]) for ra, dec in zip(group["ra"], group["dec"])]
            # format the angles 
            angles = []
            for el in angles_ICRF:
                ra = el[0]
                dec = el[1]
                coord = SkyCoord(ra = ra, dec = dec, frame = 'icrs', unit='deg')#.transform_to('fk5')
                #angles.append(np.array([coord.ra.radian, coord.dec.radian]))
                angles.append(np.mod(np.array([coord.ra.radian, coord.dec.radian]) + np.pi, 2 * np.pi) - np.pi)

            # read the residuals to build the weights table - put them in radians
            rms_RA = (group["rmsRA"].values * u.arcsec)/(np.cos(np.deg2rad(group["dec"].values)))  # weights are given in RAcos(Dec); we work in RA and Dec thus the weghts are all divided by cos(Dec)
            rms_RA_rad = rms_RA.to(u.rad)
            RA_weights = 1 / (rms_RA_rad.value ** 2)
            
            rms_Dec = (group["rmsDec"].values * u.arcsec)
            rms_Dec_rad = rms_Dec.to(u.rad)
            Dec_weights = 1 / (rms_Dec_rad.value ** 2)
            
            weights = [val for pair in zip(RA_weights, Dec_weights) for val in pair]
            errors = [val for pair in zip(rms_RA_rad.value, rms_Dec_rad.value) for val in pair]
        
            # if not already present, add observatory as ground station on earth 
            # exclude space observatories from this 
            if observatory not in self.bodies.get_body("Earth").ground_station_list and observatory not in satellite_codes:
                station_coord = self.station_definition(observatories_table)
                row = station_coord.loc[observatories_table['Code'] == observatory].iloc[0]
                X = float(row['X'])
                Y = float(row['Y'])
                Z = float(row['Z'])

                ground_station_settings = environment_setup.ground_station.basic_station(
                station_name=observatory,
                station_nominal_position=[X,Y,Z,])

                environment_setup.add_ground_station(
                    self.bodies.get_body('Earth'), ground_station_settings
                )
            else:
                print("The observatory location is already defined")

            # add ground based observations
            if observatory not in satellite_codes: 
                link_ends = dict()
                link_ends[observable_models_setup.links.transmitter] = observable_models_setup.links.body_origin_link_end_id(str(self.target))
                link_ends[observable_models_setup.links.receiver] = observable_models_setup.links.body_reference_point_link_end_id("Earth", observatory)
                link_definition = observable_models_setup.links.LinkDefinition(link_ends)
                observation_settings_list.append(observable_models_setup.model_settings.angular_position(link_definition, [observable_models_setup.light_time_corrections.first_order_relativistic_light_time_correction(['Sun'])]))

            elif observatory in satellite_codes:
                link_ends = dict()
                link_ends[observable_models_setup.links.transmitter] = observable_models_setup.links.body_origin_link_end_id(str(self.target))
                link_ends[observable_models_setup.links.receiver] = observable_models_setup.links.body_origin_link_end_id(str(observatory))
                link_definition = observable_models_setup.links.LinkDefinition(link_ends)
                observation_settings_list.append(observable_models_setup.model_settings.angular_position(link_definition, [observable_models_setup.light_time_corrections.first_order_relativistic_light_time_correction(['Sun'])]))

            else:
                ValueError("This observatory might be a satellite that has not been inserted in the satellite list")
                
            # create an observation set for each observatory
            single_observation_set = observations.create_single_observation_set(
                observable_models_setup.model_settings.angular_position_type,
                link_ends,
                angles,
                times_tdb,
                observable_models_setup.links.receiver
                )
            
            if apply_weights: 
                single_observation_set.set_tabulated_weights(weights)
            
            observation_set_list.append(single_observation_set)

            if observatory not in obs_dict:
                obs_dict[str(observatory)] = []

            obs_dict[str(observatory)] = [[time.to_float() for time in single_observation_set.observation_times], np.array(single_observation_set.list_of_observations), errors, weights]

        bodies = self.bodies
        observation_collection = observations.ObservationCollection(observation_set_list)
        return bodies, body_settings, observation_settings_list, observation_collection, obs_dict, epochs_utc

    def observations_from_state(self,states:np.ndarray):
        link_ends = dict()
        link_ends[observable_models_setup.links.observed_body] = observable_models_setup.links.body_origin_link_end_id(str(self.target))
        link_definition = observable_models_setup.links.LinkDefinition(link_ends)
        observation_settings_list = [observable_models_setup.model_settings.cartesian_position(link_definition)]
        
        observations_values = states[:,1:4]
        observation_times = states[:,0]
        single_obs_set = observations.create_single_observation_set(
            observable_models_setup.model_settings.position_observable_type,
            link_ends, 
            observations_values,
            observation_times, 
            observable_models_setup.links.observed_body,            
        )

        obs_to_plot = single_obs_set.concatenated_observations

        observation_collection = observations.ObservationCollection([single_obs_set])

        return observation_settings_list, observation_collection, obs_to_plot