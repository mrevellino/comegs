from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.constants import GRAVITATIONAL_CONSTANT

# import Horizons interface 
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.astro import element_conversion

# other useful modules
import numpy as np
import pandas as pd 
from pathlib import Path
from astropy.time import Time
from astropy import units as u
from astroquery.jplhorizons import HorizonsClass
from astropy.table import vstack
import json
import requests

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

    def _horizons_state_history(self, horizons_id, step_min, start_horizons, end_horizons,
                                origin, max_rows, refplane):
        """Query JPL Horizons in chunks of at most max_rows epochs and return
        {epoch [s since J2000, TDB]: state [m, m/s]}, ready for ephemeris.tabulated."""
        t_start = Time(start_horizons)
        t_end = Time(end_horizons)
        step = step_min * u.min
        n_total = int(np.floor((t_end - t_start).to_value(u.min) / step_min)) + 1

        fmt = "%Y-%m-%d %H:%M"
        chunks = []
        for first in range(0, n_total, max_rows):
            last = min(first + max_rows, n_total) - 1   # index of last epoch in this chunk
            t0 = t_start + first * step
            t1 = t_start + last * step
            query = HorizonsClass(
                id=horizons_id,
                location=f"@{origin}",
                epochs={
                    "start": t0.strftime(fmt),
                    "stop": t1.strftime(fmt),
                    "step": f"{step_min}m",
                },
            )
            chunks.append(query.vectors(refplane=refplane))
        ephemerides = vstack(chunks)

        position_m = np.column_stack([
            (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m)
            for axis in ("x", "y", "z")
        ])
        velocity_m_s = np.column_stack([
            (ephemerides[axis].value * ephemerides[axis].unit).to_value(u.m / u.s)
            for axis in ("vx", "vy", "vz")
        ])
        states = np.column_stack((position_m, velocity_m_s))

        # epochs in seconds since J2000
        j2000_tdb = Time("2000-01-01T12:00:00", scale="tdb")
        times_tdb = Time(ephemerides["datetime_jd"].value, format="jd", scale="tdb")
        epoch_seconds = (times_tdb - j2000_tdb).to_value(u.s)

        return {float(epoch): state for epoch, state in zip(epoch_seconds, states)}

    def system_of_bodies(self, horizons_step_extra=None, horizons_step_target=None):

        cfg = self.config["system_of_bodies"]

        # global frame: taken from the system_of_bodies block, or from a top-level "frame" entry
        frame = cfg.get("frame", self.config.get("frame"))
        global_frame_origin = frame["global_frame_origin"]
        global_frame_orientation = frame["global_frame_orientation"]

        # Horizons query settings (all optional). Steps are in minutes; the function
        # arguments are used if the config does not specify them
        horizons_cfg = cfg.get("horizons", {})
        padding_s = float(horizons_cfg.get("padding_days", 120)) * 86400
        max_rows = int(horizons_cfg.get("max_rows", 50_000))   # stay below the Horizons row limit
        refplane = horizons_cfg.get("refplane", "earth")
        step_extra = horizons_cfg.get("step_extra", horizons_step_extra)
        step_target = horizons_cfg.get("step_target", horizons_step_target)
        if step_target is None:
            raise ValueError("Horizons step for the target not set (config 'horizons: step_target' or function argument)")

        # standard body settings
        body_settings = environment_setup.get_default_body_settings(
            cfg["bodies"], global_frame_origin, global_frame_orientation
        )

        # bodies for which the barycenter replaces the body's own mass and location (optional)
        for el in cfg.get("bodies_barycenter", []):
            barycenter_name = f"{el} Barycenter"
            settings = body_settings.get(el)
            settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
                global_frame_origin, global_frame_orientation, barycenter_name
            )
            settings.gravity_field_settings = environment_setup.gravity_field.central_spice(barycenter_name)

        # start / end epochs as strings for Horizons, padded on both sides
        j2000_tdb = Time("2000-01-01T12:00:00", scale="tdb")
        start_horizons = (j2000_tdb + np.asarray(self.start - padding_s) * u.s).strftime("%Y-%m-%d %H:%M:%S")
        end_horizons = (j2000_tdb + np.asarray(self.end + padding_s) * u.s).tdb.strftime("%Y-%m-%d %H:%M:%S")

        # additional bodies not in the standard spice kernels: {horizons id: mass in kg} (optional)
        extra_bodies = cfg.get("extra_bodies", {})
        asteroids_cfg = cfg.get("asteroids")
        if (extra_bodies or asteroids_cfg) and step_extra is None:
            raise ValueError("Horizons step for extra bodies/asteroids not set (config 'horizons: step_extra' or function argument)")

        for code, mass in extra_bodies.items():
            body_settings.add_empty_settings(str(code))
            state_history = self._horizons_state_history(
                f"{code};", step_extra, start_horizons, end_horizons,
                global_frame_origin, max_rows, refplane,
            )
            body_settings.get(str(code)).ephemeris_settings = environment_setup.ephemeris.tabulated(
                state_history, global_frame_origin, global_frame_orientation
            )
            body_settings.get(str(code)).gravity_field_settings = environment_setup.gravity_field.central(
                float(mass) * GRAVITATIONAL_CONSTANT
            )

        # massive asteroids from the small body database (optional): GM above the minimum mass
        self.asteroids = []
        if asteroids_cfg:
            min_gm_km3_s2 = float(asteroids_cfg["min_mass"]) * GRAVITATIONAL_CONSTANT / 1e9   # kg -> km^3/s^2
            params = {
                "sb-kind": "a",   # asteroids only
                "sb-cdata": json.dumps({"AND": [f"GM|GT|{min_gm_km3_s2}"]}),
                "fields": "pdes,full_name,GM",
                "full-prec": "true",
            }
            response = requests.get(
                "https://ssd-api.jpl.nasa.gov/sbdb_query.api",
                params=params,
                timeout=float(asteroids_cfg.get("timeout", 60)),
            )
            response.raise_for_status()
            result = response.json()
            simda = pd.DataFrame(result["data"], columns=result["fields"])

            # never use the target as its own perturber, plus any user-specified exclusions
            exclude = {str(x) for x in asteroids_cfg.get("exclude", [])}
            exclude.add(str(self.horizons_code).rstrip(";"))
            simda = simda[~simda["pdes"].astype(str).isin(exclude)]

            self.asteroids = simda["pdes"].astype(str).to_list()
            for code, gm_km3_s2 in zip(self.asteroids, simda["GM"].astype(float).to_list()):
                body_settings.add_empty_settings(code)
                state_history = self._horizons_state_history(
                    f"{code};", step_extra, start_horizons, end_horizons,
                    global_frame_origin, max_rows, refplane,
                )
                body_settings.get(code).ephemeris_settings = environment_setup.ephemeris.tabulated(
                    state_history, global_frame_origin, global_frame_orientation
                )
                # SBDB GM is km^3/s^2; Tudat uses m^3/s^2
                body_settings.get(code).gravity_field_settings = environment_setup.gravity_field.central(gm_km3_s2 * 1e9)

        # the target and its ephemeris
        body_settings.add_empty_settings(str(self.target))
        state_history = self._horizons_state_history(
            self.horizons_code, step_target, start_horizons, end_horizons,
            global_frame_origin, max_rows, refplane,
        )
        body_settings.get(str(self.target)).ephemeris_settings = environment_setup.ephemeris.tabulated(
            state_history, global_frame_origin, global_frame_orientation
        )

        # optional precise Earth model (e.g. for radar residuals)
        earth_model = cfg.get("earth_model")
        if earth_model:
            earth_settings = body_settings.get("Earth")

            gm_scaling = earth_model.get("gm_scaling")
            if gm_scaling:
                l_b, l_g = float(gm_scaling["L_B"]), float(gm_scaling["L_G"])
                earth_settings.gravity_field_settings.gravitational_parameter *= (1.0 - l_b) / (1.0 - l_g)

            shape = earth_model.get("shape")
            if shape:
                earth_settings.shape_settings = environment_setup.shape.oblate_spherical(
                    float(shape["equatorial_radius"]),
                    1.0 / float(shape["inverse_flattening"]),
                )

            rotation = earth_model.get("rotation_model")
            if rotation:
                iau_convention = getattr(
                    environment_setup.rotation_model.IAUConventions, rotation["iau_convention"]
                )
                earth_settings.rotation_model_settings = environment_setup.rotation_model.gcrs_to_itrs(
                    iau_convention, rotation.get("base_frame", global_frame_orientation)
                )

            gravity_frame = earth_model.get("gravity_field_frame")
            if gravity_frame:
                earth_settings.gravity_field_settings.associated_reference_frame = gravity_frame

        # generic per-body modifications (optional), applied last so they override everything above;
        # rotation_model / radiation_pressure_settings are python expressions evaluated with eval
        for setting_type, entries in cfg.get("body_settings", {}).items():
            for body, setting in entries.items():
                body_setting = body_settings.get(body)
                if setting_type == "rotation_model":
                    body_setting.rotation_model_settings = eval(setting)
                elif setting_type == "radiation_pressure_settings":
                    body_setting.radiation_pressure_target_settings = eval(setting)
                elif setting_type == "gravitational_parameter":
                    # replaces the gravity field with a point mass of the given GM [m^3/s^2]
                    body_setting.gravity_field_settings = environment_setup.gravity_field.central(float(setting))
                else:
                    raise ValueError(f"Unknown body_settings entry: '{setting_type}'")

        # create the Bodies objects with all the updated and complete settings
        bodies = environment_setup.create_system_of_bodies(body_settings)

        # ground stations on Earth (optional), added once the bodies exist
        station_cfg = cfg.get("ground_stations")
        if station_cfg:
            station_groups = {
                "optical_telescopes": environment_setup.ground_station.optical_telescope_stations,
                "radio_telescopes": environment_setup.ground_station.radio_telescope_stations,
                "dsn": environment_setup.ground_station.dsn_stations,
                "evn": environment_setup.ground_station.evn_stations,
            }
            for key, factory in station_groups.items():
                if station_cfg.get(key, False): # the setting defaults to False (and the ground stations are therefore not created) if the key is missing 
                    for station in factory():
                        environment_setup.add_ground_station(bodies.get("Earth"), station)

            for name, st in station_cfg.get("custom", {}).items():
                station = environment_setup.ground_station.basic_station(
                    name,
                    [float(st["altitude"]), np.deg2rad(float(st["latitude"])), np.deg2rad(float(st["longitude"]))],
                    element_conversion.geodetic_position_type,
                )
                environment_setup.add_ground_station(bodies.get("Earth"), station)

        return bodies, body_settings

    def acceleration_model(self, nongrav_acc=None):

        cfg = self.config["acceleration_model"]
        system_of_bodies_cfg = self.config.get("system_of_bodies", {})

        # names usable inside the strings of the yaml file
        namespace = {"self": self, "nongrav_acc": nongrav_acc}

        def build(entries, body):
            """Turn a list of strings from the yaml file into acceleration settings."""
            settings = []
            for entry in entries:
                try:
                    settings.append(eval(entry, globals(), namespace))
                except Exception as err:
                    raise ValueError(
                        f"Could not build acceleration '{entry}' for '{body}': {err}"
                    ) from err
            return settings

        # accelerations applied to every body of the environment without an explicit entry
        default = cfg.get("default", [])
        # explicit per-body accelerations: if available they replace the default for that body, 
        # otherwise that body will have just the default acceleration specified before 
        explicit = {str(body): entries for body, entries in cfg.get("accelerations", {}).items()}
        # bodies to leave out completely - for these bodies no default accelerations are applied
        exclude = {str(body) for body in cfg.get("exclude", [])}

        # all the bodies created in system_of_bodies: spice bodies, extra bodies and asteroids
        # (self.asteroids is filled by system_of_bodies(), which must be called first)
        environment_bodies = (
            [str(body) for body in system_of_bodies_cfg.get("bodies", [])]
            + [str(code) for code in system_of_bodies_cfg.get("extra_bodies", {})]
            + [str(code) for code in (self.asteroids or [])]
        )

        accelerations = {}
        for body in environment_bodies:
            if body in exclude or body == str(self.target):
                continue
            accelerations[body] = build(explicit.get(body, default), body)

        # explicit entries for bodies not covered above (e.g. a body created elsewhere)
        for body, entries in explicit.items():
            if body not in accelerations and body not in exclude:
                accelerations[body] = build(entries, body)

        # drop the bodies left with no acceleration
        accelerations = {body: settings for body, settings in accelerations.items() if settings}

        return {str(self.target): accelerations}


    
