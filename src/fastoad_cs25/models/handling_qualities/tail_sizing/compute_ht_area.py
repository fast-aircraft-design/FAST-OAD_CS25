"""
Estimation of horizontal tail area
"""
#  This file is part of FAST-OAD_CS25
#  Copyright (C) 2024 ONERA & ISAE-SUPAERO
#  FAST is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np
import openmdao.api as om
from scipy.constants import g
from stdatm import Atmosphere


class ComputeHTArea(om.ExplicitComponent):
    """
    Computes area of horizontal tail plane

    Area is computed to fulfill aircraft balance requirement at rotation speed
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:length", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:at25percent:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:area", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_input("data:geometry:has_T_tail", val=np.nan, units="unitless")
        self.add_input("data:geometry:vertical_tail:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:vertical_tail:tip:leading_edge:x", val=np.nan, units="m")
        self.add_input(
            "data:geometry:horizontal_tail:MAC:at25percent:x:local", val=np.nan, units="m"
        )
        self.add_input("data:weight:airframe:landing_gear:main:CG:x", val=np.nan, units="m")
        self.add_input("data:weight:airframe:landing_gear:front:CG:x", val=np.nan, units="m")
        self.add_input("data:weight:aircraft:MTOW", val=np.nan, units="kg")
        self.add_input("settings:weight:aircraft:CG:range", val=0.3, units="unitless")
        self.add_input(
            "settings:weight:airframe:landing_gear:front:weight_ratio", val=0.08, units="unitless"
        )
        self.add_input(
            "settings:geometry:horizontal_tail:position_ratio_on_fuselage",
            val=0.91,
            units="unitless",
            desc="(does not apply for T-tails) distance to aircraft nose of 25% MAC of "
            "horizontal tail divided by fuselage length",
        )
        self.add_input(
            "settings:geometry:horizontal_tail:position_ratio_on_VTP",
            val=0.15,
            units="unitless",
            desc="(applies only for T-tails) distance between HTP root leading"
            "edge and VTP tip leading edge divided by VTP tip chord",
        )

        self.add_input("tuning:geometry:horizontal_tail:area_factor", val=1.0, units="unitless")

        self.add_output(
            "data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25", units="m", ref=30.0
        )
        self.add_output("data:geometry:horizontal_tail:wetted_area", units="m**2", ref=100.0)
        self.add_output("data:geometry:horizontal_tail:area", units="m**2", ref=50.0)

    def setup_partials(self):
        distance_inputs = [
            "data:geometry:fuselage:length",
            "settings:geometry:horizontal_tail:position_ratio_on_fuselage",
            "data:geometry:wing:MAC:at25percent:x",
            "data:geometry:vertical_tail:tip:leading_edge:x",
            "settings:geometry:horizontal_tail:position_ratio_on_VTP",
            "data:geometry:vertical_tail:tip:chord",
            "data:geometry:horizontal_tail:MAC:at25percent:x:local",
        ]
        area_inputs = distance_inputs + [
            "data:weight:aircraft:MTOW",
            "settings:weight:aircraft:CG:range",
            "data:geometry:wing:MAC:length",
            "settings:weight:airframe:landing_gear:front:weight_ratio",
            "data:weight:airframe:landing_gear:main:CG:x",
            "data:weight:airframe:landing_gear:front:CG:x",
            "tuning:geometry:horizontal_tail:area_factor",
        ]
        self.declare_partials(
            "data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25",
            distance_inputs,
            method="exact",
        )
        self.declare_partials("data:geometry:horizontal_tail:area", area_inputs, method="exact")
        self.declare_partials(
            "data:geometry:horizontal_tail:wetted_area", area_inputs, method="exact"
        )

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        # Area of HTP is computed so its "lift" can counter the moment of weight
        # on front landing gear w.r.t. main landing gear when the CG is in its
        # most front position.

        tail_type = np.round(inputs["data:geometry:has_T_tail"])
        fuselage_length = inputs["data:geometry:fuselage:length"]
        x_wing_aero_center = inputs["data:geometry:wing:MAC:at25percent:x"]
        x_main_lg = inputs["data:weight:airframe:landing_gear:main:CG:x"]
        x_front_lg = inputs["data:weight:airframe:landing_gear:front:CG:x"]
        mtow = inputs["data:weight:aircraft:MTOW"]
        wing_area = inputs["data:geometry:wing:area"]
        wing_mac = inputs["data:geometry:wing:MAC:length"]
        cg_range = inputs["settings:weight:aircraft:CG:range"]
        front_lg_weight_ratio = inputs["settings:weight:airframe:landing_gear:front:weight_ratio"]
        htp_aero_center_ratio = inputs[
            "settings:geometry:horizontal_tail:position_ratio_on_fuselage"
        ]

        vtp_tip_chord = inputs["data:geometry:vertical_tail:tip:chord"]
        vt_le_x = inputs["data:geometry:vertical_tail:tip:leading_edge:x"]
        htp_le_position_ratio = inputs["settings:geometry:horizontal_tail:position_ratio_on_VTP"]
        htp_x0 = inputs["data:geometry:horizontal_tail:MAC:at25percent:x:local"]
        htp_area_factor = inputs["tuning:geometry:horizontal_tail:area_factor"]

        delta_lg = x_main_lg - x_front_lg
        atm = Atmosphere(0.0)
        rho = atm.density
        vspeed = atm.speed_of_sound * 0.2  # assume the corresponding Mach of VR is 0.2

        # Proportion of weight on front landing gear is equal to distance between
        # main landing gear and center of gravity, divided by distance between landing gears.

        # If CG is in the most front position, the distance between main landing gear
        # and center of gravity is:
        distance_cg_to_mlg = front_lg_weight_ratio * delta_lg + wing_mac * cg_range

        # So with this front CG, moment of (weight on front landing gear) w.r.t.
        # main landing gear is:
        m_front_lg = mtow * g * distance_cg_to_mlg

        # Moment coefficient
        pdyn = 0.5 * rho * vspeed**2
        cm_front_lg = m_front_lg / (pdyn * wing_area * wing_mac)

        # # CM of MTOW on main landing gear w.r.t 25% wing MAC
        # lever_arm = front_lg_weight_ratio * delta_lg  # lever arm wrt CoG
        # lever_arm += wing_mac * cg_range  # and now wrt 25% wing MAC
        # cm_wheel = mtow * g * lever_arm / (pdyn * wing_area * wing_mac)

        ht_volume_coeff = cm_front_lg
        if tail_type == 1:
            aero_centers_distance = (
                vt_le_x + htp_le_position_ratio * vtp_tip_chord + htp_x0 - x_wing_aero_center
            )
            wet_area_coeff = 2.0  # TODO: explore more thoroughly this coefficient
        elif tail_type == 0:
            aero_centers_distance = htp_aero_center_ratio * fuselage_length - x_wing_aero_center
            wet_area_coeff = 2.0  # TODO: explore more thoroughly this coefficient
        else:
            raise ValueError("Value of data:geometry:has_T_tail can only be 0 or 1")

        htp_area = ht_volume_coeff / aero_centers_distance * wing_area * wing_mac * htp_area_factor
        wet_area_htp = wet_area_coeff * htp_area

        outputs["data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25"] = (
            aero_centers_distance
        )
        outputs["data:geometry:horizontal_tail:wetted_area"] = wet_area_htp
        outputs["data:geometry:horizontal_tail:area"] = htp_area

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        tail_type = np.round(inputs["data:geometry:has_T_tail"])
        fuselage_length = inputs["data:geometry:fuselage:length"]
        x_wing_aero_center = inputs["data:geometry:wing:MAC:at25percent:x"]
        x_main_lg = inputs["data:weight:airframe:landing_gear:main:CG:x"]
        x_front_lg = inputs["data:weight:airframe:landing_gear:front:CG:x"]
        mtow = inputs["data:weight:aircraft:MTOW"]
        wing_mac = inputs["data:geometry:wing:MAC:length"]
        cg_range = inputs["settings:weight:aircraft:CG:range"]
        front_lg_weight_ratio = inputs["settings:weight:airframe:landing_gear:front:weight_ratio"]
        htp_aero_center_ratio = inputs[
            "settings:geometry:horizontal_tail:position_ratio_on_fuselage"
        ]
        vtp_tip_chord = inputs["data:geometry:vertical_tail:tip:chord"]
        vt_le_x = inputs["data:geometry:vertical_tail:tip:leading_edge:x"]
        htp_le_position_ratio = inputs["settings:geometry:horizontal_tail:position_ratio_on_VTP"]
        htp_x0 = inputs["data:geometry:horizontal_tail:MAC:at25percent:x:local"]
        htp_area_factor = inputs["tuning:geometry:horizontal_tail:area_factor"]

        distance_name = "data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25"
        area_name = "data:geometry:horizontal_tail:area"
        wet_area_name = "data:geometry:horizontal_tail:wetted_area"

        if tail_type == 1:
            aero_centers_distance = (
                vt_le_x + htp_le_position_ratio * vtp_tip_chord + htp_x0 - x_wing_aero_center
            )
            distance_partials = {
                "data:geometry:fuselage:length": 0.0,
                "settings:geometry:horizontal_tail:position_ratio_on_fuselage": 0.0,
                "data:geometry:wing:MAC:at25percent:x": -1.0,
                "data:geometry:vertical_tail:tip:leading_edge:x": 1.0,
                "settings:geometry:horizontal_tail:position_ratio_on_VTP": vtp_tip_chord,
                "data:geometry:vertical_tail:tip:chord": htp_le_position_ratio,
                "data:geometry:horizontal_tail:MAC:at25percent:x:local": 1.0,
            }
        elif tail_type == 0:
            aero_centers_distance = htp_aero_center_ratio * fuselage_length - x_wing_aero_center
            distance_partials = {
                "data:geometry:fuselage:length": htp_aero_center_ratio,
                "settings:geometry:horizontal_tail:position_ratio_on_fuselage": fuselage_length,
                "data:geometry:wing:MAC:at25percent:x": -1.0,
                "data:geometry:vertical_tail:tip:leading_edge:x": 0.0,
                "settings:geometry:horizontal_tail:position_ratio_on_VTP": 0.0,
                "data:geometry:vertical_tail:tip:chord": 0.0,
                "data:geometry:horizontal_tail:MAC:at25percent:x:local": 0.0,
            }
        else:
            raise ValueError("Value of data:geometry:has_T_tail can only be 0 or 1")

        atm = Atmosphere(0.0)
        pdyn = 0.5 * atm.density * (0.2 * atm.speed_of_sound) ** 2

        delta_lg = x_main_lg - x_front_lg
        distance_cg_to_mlg = front_lg_weight_ratio * delta_lg + wing_mac * cg_range

        # wing_area and wing_mac cancel out between the moment coefficient and the area
        # formula, so htp_area only depends on distance_cg_to_mlg / aero_centers_distance.
        area_per_distance = mtow * g * htp_area_factor / (pdyn * aero_centers_distance)
        htp_area = area_per_distance * distance_cg_to_mlg
        d_area_d_aero_centers_distance = -htp_area / aero_centers_distance

        area_partials = {
            "data:weight:aircraft:MTOW": area_per_distance * distance_cg_to_mlg / mtow,
            "settings:weight:aircraft:CG:range": area_per_distance * wing_mac,
            "data:geometry:wing:MAC:length": area_per_distance * cg_range,
            "settings:weight:airframe:landing_gear:front:weight_ratio": area_per_distance
            * delta_lg,
            "data:weight:airframe:landing_gear:main:CG:x": area_per_distance
            * front_lg_weight_ratio,
            "data:weight:airframe:landing_gear:front:CG:x": -area_per_distance
            * front_lg_weight_ratio,
            "tuning:geometry:horizontal_tail:area_factor": htp_area / htp_area_factor,
        }
        for wrt, value in distance_partials.items():
            partials[distance_name, wrt] = value
            area_partials[wrt] = d_area_d_aero_centers_distance * value

        for wrt, value in area_partials.items():
            partials[area_name, wrt] = value
            partials[wet_area_name, wrt] = 2.0 * value
