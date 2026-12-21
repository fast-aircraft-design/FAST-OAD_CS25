"""
Estimation of control surfaces center of gravity
"""
#  This file is part of FAST-OAD_CS25
#  Copyright (C) 2022 ONERA & ISAE-SUPAERO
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

import fastoad.api as oad
import numpy as np
import openmdao.api as om

from ..constants import SERVICE_FLIGHT_CONTROLS_CG


@oad.RegisterSubmodel(
    SERVICE_FLIGHT_CONTROLS_CG, "fastoad.submodel.weight.cg.wing.control_surfaces.legacy"
)
class ComputeControlSurfacesCG(om.ExplicitComponent):
    # TODO: Document equations. Cite sources
    """Control surfaces center of gravity estimation"""

    def setup(self):
        self.add_input("data:geometry:wing:dihedral", val=6.0 * np.pi / 180.0, units="rad")
        self.add_input("data:geometry:wing:MAC:at25percent:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:thickness_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:kink:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:thickness_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:thickness_ratio", val=np.nan, units="unitless")
        self.add_input("data:weight:airframe:wing:CG:z", val=np.nan, units="m")
        self.add_input("data:weight:airframe:wing:CG:thickness", val=np.nan, units="m")

        self.add_output("data:weight:airframe:flight_controls:CG:x", units="m")
        self.add_output("data:weight:airframe:flight_controls:CG:z", units="m")

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        # TODO: build generic functions to estimate the chord, leading edge,
        #  control CG is assumed located at trailing edge with respect to MAC span wise position
        y_values = np.squeeze(
            [
                inputs["data:geometry:wing:root:y"],
                inputs["data:geometry:wing:kink:y"],
                inputs["data:geometry:wing:tip:y"],
            ]
        )
        x_values = np.squeeze(
            [
                [0.0],
                inputs["data:geometry:wing:kink:leading_edge:x:local"],
                inputs["data:geometry:wing:tip:leading_edge:x:local"],
            ]
        )
        l_values = np.squeeze(
            [
                inputs["data:geometry:wing:root:chord"],
                inputs["data:geometry:wing:kink:chord"],
                inputs["data:geometry:wing:tip:chord"],
            ]
        )
        el_values = np.squeeze(
            [
                inputs["data:geometry:wing:root:thickness_ratio"],
                inputs["data:geometry:wing:kink:thickness_ratio"],
                inputs["data:geometry:wing:tip:thickness_ratio"],
            ]
        )
        sort_idx = np.argsort(y_values)
        y_sorted = y_values[sort_idx]
        x_sorted = x_values[sort_idx]
        l_sorted = l_values[sort_idx]
        el_sorted = el_values[sort_idx]

        x_leading_edge = np.interp(inputs["data:geometry:wing:MAC:y"], y_sorted, x_sorted)
        l_cg_control = np.interp(inputs["data:geometry:wing:MAC:y"], y_sorted, l_sorted)
        el_cg_control = np.interp(inputs["data:geometry:wing:MAC:y"], y_sorted, el_sorted)
        x_cg_control = x_leading_edge + l_cg_control
        z_cg_wing = inputs["data:weight:airframe:wing:CG:z"]
        thickness_cg_wing = inputs["data:weight:airframe:wing:CG:thickness"]
        y_cg_wing = 0.35 * inputs["data:geometry:wing:tip:y"]
        z_cg_control = (
            z_cg_wing
            + (inputs["data:geometry:wing:MAC:y"] - y_cg_wing)
            * np.sin(inputs["data:geometry:wing:dihedral"])
            + np.sign(inputs["data:geometry:wing:dihedral"])
            * (l_cg_control * el_cg_control - thickness_cg_wing)
            / 2.0
        )
        # By convention low wing have positive dihedral and high wing negative dihedral. Since for
        # low wing we need to add the wing thickness and for high to subtract it this works out
        # perfectly :)

        outputs["data:weight:airframe:flight_controls:CG:x"] = (
            inputs["data:geometry:wing:MAC:at25percent:x"]
            - 0.25 * inputs["data:geometry:wing:MAC:length"]
            - inputs["data:geometry:wing:MAC:leading_edge:x:local"]
            + x_cg_control
        )
        outputs["data:weight:airframe:flight_controls:CG:z"] = z_cg_control

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        y_values = np.squeeze(
            [
                inputs["data:geometry:wing:root:y"],
                inputs["data:geometry:wing:kink:y"],
                inputs["data:geometry:wing:tip:y"],
            ]
        )
        x_values = np.squeeze(
            [
                [0.0],
                inputs["data:geometry:wing:kink:leading_edge:x:local"],
                inputs["data:geometry:wing:tip:leading_edge:x:local"],
            ]
        )
        l_values = np.squeeze(
            [
                inputs["data:geometry:wing:root:chord"],
                inputs["data:geometry:wing:kink:chord"],
                inputs["data:geometry:wing:tip:chord"],
            ]
        )
        el_values = np.squeeze(
            [
                inputs["data:geometry:wing:root:thickness_ratio"],
                inputs["data:geometry:wing:kink:thickness_ratio"],
                inputs["data:geometry:wing:tip:thickness_ratio"],
            ]
        )
        y_mac = float(np.squeeze(inputs["data:geometry:wing:MAC:y"]))
        dihedral = float(np.squeeze(inputs["data:geometry:wing:dihedral"]))
        y4_wing = float(np.squeeze(inputs["data:geometry:wing:tip:y"]))

        x_output = "data:weight:airframe:flight_controls:CG:x"
        z_output = "data:weight:airframe:flight_controls:CG:z"

        y_mac_name = "data:geometry:wing:MAC:y"
        dihedral_name = "data:geometry:wing:dihedral"
        tip_y_name = "data:geometry:wing:tip:y"
        y_names = [
            "data:geometry:wing:root:y",
            "data:geometry:wing:kink:y",
            "data:geometry:wing:tip:y",
        ]
        x_names = [
            None,
            "data:geometry:wing:kink:leading_edge:x:local",
            "data:geometry:wing:tip:leading_edge:x:local",
        ]
        l_names = [
            "data:geometry:wing:root:chord",
            "data:geometry:wing:kink:chord",
            "data:geometry:wing:tip:chord",
        ]
        el_names = [
            "data:geometry:wing:root:thickness_ratio",
            "data:geometry:wing:kink:thickness_ratio",
            "data:geometry:wing:tip:thickness_ratio",
        ]

        sort_idx = np.argsort(y_values)
        y_sorted = y_values[sort_idx]
        x_sorted = x_values[sort_idx]
        l_sorted = l_values[sort_idx]
        el_sorted = el_values[sort_idx]

        l_cg = np.interp(y_mac, y_sorted, l_sorted)
        el_cg = np.interp(y_mac, y_sorted, el_sorted)
        y_cg_wing = 0.35 * y4_wing
        sin_dihedral = np.sin(dihedral)
        sign_dihedral = np.sign(dihedral)

        def interp_partials(f_sorted, f_names):
            """Partials of np.interp(y_mac, y_sorted, f_sorted)."""
            result = {y_mac_name: 0.0}
            if y_mac <= y_sorted[0] or y_mac >= y_sorted[-1]:
                # np.interp clamps outside the interpolation range
                position = 0 if y_mac <= y_sorted[0] else -1
                name = f_names[sort_idx[position]]
                if name is not None:
                    result[name] = 1.0
                return result
            index = int(np.searchsorted(y_sorted, y_mac, side="right") - 1)
            delta_y = y_sorted[index + 1] - y_sorted[index]
            weight = (y_mac - y_sorted[index]) / delta_y
            delta_f = f_sorted[index + 1] - f_sorted[index]
            result[y_mac_name] = delta_f / delta_y
            for position, coeff in ((index, 1.0 - weight), (index + 1, weight)):
                name = f_names[sort_idx[position]]
                if name is not None:
                    result[name] = result.get(name, 0.0) + coeff
            for position, coeff in (
                (index, delta_f * (weight - 1.0) / delta_y),
                (index + 1, -delta_f * weight / delta_y),
            ):
                name = y_names[sort_idx[position]]
                result[name] = result.get(name, 0.0) + coeff
            return result

        input_names = [
            dihedral_name,
            "data:geometry:wing:MAC:at25percent:x",
            "data:geometry:wing:MAC:leading_edge:x:local",
            "data:geometry:wing:MAC:length",
            y_mac_name,
            *y_names,
            *[name for name in x_names if name is not None],
            *l_names,
            *el_names,
            "data:weight:airframe:wing:CG:z",
            "data:weight:airframe:wing:CG:thickness",
        ]
        x_partials = dict.fromkeys(input_names, 0.0)
        z_partials = dict.fromkeys(input_names, 0.0)

        x_le_partials = interp_partials(x_sorted, x_names)
        l_partials = interp_partials(l_sorted, l_names)
        el_partials = interp_partials(el_sorted, el_names)

        for source in (x_le_partials, l_partials):
            for name, value in source.items():
                x_partials[name] += value
        x_partials["data:geometry:wing:MAC:at25percent:x"] = 1.0
        x_partials["data:geometry:wing:MAC:length"] = -0.25
        x_partials["data:geometry:wing:MAC:leading_edge:x:local"] = -1.0

        for name in set(l_partials) | set(el_partials):
            z_partials[name] = (
                sign_dihedral
                / 2.0
                * (el_cg * l_partials.get(name, 0.0) + l_cg * el_partials.get(name, 0.0))
            )
        z_partials[y_mac_name] += sin_dihedral
        z_partials[tip_y_name] -= 0.35 * sin_dihedral
        z_partials[dihedral_name] = (y_mac - y_cg_wing) * np.cos(dihedral)
        z_partials["data:weight:airframe:wing:CG:z"] = 1.0
        z_partials["data:weight:airframe:wing:CG:thickness"] = -sign_dihedral / 2.0

        for name, value in x_partials.items():
            partials[x_output, name] = value
        for name, value in z_partials.items():
            partials[z_output, name] = value
