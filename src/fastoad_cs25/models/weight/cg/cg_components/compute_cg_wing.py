"""
Estimation of wing center of gravity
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

from ..constants import SERVICE_WING_CG


@oad.RegisterSubmodel(SERVICE_WING_CG, "fastoad.submodel.weight.cg.wing.legacy")
class ComputeWingCG(om.ExplicitComponent):
    # TODO: Document equations. Cite sources
    """Wing center of gravity estimation"""

    def setup(self):
        self.add_input("data:geometry:wing:kink:span_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:spar_ratio:front:root", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:spar_ratio:front:kink", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:spar_ratio:front:tip", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:spar_ratio:rear:root", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:spar_ratio:rear:kink", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:spar_ratio:rear:tip", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("data:geometry:wing:dihedral", val=6.0 * np.pi / 180.0, units="rad")
        self.add_input("data:geometry:wing:MAC:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:thickness_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:kink:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:thickness_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:tip:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:thickness_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:MAC:at25percent:x", val=np.nan, units="m")

        self.add_output("data:weight:airframe:wing:CG:x", units="m")
        self.add_output("data:weight:airframe:wing:CG:z", units="m")
        self.add_output("data:weight:airframe:wing:CG:thickness", units="m")

    def setup_partials(self):
        self.declare_partials("data:weight:airframe:wing:CG:x", "*", method="exact")
        self.declare_partials("data:weight:airframe:wing:CG:z", "*", method="exact")
        self.declare_partials("data:weight:airframe:wing:CG:thickness", "*", method="exact")

    def compute(self, inputs, outputs):
        wing_break = inputs["data:geometry:wing:kink:span_ratio"]
        front_spar_ratio_root = inputs["data:geometry:wing:spar_ratio:front:root"]
        front_spar_ratio_middle = inputs["data:geometry:wing:spar_ratio:front:kink"]
        front_spar_ratio_tip = inputs["data:geometry:wing:spar_ratio:front:tip"]
        rear_spar_ratio_root = inputs["data:geometry:wing:spar_ratio:rear:root"]
        rear_spar_ratio_middle = inputs["data:geometry:wing:spar_ratio:rear:kink"]
        rear_spar_ratio_tip = inputs["data:geometry:wing:spar_ratio:rear:tip"]
        span = inputs["data:geometry:wing:span"]
        dihedral = inputs["data:geometry:wing:dihedral"]
        x0_wing = inputs["data:geometry:wing:MAC:leading_edge:x:local"]
        l2_wing = inputs["data:geometry:wing:root:chord"]
        l3_wing = inputs["data:geometry:wing:kink:chord"]
        l4_wing = inputs["data:geometry:wing:tip:chord"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        root_thickness_ratio = inputs["data:geometry:wing:root:thickness_ratio"]
        x3_wing = inputs["data:geometry:wing:kink:leading_edge:x:local"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        kink_thickness_ratio = inputs["data:geometry:wing:kink:thickness_ratio"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        x4_wing = inputs["data:geometry:wing:tip:leading_edge:x:local"]
        tip_thickness_ratio = inputs["data:geometry:wing:tip:thickness_ratio"]
        fa_length = inputs["data:geometry:wing:MAC:at25percent:x"]

        # TODO: make this constant an option
        if wing_break >= 0.35:
            y_cg = span / 2 * 0.35
            l_cg = (y3_wing - y_cg) / (y3_wing - y2_wing) * (l2_wing - l3_wing) + l3_wing
            el_cg = (y3_wing - y_cg) / (y3_wing - y2_wing) * (
                root_thickness_ratio - kink_thickness_ratio
            ) + kink_thickness_ratio
            front_spar_cg = (y3_wing - y_cg) / (y3_wing - y2_wing) * (
                l2_wing * front_spar_ratio_root - l3_wing * front_spar_ratio_middle
            ) + l3_wing * front_spar_ratio_middle
            rear_spar_cg = (y3_wing - y_cg) / (y3_wing - y2_wing) * (
                l2_wing * rear_spar_ratio_root - l3_wing * rear_spar_ratio_middle
            ) + l3_wing * rear_spar_ratio_middle
            x_cg = (
                (y_cg - y2_wing) / (y3_wing - y2_wing) * x3_wing
                + front_spar_cg
                + (l_cg - front_spar_cg - rear_spar_cg) * 0.7
            )
            z_cg = y_cg * np.sin(dihedral) + el_cg * l_cg / 2.0

        else:
            y_cg = span / 2 * 0.35
            l_cg = (y4_wing - y_cg) / (y4_wing - y3_wing) * (l3_wing - l4_wing) + l4_wing
            el_cg = (y4_wing - y_cg) / (y4_wing - y3_wing) * (
                kink_thickness_ratio - tip_thickness_ratio
            ) + tip_thickness_ratio
            front_spar_cg = (y4_wing - y_cg) / (y4_wing - y3_wing) * (
                l3_wing * front_spar_ratio_middle - l4_wing * front_spar_ratio_tip
            ) + l4_wing * front_spar_ratio_tip
            rear_spar_cg = (y4_wing - y_cg) / (y4_wing - y3_wing) * (
                l3_wing * rear_spar_ratio_middle - l4_wing * rear_spar_ratio_tip
            ) + l4_wing * rear_spar_ratio_tip

            x_cg = (
                (y_cg - y3_wing) / (y4_wing - y3_wing) * x4_wing
                + front_spar_cg
                + (l_cg - front_spar_cg - rear_spar_cg) * 0.7
            )
            z_cg = y_cg * np.sin(dihedral) + el_cg * l_cg / 2.0
        x_cg_absolute = fa_length - 0.25 * x0_wing + (x_cg - x0_wing)

        outputs["data:weight:airframe:wing:CG:x"] = x_cg_absolute
        # This assumes a datum for z CG at the bottom of the fuselage
        outputs["data:weight:airframe:wing:CG:z"] = z_cg
        outputs["data:weight:airframe:wing:CG:thickness"] = el_cg * l_cg

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        wing_break = inputs["data:geometry:wing:kink:span_ratio"]
        front_spar_ratio_root = inputs["data:geometry:wing:spar_ratio:front:root"]
        front_spar_ratio_kink = inputs["data:geometry:wing:spar_ratio:front:kink"]
        front_spar_ratio_tip = inputs["data:geometry:wing:spar_ratio:front:tip"]
        rear_spar_ratio_root = inputs["data:geometry:wing:spar_ratio:rear:root"]
        rear_spar_ratio_kink = inputs["data:geometry:wing:spar_ratio:rear:kink"]
        rear_spar_ratio_tip = inputs["data:geometry:wing:spar_ratio:rear:tip"]
        span = inputs["data:geometry:wing:span"]
        dihedral = inputs["data:geometry:wing:dihedral"]
        l2_wing = inputs["data:geometry:wing:root:chord"]
        l3_wing = inputs["data:geometry:wing:kink:chord"]
        l4_wing = inputs["data:geometry:wing:tip:chord"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        root_thickness_ratio = inputs["data:geometry:wing:root:thickness_ratio"]
        x3_wing = inputs["data:geometry:wing:kink:leading_edge:x:local"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        kink_thickness_ratio = inputs["data:geometry:wing:kink:thickness_ratio"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        x4_wing = inputs["data:geometry:wing:tip:leading_edge:x:local"]
        tip_thickness_ratio = inputs["data:geometry:wing:tip:thickness_ratio"]

        x_output = "data:weight:airframe:wing:CG:x"
        z_output = "data:weight:airframe:wing:CG:z"
        thickness_output = "data:weight:airframe:wing:CG:thickness"

        input_names = {
            "wing_break": "data:geometry:wing:kink:span_ratio",
            "span": "data:geometry:wing:span",
            "dihedral": "data:geometry:wing:dihedral",
            "x0": "data:geometry:wing:MAC:leading_edge:x:local",
            "fa": "data:geometry:wing:MAC:at25percent:x",
            "y2": "data:geometry:wing:root:y",
            "y3": "data:geometry:wing:kink:y",
            "y4": "data:geometry:wing:tip:y",
            "l2": "data:geometry:wing:root:chord",
            "l3": "data:geometry:wing:kink:chord",
            "l4": "data:geometry:wing:tip:chord",
            "el2": "data:geometry:wing:root:thickness_ratio",
            "el3": "data:geometry:wing:kink:thickness_ratio",
            "el4": "data:geometry:wing:tip:thickness_ratio",
            "x3": "data:geometry:wing:kink:leading_edge:x:local",
            "x4": "data:geometry:wing:tip:leading_edge:x:local",
            "f_root": "data:geometry:wing:spar_ratio:front:root",
            "f_kink": "data:geometry:wing:spar_ratio:front:kink",
            "f_tip": "data:geometry:wing:spar_ratio:front:tip",
            "r_root": "data:geometry:wing:spar_ratio:rear:root",
            "r_kink": "data:geometry:wing:spar_ratio:rear:kink",
            "r_tip": "data:geometry:wing:spar_ratio:rear:tip",
        }

        y_cg = 0.175 * span  # 0.35 * span / 2
        if wing_break >= 0.35:
            y_in, y_out = y2_wing, y3_wing
            l_in, l_out = l2_wing, l3_wing
            el_in, el_out = root_thickness_ratio, kink_thickness_ratio
            x_out = x3_wing
            f_in, f_out = front_spar_ratio_root, front_spar_ratio_kink
            r_in, r_out = rear_spar_ratio_root, rear_spar_ratio_kink
            y_in_name, y_out_name = input_names["y2"], input_names["y3"]
            l_in_name, l_out_name = input_names["l2"], input_names["l3"]
            el_in_name, el_out_name = input_names["el2"], input_names["el3"]
            x_out_name = input_names["x3"]
            f_in_name, f_out_name = input_names["f_root"], input_names["f_kink"]
            r_in_name, r_out_name = input_names["r_root"], input_names["r_kink"]
        else:
            y_in, y_out = y3_wing, y4_wing
            l_in, l_out = l3_wing, l4_wing
            el_in, el_out = kink_thickness_ratio, tip_thickness_ratio
            x_out = x4_wing
            f_in, f_out = front_spar_ratio_kink, front_spar_ratio_tip
            r_in, r_out = rear_spar_ratio_kink, rear_spar_ratio_tip
            y_in_name, y_out_name = input_names["y3"], input_names["y4"]
            l_in_name, l_out_name = input_names["l3"], input_names["l4"]
            el_in_name, el_out_name = input_names["el3"], input_names["el4"]
            x_out_name = input_names["x4"]
            f_in_name, f_out_name = input_names["f_kink"], input_names["f_tip"]
            r_in_name, r_out_name = input_names["r_kink"], input_names["r_tip"]

        delta_y = y_out - y_in
        # t is the interpolation weight of the inner station at y_cg
        t = (y_out - y_cg) / delta_y
        dt_dy_cg = -1.0 / delta_y
        dt_dy_in = t / delta_y
        dt_dy_out = (y_cg - y_in) / delta_y**2

        l_cg = t * l_in + (1 - t) * l_out
        el_cg = t * el_in + (1 - t) * el_out

        dl_dy_cg = dt_dy_cg * (l_in - l_out)
        del_dy_cg = dt_dy_cg * (el_in - el_out)
        dx_dt = (
            -x_out
            + 0.3 * (l_in * f_in - l_out * f_out)
            - 0.7 * (l_in * r_in - l_out * r_out)
            + 0.7 * (l_in - l_out)
        )
        dz_dy_cg = np.sin(dihedral) + 0.5 * (el_cg * dl_dy_cg + l_cg * del_dy_cg)
        dthickness_dy_cg = el_cg * dl_dy_cg + l_cg * del_dy_cg
        d2_dt = el_cg * (l_in - l_out) + l_cg * (el_in - el_out)

        x_partials = dict.fromkeys(input_names.values(), 0.0)
        x_partials[input_names["fa"]] = 1.0
        x_partials[input_names["x0"]] = -1.25
        x_partials[input_names["span"]] = 0.175 * dx_dt * dt_dy_cg
        x_partials[y_in_name] = dx_dt * dt_dy_in
        x_partials[y_out_name] = dx_dt * dt_dy_out
        x_partials[x_out_name] = 1 - t
        x_partials[l_in_name] = t * (0.7 + 0.3 * f_in - 0.7 * r_in)
        x_partials[l_out_name] = (1 - t) * (0.7 + 0.3 * f_out - 0.7 * r_out)
        x_partials[f_in_name] = 0.3 * t * l_in
        x_partials[f_out_name] = 0.3 * (1 - t) * l_out
        x_partials[r_in_name] = -0.7 * t * l_in
        x_partials[r_out_name] = -0.7 * (1 - t) * l_out

        z_partials = dict.fromkeys(input_names.values(), 0.0)
        z_partials[input_names["dihedral"]] = y_cg * np.cos(dihedral)
        z_partials[input_names["span"]] = 0.175 * dz_dy_cg
        z_partials[y_in_name] = 0.5 * dt_dy_in * d2_dt
        z_partials[y_out_name] = 0.5 * dt_dy_out * d2_dt
        z_partials[l_in_name] = 0.5 * el_cg * t
        z_partials[l_out_name] = 0.5 * el_cg * (1 - t)
        z_partials[el_in_name] = 0.5 * l_cg * t
        z_partials[el_out_name] = 0.5 * l_cg * (1 - t)

        thickness_partials = dict.fromkeys(input_names.values(), 0.0)
        thickness_partials[input_names["span"]] = 0.175 * dthickness_dy_cg
        thickness_partials[y_in_name] = dt_dy_in * d2_dt
        thickness_partials[y_out_name] = dt_dy_out * d2_dt
        thickness_partials[l_in_name] = el_cg * t
        thickness_partials[l_out_name] = el_cg * (1 - t)
        thickness_partials[el_in_name] = l_cg * t
        thickness_partials[el_out_name] = l_cg * (1 - t)

        for wrt, value in x_partials.items():
            partials[x_output, wrt] = value
        for wrt, value in z_partials.items():
            partials[z_output, wrt] = value
        for wrt, value in thickness_partials.items():
            partials[thickness_output, wrt] = value
