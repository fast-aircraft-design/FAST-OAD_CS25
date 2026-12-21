"""
Estimation of aerodynamic center
"""
#  This file is part of FAST-OAD_CS25
#  Copyright (C) 2023 ONERA & ISAE-SUPAERO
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

from .constants import SERVICE_AIRCRAFT_AERODYNAMIC_CENTER


@oad.RegisterSubmodel(
    SERVICE_AIRCRAFT_AERODYNAMIC_CENTER,
    "fastoad.submodel.geometry.aircraft.aerodynamic_center.legacy",
)
class ComputeAeroCenter(om.ExplicitComponent):
    # TODO: Document equations. Cite sources
    """Aerodynamic center estimation"""

    def setup(self):
        self.add_input("data:geometry:wing:MAC:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:virtual_chord", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:maximum_width", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:length", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:at25percent:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:area", val=np.nan, units="m**2")
        self.add_input("data:geometry:horizontal_tail:area", val=np.nan, units="m**2")
        self.add_input(
            "data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25", val=np.nan, units="m"
        )
        self.add_input("data:aerodynamics:aircraft:high_speed:CL_alpha", val=np.nan, units="1/rad")
        self.add_input(
            "data:aerodynamics:horizontal_tail:high_speed:CL_alpha", val=np.nan, units="1/rad"
        )

        self.add_output("data:aerodynamics:high_speed:neutral_point:x", units="unitless")

    def setup_partials(self):
        self.declare_partials(
            "data:aerodynamics:high_speed:neutral_point:x",
            [
                "data:geometry:wing:MAC:leading_edge:x:local",
                "data:geometry:wing:MAC:length",
                "data:geometry:wing:root:virtual_chord",
                "data:geometry:fuselage:maximum_width",
                "data:geometry:fuselage:length",
                "data:geometry:wing:MAC:at25percent:x",
                "data:geometry:wing:area",
                "data:geometry:horizontal_tail:area",
                "data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25",
                "data:aerodynamics:aircraft:high_speed:CL_alpha",
                "data:aerodynamics:horizontal_tail:high_speed:CL_alpha",
            ],
            method="exact",
        )

    def compute(self, inputs, outputs):
        x0_wing = inputs["data:geometry:wing:MAC:leading_edge:x:local"]
        l0_wing = inputs["data:geometry:wing:MAC:length"]
        l1_wing = inputs["data:geometry:wing:root:virtual_chord"]
        width_max = inputs["data:geometry:fuselage:maximum_width"]
        fa_length = inputs["data:geometry:wing:MAC:at25percent:x"]
        fus_length = inputs["data:geometry:fuselage:length"]
        wing_area = inputs["data:geometry:wing:area"]
        s_h = inputs["data:geometry:horizontal_tail:area"]
        lp_ht = inputs["data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25"]
        cl_alpha_wing = inputs["data:aerodynamics:aircraft:high_speed:CL_alpha"]
        cl_alpha_ht = inputs["data:aerodynamics:horizontal_tail:high_speed:CL_alpha"]
        # TODO: make variable name is computation sequence more english
        x0_25 = fa_length - 0.25 * l0_wing - x0_wing + 0.25 * l1_wing
        ratio_x025 = x0_25 / fus_length
        # fitting result of Raymer book, figure 16.14
        k_h = 0.01222 - 7.40541e-4 * ratio_x025 * 100 + 2.1956e-5 * (ratio_x025 * 100) ** 2
        # equation from Raymer book, eqn 16.22
        cm_alpha_fus = k_h * width_max**2 * fus_length / (l0_wing * wing_area) * 180.0 / np.pi
        x_ca_plane = (
            cl_alpha_wing * fa_length / l0_wing
            - cm_alpha_fus
            + cl_alpha_ht * (1 - 0.4) * 0.9 * s_h / wing_area * (lp_ht + fa_length) / l0_wing
        ) / (cl_alpha_wing + cl_alpha_ht * (1 - 0.4) * 0.9 * s_h / wing_area)
        x_aero_center = x_ca_plane - fa_length / l0_wing + 0.25

        outputs["data:aerodynamics:high_speed:neutral_point:x"] = x_aero_center

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        x0_wing = inputs["data:geometry:wing:MAC:leading_edge:x:local"]
        l0_wing = inputs["data:geometry:wing:MAC:length"]
        l1_wing = inputs["data:geometry:wing:root:virtual_chord"]
        width_max = inputs["data:geometry:fuselage:maximum_width"]
        fa_length = inputs["data:geometry:wing:MAC:at25percent:x"]
        fus_length = inputs["data:geometry:fuselage:length"]
        wing_area = inputs["data:geometry:wing:area"]
        s_h = inputs["data:geometry:horizontal_tail:area"]
        lp_ht = inputs["data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25"]
        cl_alpha_wing = inputs["data:aerodynamics:aircraft:high_speed:CL_alpha"]
        cl_alpha_ht = inputs["data:aerodynamics:horizontal_tail:high_speed:CL_alpha"]

        output = "data:aerodynamics:high_speed:neutral_point:x"

        x0_25 = fa_length - 0.25 * l0_wing - x0_wing + 0.25 * l1_wing
        ratio_x025 = x0_25 / fus_length
        u = ratio_x025 * 100
        k_h = 0.01222 - 7.40541e-4 * u + 2.1956e-5 * u**2
        dk_h_du = -7.40541e-4 + 2 * 2.1956e-5 * u
        cm_factor = 180.0 / np.pi * width_max**2 * fus_length / (l0_wing * wing_area)
        cm_alpha_fus = k_h * cm_factor
        dcm_du = dk_h_du * cm_factor

        # k_h is a function of u = 100 * x0_25 / fus_length
        dcm_dx0_25 = dcm_du * 100.0 / fus_length
        dcm_dx0 = -dcm_dx0_25
        dcm_dl1 = 0.25 * dcm_dx0_25
        dcm_dl0 = -0.25 * dcm_dx0_25 - cm_alpha_fus / l0_wing
        dcm_dfus_length = -u / fus_length * dcm_du + cm_alpha_fus / fus_length
        dcm_dfa_length = dcm_dx0_25
        dcm_dwidth_max = 2 * cm_alpha_fus / width_max
        dcm_dwing_area = -cm_alpha_fus / wing_area

        eta = cl_alpha_ht * (1 - 0.4) * 0.9 * s_h / wing_area
        deta_dcl_alpha_ht = (1 - 0.4) * 0.9 * s_h / wing_area
        deta_ds_h = cl_alpha_ht * (1 - 0.4) * 0.9 / wing_area
        deta_dwing_area = -eta / wing_area

        denominator = cl_alpha_wing + eta
        numerator = (
            cl_alpha_wing * fa_length / l0_wing - cm_alpha_fus + eta * (lp_ht + fa_length) / l0_wing
        )
        x_ca_plane = numerator / denominator

        def plane_derivative(d_numerator, d_denominator=0.0):
            return (d_numerator - x_ca_plane * d_denominator) / denominator

        partials[output, "data:aerodynamics:aircraft:high_speed:CL_alpha"] = plane_derivative(
            fa_length / l0_wing, 1.0
        )
        partials[output, "data:aerodynamics:horizontal_tail:high_speed:CL_alpha"] = (
            plane_derivative(deta_dcl_alpha_ht * (lp_ht + fa_length) / l0_wing, deta_dcl_alpha_ht)
        )
        partials[output, "data:geometry:horizontal_tail:area"] = plane_derivative(
            deta_ds_h * (lp_ht + fa_length) / l0_wing, deta_ds_h
        )
        partials[output, "data:geometry:wing:area"] = plane_derivative(
            -dcm_dwing_area + deta_dwing_area * (lp_ht + fa_length) / l0_wing,
            deta_dwing_area,
        )
        partials[output, "data:geometry:horizontal_tail:MAC:at25percent:x:from_wingMAC25"] = (
            plane_derivative(eta / l0_wing)
        )
        # fa_length also appears in x_ca_plane - fa_length / l0_wing
        partials[output, "data:geometry:wing:MAC:at25percent:x"] = (
            plane_derivative(denominator / l0_wing - dcm_dfa_length) - 1.0 / l0_wing
        )
        # l0_wing also appears in x_ca_plane - fa_length / l0_wing
        partials[output, "data:geometry:wing:MAC:length"] = (
            plane_derivative(
                -(cl_alpha_wing * fa_length + eta * (lp_ht + fa_length)) / l0_wing**2 - dcm_dl0
            )
            + fa_length / l0_wing**2
        )
        partials[output, "data:geometry:wing:MAC:leading_edge:x:local"] = plane_derivative(-dcm_dx0)
        partials[output, "data:geometry:wing:root:virtual_chord"] = plane_derivative(-dcm_dl1)
        partials[output, "data:geometry:fuselage:length"] = plane_derivative(-dcm_dfus_length)
        partials[output, "data:geometry:fuselage:maximum_width"] = plane_derivative(-dcm_dwidth_max)
