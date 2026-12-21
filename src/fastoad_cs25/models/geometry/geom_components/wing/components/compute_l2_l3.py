"""
Estimation of wing chords (l2 and l3)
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


class ComputeL2AndL3Wing(om.ExplicitComponent):
    # TODO: Document equations. Cite sources
    """Wing chords (l2 and l3) estimation"""

    def setup(self):
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("data:geometry:wing:sweep_25", val=np.nan, units="rad")
        self.add_input("data:geometry:wing:sweep_100_inner", val=np.nan, units="rad")
        self.add_input("data:geometry:wing:root:virtual_chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:virtual_taper_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:fuselage:maximum_width", val=np.nan, units="m")

        self.add_output("data:geometry:wing:root:chord", units="m")
        self.add_output("data:geometry:wing:kink:chord", units="m")
        self.add_output("data:geometry:wing:taper_ratio", units="unitless")

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:wing:root:chord",
            [
                "data:geometry:wing:root:virtual_chord",
                "data:geometry:wing:root:y",
                "data:geometry:wing:kink:y",
                "data:geometry:wing:virtual_taper_ratio",
                "data:geometry:wing:span",
                "data:geometry:fuselage:maximum_width",
                "data:geometry:wing:sweep_25",
                "data:geometry:wing:sweep_100_inner",
            ],
            method="exact",
        )
        self.declare_partials(
            "data:geometry:wing:kink:chord",
            [
                "data:geometry:wing:root:virtual_chord",
                "data:geometry:wing:tip:chord",
                "data:geometry:wing:root:y",
                "data:geometry:wing:kink:y",
                "data:geometry:wing:tip:y",
            ],
            method="exact",
        )
        self.declare_partials(
            "data:geometry:wing:taper_ratio",
            [
                "data:geometry:wing:root:virtual_chord",
                "data:geometry:wing:tip:chord",
                "data:geometry:wing:root:y",
                "data:geometry:wing:kink:y",
                "data:geometry:wing:virtual_taper_ratio",
                "data:geometry:wing:span",
                "data:geometry:fuselage:maximum_width",
                "data:geometry:wing:sweep_25",
                "data:geometry:wing:sweep_100_inner",
            ],
            method="exact",
        )

    def compute(self, inputs, outputs):
        l1_wing = inputs["data:geometry:wing:root:virtual_chord"]
        l4_wing = inputs["data:geometry:wing:tip:chord"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        span = inputs["data:geometry:wing:span"]
        width_max = inputs["data:geometry:fuselage:maximum_width"]
        virtual_taper_ratio = inputs["data:geometry:wing:virtual_taper_ratio"]
        sweep_25 = inputs["data:geometry:wing:sweep_25"]
        sweep_100 = inputs["data:geometry:wing:sweep_100_inner"]

        if y3_wing <= y2_wing:
            l2_wing = l3_wing = l1_wing
        else:
            l2_wing = l1_wing + (y3_wing - y2_wing) * (
                np.tan(sweep_25)
                - np.tan(sweep_100)
                - 3.0 / 2.0 * (1.0 - virtual_taper_ratio) / (span - width_max) * l1_wing
            )

            l3_wing = l4_wing + (l1_wing - l4_wing) * (y4_wing - y3_wing) / (y4_wing - y2_wing)

        outputs["data:geometry:wing:root:chord"] = l2_wing
        outputs["data:geometry:wing:kink:chord"] = l3_wing
        outputs["data:geometry:wing:taper_ratio"] = l4_wing / l2_wing

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        l1_wing = inputs["data:geometry:wing:root:virtual_chord"]
        l4_wing = inputs["data:geometry:wing:tip:chord"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        span = inputs["data:geometry:wing:span"]
        width_max = inputs["data:geometry:fuselage:maximum_width"]
        virtual_taper_ratio = inputs["data:geometry:wing:virtual_taper_ratio"]
        sweep_25 = inputs["data:geometry:wing:sweep_25"]
        sweep_100 = inputs["data:geometry:wing:sweep_100_inner"]

        l2_output = "data:geometry:wing:root:chord"
        l3_output = "data:geometry:wing:kink:chord"
        taper_output = "data:geometry:wing:taper_ratio"

        l1_name = "data:geometry:wing:root:virtual_chord"
        l4_name = "data:geometry:wing:tip:chord"
        y2_name = "data:geometry:wing:root:y"
        y3_name = "data:geometry:wing:kink:y"
        y4_name = "data:geometry:wing:tip:y"
        span_name = "data:geometry:wing:span"
        width_name = "data:geometry:fuselage:maximum_width"
        vtr_name = "data:geometry:wing:virtual_taper_ratio"
        sweep_25_name = "data:geometry:wing:sweep_25"
        sweep_100_name = "data:geometry:wing:sweep_100_inner"
        l2_input_names = [
            l1_name,
            y2_name,
            y3_name,
            span_name,
            width_name,
            vtr_name,
            sweep_25_name,
            sweep_100_name,
        ]

        if y3_wing <= y2_wing:
            l2_wing = l1_wing
            l2_partials = {l1_name: 1.0}
            kink_partials = {l1_name: 1.0}
        else:
            tan_difference = np.tan(sweep_25) - np.tan(sweep_100)
            delta_y = y3_wing - y2_wing
            taper_slope = 1.5 * (1.0 - virtual_taper_ratio) / (span - width_max)
            l2_wing = l1_wing + delta_y * (tan_difference - taper_slope * l1_wing)
            l2_partials = {
                l1_name: 1.0 - delta_y * taper_slope,
                y2_name: taper_slope * l1_wing - tan_difference,
                y3_name: tan_difference - taper_slope * l1_wing,
                span_name: (
                    delta_y * l1_wing * 1.5 * (1.0 - virtual_taper_ratio) / (span - width_max) ** 2
                ),
                vtr_name: delta_y * l1_wing * 1.5 / (span - width_max),
                sweep_25_name: delta_y / np.cos(sweep_25) ** 2,
                sweep_100_name: -delta_y / np.cos(sweep_100) ** 2,
            }
            l2_partials[width_name] = -l2_partials[span_name]

            ratio = (y4_wing - y3_wing) / (y4_wing - y2_wing)
            kink_partials = {
                l1_name: ratio,
                l4_name: 1.0 - ratio,
                y2_name: (l1_wing - l4_wing) * (y4_wing - y3_wing) / (y4_wing - y2_wing) ** 2,
                y3_name: -(l1_wing - l4_wing) / (y4_wing - y2_wing),
                y4_name: (l1_wing - l4_wing) * (y3_wing - y2_wing) / (y4_wing - y2_wing) ** 2,
            }

        for name in l2_input_names:
            l2_partials.setdefault(name, 0.0)
        for name in (l1_name, l4_name, y2_name, y3_name, y4_name):
            kink_partials.setdefault(name, 0.0)

        for name, value in l2_partials.items():
            partials[l2_output, name] = value
            partials[taper_output, name] = -l4_wing / l2_wing**2 * value
        partials[taper_output, l4_name] = 1.0 / l2_wing
        for name, value in kink_partials.items():
            partials[l3_output, name] = value
