"""
Estimation of wing mean aerodynamic chord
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


# TODO: it would be good to have a function to compute MAC for HT, VT and WING
class ComputeMACWing(om.ExplicitComponent):
    # TODO: Document equations. Cite sources
    """Wing mean aerodynamic chord estimation"""

    def setup(self):
        self.add_input("data:geometry:wing:area", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:kink:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:leading_edge:x:local", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")

        self.add_output("data:geometry:wing:MAC:length", units="m")
        self.add_output("data:geometry:wing:MAC:leading_edge:x:local", units="m")
        self.add_output("data:geometry:wing:MAC:y", units="m")

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:wing:MAC:length",
            [
                "data:geometry:wing:root:y",
                "data:geometry:wing:kink:y",
                "data:geometry:wing:tip:y",
                "data:geometry:wing:root:chord",
                "data:geometry:wing:kink:chord",
                "data:geometry:wing:tip:chord",
                "data:geometry:wing:area",
            ],
            method="exact",
        )
        self.declare_partials(
            "data:geometry:wing:MAC:leading_edge:x:local",
            [
                "data:geometry:wing:kink:leading_edge:x:local",
                "data:geometry:wing:tip:leading_edge:x:local",
                "data:geometry:wing:root:y",
                "data:geometry:wing:kink:y",
                "data:geometry:wing:tip:y",
                "data:geometry:wing:root:chord",
                "data:geometry:wing:kink:chord",
                "data:geometry:wing:tip:chord",
                "data:geometry:wing:area",
            ],
            method="exact",
        )
        self.declare_partials(
            "data:geometry:wing:MAC:y",
            [
                "data:geometry:wing:root:y",
                "data:geometry:wing:kink:y",
                "data:geometry:wing:tip:y",
                "data:geometry:wing:root:chord",
                "data:geometry:wing:kink:chord",
                "data:geometry:wing:tip:chord",
                "data:geometry:wing:area",
            ],
            method="exact",
        )

    def compute(self, inputs, outputs):
        wing_area = inputs["data:geometry:wing:area"]
        x3_wing = inputs["data:geometry:wing:kink:leading_edge:x:local"]
        x4_wing = inputs["data:geometry:wing:tip:leading_edge:x:local"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        l2_wing = inputs["data:geometry:wing:root:chord"]
        l3_wing = inputs["data:geometry:wing:kink:chord"]
        l4_wing = inputs["data:geometry:wing:tip:chord"]

        l0_wing = (
            3 * y2_wing * l2_wing**2
            + (y3_wing - y2_wing) * (l2_wing**2 + l3_wing**2 + l2_wing * l3_wing)
            + (y4_wing - y3_wing) * (l3_wing**2 + l4_wing**2 + l3_wing * l4_wing)
        ) * (2 / (3 * wing_area))

        x0_wing = (
            x3_wing
            * (
                (y3_wing - y2_wing) * (2 * l3_wing + l2_wing)
                + (y4_wing - y3_wing) * (2 * l3_wing + l4_wing)
            )
            + x4_wing * (y4_wing - y3_wing) * (2 * l4_wing + l3_wing)
        ) / (3 * wing_area)

        y0_wing = (
            3 * y2_wing**2 * l2_wing
            + (y3_wing - y2_wing)
            * (l3_wing * (y2_wing + 2 * y3_wing) + l2_wing * (y3_wing + 2 * y2_wing))
            + (y4_wing - y3_wing)
            * (l4_wing * (y3_wing + 2 * y4_wing) + l3_wing * (y4_wing + 2 * y3_wing))
        ) / (3 * wing_area)

        outputs["data:geometry:wing:MAC:length"] = l0_wing
        outputs["data:geometry:wing:MAC:leading_edge:x:local"] = x0_wing
        outputs["data:geometry:wing:MAC:y"] = y0_wing

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        wing_area = inputs["data:geometry:wing:area"]
        x3_wing = inputs["data:geometry:wing:kink:leading_edge:x:local"]
        x4_wing = inputs["data:geometry:wing:tip:leading_edge:x:local"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        l2_wing = inputs["data:geometry:wing:root:chord"]
        l3_wing = inputs["data:geometry:wing:kink:chord"]
        l4_wing = inputs["data:geometry:wing:tip:chord"]

        l0_output = "data:geometry:wing:MAC:length"
        x0_output = "data:geometry:wing:MAC:leading_edge:x:local"
        y0_output = "data:geometry:wing:MAC:y"

        y2_name = "data:geometry:wing:root:y"
        y3_name = "data:geometry:wing:kink:y"
        y4_name = "data:geometry:wing:tip:y"
        l2_name = "data:geometry:wing:root:chord"
        l3_name = "data:geometry:wing:kink:chord"
        l4_name = "data:geometry:wing:tip:chord"
        x3_name = "data:geometry:wing:kink:leading_edge:x:local"
        x4_name = "data:geometry:wing:tip:leading_edge:x:local"
        area_name = "data:geometry:wing:area"

        # MAC length
        l0_wing = (
            3 * y2_wing * l2_wing**2
            + (y3_wing - y2_wing) * (l2_wing**2 + l3_wing**2 + l2_wing * l3_wing)
            + (y4_wing - y3_wing) * (l3_wing**2 + l4_wing**2 + l3_wing * l4_wing)
        ) * (2 / (3 * wing_area))
        inner_term = l2_wing**2 + l3_wing**2 + l2_wing * l3_wing
        outer_term = l3_wing**2 + l4_wing**2 + l3_wing * l4_wing
        l0_numerator_partials = {
            y2_name: 3 * l2_wing**2 - inner_term,
            y3_name: inner_term - outer_term,
            y4_name: outer_term,
            l2_name: 6 * y2_wing * l2_wing + (y3_wing - y2_wing) * (2 * l2_wing + l3_wing),
            l3_name: (y3_wing - y2_wing) * (2 * l3_wing + l2_wing)
            + (y4_wing - y3_wing) * (2 * l3_wing + l4_wing),
            l4_name: (y4_wing - y3_wing) * (2 * l4_wing + l3_wing),
        }
        for wrt, value in l0_numerator_partials.items():
            partials[l0_output, wrt] = value * 2 / (3 * wing_area)
        partials[l0_output, area_name] = -l0_wing / wing_area

        # MAC leading edge x
        x0_wing = (
            x3_wing
            * (
                (y3_wing - y2_wing) * (2 * l3_wing + l2_wing)
                + (y4_wing - y3_wing) * (2 * l3_wing + l4_wing)
            )
            + x4_wing * (y4_wing - y3_wing) * (2 * l4_wing + l3_wing)
        ) / (3 * wing_area)
        x0_wing_partials = {
            x3_name: (
                (y3_wing - y2_wing) * (2 * l3_wing + l2_wing)
                + (y4_wing - y3_wing) * (2 * l3_wing + l4_wing)
            ),
            x4_name: (y4_wing - y3_wing) * (2 * l4_wing + l3_wing),
            y2_name: -x3_wing * (2 * l3_wing + l2_wing),
            y3_name: x3_wing * ((2 * l3_wing + l2_wing) - (2 * l3_wing + l4_wing))
            - x4_wing * (2 * l4_wing + l3_wing),
            y4_name: x3_wing * (2 * l3_wing + l4_wing) + x4_wing * (2 * l4_wing + l3_wing),
            l2_name: x3_wing * (y3_wing - y2_wing),
            l3_name: 2 * x3_wing * (y4_wing - y2_wing) + x4_wing * (y4_wing - y3_wing),
            l4_name: (y4_wing - y3_wing) * (x3_wing + 2 * x4_wing),
            area_name: -3 * x0_wing,
        }
        for wrt, value in x0_wing_partials.items():
            partials[x0_output, wrt] = value / (3 * wing_area)

        # MAC y
        y0_wing = (
            3 * y2_wing**2 * l2_wing
            + (y3_wing - y2_wing)
            * (l3_wing * (y2_wing + 2 * y3_wing) + l2_wing * (y3_wing + 2 * y2_wing))
            + (y4_wing - y3_wing)
            * (l4_wing * (y3_wing + 2 * y4_wing) + l3_wing * (y4_wing + 2 * y3_wing))
        ) / (3 * wing_area)
        inner_y = l3_wing * (y2_wing + 2 * y3_wing) + l2_wing * (y3_wing + 2 * y2_wing)
        outer_y = l4_wing * (y3_wing + 2 * y4_wing) + l3_wing * (y4_wing + 2 * y3_wing)
        y0_wing_partials = {
            y2_name: 6 * y2_wing * l2_wing
            - inner_y
            + (y3_wing - y2_wing) * (l3_wing + 2 * l2_wing),
            y3_name: inner_y
            + (y3_wing - y2_wing) * (2 * l3_wing + l2_wing)
            - outer_y
            + (y4_wing - y3_wing) * (l4_wing + 2 * l3_wing),
            y4_name: outer_y + (y4_wing - y3_wing) * (2 * l4_wing + l3_wing),
            l2_name: 3 * y2_wing**2 + (y3_wing - y2_wing) * (y3_wing + 2 * y2_wing),
            l3_name: (y3_wing - y2_wing) * (y2_wing + 2 * y3_wing)
            + (y4_wing - y3_wing) * (y4_wing + 2 * y3_wing),
            l4_name: (y4_wing - y3_wing) * (y3_wing + 2 * y4_wing),
            area_name: -3 * y0_wing,
        }
        for wrt, value in y0_wing_partials.items():
            partials[y0_output, wrt] = value / (3 * wing_area)
