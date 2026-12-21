"""
Estimation of wing chords (l1 and l4)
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

import logging

import numpy as np
import openmdao.api as om
from fastoad.api import ValidityDomainChecker

_LOGGER = logging.getLogger(__name__)  # Logger for this module


@ValidityDomainChecker(
    {"data:geometry:wing:root:virtual_chord": (0.0, None)},
)
class ComputeL1AndL4Wing(om.ExplicitComponent):
    # TODO: Document equations. Cite sources
    """Wing chords (l1 and l4) estimation"""

    def setup(self):
        self.add_input("data:geometry:wing:area", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:root:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:kink:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:virtual_taper_ratio", val=np.nan, units="unitless")
        self.add_input("data:geometry:wing:sweep_25", val=np.nan, units="rad")
        self.add_input("data:geometry:wing:sweep_100_inner", val=0.0, units="rad")

        self.add_output("data:geometry:wing:root:virtual_chord", units="m")
        self.add_output("data:geometry:wing:tip:chord", units="m")

    def setup_partials(self):
        self.declare_partials("data:geometry:wing:root:virtual_chord", "*", method="exact")
        self.declare_partials("data:geometry:wing:tip:chord", "*", method="exact")

    def compute(self, inputs, outputs):
        wing_area = inputs["data:geometry:wing:area"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        span = 2 * y4_wing
        sweep_25 = inputs["data:geometry:wing:sweep_25"]
        sweep_100 = inputs["data:geometry:wing:sweep_100_inner"]
        virtual_taper_ratio = inputs["data:geometry:wing:virtual_taper_ratio"]

        l1_wing = (
            wing_area
            - (y3_wing - y2_wing) * (y3_wing + y2_wing) * (np.tan(sweep_25) - np.tan(sweep_100))
        ) / (
            (1.0 + virtual_taper_ratio) / 2.0 * (span - 2 * y2_wing)
            + 2 * y2_wing
            - (3.0 * (1.0 - virtual_taper_ratio) * (y3_wing - y2_wing) * (y3_wing + y2_wing))
            / (2.0 * (span - 2 * y2_wing))
        )

        if l1_wing <= 0.0:
            _LOGGER.warning(
                "Computed root virtual chord is non-positive. Using 5%% of span "
                "as a fallback. This is likely a transient effect."
            )
            l1_wing = span * 0.05
        l4_wing = l1_wing * virtual_taper_ratio

        outputs["data:geometry:wing:root:virtual_chord"] = l1_wing
        outputs["data:geometry:wing:tip:chord"] = l4_wing

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        wing_area = inputs["data:geometry:wing:area"]
        y2_wing = inputs["data:geometry:wing:root:y"]
        y3_wing = inputs["data:geometry:wing:kink:y"]
        y4_wing = inputs["data:geometry:wing:tip:y"]
        sweep_25 = inputs["data:geometry:wing:sweep_25"]
        sweep_100 = inputs["data:geometry:wing:sweep_100_inner"]
        virtual_taper_ratio = inputs["data:geometry:wing:virtual_taper_ratio"]

        l1_output = "data:geometry:wing:root:virtual_chord"
        l4_output = "data:geometry:wing:tip:chord"

        y2_name = "data:geometry:wing:root:y"
        y3_name = "data:geometry:wing:kink:y"
        y4_name = "data:geometry:wing:tip:y"
        vtr_name = "data:geometry:wing:virtual_taper_ratio"
        sweep_25_name = "data:geometry:wing:sweep_25"
        sweep_100_name = "data:geometry:wing:sweep_100_inner"

        tan_difference = np.tan(sweep_25) - np.tan(sweep_100)
        chord_square_difference = y3_wing**2 - y2_wing**2
        dy42 = y4_wing - y2_wing

        numerator = wing_area - chord_square_difference * tan_difference
        denominator = (
            (1.0 + virtual_taper_ratio) * dy42
            + 2 * y2_wing
            - 3.0 * (1.0 - virtual_taper_ratio) * chord_square_difference / (4.0 * dy42)
        )
        l1_wing = numerator / denominator

        if l1_wing <= 0.0:
            # Using 5% of span as a fallback
            l1_wing = 0.1 * y4_wing
            l1_partials = {y4_name: 0.1}
        else:
            l1_partials = {
                "data:geometry:wing:area": 1.0 / denominator,
                y2_name: (
                    2 * y2_wing * tan_difference
                    - l1_wing
                    * (
                        (1.0 - virtual_taper_ratio)
                        - 3.0
                        * (1.0 - virtual_taper_ratio)
                        * (chord_square_difference - 2 * y2_wing * dy42)
                        / (4.0 * dy42**2)
                    )
                )
                / denominator,
                y3_name: (
                    -2 * y3_wing * tan_difference
                    + l1_wing * 3.0 * (1.0 - virtual_taper_ratio) * y3_wing / (2.0 * dy42)
                )
                / denominator,
                y4_name: (
                    -l1_wing
                    * (
                        (1.0 + virtual_taper_ratio)
                        + 3.0
                        * (1.0 - virtual_taper_ratio)
                        * chord_square_difference
                        / (4.0 * dy42**2)
                    )
                    / denominator
                ),
                vtr_name: (
                    -l1_wing * (dy42 + 3.0 * chord_square_difference / (4.0 * dy42)) / denominator
                ),
                sweep_25_name: (-chord_square_difference / np.cos(sweep_25) ** 2 / denominator),
                sweep_100_name: (chord_square_difference / np.cos(sweep_100) ** 2 / denominator),
            }

        l1_partials.setdefault(y2_name, 0.0)
        l1_partials.setdefault(y3_name, 0.0)
        l1_partials.setdefault(y4_name, 0.0)
        l1_partials.setdefault(vtr_name, 0.0)
        l1_partials.setdefault(sweep_25_name, 0.0)
        l1_partials.setdefault(sweep_100_name, 0.0)
        l1_partials.setdefault("data:geometry:wing:area", 0.0)

        for wrt, value in l1_partials.items():
            partials[l1_output, wrt] = value
            partials[l4_output, wrt] = virtual_taper_ratio * value
        partials[l4_output, vtr_name] = l1_wing + virtual_taper_ratio * l1_partials[vtr_name]
