"""Utilities for analytic derivative checks."""

#  This file is part of FAST-OAD_CS25
#  Copyright (C) 2026 ONERA & ISAE-SUPAERO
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

import openmdao.api as om
from fastoad.testing import COMPONENT_TEST_NAME
from openmdao.utils.assert_utils import assert_check_partials


def assert_has_compute_partials(problem):
    """Checks that the component overrides compute_partials()."""
    # Class is needed: on an instance, compute_partials is a bound method
    # recreated at each access, so `is not` would always be True.
    component_class = type(getattr(problem.model, COMPONENT_TEST_NAME))

    # The component must override compute_partials(), or check_partials()
    # would only see finite-difference derivatives.
    assert component_class.compute_partials is not om.ExplicitComponent.compute_partials, (
        f"{component_class.__name__} does not implement compute_partials()."
    )


def assert_component_derivatives(problem, atol=1e-5, rtol=1e-5):
    """Checks analytic partials against finite differences."""
    assert_has_compute_partials(problem)
    data = problem.check_partials(out_stream=None)
    assert_check_partials(data, atol=atol, rtol=rtol)
