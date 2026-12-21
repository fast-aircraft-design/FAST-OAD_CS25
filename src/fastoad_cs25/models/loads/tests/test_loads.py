"""
Test module for load functions.
"""
#  This file is part of FAST-OAD_CS25
#  Copyright (C) 2025 ONERA & ISAE-SUPAERO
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

from pathlib import Path

import openmdao.api as om
import pytest
from fastoad.io import VariableIO
from fastoad.testing import run_system
from scipy.constants import g

from fastoad_cs25.models.tests.derivative_check_utils import assert_component_derivatives

from ..loads import ComputeLoads
from ..sizing_loads.gust import GustLoads
from ..sizing_loads.maneuver import ManeuverLoads
from ..sizing_loads.sizing_loads_envelope import SizingLoadsEnvelope
from ..sizing_loads.sizing_loads_max import SizingLoadsEnvelope as SizingLoadsMax


def get_indep_var_comp(var_names):
    """Reads required input data and returns an IndepVarcomp() instance"""
    reader = VariableIO(Path(__file__).parent / "data" / "mass_breakdown_inputs.xml")
    reader.path_separator = ":"
    ivc = reader.read(only=var_names).to_ivc()
    return ivc


@pytest.mark.parametrize(
    "w_kg, expected",
    [
        (1000, 3.8),  # very low weight, should clip to max 3.8
        (100000, 2.5),  # high weight, should clip to min 2.5
        (20000, 2.88),  # in-between value
    ],
)
def test__n_maneuver(w_kg, expected):
    result = ManeuverLoads._ManeuverLoads__n_maneuver(w_kg)
    assert result == pytest.approx(expected, abs=0.01)


def test_maneuver_loads():
    """Tests computation of maneuver load factors"""
    # With a prescribed maneuver load factor
    ivc = om.IndepVarComp()
    ivc.add_output("data:load_case:maneuver_load_factor", val=2.5, units="unitless")
    ivc.add_output("data:mission:sizing:cs25:safety_factor", val=1.5, units="unitless")
    ivc.add_output("data:weight:aircraft:MTOW", val=75798.0, units="kg")
    problem = run_system(ManeuverLoads(), ivc)

    n1 = problem["data:mission:sizing:cs25:maneuver:load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:maneuver:load_factor_2"]
    assert n1 == pytest.approx(3.75, abs=1e-6)
    assert n2 == pytest.approx(3.75, abs=1e-6)

    # The derivative check reuses the problem above because its setup is
    # much more expensive than the partials check itself.
    assert_component_derivatives(problem)

    # Without prescribed maneuver load factor, the CS 25.337 evaluation is used
    problem.set_val("data:load_case:maneuver_load_factor", val=0.0)
    # MTOW moved away from the clipping boundaries of the load factor
    problem.set_val("data:weight:aircraft:MTOW", val=17000.0, units="kg")
    problem.run_model()

    n1 = problem["data:mission:sizing:cs25:maneuver:load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:maneuver:load_factor_2"]
    assert n1 == pytest.approx(4.516, abs=1e-2)
    assert n2 == pytest.approx(4.516, abs=1e-2)

    assert_component_derivatives(problem)


def test_gust_load_factor():
    """Tests computation of gust loads factor"""
    input_list = [
        "data:geometry:wing:area",
        "data:geometry:wing:span",
        "data:weight:aircraft:MZFW",
        "data:weight:aircraft:MFW",
        "data:weight:aircraft:MTOW",
        "data:aerodynamics:aircraft:high_speed:CL_alpha",
        "data:load_case:lc1:U_gust",
        "data:load_case:lc1:altitude",
        "data:load_case:lc1:Vc_EAS",
        "data:load_case:lc2:U_gust",
        "data:load_case:lc2:altitude",
        "data:load_case:lc2:Vc_EAS",
    ]

    ivc = get_indep_var_comp(input_list)
    ivc.add_output("data:load_case:gust_intensity", val=0.0, units="unitless")
    problem = run_system(GustLoads(), ivc)

    n1 = problem["data:mission:sizing:cs25:gust:load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:gust:load_factor_2"]

    assert n1 == pytest.approx(0.0, abs=0.01)
    assert n2 == pytest.approx(0.0, abs=0.01)

    ivc = get_indep_var_comp(input_list)
    ivc.add_output("data:load_case:gust_intensity", val=1.0, units="unitless")
    problem = run_system(GustLoads(), ivc)

    n1 = problem["data:mission:sizing:cs25:gust:load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:gust:load_factor_2"]

    assert n1 == pytest.approx(4.198, abs=0.01)
    assert n2 == pytest.approx(3.81, abs=0.01)

    # The derivative check reuses the problem above because its setup is
    # much more expensive than the partials check itself.
    assert_component_derivatives(problem)


def test_sizing_loads_envelope():
    """Tests computation of the load envelopes"""
    ivc = om.IndepVarComp()
    # Small masses are used to keep finite difference round-off errors in the
    # derivative check negligible compared to the (Newton-valued) outputs.
    ivc.add_output("data:weight:aircraft:MZFW", 2000.0, units="kg")
    ivc.add_output("data:weight:aircraft:MFW", 400.0, units="kg")
    ivc.add_output("data:weight:aircraft:MTOW", 2400.0, units="kg")
    ivc.add_output("data:mission:sizing:cs25:gust:load_factor_1", 4.0, units="unitless")
    ivc.add_output("data:mission:sizing:cs25:gust:load_factor_2", 3.5, units="unitless")
    ivc.add_output("data:mission:sizing:cs25:maneuver:load_factor_1", 3.75, units="unitless")
    ivc.add_output("data:mission:sizing:cs25:maneuver:load_factor_2", 3.75, units="unitless")

    problem = run_system(SizingLoadsEnvelope(), ivc)

    n1 = problem["data:mission:sizing:cs25:envelope:max_load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:envelope:max_load_factor_2"]
    n1m1 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_1"]
    n2m2 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_2"]

    assert n1 == pytest.approx(4.0, abs=1e-6)
    assert n2 == pytest.approx(3.75, abs=1e-6)
    assert n1m1 == pytest.approx(4.0 * 1.05 * 2000.0 * g, rel=1e-6)
    assert n2m2 == pytest.approx(3.75 * (2400.0 - 0.55 * 0.8 * 400.0) * g, rel=1e-6)

    # The derivative check reuses the problem above because its setup is
    # much more expensive than the partials check itself.
    assert_component_derivatives(problem)

    # Maneuver dominates load case 1, gust load case 2
    problem.set_val("data:mission:sizing:cs25:gust:load_factor_1", val=3.0)
    problem.set_val("data:mission:sizing:cs25:gust:load_factor_2", val=4.5)
    problem.run_model()
    assert problem["data:mission:sizing:cs25:envelope:max_load_factor_1"] == pytest.approx(
        3.75, abs=1e-6
    )
    assert problem["data:mission:sizing:cs25:envelope:max_load_factor_2"] == pytest.approx(
        4.5, abs=1e-6
    )
    assert_component_derivatives(problem)

    # MTOW - MZFW becomes the limiting term in the fuel load alleviation
    problem.set_val("data:weight:aircraft:MFW", val=1000.0, units="kg")
    problem.run_model()
    assert problem["data:mission:sizing:cs25:envelope:max_sizing_load_2"] == pytest.approx(
        4.5 * (2400.0 - 0.55 * (2400.0 - 2000.0)) * g, rel=1e-6
    )
    assert_component_derivatives(problem)

    # Without fuel load alleviation
    problem = run_system(SizingLoadsEnvelope(fuel_load_alleviation=False), ivc)
    assert problem["data:mission:sizing:cs25:envelope:max_load_factor_2"] == pytest.approx(
        3.75, abs=1e-6
    )
    assert_component_derivatives(problem)


def test_sizing_loads_max():
    """Tests computation of the maximum sizing loads"""
    ivc = om.IndepVarComp()
    ivc.add_output("data:mission:sizing:cs25:envelope:max_sizing_load_1", 240.968, units="N")
    ivc.add_output("data:mission:sizing:cs25:envelope:max_sizing_load_2", 254.13, units="N")
    ivc.add_output("data:mission:sizing:cs25:envelope:max_load_factor_1", 3.75, units="unitless")
    ivc.add_output("data:mission:sizing:cs25:envelope:max_load_factor_2", 3.75, units="unitless")

    problem = run_system(SizingLoadsMax(), ivc)

    assert problem["data:mission:sizing:cs25:sizing_load"] == pytest.approx(254.13, rel=1e-6)
    assert problem["data:mission:sizing:cs25:sizing_load_factor"] == pytest.approx(3.75, rel=1e-6)

    # The derivative check reuses the problem above because its setup is
    # much more expensive than the partials check itself.
    assert_component_derivatives(problem)

    # Load case 1 becomes the maximum
    problem.set_val("data:mission:sizing:cs25:envelope:max_sizing_load_1", val=284.242, units="N")
    problem.set_val("data:mission:sizing:cs25:envelope:max_load_factor_1", val=4.198)
    problem.run_model()

    assert problem["data:mission:sizing:cs25:sizing_load"] == pytest.approx(284.242, rel=1e-6)
    assert problem["data:mission:sizing:cs25:sizing_load_factor"] == pytest.approx(4.198, rel=1e-6)

    assert_component_derivatives(problem)


def test_compute_loads():
    """Tests computation of sizing loads"""
    input_list = [
        "data:geometry:wing:area",
        "data:geometry:wing:span",
        "data:weight:aircraft:MZFW",
        "data:weight:aircraft:MFW",
        "data:weight:aircraft:MTOW",
        "data:aerodynamics:aircraft:high_speed:CL_alpha",
        "data:load_case:lc1:U_gust",
        "data:load_case:lc1:altitude",
        "data:load_case:lc1:Vc_EAS",
        "data:load_case:lc2:U_gust",
        "data:load_case:lc2:altitude",
        "data:load_case:lc2:Vc_EAS",
    ]
    ivc = get_indep_var_comp(input_list)
    ivc.add_output("data:load_case:gust_intensity", val=0.5, units="unitless")
    problem = run_system(ComputeLoads(), ivc)

    n1m1 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_1"]
    n2m2 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_2"]
    n1 = problem["data:mission:sizing:cs25:envelope:max_load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:envelope:max_load_factor_2"]
    assert n1m1 == pytest.approx(240968 * g, abs=10)
    assert n2m2 == pytest.approx(254130 * g, abs=10)
    assert n1 == pytest.approx(3.75, abs=0.01)
    assert n2 == pytest.approx(3.75, abs=0.01)
    nm = problem["data:mission:sizing:cs25:sizing_load"]
    assert nm == pytest.approx(254130 * g, abs=10)
    n = problem["data:mission:sizing:cs25:sizing_load_factor"]
    assert n == pytest.approx(3.75, abs=0.01)

    # Now without fuel alleviation
    problem = run_system(ComputeLoads(fuel_load_alleviation=False), ivc)

    n1m1 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_1"]
    n2m2 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_2"]

    assert n1m1 == pytest.approx(240968 * g, abs=10)
    assert n2m2 == pytest.approx(284242 * g, abs=10)
    nm = problem["data:mission:sizing:cs25:sizing_load"]
    assert nm == pytest.approx(284242 * g, abs=10)

    # Now with different maneuver load factor
    ivc.add_output("data:load_case:maneuver_load_factor", val=2.25, units="unitless")
    problem = run_system(ComputeLoads(), ivc)

    n1 = problem["data:mission:sizing:cs25:envelope:max_load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:envelope:max_load_factor_2"]
    assert n1 == pytest.approx(3.375, abs=0.01)
    assert n2 == pytest.approx(3.375, abs=0.01)
    n = problem["data:mission:sizing:cs25:sizing_load_factor"]
    assert n == pytest.approx(3.375, abs=0.01)

    # Now without gust load alleviation
    ivc = get_indep_var_comp(input_list)
    problem = run_system(ComputeLoads(), ivc)

    n1 = problem["data:mission:sizing:cs25:envelope:max_load_factor_1"]
    n2 = problem["data:mission:sizing:cs25:envelope:max_load_factor_2"]
    n1m1 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_1"]
    n2m2 = problem["data:mission:sizing:cs25:envelope:max_sizing_load_2"]
    assert n1 == pytest.approx(4.198, abs=0.01)
    assert n2 == pytest.approx(3.81, abs=0.01)
    assert n1m1 == pytest.approx(269848 * g, abs=10)
    assert n2m2 == pytest.approx(258553 * g, abs=10)
    nm = problem["data:mission:sizing:cs25:sizing_load"]
    assert nm == pytest.approx(269848 * g, abs=10)
    n = problem["data:mission:sizing:cs25:sizing_load_factor"]
    assert n == pytest.approx(4.198, abs=0.01)
