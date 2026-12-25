"""Checks against the balances themselves, not against stored output."""

import casadi as ca
import numpy as np
import pytest
from scipy.optimize import brentq

from photosynthesis_adaptation.model import biochemical_model as bio
from photosynthesis_adaptation.model.model_builder import ModelBuilder
from photosynthesis_adaptation.parameters import load_parameters
from photosynthesis_adaptation.utils import unit_conversion as uc

CLIMATES = ["default", "sudan", "brazil", "niger", "russia", "germany", "canada"]


@pytest.mark.parametrize("climate", CLIMATES)
def test_climates_differ_in_temperature_and_close_the_carbon_balance(climate):
    p = load_parameters(environment=climate)
    model = ModelBuilder(p)
    model.build()
    out = model.run()
    expected = p["a_air"] * p["solar_irradiance"] + p["b_air"]
    assert out["temp_air_K"] == pytest.approx(expected)
    assert out["co2_uptake_rate"] == pytest.approx(out["assimilation_total"], abs=1e-4)
    assert 0 < out["assimilation_total"] < 80  # µmol m-2 s-1
    assert out["g_s"] > 1e-3


def test_bundle_sheath_quadratic_solves_the_sheath_balance():
    conc = lambda x: float(uc.ubar_to_molar_concentration(x))
    kc, ko, kp, o2 = conc(1210), conc(292000), conc(82), conc(210000)
    gbs = float(uc.convert_conductance_w_bar(0.003))
    vb, vp_max, rb, gstar, cm = 40.0, 80.0, 0.6, 0.000381679, conc(150)
    vp = vp_max * cm / (kp + cm)
    net = float(
        bio._safe_assimilation_bs_rate(ko, kc, vp, rb, gbs, cm, o2, vb, gstar, 0.047, 0.0)
    )

    def sheath(cs):
        fixed = vb * (cs - gstar * o2) / (cs + kc * (1 + o2 / ko)) - rb
        return vp - gbs * (cs - cm) - fixed

    cs = brentq(sheath, 1e-6, 1e9)
    assert net == pytest.approx(vp - gbs * (cs - cm), rel=1e-6)


def test_closed_stomata_cannot_gain_carbon():
    p = load_parameters()
    model = ModelBuilder(p)
    model.build()
    model.opti.subject_to(model.variables["g_s"] <= 2e-7)
    out = model.run()
    assert out["assimilation_total"] < 0.01
    assert np.isfinite(out["co2_mes"])


def test_kinetic_constants_are_converted():
    assert float(uc.ubar_to_molar_concentration(404)) == pytest.approx(16297, rel=1e-3)
    assert isinstance(bio._temp_dependence(ca.MX(1), 298.15, 1e4), ca.MX)
