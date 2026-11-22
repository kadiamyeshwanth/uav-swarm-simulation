"""Deterministic checks for the staged discharge model."""

from math import isclose

from swarmsar.energy import HoverModel, PackConfig, ShepherdBattery


def test_energy_and_loaded_operating_point():
    demand_w = 100.0
    step = ShepherdBattery().step(demand_w, 60.0)
    assert not step.cutoff
    assert step.voltage_v is not None
    # Floating point tolerances for an algebraic power solve and smooth quadrature.
    assert isclose(step.voltage_v * step.current_a, demand_w, abs_tol=1e-10, rel_tol=0)
    assert isclose(step.load_wh, 100.0 / 60.0, abs_tol=1e-9, rel_tol=0)
    assert isclose(step.source_wh, step.load_wh + step.internal_loss_wh, abs_tol=1e-9, rel_tol=0)
    assert step.source_wh > step.load_wh > 0
    assert step.internal_loss_wh > 0


def test_voltage_falls_at_fixed_power():
    pack = ShepherdBattery()
    steps = [pack.step(90.0, 100.0) for _ in range(8)]
    voltages = [step.voltage_v for step in steps]
    assert all(not step.cutoff for step in steps)
    assert all(v is not None for v in voltages)
    assert all(a > b for a, b in zip(voltages[:-1], voltages[1:], strict=True))


def test_payload_mass_increases_power_and_shortens_hover():
    hover = HoverModel()
    light_w = hover.power_w()
    loaded_w = hover.power_w(payload_kg=0.30)
    assert loaded_w > light_w > 0
    # Only the added electrical draw changes here. Tolerance covers rounding.
    assert isclose(hover.power_w(payload_w=7.0) - light_w, 7.0, abs_tol=1e-12, rel_tol=0)
    light = ShepherdBattery().step(light_w, 10_000.0)
    loaded = ShepherdBattery().step(loaded_w, 10_000.0)
    assert light.cutoff and loaded.cutoff
    assert 0 < loaded.active_s < light.active_s < 10_000


def test_voltage_cutoff_is_located_inside_the_step_and_latched():
    cfg = PackConfig(cutoff_cell_v=3.80)
    pack = ShepherdBattery(cfg)
    step = pack.step(90.0, 2000.0)
    assert step.cutoff and 0 < step.active_s < 2000.0
    assert step.voltage_v is not None
    # The bisection finds the cutoff on its feasible side to sub-microvolt precision.
    assert 0 <= step.voltage_v - cfg.cells * cfg.cutoff_cell_v < 1e-6
    assert cfg.min_soc < pack.soc < 1.0
    remaining = pack.used_ah
    after = pack.step(25.0, 5.0)
    assert after.cutoff and after.active_s == after.load_wh == after.current_a == 0.0
    assert after.voltage_v is None and pack.used_ah == remaining


def test_charge_floor_and_infeasible_load():
    cfg = PackConfig(cutoff_cell_v=3.0)
    pack = ShepherdBattery(cfg)
    step = pack.step(90.0, 10_000.0)
    assert step.cutoff and 0 < step.active_s < 10_000.0
    # Rounding tolerance only. The step may spend its entire charge allowance.
    assert isclose(pack.soc, cfg.min_soc, abs_tol=1e-12, rel_tol=0)
    impossible = ShepherdBattery().step(10_000.0, 1.0)
    assert impossible.cutoff and impossible.active_s == impossible.load_wh == 0.0


def test_step_size_independence_through_cutoff():
    power_w = 100.0
    coarse_pack = ShepherdBattery()
    coarse = coarse_pack.step(power_w, 3000.0)
    fine_pack = ShepherdBattery()
    fine = []
    for _ in range(100):
        step = fine_pack.step(power_w, 30.0)
        fine.append(step)
        if step.cutoff:
            break
    assert coarse.cutoff and fine[-1].cutoff
    # Allow quadrature roundoff across different panels and event locations.
    assert isclose(coarse.active_s, sum(step.active_s for step in fine), abs_tol=0.01, rel_tol=0)
    assert isclose(coarse.load_wh, sum(step.load_wh for step in fine), abs_tol=0.0003, rel_tol=0)
    assert isclose(coarse_pack.soc, fine_pack.soc, abs_tol=1e-8, rel_tol=0)
