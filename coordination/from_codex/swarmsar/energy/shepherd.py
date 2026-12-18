"""Steady-state modified Shepherd discharge for a notional LiPo pack.

Model source: Tremblay and Dessaint, 2009, section 2.3.2,
https://doi.org/10.3390/WEVJ3020289. Use the discharge equation with
filtered current equal to current, and distinguish the polarization
coefficients in V/Ah and ohms. Coefficients below are assumptions pending
pack-specific discharge curves. This model has no temperature, aging,
cell imbalance, current transients or rated current limit. A feasible
electrical solution does not establish safe high-current operation.
The default charge floor avoids extrapolation toward the empty-pack pole.

Hover source: NASA/TM-20250007320, section 3.1.1, equations 3.3 and 3.9,
https://ntrs.nasa.gov/citations/20250007320. Assume equal thrust, isolated
rotor disks, steady hover, and a lumped ideal-to-electrical efficiency.

Historical cross-check only (PAPER_VS_CODE.md section 4, items 2, 5, 6):
the old hover power figures differ at the same mass. Nominal energy
divided by constant power gives about 30 min for 74 Wh at 148 W, and
about 0.0028 percentage points per step at 20 Hz, versus the stated
0.01. The two quoted hover reserves also disagree, and the old maximum
per-step drain cannot reach the delegation threshold within its episode
horizons from a full pack. These checks are arithmetic, not flight
predictions or parameter targets. Model flight time remains unmeasured.
"""

from dataclasses import dataclass
from math import ceil, exp, isfinite, pi, sqrt


@dataclass(frozen=True)
class PackConfig:
    """Cell voltages and coefficients are per-cell. Series cells share Ah and A."""

    cells: int = 4  # Project requirement, PROJECT_PLAN.md WP-4.
    capacity_ah: float = 5.0  # Project requirement, PROJECT_PLAN.md WP-4.
    base_cell_v: float = 3.90  # Assumption: Shepherd E0.
    exp_cell_v: float = 0.30  # Assumption: exponential voltage amplitude.
    exp_rate_per_ah: float = 2.5  # Assumption: inverse exponential charge scale.
    polarization_v_per_ah: float = 0.025  # Assumption: charge polarization.
    polarization_ohm: float = 0.001  # Assumption: steady current polarization.
    resistance_ohm: float = 0.010  # Assumption: cell ohmic resistance.
    cutoff_cell_v: float = 3.30  # Assumption: minimum loaded cell voltage.
    min_soc: float = 0.20  # Assumption: charge-fraction floor for this pack.

    def __post_init__(self) -> None:
        if not isinstance(self.cells, int) or self.cells < 1:
            raise ValueError("cells must be a positive integer")
        positive = (self.capacity_ah, self.base_cell_v, self.exp_rate_per_ah, self.cutoff_cell_v)
        nonnegative = (
            self.exp_cell_v, self.polarization_v_per_ah, self.polarization_ohm, self.resistance_ohm,
        )
        if any(not isfinite(x) or x <= 0 for x in positive):
            raise ValueError("capacity, base voltage, exponential rate and cutoff voltage must be positive")
        if any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("voltage amplitude, polarization and resistance must be nonnegative")
        if not 0 < self.min_soc < 1:
            raise ValueError("min_soc must be strictly between 0 and 1")


@dataclass(frozen=True)
class HoverModel:
    """Parameters for induced hover power and onboard electrical loads."""

    dry_mass_kg: float = 1.25  # Assumption: aircraft and pack without added payload.
    rotor_count: int = 4  # Assumption: quadrotor.
    rotor_radius_m: float = 0.127  # Assumption: rotor radius.
    air_density_kg_m3: float = 1.225  # Assumption: fixed reference air.
    efficiency: float = 0.55  # Assumption: ideal induced power / electrical propulsion power.
    avionics_w: float = 10.0  # Assumption: fixed onboard overhead.
    gravity_m_s2: float = 9.80665  # Assumption: conventional standard gravity.

    def __post_init__(self) -> None:
        if not isinstance(self.rotor_count, int) or self.rotor_count < 1:
            raise ValueError("rotor_count must be a positive integer")
        positive = (self.dry_mass_kg, self.rotor_radius_m, self.air_density_kg_m3, self.gravity_m_s2)
        if any(not isfinite(x) or x <= 0 for x in positive) or not 0 < self.efficiency <= 1:
            raise ValueError("hover geometry, air density, gravity and efficiency must be positive")
        if not isfinite(self.avionics_w) or self.avionics_w < 0:
            raise ValueError("avionics power must be nonnegative")

    def power_w(self, payload_kg: float = 0.0, payload_w: float = 0.0) -> float:
        """Total pack demand. Defaults assume no added payload mass or draw."""
        if any(not isfinite(x) or x < 0 for x in (payload_kg, payload_w)):
            raise ValueError("payload mass and electrical draw must be nonnegative")
        thrust_n = (self.dry_mass_kg + payload_kg) * self.gravity_m_s2
        disk_area_m2 = self.rotor_count * pi * self.rotor_radius_m**2
        induced_w = thrust_n * sqrt(thrust_n / (2 * self.air_density_kg_m3 * disk_area_m2))
        return induced_w / self.efficiency + self.avionics_w + payload_w


@dataclass(frozen=True)
class DischargeStep:
    """Delivered seconds and energies; voltage/current describe the end under load."""

    active_s: float
    load_wh: float
    source_wh: float
    internal_loss_wh: float
    voltage_v: float | None
    current_a: float
    cutoff: bool


# Positive nodes and weights of 8-point Gauss-Legendre quadrature on [-1, 1].
_GAUSS = (
    (0.1834346424956498, 0.3626837833783620),
    (0.5255324099163290, 0.3137066458778873),
    (0.7966664774136267, 0.2223810344533745),
    (0.9602898564975363, 0.1012285362903763),
)
# Numerical resolution choices, independent of pack parameters.
_PANELS_PER_CAPACITY = 16
_BISECTION_ITERATIONS = 48
_SECONDS_PER_HOUR = 3600.0


class ShepherdBattery:
    """Discharge only, with a latched shutdown on charge or loaded voltage cutoff."""

    def __init__(self, config: PackConfig | None = None, initial_soc: float = 1.0) -> None:
        if not 0 <= initial_soc <= 1:
            raise ValueError("initial_soc must be between 0 and 1")
        self.config = config if config is not None else PackConfig()
        self._used_ah = (1 - initial_soc) * self.config.capacity_ah
        self._limit_ah = (1 - self.config.min_soc) * self.config.capacity_ah
        self._cutoff_v = self.config.cells * self.config.cutoff_cell_v
        self._cutoff = self._used_ah >= self._limit_ah

    @property
    def used_ah(self) -> float:
        return self._used_ah

    @property
    def soc(self) -> float:
        if self._used_ah == self._limit_ah:
            return self.config.min_soc
        return 1.0 - self._used_ah / self.config.capacity_ah

    def _source(self, used_ah: float) -> tuple[float, float]:
        cfg = self.config
        scale = cfg.capacity_ah / (cfg.capacity_ah - used_ah)
        cell_v = (
            cfg.base_cell_v - cfg.polarization_v_per_ah * scale * used_ah
            + cfg.exp_cell_v * exp(-cfg.exp_rate_per_ah * used_ah)
        )
        return cfg.cells * cell_v, cfg.cells * (cfg.resistance_ohm + cfg.polarization_ohm * scale)

    def _operating_point(self, used_ah: float, power_w: float) -> tuple[float, float, float] | None:
        source_v, resistance_ohm = self._source(used_ah)
        discriminant = source_v**2 - 4 * resistance_ohm * power_w
        if source_v < self._cutoff_v or discriminant < 0:
            return None
        # Higher voltage root of V = source_v - R*I, with P = V*I.
        voltage_v = (source_v + sqrt(discriminant)) / 2
        if voltage_v < self._cutoff_v:
            return None
        return voltage_v, power_w / voltage_v, source_v

    def _integrals(self, end_ah: float, power_w: float, *, energy: bool = False) -> tuple[float, float, float]:
        """Integrate time, source energy and resistive/polarization loss in charge space."""
        span_ah = end_ah - self._used_ah
        panels = max(1, ceil(_PANELS_PER_CAPACITY * span_ah / self.config.capacity_ah))
        half_width_ah = span_ah / (2 * panels)
        time_h = source_wh = loss_wh = 0.0
        for panel in range(panels):
            centre_ah = self._used_ah + (2 * panel + 1) * half_width_ah
            for node, weight in _GAUSS:
                delta_ah = node * half_width_ah
                for used_ah in (centre_ah - delta_ah, centre_ah + delta_ah):
                    point = self._operating_point(used_ah, power_w)
                    if point is None:
                        raise ArithmeticError("integration left the feasible discharge interval")
                    voltage_v, current_a, source_v = point
                    time_h += weight / current_a
                    if energy:
                        source_wh += weight * source_v
                        loss_wh += weight * (source_v - voltage_v)
        return (time_h * half_width_ah * _SECONDS_PER_HOUR,
                source_wh * half_width_ah, loss_wh * half_width_ah)

    def step(self, power_w: float, dt_s: float) -> DischargeStep:
        """Apply a positive constant pack demand for up to dt_s seconds."""
        if not isfinite(power_w) or power_w <= 0 or not isfinite(dt_s) or dt_s <= 0:
            raise ValueError("power_w and dt_s must be finite and positive")
        if self._cutoff or self._operating_point(self._used_ah, power_w) is None:
            self._cutoff = True
            return DischargeStep(0.0, 0.0, 0.0, 0.0, None, 0.0, True)

        upper_ah = min(self._limit_ah, self._used_ah + (power_w / self._cutoff_v) * dt_s / _SECONDS_PER_HOUR)
        reaches_limit = upper_ah == self._limit_ah
        if self._operating_point(upper_ah, power_w) is None:
            lo_ah, hi_ah = self._used_ah, upper_ah
            for _ in range(_BISECTION_ITERATIONS):
                mid_ah = (lo_ah + hi_ah) / 2
                if self._operating_point(mid_ah, power_w) is None:
                    hi_ah = mid_ah
                else:
                    lo_ah = mid_ah
            upper_ah, reaches_limit = lo_ah, True

        end_ah = upper_ah
        if self._integrals(upper_ah, power_w)[0] > dt_s:
            lo_ah, hi_ah = self._used_ah, upper_ah
            for _ in range(_BISECTION_ITERATIONS):
                mid_ah = (lo_ah + hi_ah) / 2
                if self._integrals(mid_ah, power_w)[0] > dt_s:
                    hi_ah = mid_ah
                else:
                    lo_ah = mid_ah
            end_ah, reaches_limit = lo_ah, False

        active_s, source_wh, loss_wh = self._integrals(end_ah, power_w, energy=True)
        point = self._operating_point(end_ah, power_w)
        if point is None:
            raise ArithmeticError("end of step is outside the feasible discharge interval")
        voltage_v, current_a, _ = point
        self._used_ah, self._cutoff = end_ah, reaches_limit
        return DischargeStep(active_s, power_w * active_s / _SECONDS_PER_HOUR,
                             source_wh, loss_wh, voltage_v, current_a, self._cutoff)
