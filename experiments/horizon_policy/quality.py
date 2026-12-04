"""Explicit arrival-price changes, preserving each candidate's optimizer.

For a frozen candidate horizon N, adding (rho-rho0)*N is constant in all
state/control variables. It changes only cross-horizon ranking, never the
candidate constraints, minimizer, Hessian or requested numerical accuracy.
The common four-second executed evaluation cost must retain its original price.
"""
from dataclasses import replace
from math import isfinite


BASE_PRICE = .05


def price_model(model, arrival_price):
    """Change the explicit cross-horizon objective, not the physical evaluator."""
    value = float(arrival_price)
    if not isfinite(value) or value < 0:
        raise ValueError("Arrival price must be finite and nonnegative")
    return replace(model, price=value)


def repriced_values(values, arrival_price, *, base_price=BASE_PRICE):
    """Apply the same constant shift to exact values or valid lower bounds."""
    arrival_price, base_price = float(arrival_price), float(base_price)
    if (not isfinite(arrival_price) or not isfinite(base_price)
            or min(arrival_price, base_price) < 0):
        raise ValueError("Prices must be finite and nonnegative")
    if not values:
        raise ValueError("Empty candidate family")
    result = {}
    for horizon, value in values.items():
        if not isinstance(horizon, int) or horizon <= 0 or not isfinite(float(value)):
            raise ValueError("Expected positive integer horizons and finite values")
        result[horizon] = float(value)+(arrival_price-base_price)*horizon
    return result


def selected_horizon(values, arrival_price, *, base_price=BASE_PRICE):
    """Exact full-family argmin, using the original (computed value,N) order."""
    adjusted = repriced_values(values, arrival_price, base_price=base_price)
    return min(adjusted, key=lambda n:(adjusted[n], n))


def envelope_switches(values, *, base_price=BASE_PRICE):
    """All lower-envelope changes at or above the original arrival price.

    This is a read-only development diagnostic, not an online controller or a
    floating-point certificate. No archived outcomes are used as runtime seeds.
    """
    base = repriced_values(values, base_price, base_price=base_price)
    horizons = sorted(base)
    points = sorted({base_price+(base[a]-base[b])/(b-a)
                     for a in horizons for b in horizons if a < b
                     and base_price+(base[a]-base[b])/(b-a) >= base_price})
    switches = []
    for price in points:
        delta = 1e-8*max(1., abs(price))
        before = selected_horizon(base, max(base_price, price-delta), base_price=base_price)
        after = selected_horizon(base, price+delta, base_price=base_price)
        if before != after:
            switches.append({"arrival_price":price, "before":before, "after":after})
    return switches
