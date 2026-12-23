"""Precisió de lectura. No es fa servir per calcular, comparar ni exportar dades."""
from math import isfinite


def reading(value, decimals):
    if value is None or not isfinite(float(value)):
        return "—"
    step = 10.0 ** (-decimals)
    if 0 < abs(value) <= step / 2:
        return ("< " if value > 0 else "> −") + f"{step:.{decimals}f}".replace(".", ",")
    return f"{value or 0:.{decimals}f}".replace(".", ",")


def ppb(value):
    return reading(value, 0)


def ppm(value):
    return reading(value, 2)
