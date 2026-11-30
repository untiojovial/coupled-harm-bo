"""Synthetic test-function suite for phase 4 (own numpy implementation; not the official COCO/BBOB code).

24 classic 2-D families on their usual native boxes. An instance applies, in the unit square, a
rotation by theta ~ U(-pi/6, pi/6) about the centre and a shift t ~ U(-0.1, 0.1)^2, then maps to the
native box:  z = a + (b - a) * (0.5 + R(theta) (g - 0.5 - t)).  Instances of one family are related
tasks; different families are unrelated.  The latent utility on the 8 x 8 grid is
    u(x) = 1 - g(x) / max_grid g,   g(x) = log10(1 + f(z(x)) - min_grid f),
so u is in [0, 1], the best grid configuration has u = 1, and regret is in utility units.
Instance index 0 is the pilot target, 1 the source, 2..5 the confirmatory targets.
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
import common as C  # noqa: E402  (frozen phase-3 helpers: seed_of, grid_points)

PI = np.pi


def _f(name, x, y):
    if name == "sphere":
        return x ** 2 + y ** 2
    if name == "ellipsoid":
        return x ** 2 + 1e6 * y ** 2
    if name == "sharp_ridge":
        return x ** 2 + 100 * np.abs(y)
    if name == "different_powers":
        return np.sqrt(np.abs(x) ** 2 + np.abs(y) ** 6)
    if name == "rosenbrock":
        return 100 * (x ** 2 - y) ** 2 + (x - 1) ** 2
    if name == "rastrigin":
        return 20 + x ** 2 - 10 * np.cos(2 * PI * x) + y ** 2 - 10 * np.cos(2 * PI * y)
    if name == "ackley":
        return (-20 * np.exp(-0.2 * np.sqrt(0.5 * (x ** 2 + y ** 2)))
                - np.exp(0.5 * (np.cos(2 * PI * x) + np.cos(2 * PI * y))) + 20 + np.e)
    if name == "griewank":
        return 1 + (x ** 2 + y ** 2) / 4000 - np.cos(x) * np.cos(y / np.sqrt(2))
    if name == "schwefel":
        return 418.9829 * 2 - x * np.sin(np.sqrt(np.abs(x))) - y * np.sin(np.sqrt(np.abs(y)))
    if name == "styblinski_tang":
        return 0.5 * (x ** 4 - 16 * x ** 2 + 5 * x + y ** 4 - 16 * y ** 2 + 5 * y)
    if name == "levy":
        w1, w2 = 1 + (x - 1) / 4, 1 + (y - 1) / 4
        return (np.sin(PI * w1) ** 2 + (w1 - 1) ** 2 * (1 + 10 * np.sin(PI * w1 + 1) ** 2)
                + (w2 - 1) ** 2 * (1 + np.sin(2 * PI * w2) ** 2))
    if name == "six_hump_camel":
        return (4 - 2.1 * x ** 2 + x ** 4 / 3) * x ** 2 + x * y + (-4 + 4 * y ** 2) * y ** 2
    if name == "branin":
        b, c, r, s, t = 5.1 / (4 * PI ** 2), 5 / PI, 6, 10, 1 / (8 * PI)
        return (y - b * x ** 2 + c * x - r) ** 2 + s * (1 - t) * np.cos(x) + s
    if name == "himmelblau":
        return (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    if name == "beale":
        return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y ** 2) ** 2 + (2.625 - x + x * y ** 3) ** 2
    if name == "goldstein_price":
        a = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x ** 2 - 14 * y + 6 * x * y + 3 * y ** 2)
        b = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x ** 2 + 48 * y - 36 * x * y + 27 * y ** 2)
        return a * b
    if name == "michalewicz":
        return -(np.sin(x) * np.sin(x ** 2 / PI) ** 20 + np.sin(y) * np.sin(2 * y ** 2 / PI) ** 20)
    if name == "drop_wave":
        r2 = x ** 2 + y ** 2
        return -(1 + np.cos(12 * np.sqrt(r2))) / (0.5 * r2 + 2)
    if name == "eggholder":
        return -(y + 47) * np.sin(np.sqrt(np.abs(x / 2 + y + 47))) - x * np.sin(np.sqrt(np.abs(x - (y + 47))))
    if name == "holder_table":
        return -np.abs(np.sin(x) * np.cos(y) * np.exp(np.abs(1 - np.sqrt(x ** 2 + y ** 2) / PI)))
    if name == "bohachevsky":
        return x ** 2 + 2 * y ** 2 - 0.3 * np.cos(3 * PI * x) - 0.4 * np.cos(4 * PI * y) + 0.7
    if name == "matyas":
        return 0.26 * (x ** 2 + y ** 2) - 0.48 * x * y
    if name == "zakharov":
        s = 0.5 * x + 1.0 * y
        return x ** 2 + y ** 2 + s ** 2 + s ** 4
    if name == "dixon_price":
        return (x - 1) ** 2 + 2 * (2 * y ** 2 - x) ** 2
    raise ValueError(name)


BOXES = {
    "sphere": ((-5, 5), (-5, 5)), "ellipsoid": ((-5, 5), (-5, 5)), "sharp_ridge": ((-5, 5), (-5, 5)),
    "different_powers": ((-5, 5), (-5, 5)), "rosenbrock": ((-2, 2), (-2, 2)),
    "rastrigin": ((-5.12, 5.12), (-5.12, 5.12)), "ackley": ((-5, 5), (-5, 5)),
    "griewank": ((-50, 50), (-50, 50)), "schwefel": ((-500, 500), (-500, 500)),
    "styblinski_tang": ((-5, 5), (-5, 5)), "levy": ((-10, 10), (-10, 10)),
    "six_hump_camel": ((-3, 3), (-2, 2)), "branin": ((-5, 10), (0, 15)), "himmelblau": ((-5, 5), (-5, 5)),
    "beale": ((-4.5, 4.5), (-4.5, 4.5)), "goldstein_price": ((-2, 2), (-2, 2)), "michalewicz": ((0, PI), (0, PI)),
    "drop_wave": ((-5.12, 5.12), (-5.12, 5.12)), "eggholder": ((-512, 512), (-512, 512)),
    "holder_table": ((-10, 10), (-10, 10)), "bohachevsky": ((-100, 100), (-100, 100)),
    "matyas": ((-10, 10), (-10, 10)), "zakharov": ((-5, 10), (-5, 10)), "dixon_price": ((-10, 10), (-10, 10)),
}
FAMILIES = tuple(sorted(BOXES))
PILOT_INSTANCE, SOURCE_INSTANCE, TARGET_INSTANCES = 0, 1, (2, 3, 4, 5)
GRID = C.grid_points()


def instance_params(family, instance):
    rng = np.random.default_rng(C.seed_of("suite-instance", family, instance))
    return float(rng.uniform(-PI / 6, PI / 6)), rng.uniform(-0.1, 0.1, 2)


def latent(family, instance, grid=GRID):
    """Latent utility u on the grid (array of length len(grid)), in [0, 1] with max exactly 1."""
    theta, t = instance_params(family, instance)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    zn = 0.5 + (grid - 0.5 - t) @ R.T
    (ax, bx), (ay, by) = BOXES[family]
    f = _f(family, ax + (bx - ax) * zn[:, 0], ay + (by - ay) * zn[:, 1])
    g = np.log10(1 + f - f.min())
    return 1 - g / g.max() if g.max() > 0 else np.ones_like(g)


def key(family, instance):
    return f"{family}#{instance}"


if __name__ == "__main__":
    for fam in FAMILIES:
        us = [latent(fam, i) for i in range(6)]
        corr = [float(np.corrcoef(us[SOURCE_INSTANCE], u)[0, 1]) for u in us]
        print(f"{fam:18s} argmax {[int(np.argmax(u)) for u in us]}  corr(src, i) {np.round(corr, 2).tolist()}  "
              f"median u {np.median(us[2]):.3f}")
