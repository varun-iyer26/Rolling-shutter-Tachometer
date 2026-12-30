"""Verify the closed forms symbolically with SymPy.

Each identity is reduced to an expression that must simplify to zero. The outcome is printed and
written to ``identities.json``; the exit status is 1 if any identity fails. SymPy is needed by
this script only (``pip install sympy``).
"""

import sys

import sympy as sp
from numerics import parse_results_dir, save_json

HALF = sp.Rational(1, 2)


class Identities:
    """Collect named expressions that must simplify to zero."""

    def __init__(self):
        self.outcome = {}

    def check(self, name, expression):
        remainder = sp.simplify(expression)
        if hasattr(remainder, "is_zero_matrix"):
            passed = bool(remainder.is_zero_matrix)
        else:
            passed = remainder == 0
        self.outcome[name] = bool(passed)
        print("PASS" if passed else "FAIL", name, "" if passed else remainder, flush=True)


def track_information(ids):
    """Information matrix of one track, whose trace is the share rho used with Eq. (10)."""
    # c, d: means of cos and sin of the phase; p + jq: mean of exp(2j * phase).
    c, d, p, q = sp.symbols("c d p q", real=True)
    information = sp.Matrix(
        [
            [(1 + p) / 2 - c * c, -(q / 2) + c * d],
            [-(q / 2) + c * d, (1 - p) / 2 - d * d],
        ]
    )
    rho = 1 - c * c - d * d
    kappa = (p + sp.I * q) - (c + sp.I * d) ** 2
    kr, ki = sp.re(sp.expand(kappa)), sp.im(sp.expand(kappa))
    ids.check(
        "track FIM = (rho I + S(kappa))/2",
        information - sp.Matrix([[rho + kr, -ki], [-ki, rho - kr]]) / 2,
    )
    ids.check(
        "det FIM = (rho^2-|kappa|^2)/4",
        sp.simplify(information.det() - (rho**2 - kr**2 - ki**2) / 4),
    )


def polynomial_removal(ids):
    """Legendre coefficients behind Eq. (8) and its limit for a short readout."""
    u, b = sp.symbols("u beta", positive=True)
    for l in range(4):
        wave = sp.cos(b * u) if l % 2 == 0 else sp.sin(b * u)
        integral = sp.integrate(sp.expand(sp.legendre(l, u) * wave), (u, -1, 1)) / 2
        bessel = sp.expand_func(sp.jn(l, b))
        sign = [1, 1, -1, -1][l]
        ids.check(
            f"<P_{l} e^(jbu)> = j^{l} j_{l}(b)",
            sp.simplify(sp.expand_trig(integral) - sign * bessel),
        )
    for d, coefficient, power in (
        (0, sp.Rational(1, 3), 2),
        (1, sp.Rational(1, 45), 4),
        (2, sp.Rational(1, 1575), 6),
    ):
        chi = 1 - sum(
            (2 * l + 1) * sp.expand_func(sp.jn(l, b)).rewrite(sp.cos) ** 2 for l in range(d + 1)
        )
        series = sp.series(chi, b, 0, power + 1).removeO()
        ids.check(f"chi_{d} ~ {coefficient} b^{power}", sp.expand(series - coefficient * b**power))


def speed_bound(ids):
    """Mean square time in a window, which gives the factor 12 of Eq. (11)."""
    t = sp.symbols("t", positive=True)
    ids.check("int t^2 = 1/12", sp.integrate(t**2, (t, -HALF, HALF)) - sp.Rational(1, 12))


def ramp_loss(ids):
    """Second-order phase loss of a constant tone under a linear speed ramp."""
    t, r, T = sp.symbols("t r T", positive=True)
    phase = sp.pi * r * t**2
    window = (t, -T / 2, T / 2)
    variance = sp.integrate(phase**2, window) / T - (sp.integrate(phase, window) / T) ** 2
    ids.check("var quad phase = (pi r T^2)^2/180", variance - (sp.pi * r * T**2) ** 2 / 180)


def two_tones(ids):
    """Moments behind ``core.two_tone_information`` and its values at one cycle."""
    s, t = sp.symbols("s t", positive=True)
    g = sp.sin(s) / s
    h1 = sp.integrate(t * sp.sin(2 * s * t), (t, -HALF, HALF))
    ids.check("gamma = -g'/2", h1 + sp.diff(g, s) / 2)
    h2 = sp.integrate(t**2 * sp.cos(2 * s * t), (t, -HALF, HALF))
    ids.check("h = -g''/4", h2 + sp.diff(g, s, 2) / 4)
    q_own = sp.Rational(1, 12) - h1**2 / (1 - g**2)
    q_cross = h2 - g * h1**2 / (1 - g**2)
    print("q_own series", sp.series(q_own, s, 0, 7))
    print("q_cross series", sp.series(q_cross, s, 0, 7))
    own, cross = (sp.simplify(e.subs(s, sp.pi)) for e in (q_own, q_cross))
    print("one cycle: q_own", own, " q_cross", cross, " V(1) =", sp.N(1 / (12 * own)))


def best_exposure():
    """Exposure that maximizes Lambda when noise follows the photon count, Eq. (18)."""
    y = sp.symbols("y", positive=True)
    root = sp.nsolve(sp.tan(y) - 2 * y, 1.16)
    print("photon-limited exposure: root of tan y = 2y", root, " f T_e =", sp.N(root / sp.pi))


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    ids = Identities()
    track_information(ids)
    polynomial_removal(ids)
    speed_bound(ids)
    ramp_loss(ids)
    two_tones(ids)
    best_exposure()
    save_json(out_dir / "identities.json", ids.outcome)
    sys.exit(0 if all(ids.outcome.values()) else 1)


if __name__ == "__main__":
    main()
