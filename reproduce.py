"""Reproduce the common-rank and site-specific examples and Table 1.
Run: python reproduce.py
Dependencies: mpmath, numpy, scipy. No simulated data or random seeds.
"""
from collections import defaultdict
from fractions import Fraction
from math import comb, factorial, floor, lcm
from mpmath import iv
import numpy as np
from scipy.stats import binom


def tail(n, rank, probability):
    return sum(comb(n, k) * probability**k * (1 - probability)**(n-k)
               for k in range(rank, n + 1))


def iv_fraction(x):
    return iv.mpf(x.numerator) / x.denominator


def normal_cdf(x):
    # Integrate the Taylor polynomial for exp(-t^2/2). On |x| < 1
    # Taylor's remainder is bounded by the first omitted integrated term.
    assert abs(x) < 1
    order = 7
    square = x*x
    polynomial = iv.mpf(0)
    for j in reversed(range(order + 1)):
        coefficient = iv.mpf((-1)**j) / (2**j * factorial(j) * (2*j + 1))
        polynomial = coefficient + square*polynomial
    j = order + 1
    remainder = abs(x)**(2*j + 1) / (2**j * factorial(j) * (2*j + 1))
    return iv.mpf('0.5') + (x*polynomial + iv.mpf([-1, 1])*remainder) / iv.sqrt(2*iv.pi)


def midpoint_integral(function, left, right, curvature):
    """Enclose the integral using a bound on the integrand's second derivative."""
    cells = 1024
    step = (right-left)/cells
    estimate = step*sum(function(left+(i+iv.mpf('0.5'))*step) for i in range(cells))
    error = curvature*(right-left)**3/(24*cells**2)
    return estimate + iv.mpf([-1, 1])*error


def certify_window(a, b, shift, bracket, bounds):
    iv.dps = 42
    a, b = iv_fraction(a), iv_fraction(b)
    c = iv_fraction(shift)
    sx, sy = iv.sqrt(a*(1-a)), iv.sqrt(b*(1-b))
    rho = a*(1-b)/(sx*sy)
    w = iv.sqrt(1-rho**2)
    kx, ky = (rho/sx-1/sy)/w, (1/sx-rho/sy)/w
    assert sx > iv.mpf('.45') and sy > iv.mpf('.45')
    assert max(abs(kx), abs(ky), abs(rho/(sy*w))) < 10
    density_at_zero = 1/iv.sqrt(2*iv.pi)

    def density(z, sd):
        return density_at_zero * iv.exp(-(z/sd)**2/2) / sd

    def derivative(z):
        term_x = density(z, sx) * normal_cdf(kx*z-c/(sy*w))
        term_y = density(z+c, sy) * normal_cdf(ky*z-rho*c/(sy*w))
        return term_x-term_y

    left, right = (iv.mpf(endpoint) for endpoint in bracket)
    assert derivative(left) > 0 and derivative(right) < 0
    # Log-concavity puts the global maximum in [left, right].
    j_zero = iv.mpf('0.25') - iv.atan2(rho, w)/(2*iv.pi)
    # At c=0 each term is g(z) Phi(k*z), g=phi(z/s)/s. For |z|<.02:
    # |g|<2.23, |g'|<.22, |g''|<12, |Phi''(k*z)|<=|k*z|<.2.
    curvature = 200
    if shift:
        assert 0 < c < iv.mpf('.04') and -iv.mpf('.04') < left < right < 0
        # With offsets the arguments of g remain within .04 and |g'|<.45.
        # |Phi'|, |Phi''| <= 1 and |k|<10 give 550 for the sum of two terms.
        curvature = 550

        def strip_density(y):
            return density(y, sy)*normal_cdf(-rho*y/(sy*w))

        j_zero -= midpoint_integral(strip_density, iv.mpf(0), c, curvature)
    else:
        assert -iv.mpf('.02') < left < right < 0
    value = j_zero-midpoint_integral(derivative, left, iv.mpf(0), curvature)
    # |J'| <= 1/sx + 1/sy < 5.
    optimum = value + iv.mpf([0, 5])*(right-left)
    assert iv.mpf(bounds[0]) < optimum < iv.mpf(bounds[1])
    return optimum


def exact_pooled_values(endpoints, ranks, deletion):
    """Worst success for each fixed pooled rank, with exact integer coefficients."""
    by_rank = {rank: (a, b) for rank, a, b in endpoints}
    pairs = [by_rank[rank] for rank in ranks]
    scale = lcm(*(x.denominator for pair in pairs for x in pair))
    coefficients = {(0, 0): 1}
    for a, b in pairs:
        low, upper = int(a*scale), int(b*scale)
        updated = defaultdict(int)
        for (l, u), count in coefficients.items():
            updated[l, u] += count*(scale-upper)
            updated[l, u+1] += count*(upper-low)
            updated[l+1, u+1] += count*low
        coefficients = updated
    denominator = scale**len(ranks)
    assert sum(coefficients.values()) == denominator
    return [Fraction(sum(v for (l, u), v in coefficients.items()
                         if l < k and u >= k+deletion), denominator)
            for k in range(1, len(ranks)-deletion+1)]


def finite_value(m, d, endpoints):
    """Optimize the exact multinomial formula numerically over both ranks."""
    ranks = np.arange(1, m-d)
    best, best_ell, best_k = -1.0, 0, 0
    for ell, a, b in sorted(endpoints, key=lambda r: r[2]-r[1], reverse=True):
        gap = b-a
        if gap <= 0 or binom.sf(d, m, gap) <= best:
            continue
        hit = gap/(1-a)
        # When k rises by one, paths enter at L=k or leave at U=k+d.
        first = (1-a)**m * binom.sf(d, m, hit)
        gain = binom.pmf(ranks, m, a) * binom.sf(d, m-ranks, hit)
        loss = binom.pmf(ranks+d, m, b) * binom.cdf(ranks-1, ranks+d, a/b)
        values = first + np.r_[0., np.cumsum(gain-loss)]
        k = int(np.argmax(values)) + 1
        if values[k-1] > best:
            best, best_ell, best_k = values[k-1], ell, k
    _, a, b = endpoints[best_ell-1]
    low = np.arange(best_k)
    direct = np.sum(binom.pmf(low, m, a) *
                    binom.sf(best_k+d-low-1, m-low, (b-a)/(1-a)))
    assert abs(best-direct) < 2e-10
    return best_ell, best_k, direct


if __name__ == '__main__':
    n, p, q = 50, Fraction(9, 10), Fraction(23, 25)
    endpoints = [(j, tail(n, j, p), tail(n, j, q)) for j in range(1, n+1)]
    ell, a, b = max(endpoints, key=lambda r: r[2]-r[1])
    dstar = b-a
    assert ell == 46 and all(y-x < dstar for j, x, y in endpoints if j != ell)
    ratio = lambda k: (q/p)**k * ((1-q)/(1-p))**(n-k)
    assert ratio(45) < 1 < ratio(46)
    print(f'ell={ell}, A={float(a):.12f}, B={float(b):.12f}, D={float(dstar):.12f}')
    center = certify_window(a, b, Fraction(0), ('-.017091041005', '-.017091041004'),
                            ('.1335006822', '.1335006824'))
    print('Certified center optimum:', center)
    print('Certified center gap:    ', iv.mpf('.5')-center)
    _, a45, b45 = endpoints[44]
    deficit = dstar-(b45-a45)
    shifted = certify_window(a, b, deficit, ('-.028624087770', '-.028624087768'),
                             ('.12470889', '.12470890'))
    print(f'D-D_45={float(deficit):.12f}. Certified shifted limit:', shifted)
    deletion = floor(7*dstar)
    assert deletion == 1
    common = max(max(exact_pooled_values(endpoints, [s]*7, deletion))
                 for s in range(1, n+1))
    mixed = exact_pooled_values(endpoints, [46]*6+[45], deletion)[3]
    assert Fraction('.19376321') < common < Fraction('.19376322')
    assert Fraction('.19536198') < mixed < Fraction('.19536199')
    print(f'Seven sites: best common {float(common):.12f}, mixed fourth {float(mixed):.12f}.')
    numeric_endpoints = [(j, float(x), float(y)) for j, x, y in endpoints]
    print('m       d       local rank    server rank     finite value')
    for sites in [100, 500, 2000, 10000, 50000]:
        deletion = floor(sites*dstar)
        local, server, val = finite_value(sites, deletion, numeric_endpoints)
        print(f'{sites:5}   {deletion:5}       {local:3}         {server:5}          {val:.8f}')

