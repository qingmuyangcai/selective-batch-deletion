"""Exact checks of the public-design example and seven-site conditioning in Appendix A.

Run python check_appendix_a.py. Only the Python standard library is needed.
Six sites report their maximum of two scores. One reports its minimum.
The cut ranges below are chosen for a finite check of the feasible-budget
inequality. They have rational square endpoints for exact integration.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
from math import comb, factorial, prod

N = 6
I, J = 2, 5                         # one-based ranks of the two random cuts
P, Q = F(3, 5), F(4, 5)
A, B = P**2, Q**2
LEFT_ROOT, RIGHT_ROOT = F(5, 13), F(12, 13)
X0, Y1 = LEFT_ROOT**2, RIGHT_ROOT**2
OTHER = N                           # name of the exceptional site
SIX_FACTORIAL = factorial(N)


def endpoint_laws():
    """Enumerate five bin counts without conditioning on exact order statistics."""
    widths = (X0, A-X0, B-A, Y1-B, 1-Y1)
    clean, on_event = defaultdict(F), defaultdict(F)
    for bins in combinations_with_replacement(range(5), N):
        sizes = [bins.count(k) for k in range(5)]
        ways = SIX_FACTORIAL // prod(factorial(s) for s in sizes)
        mass = ways * prod(w**s for w, s in zip(widths, sizes))
        low, upper = sum(sizes[:2]), sum(sizes[:3])
        clean[low, upper] += mass
        if sizes[0] < I <= low and upper < J <= N-sizes[-1]:
            on_event[low, upper] += mass
    return clean, on_event


def ordered_density_mass(low, upper, unthinned_left=False):
    """Integrate the cut density and the interior counts over the cut rectangle.

    With unthinned_left=True, also require the type-1 report to lie below x.
    Given x this has probability 2*sqrt(x)-x on the best-rank scale.
    """
    nl, ng, nr = low-I, upper-low, J-1-upper
    factor = SIX_FACTORIAL // prod(factorial(z) for z in (I-1, nl, ng, nr, N-J))

    def moment(k):
        return (P**(k+1)-LEFT_ROOT**(k+1))/(k+1)

    # Integrate x^(I-1)*(A-x)^nl, with x=s^2.
    left = F(0)
    for k in range(nl+1):
        degree = 2*I-1+2*k
        term = 2*moment(degree+1)-moment(degree+2) if unthinned_left else moment(degree)
        left += 2*(-1)**k*comb(nl, k)*A**(nl-k)*term
    # N-J=1. Integrate (1-y)*(y-B)^nr from B to Y1.
    width = Y1-B
    right = (1-B)*width**(nr+1)/(nr+1) - width**(nr+2)/(nr+2)
    return factor * left * (B-A)**ng * right


def insertion_law():
    """Integrate the accepted exceptional score relative to each outer singleton.

    For type 1 its density on the uniform best-rank scale is t^(-1/2)-1.
    LEFT_ROOT+P<1 makes the left envelope occur at X0 throughout; the
    decreasing right-tail subdensity has its minimum at Y1. With s=sqrt(v)
    on the left, the accepted density is 2*(LEFT_ROOT-X0*s) ds. On the
    right put s=sqrt(Y1+(1-Y1)*v); the accepted density is 2*(1-s) ds.
    The probability that the best-rank singleton precedes the other mark is v.
    """
    assert LEFT_ROOT+P < 1
    left = 2*LEFT_ROOT-X0
    left_after = 2*LEFT_ROOT/3-X0/2
    right = (1-RIGHT_ROOT)**2

    def primitive(s):
        return s**3/3-s**4/4-Y1*(s-s**2/2)

    right_after = 2*(primitive(F(1))-primitive(RIGHT_ROOT))/(1-Y1)
    return {'erased': 1-left-right,
            'left_first': left-left_after, 'left_second': left_after,
            'right_first': right-right_after, 'right_second': right_after}


def retained_positions(low, upper, role):
    """Apply the actual deletion before attaching the best-rank names."""
    best = list(range(N))
    if role != 'erased':
        eligible = range(I-1, J)   # includes the cut rows
        good = [pos for pos in eligible if low <= pos < upper]
        best.remove(good[0] if good else I-1)
        offsets = {'left_first': 0, 'left_second': 1,
                   'right_first': len(best)-1, 'right_second': len(best)}
        best.insert(offsets[role], OTHER)
    return best


def count_envelope(law, budget):
    return max(sum(v for (l, u), v in law.items() if l < k <= u-budget)
               for k in range(1, N-budget+1))


def check_public_assignment():
    """Integrate the two clamped reports at cuts below, inside and above the band."""
    lower, upper = F(1, 4), F(3, 4)
    pairs = []
    for cut in (F(0), F(1, 8), lower, F(1, 2), upper, F(7, 8), F(1)):
        endpoints = sorted({F(0), lower, cut, upper, F(1)})
        # Both success indicators are constant on each product of open bins.
        bins = [((lo + hi) / 2, hi - lo) for lo, hi in zip(endpoints, endpoints[1:])]
        left, right = F(0), F(0)
        for (u, width_u), (v, width_v) in product(bins, repeat=2):
            mass = width_u * width_v
            if lower <= min(u, v, cut) <= upper:
                left += mass
            if lower <= max(u, v, cut) <= upper:
                right += mass
        pairs.append((left, right))
    assert set(pairs) == {(0, F(1, 2)), (F(9, 16), F(9, 16)), (F(1, 2), 0)}
    separate = (min(left for left, _ in pairs) + min(right for _, right in pairs)) / 2
    shared = min((left + right) / 2 for left, right in pairs)
    assert separate == 0 and shared == F(1, 4)
    print(f'Two-site public draw, fixed server: separate infima average {separate}, common-law infimum {shared}.')


def main():
    check_public_assignment()
    clean, on_event = endpoint_laws()
    event_prob = sum(on_event.values())
    assert sum(clean.values()) == 1 and 0 < event_prob < 1
    assert all(ordered_density_mass(l, u) == v for (l, u), v in on_event.items())
    # One negative control: conditioning on the cut rectangle alone does
    # not decorrelate the unthinned other site's side from the lower count.
    left_joint = {key: ordered_density_mass(*key, unthinned_left=True) for key in on_event}
    left_and_low = sum(v for (l, _), v in left_joint.items() if l == I)
    low_mass = sum(v for (l, _), v in on_event.items() if l == I)
    assert left_and_low*event_prob != sum(left_joint.values())*low_mass

    roles = insertion_law()
    assert sum(roles.values()) == 1 and all(v > 0 for v in roles.values())
    assert roles['erased'] == F(63, 169)
    names = list(permutations(range(N)))
    word_payoff = defaultdict(lambda: [F(0)]*N)
    first_joint = None
    for (low, upper), count_mass in on_event.items():
        joint = Counter()
        for role, role_mass in roles.items():
            positions = retained_positions(low, upper, role)
            erased, on_left = int(role == 'erased'), int(role.startswith('left'))
            good = [k for k, pos in enumerate(positions, 1) if pos != OTHER and low <= pos < upper]
            assert good == [k for k in range(1, N+1) if low < k-on_left <= upper-(1-erased)]
            for perm in names:
                word = tuple(OTHER if pos == OTHER else perm[pos] for pos in positions)
                joint[word, erased, on_left] += role_mass/SIX_FACTORIAL
                payoff = word_payoff[word]
                for k in good:
                    payoff[k-1] += count_mass*role_mass/SIX_FACTORIAL
        assert sum(joint.values()) == 1
        if first_joint is None:
            first_joint = joint
        assert first_joint == joint
    # Maximize separately for each fully labelled word. The exceptional
    # name reveals its side in this example, so the conditional envelope is attained.
    conditional_success = sum(max(x) for x in word_payoff.values())/event_prob
    erasure = roles['erased']
    conditional_bound = (erasure*count_envelope(on_event, 0)
                         + (1-erasure)*count_envelope(on_event, 1))/event_prob
    budget_mixture = erasure*count_envelope(clean, 0)+(1-erasure)*count_envelope(clean, 1)
    assert conditional_success == conditional_bound
    assert event_prob*conditional_success <= budget_mixture < conditional_success
    print(f'P(E)={float(event_prob):.12f}; {len(on_event)} count pairs, '
          f'{len(first_joint)} joint word/erasure/left-count outcomes, {len(names)} permutations.')
    print('Fixed budget t=1: conditional and unconditional count maxima',
          f'{float(count_envelope(on_event, 1)/event_prob):.12f},',
          f'{float(count_envelope(clean, 1)):.12f}.')
    print('Optimal word success on E, deterministic-budget mixture, success mass on E:',
          *(f'{float(v):.12f}' for v in (conditional_success, budget_mixture,
                                         event_prob*conditional_success)))


if __name__ == '__main__':
    main()
