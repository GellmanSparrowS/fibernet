"""Check prescribed curved-fiber clearance between saved poses.

Run from the checkout: python -m examples.curved_fiber_clearance
The synthetic centerline is cubic in its axial coordinate and in time. The
test checks this prescribed interpolation, not an unknown physical trajectory.
"""

import json

import numpy as np


def _split_midpoint(points, axis):
    """Split one axis of a cubic Bézier control net at its midpoint."""
    p = np.moveaxis(points, axis, 0)
    a, b, c = (p[:-1] + p[1:]) * .5
    d, e = (a + b) * .5, (b + c) * .5
    mid = (d + e) * .5
    return tuple(
        np.moveaxis(np.stack(q), 0, axis)
        for q in ((p[0], a, d, mid), (mid, e, c, p[-1]))
    )


def _inputs(control_net, support_radius, budget):
    p = np.asarray(control_net, dtype=float)
    radius = float(support_radius)
    if p.shape != (4, 4, 3) or not np.all(np.isfinite(p)):
        raise ValueError("expected a finite (4, 4, 3) control net")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("support radius must be finite and nonnegative")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    scale = max(float(np.max(np.abs(p))), radius)
    return p, radius, scale


def _classify(control_net, support_radius, budget=512):
    """Return clear, a witnessed point inside support, or unresolved.

    The net has axes (axial, time, xyz) and positions are relative to the
    sphere. An effective cutoff can include both radii and an adhesion range.
    """
    p, radius, scale = _inputs(control_net, support_radius, budget)
    if scale == 0:
        return "unresolved", None
    # Values small enough to underflow in this scaled problem are far below
    # the ambiguity band. Don't depend on the caller's NumPy error policy.
    with np.errstate(under="ignore"):
        return _search(p / scale, radius / scale, scale, budget)


def _search(p, radius, scale, budget):
    # An ambiguity band for roundoff, not an addition to physical reach.
    margin = 128 * np.finfo(float).eps
    midpoint = np.array([.125, .375, .375, .125])
    stack = [(p, (0., 1., 0., 1.), 0)]
    unresolved = False
    for _ in range(budget):
        if not stack:
            break
        cells, limits, depth = stack.pop()
        low, high = cells.min(axis=(0, 1)), cells.max(axis=(0, 1))
        if np.linalg.norm(np.maximum(np.maximum(low, -high), 0.)) > radius + margin:
            continue
        value = midpoint @ np.einsum("i,ijc->jc", midpoint, cells)
        distance = float(np.linalg.norm(value))
        u0, u1, t0, t1 = limits
        um, tm = .5 * (u0 + u1), .5 * (t0 + t1)
        if distance < radius - margin:
            return "witness", (um, tm, (distance - radius) * scale)
        if depth >= 40:
            unresolved = True
            continue
        # Alternate parameter axes so neither space nor time remains unresolved
        # merely because subdivisions keep choosing the other direction.
        axis = depth % 2
        if axis == 0:
            boxes = ((u0, um, t0, t1), (um, u1, t0, t1))
        else:
            boxes = ((u0, u1, t0, tm), (u0, u1, tm, t1))
        stack.extend(
            (child, box, depth + 1)
            for child, box in zip(_split_midpoint(cells, axis), boxes)
        )
    return ("unresolved" if unresolved or stack else "clear"), None


def _prefix(points, end):
    """Reparameterize the original time interval [0, end] onto [0, 1]."""
    net = points
    start = [net[:, 0, :]]
    for _ in range(3):
        net = (1 - end) * net[:, :-1, :] + end * net[:, 1:, :]
        start.append(net[:, 0, :])
    return np.stack(start, axis=1)


def _first_entry(control_net, support_radius, budget=4096):
    """Bracket the first strict entry, not just any point inside support.

    The lower bound excludes earlier entry up to numerical ambiguity. The
    upper bound is an evaluated point inside support. If the initial state
    or the budget prevents a tight bracket, do not infer the entry time.
    The budget is per query, with at most 74 queries.
    """
    p, radius, scale = _inputs(control_net, support_radius, budget)
    if scale == 0:
        return "unresolved", None
    with np.errstate(under="ignore"):
        p = p / scale
        radius = radius / scale

        def scan(end):
            return _classify(_prefix(p, end), radius, budget)

        initial, _ = scan(0.)
        if initial != "clear":
            return ("initial_inside" if initial == "witness" else "unresolved"), None
        status, hit = scan(1.)
        if status != "witness":
            return status, None
        low, high = 0., hit[1]
        tolerance = 2e-5
        for _ in range(24):
            if high - low <= tolerance:
                break
            status, hit = scan((low + high) * .5)
            if status == "clear":
                low = (low + high) * .5
            elif status == "witness":
                high = (low + high) * .5 * hit[1]
            else:
                # An ambiguous prefix is not evidence of clearance.
                old = (low, high)
                a, b = old
                for probe in (a + (b - a) / 3, a + (b - a) * (2 / 3)):
                    if not low < probe < high:
                        continue
                    tag, point = scan(probe)
                    if tag == "clear":
                        low = probe
                    elif tag == "witness":
                        high = probe * point[1]
                if old == (low, high):
                    break
        if high - low <= tolerance:
            return "bracketed", (low, high)
        return "unresolved", None


def _case(space_y, time_z):
    net = np.zeros((4, 4, 3))
    net[:, :, 0] = np.linspace(-.6, .6, 4)[:, None]
    net[:, :, 1] = np.asarray(space_y)[:, None]
    net[:, :, 2] = np.asarray(time_z)[None, :]
    return net


def run_example():
    """Return verdicts for four synthetic motions with known controls."""
    cases = {
        "curved_centerline": _case((.5, .1, .1, .5), (0.,) * 4),
        "within_step_crossing": _case((0.,) * 4, (.5, .1, .1, .5)),
        "exact_tangency": _case((0.,) * 4, (.5, 1/6, 1/6, .5)),
        "strict_clearance": _case((.9, .85, .95, 1.), (.65, .71, .62, .67)),
    }
    return [
        {"case": name, "status": status, "witness": witness}
        for name, net in cases.items()
        for status, witness in [_classify(net, .25)]
    ]


def _first_entry_example():
    # y(t) = (t - .5)^2 - .04. This profile visits the sphere twice.
    net = _case((0.,) * 4, (.21, -37/300, -37/300, .21))
    radius = .01
    _, any_hit = _classify(net, radius)
    status, bracket = _first_entry(net, radius)
    return {"status": status, "first_entry_bracket": bracket,
            "any_hit_time": None if any_hit is None else any_hit[1]}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-entry", action="store_true",
                        help="show the first-entry bracket for a two-visit trajectory")
    args = parser.parse_args()
    print(json.dumps(_first_entry_example() if args.first_entry else run_example(),
                     indent=2, allow_nan=False))
