def axis_values(top):
    out = {top}
    k = 1
    while k <= top:
        out.add(k)
        if 3 * k // 2 <= top and k >= 2:
            out.add(3 * k // 2)
        k *= 2
    return sorted(out)


def size_grid(max_m, per_octave=4, unit=1):
    out, k = set(), 0
    while round(2 ** (k / per_octave)) <= max_m:
        out.add(max(unit, round(2 ** (k / per_octave) / unit) * unit))
        k += 1
    return sorted(out | {max_m // unit * unit})
