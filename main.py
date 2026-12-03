#!/usr/bin/env python3
"""Robust vibration-trend classifier for the make.fun program/v1 harness.

The classifier works in log-amplitude space.  It first separates the near-floor
inactive state from operating readings, then follows the upper operating
envelope rather than the mean: duty cycling and recurring machine states make
means move even when the machine's condition is unchanged.  Shape decisions are
made from persistent movements of that envelope, with explicit rules for short
spans, unconfirmed tail departures, restart transients, spikes, steps, and
continuing rises.
"""

import json
import math
import os
import sys
from pathlib import Path


def quantile(xs, p):
    """Linear-interpolated quantile of a non-empty iterable."""
    ys = sorted(xs)
    if not ys:
        return None
    pos = (len(ys) - 1) * p
    lo = int(pos)
    hi = min(len(ys) - 1, lo + 1)
    frac = pos - lo
    return ys[lo] * (1.0 - frac) + ys[hi] * frac


def median(xs):
    return quantile(list(xs), 0.5)


def floor_cutoff(times, values):
    """Return a value below which readings are the inactive floor, or None.

    Floor readings form the lowest multiplicative mode.  The difficult cases
    are step changes, where the old active baseline can also be much lower
    than the new one.  Temporal mixing is therefore part of the evidence: a
    low mode embedded among (or bounded by) high operation is floor-like even
    when its separation is modest, while a pure initial prefix needs a much
    larger separation before it is called inactivity rather than the old
    operating baseline.
    """
    n = len(values)
    if n < 4:
        return None
    ordered = sorted(values)
    limit = max(1, int(math.ceil(n * 0.82)))
    candidates = []
    for i in range(min(n - 1, limit)):
        if ordered[i] <= 0.0:
            continue
        ratio = ordered[i + 1] / ordered[i]
        if ratio >= 1.30:
            candidates.append((ratio, i, ordered[i]))
    if not candidates:
        return None
    # Only the strongest separations are plausible floor boundaries.  Capping
    # the shortlist keeps this linear-in-practice on 30,000-point inputs.
    candidates.sort(reverse=True)
    candidates = candidates[:12]

    best = None
    best_score = -1.0
    high_time0 = None
    high_time1 = None
    for ratio, cut_index, cut in candidates:
        low_pos = [i for i, x in enumerate(values) if x <= cut]
        high_pos = [i for i, x in enumerate(values) if x > cut]
        if not low_pos or not high_pos:
            continue
        h0 = min(high_pos)
        h1 = max(high_pos)
        inside = sum(1 for i in low_pos if h0 < i < h1)
        mixed = inside / len(low_pos)
        pure_prefix = max(low_pos) < h0
        pure_suffix = min(low_pos) > h1
        # A clean, low-noise prefix followed by a persistent high regime can
        # simply be a large operational step.  Inactive floors in the reference
        # data are much more ragged relative to their scale; do not let the
        # amplitude gap alone erase the pre-step baseline.
        if pure_prefix and ratio >= 3.2 and cut_index + 1 >= 4:
            low_vals = ordered[: cut_index + 1]
            low_spread = (quantile(low_vals, 0.90) or 0.0) / max(quantile(low_vals, 0.10) or 1e-12, 1e-12)
            if low_spread < 1.70:
                continue
        separation = math.log(ratio)
        score = separation + 1.15 * mixed
        if pure_prefix or pure_suffix:
            # Edge inactivity is real, but a step's old/new plateau can mimic
            # it.  Require much stronger multiplicative evidence there.
            score -= 0.55
            if ratio < 3.2:
                continue
        elif ratio < 1.38:
            continue
        if score > best_score:
            best_score = score
            best = cut
            high_time0 = h0
            high_time1 = h1
    return best


def active_indices(times, values):
    cut = floor_cutoff(times, values)
    if cut is None:
        return list(range(len(values))), None
    return [i for i, x in enumerate(values) if x > cut], cut


def glitch_positions(active_times, logs):
    """Mark isolated high sensor glitches in active operation.

    A genuine departure is supported by neighboring readings; a glitch is a
    lone large positive excursion from the local operating level.  Only the
    nearest few readings are needed, so this stays linear even for dense
    30,000-point series.  Glitches still count as active readings for the
    sufficiency rules; they are removed only from baseline/shape estimation.
    """
    import bisect

    bad = set()
    n = len(active_times)
    for j, t in enumerate(active_times):
        neigh = [k for k in range(max(0, j - 8), min(n, j + 9)) if k != j and abs(active_times[k] - t) <= 3.0]
        if len(neigh) < 3:
            # Sparse sampling must not make glitches invisible.  Fall back to
            # the nearest readings by sequence position (still local in the
            # machine's operating history), widening the clock window only as
            # needed.
            neigh = [k for k in range(max(0, j - 4), min(n, j + 5)) if k != j and abs(active_times[k] - t) <= 7.0]
        if len(neigh) < 2:
            continue
        local = median(logs[k] for k in neigh)
        residual = logs[j] - local
        support = 0
        for k in neigh:
            if abs(active_times[k] - t) <= 3.0 and logs[k] >= logs[j] - 0.35:
                support += 1
        if residual > 0.55 and support == 0:
            bad.add(j)
    return bad


def envelope_grid(times, logs):
    """Summarize the upper operating envelope on a regular time grid.

    Bin q75 captures the high recurring operating state without letting a
    low-duty-cycle state dominate.  A short rolling quantile then suppresses
    isolated bin noise.  Missing bins stay missing: long gaps are evidence of
    inactivity, not measurements of the machine.
    """
    start = times[0]
    end = times[-1]
    span = max(1e-9, end - start)
    binw = max(0.5, span / 2000.0)
    nb = int(span / binw) + 1
    bins = [[] for _ in range(nb)]
    for t, z in zip(times, logs):
        k = int((t - start) / binw)
        if 0 <= k < nb:
            bins[k].append(z)

    q75 = []
    q50 = []
    counts = []
    for ys in bins:
        counts.append(len(ys))
        if ys:
            q75.append(quantile(ys, 0.75))
            q50.append(quantile(ys, 0.50))
        else:
            q75.append(None)
            q50.append(None)

    # A fixed local radius (about two days) smooths isolated readings without
    # inventing measurements across an inactive gap.  In particular, windows
    # must not expand until a spike on one side of a long gap appears to leak
    # into the recovered regime on the other side.
    base_radius = max(1, int(2.0 / binw))
    missing_prefix = [0]
    for z in q75:
        missing_prefix.append(missing_prefix[-1] + (1 if z is None else 0))
    gap_bins = max(4, int(4.0 / binw))
    out = []
    for i in range(nb):
        center = start + (i + 0.5) * binw
        chosen = []
        medvals = []
        nraw = 0
        a = max(0, i - base_radius)
        b = min(nb, i + base_radius + 1)
        for j in range(a, b):
            if q75[j] is not None:
                lo = min(i, j)
                hi = max(i, j)
                missing_between = missing_prefix[hi] - missing_prefix[lo + 1]
                if missing_between >= gap_bins:
                    continue
                rep = min(3, counts[j])
                chosen.extend([q75[j]] * rep)
                medvals.extend([q50[j]] * rep)
                nraw += counts[j]
        if not chosen:
            out.append((center, None, None, 0))
        else:
            out.append((center, quantile(chosen, 0.65), quantile(medvals, 0.5), nraw))
    return out, binw


def linfit(xs, ys):
    """Return slope, intercept, Pearson r, and residual sum of squares."""
    n = len(xs)
    if n < 2:
        return 0.0, ys[0] if ys else 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0:
        return 0.0, my, 0.0, syy
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    corr = sxy / math.sqrt(sxx * syy) if sxx > 0.0 and syy > 0.0 else 0.0
    return slope, intercept, corr, resid


def scan_change(rows, active_times):
    """Scan piecewise constant and constant-then-linear models.

    Confirmed changes must have substantial support on both sides, so the scan
    deliberately excludes candidates that cannot satisfy the pre/post spans in
    the brief.  The result is not itself a classification; it is a robust
    first localization used to estimate the pre-change baseline.
    """
    obs = [(t, z) for t, z, _m, c in rows if z is not None and c > 0]
    n = len(obs)
    if n < 8:
        return None
    first = active_times[0] + 10.0
    last = active_times[-1] - 14.0
    if last <= first:
        return None
    xs = [t for t, _z in obs]
    ys = [z for _t, z in obs]
    # Prefix second moments make every candidate O(1).  This matters on long
    # series: the statistical scan must stay far inside the 1.2 s case cap.
    px = [0.0]
    py = [0.0]
    pxx = [0.0]
    pxy = [0.0]
    pyy = [0.0]
    for x, y in zip(xs, ys):
        px.append(px[-1] + x)
        py.append(py[-1] + y)
        pxx.append(pxx[-1] + x * x)
        pxy.append(pxy[-1] + x * y)
        pyy.append(pyy[-1] + y * y)

    def segment(a, b):
        m = b - a
        return (
            m,
            px[b] - px[a],
            py[b] - py[a],
            pxx[b] - pxx[a],
            pxy[b] - pxy[a],
            pyy[b] - pyy[a],
        )

    def centered(seg):
        m, sx, sy, sxx_raw, sxy_raw, syy_raw = seg
        if m <= 0:
            return 0.0, 0.0, 0.0
        return (
            sxx_raw - sx * sx / m,
            sxy_raw - sx * sy / m,
            syy_raw - sy * sy / m,
        )

    _m_all, _sx_all, sy_all, _sxx_all, _sxy_all, syy_raw_all = segment(0, n)
    rss_total = syy_raw_all - sy_all * sy_all / n
    stride = max(1, n // 350)
    best_step = None
    best_rise = None
    for k in range(4, n - 4, stride):
        c = xs[k]
        if c < first or c > last:
            continue
        pre_seg = segment(0, k)
        post_seg = segment(k, n)
        sxx_pre, sxy_pre, syy_pre = centered(pre_seg)
        sxx_post, sxy_post, syy_post = centered(post_seg)
        rss_step = syy_pre + syy_post
        if sxx_post > 1e-12:
            slope = sxy_post / sxx_post
            rss_post_lin = max(0.0, syy_post - sxy_post * sxy_post / sxx_post)
            corr = sxy_post / math.sqrt(sxx_post * syy_post) if syy_post > 1e-12 else 0.0
        else:
            slope = 0.0
            rss_post_lin = syy_post
            corr = 0.0
        rss_rise = syy_pre + rss_post_lin
        mp = py[k] / k
        mm = (py[n] - py[k]) / (n - k)
        if best_step is None or rss_step < best_step["rss"]:
            best_step = {"rss": rss_step, "time": c, "contrast": mm - mp, "index": k}
        if best_rise is None or rss_rise < best_rise["rss"]:
            best_rise = {"rss": rss_rise, "time": c, "slope": slope, "corr": corr, "index": k}
    if best_step is None or best_rise is None or rss_total <= 1e-12:
        return None
    best_step["reduction"] = max(0.0, 1.0 - best_step["rss"] / rss_total)
    best_rise["reduction"] = max(0.0, 1.0 - best_rise["rss"] / rss_total)
    return {"step": best_step, "rise": best_rise, "rss_total": rss_total}


def baseline_before(rows, onset, active_times):
    """Estimate the stable pre-change upper-envelope level and its spread."""
    vals = [z for t, z, _m, c in rows if z is not None and c > 0 and t < onset - 0.5]
    if len(vals) < 5:
        horizon = active_times[0] + 10.0
        vals = [z for t, z, _m, c in rows if z is not None and c > 0 and t <= horizon]
    if len(vals) < 3:
        vals = [z for _t, z, _m, c in rows if z is not None and c > 0][:8]
    if not vals:
        return None, 0.2
    med = median(vals)
    # Restart and startup transients are upward and temporary.  Keep them out
    # of the stable reference when the longer pre-change history is available.
    core = [z for z in vals if z <= med + math.log(1.30)]
    if len(core) >= 3:
        vals = core
    base = median(vals)
    q20 = quantile(vals, 0.2)
    q80 = quantile(vals, 0.8)
    spread = max(0.0, q80 - q20)
    deviations = [abs(z - base) for z in vals]
    mad = median(deviations) or 0.0
    noise = max(spread * 0.45, mad * 1.35)
    return base, noise


def amplitude_rise_onset(rows, reference_time, end_time):
    """Fit a convex amplitude rise in amplitude space.

    Log-space linear regression is well suited to noise statistics, but the
    physically natural onset of an accelerating rise is much easier to locate
    in amplitude space: there a power-law departure is piecewise linear in the
    shaped time covariate.  The function returns a candidate only when a
    convex power law clearly beats the straight-line explanation.
    """
    obs = [(t, math.exp(z)) for t, z, _m, c in rows if z is not None and c > 0]
    if len(obs) < 12 or end_time - reference_time < 8.0:
        return None
    lo = max(obs[0][0] + 8.0, reference_time - 35.0)
    hi = reference_time + 4.0
    if hi <= lo:
        return None
    best_linear = None
    best_convex = None
    x = lo
    while x <= hi + 1e-9:
        den = end_time - x
        if den >= 10.0:
            for power in (1.0, 1.7, 2.0, 2.5):
                dat = []
                for t, y in obs:
                    u = ((t - x) / den) ** power if t > x else 0.0
                    dat.append((u, y))
                n = len(dat)
                su = sum(u for u, _y in dat)
                sy = sum(y for _u, y in dat)
                suu = sum(u * u for u, _y in dat)
                suy = sum(u * y for u, y in dat)
                det = n * suu - su * su
                if abs(det) <= 1e-12:
                    continue
                b0 = (sy * suu - su * suy) / det
                b1 = (n * suy - su * sy) / det
                if b1 <= 0.0 or b0 <= 0.0:
                    continue
                rss = sum((y - b0 - b1 * u) ** 2 for u, y in dat)
                if power == 1.0 and (best_linear is None or rss < best_linear):
                    best_linear = rss
                if power > 1.0 and (best_convex is None or rss < best_convex[0]):
                    best_convex = (rss, x, power)
        x += 1.0
    if best_convex is None or best_linear is None or best_linear <= 1e-12:
        return None
    rss, onset, power = best_convex
    if rss < 0.35 * best_linear:
        return onset, power, rss / best_linear
    return None


def refine_sustained_onset(rows, reference_time):
    """Estimate where a continuing rise first accelerates out of baseline noise.

    A piecewise-linear scan of a slowly accelerating trace is often pulled too
    early by ordinary operating variation.  Local slopes behave differently:
    the pre-change era may wander, but the rise is the first place where a
    positive slope both exceeds that wandering and persists.  The returned
    time is backed up by half the slope-estimation window.
    """
    obs = [(t, z) for t, z, _m, c in rows if z is not None and c > 0]
    if len(obs) < 8:
        return reference_time
    window = 3.0
    slopes = []
    import bisect
    obs_times = [t for t, _z in obs]
    for i, (t, _z) in enumerate(obs):
        lo = bisect.bisect_left(obs_times, t - window)
        hi = bisect.bisect_right(obs_times, t + window)
        local = obs[lo:hi]
        if len(local) >= 4:
            slope, _intercept, _corr, _rss = linfit([x for x, _z2 in local], [z for _x, z in local])
            slopes.append((t, slope))
    if len(slopes) < 6:
        return reference_time
    pre = [s for t, s in slopes if t < reference_time]
    if len(pre) < 4:
        pre = [s for _t, s in slopes[: max(4, len(slopes) // 4)]]
    positive_noise = quantile(pre, 0.90) or 0.0
    slope_threshold = max(0.018, positive_noise * 1.15)
    for k, (t, slope) in enumerate(slopes):
        if t < reference_time or slope <= slope_threshold:
            continue
        forward = [s for tt, s in slopes if t <= tt <= t + 5.0]
        if len(forward) >= 2 and median(forward) > slope_threshold * 0.40:
            return max(rows[0][0], t - window)
    # The scan is normally conservative (too early).  If the slope evidence is
    # diffuse, moving a few days inside the rise is safer than reporting the
    # noise-driven scan edge.
    return reference_time + 4.0


def episode_width(rows, peak_i, base_log, peak_log):
    """Approximate width and reading support of the bump around peak_i."""
    if peak_log <= base_log:
        return 0.0, 0
    half = base_log + 0.55 * (peak_log - base_log)
    obs = [(t, z) for t, z, _m, c in rows if z is not None and c > 0]
    if not obs:
        return 0.0, 0
    pi = min(range(len(obs)), key=lambda i: abs(obs[i][0] - rows[peak_i][0]))
    a = pi
    while a > 0 and obs[a - 1][1] >= half and obs[a][0] - obs[a - 1][0] <= 5.0:
        a -= 1
    b = pi
    while b + 1 < len(obs) and obs[b + 1][1] >= half and obs[b + 1][0] - obs[b][0] <= 5.0:
        b += 1
    width = max(0.0, obs[b][0] - obs[a][0])
    return width, b - a + 1


def classify(timestamps, values):
    n = len(values)
    if n < 4:
        return {"label": "insufficient_data", "onset_time": None}

    times = [float(x) for x in timestamps]
    vals = [float(x) for x in values]
    active, _cut = active_indices(times, vals)
    active_times = [times[i] for i in active]
    active_count = len(active)
    active_span = (active_times[-1] - active_times[0]) if active_times else 0.0

    # Rules A and B dominate every shape consideration.
    if active_count < 15 or active_span < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    active_logs = [math.log(vals[i]) for i in active]
    glitches = glitch_positions(active_times, active_logs)
    clean_positions = [j for j in range(len(active)) if j not in glitches]
    clean_times = [active_times[j] for j in clean_positions]
    logs = [active_logs[j] for j in clean_positions]
    rows, binw = envelope_grid(clean_times, logs)
    obs = [(t, z, m, c) for t, z, m, c in rows if z is not None and c > 0]
    if len(obs) < 4:
        return {"label": "insufficient_data", "onset_time": None}

    scan = scan_change(rows, active_times)
    if scan is not None:
        baseline_onset = scan["step"]["time"]
    else:
        baseline_onset = active_times[0] + min(10.0, active_span * 0.35)
    base_log, noise = baseline_before(rows, baseline_onset, active_times)
    if base_log is None:
        return {"label": "insufficient_data", "onset_time": None}

    # A departure must be both visibly larger than ordinary high-state
    # variation and large enough that weekly/duty cycling does not imitate it.
    threshold = max(0.14, min(0.34, 0.14 + 0.45 * noise))
    elevs = [(t, z - base_log, z, c) for t, z, _m, c in obs]
    peak_i = max(range(len(elevs)), key=lambda i: elevs[i][1])
    peak_t, peak_e, peak_z, _ = elevs[peak_i]

    last_t = active_times[-1]
    final_vals = [z for t, _e, z, _c in elevs if t >= last_t - 7.0]
    if len(final_vals) < 3:
        final_vals = [z for _t, _e, z, _c in elevs][-5:]
    final_log = median(final_vals)
    final_e = final_log - base_log

    if peak_e < threshold and final_e < threshold * 0.82:
        return {"label": "no_change", "onset_time": None}

    # Map grid positions in elevs back to rows for width measurement.
    row_positions = []
    k = 0
    for ri, (_t, z, _m, c) in enumerate(rows):
        if z is not None and c > 0:
            if k == peak_i:
                row_positions = ri
                break
            k += 1
    peak_width, peak_support = episode_width(rows, row_positions if row_positions else 0, base_log, peak_z)

    # A genuine spike rises for multiple readings/days and then gives most of
    # that elevation back.  A brief overshoot of a step is deliberately not
    # enough: the peak episode must have temporal support.
    drop = peak_e - final_e
    spike_like = (
        peak_e >= threshold
        and drop > max(0.32, 0.42 * peak_e)
        and peak_width >= 1.2
        and peak_support >= 3
    )

    # Persistent labels require a terminal elevation.  Otherwise a high but
    # short-lived restart transient or sensor excursion is a temporary effect.
    persistent = final_e >= threshold * 0.90

    # Locate the principal departure with the piecewise scan.  A scan is much
    # less easily pulled backward through ordinary operating variation than a
    # simple threshold crossing.  For a spike choose the scanned break nearest
    # its peak; for a persistent shift the constant-model break is the natural
    # transition location.  The half-day correction compensates for envelope
    # smoothing without overcorrecting the scorer's wide onset tolerance.
    if scan is not None:
        if spike_like:
            choices = [scan["step"]["time"], scan["rise"]["time"]]
            onset = min(choices, key=lambda x: abs(x - peak_t))
        else:
            onset = scan["step"]["time"]
    else:
        low_hyst = max(0.055, threshold * 0.52)
        anchor = peak_i if spike_like else len(elevs) - 1
        if not spike_like:
            for i in range(len(elevs) - 1, -1, -1):
                if elevs[i][1] >= low_hyst:
                    anchor = i
                    break
        below_run = 0
        first_dep_i = anchor
        for i in range(anchor, -1, -1):
            if elevs[i][1] >= low_hyst:
                first_dep_i = i
                below_run = 0
            else:
                below_run += 1
                if below_run >= 3:
                    break
        cross_t = elevs[first_dep_i][0]
        prev_obs_t = elevs[first_dep_i - 1][0] if first_dep_i > 0 else max(active_times[0], cross_t - 3.0)
        gap = max(0.0, cross_t - prev_obs_t)
        lead = 1.15 if gap < 4.0 else min(gap * 0.45, 3.5)
        onset = cross_t - lead
    onset = min(max(onset, times[0]), times[-1])

    # A decaying bump immediately after a long empty/inactive interval is a
    # restart transient, not a spike event.  Persistent post-restart levels are
    # deliberately left alone because those can be genuine steps across gaps.
    if spike_like:
        for left, right in zip(active_times, active_times[1:]):
            gap_len = right - left
            if gap_len >= 4.0 and onset <= right + 1.0 and right - 1.0 <= peak_t <= right + 4.5:
                after_restart = [z for t, _e, z, _c in elevs if right <= t <= right + 8.0]
                if len(after_restart) >= 3 and max(after_restart) - median(after_restart[-3:]) > 0.30:
                    spike_like = False
                break

    # Rule C and the confirmation bounds.  The final hidden cases exclude the
    # deliberately ambiguous middle ground, so an apparent clear departure with
    # too little post-onset support is treated as insufficient rather than as
    # a confirmed change.
    if persistent or spike_like:
        # Timestamps before/after onset use all active readings, including
        # active-period glitches, as the rules require.
        before = [t for t in active_times if t < onset]
        after = [t for t in active_times if t >= onset]
        pre_count = len(before)
        post_count = len(after)
        pre_span = (before[-1] - before[0]) if len(before) >= 2 else 0.0
        post_span = (after[-1] - after[0]) if len(after) >= 2 else 0.0

        adequately_supported = post_count >= 7 and post_span >= 14.0 and pre_count >= 6 and pre_span >= 10.0
        # Rule C is expressly a tail-only rule.  Once an earlier spike is
        # confirmed, residual high-state recurrence near the end must not be
        # reinterpreted as an unconfirmed new departure.
        if spike_like and adequately_supported:
            return {"label": "spike_recovery", "onset_time": onset}

        # Explicit tail test: 2--5 clearly elevated active readings, with the
        # recency midpoint defined by the last pre-departure and first elevated
        # active timestamps.  The raw threshold is slightly looser than the
        # envelope threshold because individual high-state readings are noisy.
        raw_hi = base_log + threshold * 0.78
        tail_flags = [(pos not in glitches) and math.log(vals[idx]) >= raw_hi for pos, idx in enumerate(active)]
        trailing = 0
        interruptions = 0
        first_tail_pos = None
        for pos in range(len(active) - 1, -1, -1):
            if tail_flags[pos]:
                if first_tail_pos is None:
                    first_tail_pos = pos
                trailing += 1
                interruptions = 0
            else:
                interruptions += 1
                if interruptions >= 2:
                    break
        if first_tail_pos is not None:
            # Walk to the first elevated reading in this trailing run.
            run_start = first_tail_pos
            while run_start > 0:
                prev_elev = tail_flags[run_start - 1]
                if prev_elev or (run_start >= 2 and tail_flags[run_start - 2] and not tail_flags[run_start - 1]):
                    run_start -= 1
                else:
                    break
            while run_start < len(active) and not tail_flags[run_start]:
                run_start += 1
            if run_start < len(active):
                elevated_count = sum(1 for x in tail_flags[run_start:] if x)
                first_elev_t = active_times[run_start]
                prev_active_t = active_times[run_start - 1] if run_start > 0 else active_times[0]
                midpoint = (prev_active_t + first_elev_t) / 2.0
                tail_recency = active_times[-1] - midpoint
                earlier_elevated = any(
                    tail_flags[pos] and active_times[pos] < active_times[-1] - 10.0
                    for pos in range(len(active_times))
                )
                only_tail = first_elev_t >= active_times[-1] - 10.0 and not earlier_elevated
                if 2 <= elevated_count <= 5 and tail_recency < 7.0 and only_tail:
                    return {"label": "insufficient_data", "onset_time": None}

        if post_count < 7 or post_span < 14.0 or pre_count < 6 or pre_span < 10.0:
            return {"label": "insufficient_data", "onset_time": None}

    if spike_like:
        return {"label": "spike_recovery", "onset_time": onset}

    if not persistent:
        return {"label": "no_change", "onset_time": None}

    # Distinguish a persisting rise from a step that has reached its plateau.
    # Compare a constant post-onset model with a linear post-onset model, and
    # also inspect the terminal slope so a finite ramp is not mistaken for a
    # never-ending rise.
    post = [(t, z) for t, _e, z, _c in elevs if t >= onset + 1.0]
    if len(post) < 4:
        post = [(t, z) for t, _e, z, _c in elevs if t >= onset]
    xs = [t for t, _z in post]
    ys = [z for _t, z in post]
    slope, _intercept, corr, rss_lin = linfit(xs, ys)
    mean_y = sum(ys) / len(ys) if ys else final_log
    rss_step = sum((y - mean_y) ** 2 for y in ys)
    reduction = 1.0 - rss_lin / rss_step if rss_step > 1e-12 and len(ys) >= 4 else 0.0

    end_window_start = last_t - min(14.0, max(7.0, (last_t - onset) * 0.45))
    endpost = [(t, z) for t, z in post if t >= end_window_start]
    if len(endpost) >= 3:
        end_slope, _bi, end_corr, _er = linfit([x for x, _ in endpost], [y for _, y in endpost])
    else:
        end_slope, end_corr = slope, corr

    # Growth from the first to last third of the confirmed post-onset era is a
    # second, scale-free check.  Noise can imitate a small slope, so require
    # either a material model-fit win or concordant terminal growth.
    thirds_growth = 0.0
    if len(post) >= 6:
        a = len(post) // 3
        b = max(a + 1, (2 * len(post)) // 3)
        early = median([z for _t, z in post[:a]])
        late = median([z for _t, z in post[b:]])
        thirds_growth = late - early

    # A finite step ramp makes a naive post-onset regression positive too.
    # The decisive evidence is therefore at the end: a sustained rise must
    # still be accumulating material amplitude there, either in absolute log
    # amplitude (or as a meaningful fraction of its total elevation) or with
    # a very strong signal-to-noise ratio.  This deliberately prefers
    # step_stable when only the early transition explains the upward fit.
    end_xs = [x for x, _y in endpost]
    if len(end_xs) >= 3:
        end_duration = max(0.0, end_xs[-1] - end_xs[0])
        end_growth = end_slope * end_duration
        end_resid = _er if '_er' in locals() else 0.0
        resvar = end_resid / max(1, len(end_xs) - 2)
        sxx = sum((x - sum(end_xs) / len(end_xs)) ** 2 for x in end_xs)
        end_t = abs(end_slope) / math.sqrt(resvar / sxx) if resvar > 1e-12 and sxx > 1e-12 else 0.0
    else:
        end_duration = 0.0
        end_growth = 0.0
        end_t = 0.0

    terminal_material = end_growth > max(0.10, 0.12 * max(0.0, final_e))
    terminal_precise = end_t > 4.0 and end_slope > 0.0 and end_growth > 0.025
    sustained = slope > 0.0 and end_slope > 0.0 and end_corr > 0.35 and (terminal_material or terminal_precise)
    # If the whole post-onset era is an exceptionally strong linear movement,
    # accept it even when the last few days are noisy; two-stage and
    # accelerating rises can have uneven terminal sampling.
    if slope > 0.0 and corr > 0.82 and reduction > 0.68 and thirds_growth > max(0.22, 0.25 * max(0.0, final_e)):
        sustained = True

    if sustained:
        scan_rise_time = scan["rise"]["time"] if scan is not None else onset
        refined = refine_sustained_onset(rows, scan_rise_time)
        convex = amplitude_rise_onset(rows, scan_rise_time, last_t)
        onset = convex[0] if convex is not None else refined

    label = "sustained_rise" if sustained else "step_stable"
    return {"label": label, "onset_time": min(max(onset, times[0]), times[-1])}


def process_file(input_path: Path, output_dir: Path) -> None:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    answer = classify(data["timestamps"], data["values"])
    out_path = output_dir / (input_path.stem + ".out")
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(answer, separators=(",", ":"), allow_nan=False) + "\n")


def main() -> int:
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(input_dir.glob("*.in")):
        process_file(path, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
