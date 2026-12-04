"""Yes/no signal detection: sensitivity (d') and response criterion (c).

Accuracy on a "yes" probe and its matched "no" probe mixes two things: how well the
model separates them (d') and how readily it says "yes" (c; negative = liberal). A
compression that only shifts the criterion moves the two accuracies in opposite
directions with little change in d'. Rates use the log-linear correction (add 0.5 to
each count and 1 to each total; Hautus 1995), so perfect rates stay finite. Ceiling
cells therefore have a capped d' that depends on the sample size: compare like with like.
"""
from __future__ import annotations

from statistics import NormalDist

_Z = NormalDist().inv_cdf


def detection_scores(hits, n_signal, false_alarms, n_noise):
    """d' and criterion c from counts of "yes" on signal and on noise trials."""
    for count, total in ((hits, n_signal), (false_alarms, n_noise)):
        if type(count) is not int or type(total) is not int or total < 1 or not 0 <= count <= total:
            raise ValueError("Counts must be integers with 0 <= count <= total and total >= 1")
    z_hit = _Z((hits + 0.5) / (n_signal + 1))
    z_false = _Z((false_alarms + 0.5) / (n_noise + 1))
    return {"hit_rate": hits / n_signal, "false_alarm_rate": false_alarms / n_noise,
            "d_prime": z_hit - z_false, "criterion": -(z_hit + z_false) / 2}


def scores_from_correct(signal_correct, noise_correct):
    """Detection scores from 0/1 correctness: correct signal = "yes", correct noise = "no"."""
    signal, noise = list(signal_correct), list(noise_correct)
    if any(v not in (0, 1) for v in signal + noise):
        raise ValueError("Correctness values must be 0 or 1")
    return detection_scores(sum(signal), len(signal), len(noise) - sum(noise), len(noise))
