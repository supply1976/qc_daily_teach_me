"""Day 104: Sequential syndrome-likelihood detection of quantum-noise drift."""

from itertools import product

import numpy as np

from day94_mixture_importance_sampling import burst_masks
from day96_noise_aware_ml_decoder import (
    error_probability,
    maximum_likelihood_correction,
    qiskit_recovery_fidelity,
    syndrome_candidates,
)


def syndrome_distribution(
    distance,
    iid_error_rate,
    burst_rate,
    allowed_bursts,
):
    """Marginalize hidden physical errors to obtain observable P(s)."""
    syndromes = list(product((0, 1), repeat=distance - 1))
    probabilities = np.empty(len(syndromes), dtype=float)
    for index, syndrome_bits in enumerate(syndromes):
        probabilities[index] = sum(
            error_probability(
                candidate,
                distance,
                iid_error_rate,
                burst_rate,
                allowed_bursts,
            )
            for candidate in syndrome_candidates(syndrome_bits)
        )
    probabilities /= np.sum(probabilities)
    return syndromes, probabilities


def page_cusum(log_likelihood_increments, threshold):
    """Reset negative evidence and alarm when accumulated evidence is large."""
    statistic = 0.0
    path = []
    alarm_time = None
    for time_index, increment in enumerate(log_likelihood_increments, start=1):
        statistic = max(0.0, statistic + float(increment))
        path.append(statistic)
        if alarm_time is None and statistic >= threshold:
            alarm_time = time_index
    return np.array(path), alarm_time


def sample_indices(probabilities, count, rng):
    return rng.choice(len(probabilities), size=count, p=probabilities)


def monte_carlo_performance(
    source_probability,
    target_probability,
    log_ratio,
    threshold,
    trials,
    no_drift_length,
    change_time,
    post_change_length,
    rng,
):
    """Estimate finite-window false alarms and post-change detection delay."""
    false_alarms = 0
    for _ in range(trials):
        indices = sample_indices(source_probability, no_drift_length, rng)
        _, alarm = page_cusum(log_ratio[indices], threshold)
        false_alarms += alarm is not None

    premature_alarms = 0
    delays = []
    missed = 0
    for _ in range(trials):
        before = sample_indices(source_probability, change_time, rng)
        after = sample_indices(target_probability, post_change_length, rng)
        indices = np.concatenate([before, after])
        _, alarm = page_cusum(log_ratio[indices], threshold)
        if alarm is None:
            missed += 1
        elif alarm <= change_time:
            premature_alarms += 1
        else:
            delays.append(alarm - change_time)

    return {
        "false_alarm_probability": false_alarms / trials,
        "premature_probability": premature_alarms / trials,
        "detection_probability": len(delays) / trials,
        "miss_probability": missed / trials,
        "median_delay": float(np.median(delays)),
        "mean_delay": float(np.mean(delays)),
    }


def main():
    distance = 7
    burst_length = 4
    source_parameters = (0.20, 0.05)
    target_parameters = (0.25, 0.10)
    threshold = 6.0
    change_time = 200
    stream_length = 1_200
    rng_path = np.random.default_rng(10401)
    rng_monte_carlo = np.random.default_rng(10402)

    allowed_bursts = frozenset(
        int(mask) for mask in burst_masks(distance, burst_length)
    )
    syndromes, source_probability = syndrome_distribution(
        distance,
        source_parameters[0],
        source_parameters[1],
        allowed_bursts,
    )
    _, target_probability = syndrome_distribution(
        distance,
        target_parameters[0],
        target_parameters[1],
        allowed_bursts,
    )
    log_ratio = np.log(target_probability / source_probability)

    source_drift = float(np.sum(source_probability * log_ratio))
    target_drift = float(np.sum(target_probability * log_ratio))
    kl_source_target = -source_drift
    kl_target_source = target_drift

    before = sample_indices(source_probability, change_time, rng_path)
    after = sample_indices(
        target_probability,
        stream_length - change_time,
        rng_path,
    )
    observed_indices = np.concatenate([before, after])
    cusum_path, alarm_time = page_cusum(
        log_ratio[observed_indices],
        threshold,
    )

    performance = monte_carlo_performance(
        source_probability,
        target_probability,
        log_ratio,
        threshold,
        trials=2_000,
        no_drift_length=500,
        change_time=change_time,
        post_change_length=1_000,
        rng=rng_monte_carlo,
    )

    print("Sequential likelihood-ratio detection of quantum-noise drift")
    print(
        "source noise (p, r):        "
        f"({source_parameters[0]:.3f}, {source_parameters[1]:.3f})"
    )
    print(
        "target noise (p, r):        "
        f"({target_parameters[0]:.3f}, {target_parameters[1]:.3f})"
    )
    print(f"CUSUM threshold h:           {threshold:.3f}")
    print(f"D_KL(source || target):      {kl_source_target:.9f} nat")
    print(f"D_KL(target || source):      {kl_target_source:.9f} nat")
    print(f"E_source[log P1/P0]:         {source_drift:+.9f}")
    print(f"E_target[log P1/P0]:         {target_drift:+.9f}")

    print("\nOne reproducible syndrome stream")
    print(f"true change time:             {change_time}")
    print(f"alarm time:                   {alarm_time}")
    print(f"detection delay:              {alarm_time - change_time}")
    print("time       CUSUM")
    print("-" * 24)
    checkpoint_times = (1, 50, 100, 150, 200, 240, 280, 300, alarm_time)
    for time_index in checkpoint_times:
        print(f"{time_index:4d}       {cusum_path[time_index - 1]:.9f}")

    print("\nMonte Carlo operating characteristics (2,000 trials)")
    print(
        "false alarm within 500 source rounds: "
        f"{performance['false_alarm_probability']:.3%}"
    )
    print(
        "premature alarm before change:        "
        f"{performance['premature_probability']:.3%}"
    )
    print(
        "post-change detection probability:    "
        f"{performance['detection_probability']:.3%}"
    )
    print(
        "miss probability within 1,000 rounds: "
        f"{performance['miss_probability']:.3%}"
    )
    print(
        "median / mean detection delay:         "
        f"{performance['median_delay']:.1f} / "
        f"{performance['mean_delay']:.1f} rounds"
    )

    most_sensitive_index = int(np.argmax(log_ratio))
    sensitive_syndrome = syndromes[most_sensitive_index]
    candidates = syndrome_candidates(sensitive_syndrome)
    correction, _, _ = maximum_likelihood_correction(
        sensitive_syndrome,
        source_parameters[0],
        source_parameters[1],
        allowed_bursts,
    )
    true_burst = 0b0001111
    fidelity = qiskit_recovery_fidelity(
        distance,
        true_burst,
        correction,
    )

    print("\nMost drift-sensitive observable syndrome")
    print(f"syndrome:                     {''.join(map(str, sensitive_syndrome))}")
    print(
        "compatible errors:          "
        f"{candidates[0]:07b}, {candidates[1]:07b}"
    )
    print(
        "P_source(s) -> P_target(s): "
        f"{source_probability[most_sensitive_index]:.9f} -> "
        f"{target_probability[most_sensitive_index]:.9f}"
    )
    print(
        "single-round log evidence:  "
        f"{log_ratio[most_sensitive_index]:+.9f}"
    )
    print(f"source-model correction:      {correction:07b}")
    print(f"Qiskit burst fidelity:        {fidelity:.9f}")

    print("\nInterpretation")
    print(
        "Before drift the expected log-likelihood increment is negative, "
        "so Page CUSUM repeatedly resets to zero."
    )
    print(
        "After drift the expected increment equals D_KL(P1 || P0)>0, "
        "so evidence accumulates until the alarm threshold is crossed."
    )


if __name__ == "__main__":
    main()
