"""Day 105: Multi-hypothesis GLR-CUSUM for unknown quantum-noise drift."""

import numpy as np

from day94_mixture_importance_sampling import burst_masks
from day96_noise_aware_ml_decoder import (
    maximum_likelihood_correction,
    qiskit_recovery_fidelity,
    syndrome_candidates,
)
from day104_sequential_noise_drift_detection import syndrome_distribution


def multi_cusum(observed_indices, log_ratio_table, threshold):
    """Run one Page CUSUM per candidate alternative."""
    statistics = np.zeros(log_ratio_table.shape[0], dtype=float)
    maximum_path = []
    alarm_time = None
    alarm_model = None

    for time_index, syndrome_index in enumerate(observed_indices, start=1):
        statistics = np.maximum(
            0.0,
            statistics + log_ratio_table[:, syndrome_index],
        )
        maximum_path.append(float(np.max(statistics)))
        if alarm_time is None and np.max(statistics) >= threshold:
            alarm_time = time_index
            alarm_model = int(np.argmax(statistics))

    return np.array(maximum_path), alarm_time, alarm_model


def maximum_likelihood_model(observed_indices, log_probability_table):
    """Estimate the stationary model from a post-alarm observation window."""
    log_likelihoods = np.sum(
        log_probability_table[:, observed_indices],
        axis=1,
    )
    return int(np.argmax(log_likelihoods)), log_likelihoods


def sample_stream(
    source_probability,
    target_probability,
    change_time,
    post_change_length,
    rng,
):
    before = rng.choice(
        len(source_probability),
        size=change_time,
        p=source_probability,
    )
    after = rng.choice(
        len(target_probability),
        size=post_change_length,
        p=target_probability,
    )
    return np.concatenate([before, after])


def monte_carlo_performance(
    source_probability,
    target_probability,
    log_ratio_table,
    log_probability_table,
    true_model_index,
    threshold,
    trials,
    change_time,
    post_change_length,
    identification_window,
    rng,
):
    false_alarms = 0
    premature = 0
    misses = 0
    delays = []
    trigger_correct = 0
    refined_correct = 0

    for _ in range(trials):
        no_drift = rng.choice(
            len(source_probability),
            size=500,
            p=source_probability,
        )
        _, alarm, _ = multi_cusum(
            no_drift,
            log_ratio_table,
            threshold,
        )
        false_alarms += alarm is not None

        stream = sample_stream(
            source_probability,
            target_probability,
            change_time,
            post_change_length,
            rng,
        )
        _, alarm, trigger_model = multi_cusum(
            stream,
            log_ratio_table,
            threshold,
        )
        if alarm is None:
            misses += 1
        elif alarm <= change_time:
            premature += 1
        else:
            delays.append(alarm - change_time)
            trigger_correct += trigger_model == true_model_index
            window = stream[
                alarm:min(alarm + identification_window, len(stream))
            ]
            refined_model, _ = maximum_likelihood_model(
                window,
                log_probability_table,
            )
            refined_correct += refined_model == true_model_index

    detected = len(delays)
    return {
        "false_alarm": false_alarms / trials,
        "premature": premature / trials,
        "miss": misses / trials,
        "detection": detected / trials,
        "median_delay": float(np.median(delays)),
        "mean_delay": float(np.mean(delays)),
        "trigger_accuracy": trigger_correct / detected,
        "refined_accuracy": refined_correct / detected,
    }


def main():
    distance = 7
    burst_length = 4
    source_parameters = (0.20, 0.05)
    true_target = (0.30, 0.15)
    candidate_parameters = [
        (iid_rate, burst_rate)
        for iid_rate in (0.25, 0.30, 0.35)
        for burst_rate in (0.05, 0.15, 0.25)
    ]
    threshold = 10.0
    change_time = 200
    post_change_length = 1_200
    identification_window = 200
    rng_path = np.random.default_rng(10501)
    rng_monte_carlo = np.random.default_rng(10502)

    allowed_bursts = frozenset(
        int(mask) for mask in burst_masks(distance, burst_length)
    )
    syndromes, source_probability = syndrome_distribution(
        distance,
        source_parameters[0],
        source_parameters[1],
        allowed_bursts,
    )
    candidate_probability = np.array([
        syndrome_distribution(
            distance,
            iid_rate,
            burst_rate,
            allowed_bursts,
        )[1]
        for iid_rate, burst_rate in candidate_parameters
    ])
    true_model_index = candidate_parameters.index(true_target)
    target_probability = candidate_probability[true_model_index]
    log_probability_table = np.log(candidate_probability)
    log_ratio_table = np.log(
        candidate_probability / source_probability[None, :]
    )

    stream = sample_stream(
        source_probability,
        target_probability,
        change_time,
        post_change_length,
        rng_path,
    )
    maximum_path, alarm_time, trigger_model = multi_cusum(
        stream,
        log_ratio_table,
        threshold,
    )
    identification_data = stream[
        alarm_time:min(
            alarm_time + identification_window,
            len(stream),
        )
    ]
    refined_model, refined_log_likelihoods = maximum_likelihood_model(
        identification_data,
        log_probability_table,
    )

    performance = monte_carlo_performance(
        source_probability,
        target_probability,
        log_ratio_table,
        log_probability_table,
        true_model_index,
        threshold,
        trials=2_000,
        change_time=change_time,
        post_change_length=post_change_length,
        identification_window=identification_window,
        rng=rng_monte_carlo,
    )

    print("Multi-hypothesis GLR-CUSUM for unknown quantum-noise drift")
    print(
        "source noise (p, r):          "
        f"({source_parameters[0]:.3f}, {source_parameters[1]:.3f})"
    )
    print(
        "hidden target (p, r):         "
        f"({true_target[0]:.3f}, {true_target[1]:.3f})"
    )
    print(f"number of candidate models:   {len(candidate_parameters)}")
    print(f"shared alarm threshold:        {threshold:.3f}")

    print("\nOne reproducible drift sequence")
    print(f"true change time:               {change_time}")
    print(f"alarm time / delay:             {alarm_time} / {alarm_time - change_time}")
    print(
        "model winning at alarm:       "
        f"{candidate_parameters[trigger_model]}"
    )
    print(
        f"ML model after {identification_window} extra rounds: "
        f"{candidate_parameters[refined_model]}"
    )
    print(f"maximum CUSUM at alarm:         {maximum_path[alarm_time - 1]:.9f}")

    print("\nTop post-alarm parameter hypotheses")
    print("rank     p       r       relative log likelihood")
    print("-" * 54)
    order = np.argsort(refined_log_likelihoods)[::-1]
    best_value = refined_log_likelihoods[order[0]]
    for rank, model_index in enumerate(order[:5], start=1):
        iid_rate, burst_rate = candidate_parameters[model_index]
        print(
            f"{rank:4d}   {iid_rate:.3f}   {burst_rate:.3f}"
            f"       {refined_log_likelihoods[model_index] - best_value:+.6f}"
        )

    print("\nMonte Carlo performance (2,000 trials)")
    print(f"false alarm within 500 rounds:  {performance['false_alarm']:.3%}")
    print(f"premature alarm probability:    {performance['premature']:.3%}")
    print(f"post-change detection rate:     {performance['detection']:.3%}")
    print(f"miss rate within 1,200 rounds:  {performance['miss']:.3%}")
    print(
        "median / mean delay:          "
        f"{performance['median_delay']:.1f} / "
        f"{performance['mean_delay']:.1f} rounds"
    )
    print(
        "exact target ID at alarm:     "
        f"{performance['trigger_accuracy']:.3%}"
    )
    print(
        f"target ID after +{identification_window} rounds: "
        f"{performance['refined_accuracy']:.3%}"
    )

    true_log_ratio = log_ratio_table[true_model_index]
    sensitive_index = int(np.argmax(true_log_ratio))
    sensitive_syndrome = syndromes[sensitive_index]
    compatible = syndrome_candidates(sensitive_syndrome)
    correction, _, _ = maximum_likelihood_correction(
        sensitive_syndrome,
        source_parameters[0],
        source_parameters[1],
        allowed_bursts,
    )
    true_burst = 0b0001111

    print("\nMost target-sensitive syndrome")
    print(f"syndrome:                       {''.join(map(str, sensitive_syndrome))}")
    print(
        "compatible errors:            "
        f"{compatible[0]:07b}, {compatible[1]:07b}"
    )
    print(
        "P_source(s) -> P_target(s):   "
        f"{source_probability[sensitive_index]:.9f} -> "
        f"{target_probability[sensitive_index]:.9f}"
    )
    print(
        "single-round log evidence:    "
        f"{true_log_ratio[sensitive_index]:+.9f}"
    )
    print(f"source-model correction:        {correction:07b}")
    print(
        "Qiskit burst fidelity:          "
        f"{qiskit_recovery_fidelity(distance, true_burst, correction):.9f}"
    )

    print("\nInterpretation")
    print(
        "Parallel CUSUMs detect an unknown change quickly, but the first "
        "threshold winner is biased toward an overly extreme model."
    )
    print(
        "A separate post-alarm estimation window sharply improves parameter "
        "identification: detection and estimation are different tasks."
    )


if __name__ == "__main__":
    main()
