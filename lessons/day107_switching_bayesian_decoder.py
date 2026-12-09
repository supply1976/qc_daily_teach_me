"""Day 107: Switching Bayesian decoding for nonstationary quantum noise."""

from itertools import product

import numpy as np

from day94_mixture_importance_sampling import burst_masks
from day96_noise_aware_ml_decoder import (
    qiskit_recovery_fidelity,
    syndrome_candidates,
)
from day106_bayesian_model_averaged_decoder import (
    averaged_logical_posterior,
    build_model_tables,
    exact_target_logical_error,
    normalize_log_weights,
)


def simulate_regime_stream(
    segments,
    syndrome_probabilities,
    rng,
):
    """Draw syndromes from a piecewise-constant hidden noise regime."""
    hidden_regimes = np.concatenate([
        np.full(length, regime, dtype=int)
        for regime, length in segments
    ])
    observations = np.array([
        rng.choice(
            syndrome_probabilities.shape[1],
            p=syndrome_probabilities[regime],
        )
        for regime in hidden_regimes
    ])
    return hidden_regimes, observations


def static_bayesian_filter(
    observations,
    prior,
    syndrome_probabilities,
):
    """Infer one fixed regime using all observations accumulated so far."""
    log_weights = np.log(prior)
    trace = [prior.copy()]
    for syndrome_index in observations:
        log_weights += np.log(
            syndrome_probabilities[:, syndrome_index]
        )
        trace.append(normalize_log_weights(log_weights))
    return np.array(trace)


def switching_bayesian_filter(
    observations,
    prior,
    syndrome_probabilities,
    transition,
):
    """Hidden-Markov filtering: predict a switch, then observe a syndrome."""
    weights = prior.copy()
    trace = [weights.copy()]
    for syndrome_index in observations:
        predicted = transition.T @ weights
        weights = (
            predicted
            * syndrome_probabilities[:, syndrome_index]
        )
        weights /= np.sum(weights)
        trace.append(weights.copy())
    return np.array(trace)


def first_map_crossing_delay(trace, boundary, new_regime):
    """Rounds after a boundary until MAP first favors the new regime."""
    if int(np.argmax(trace[boundary])) == new_regime:
        return 0
    for round_index in range(boundary + 1, len(trace)):
        if int(np.argmax(trace[round_index])) == new_regime:
            return round_index - boundary
    return None


def mean_tracking_accuracy(trace, hidden_regimes):
    inferred = np.argmax(trace[1:], axis=1)
    return float(np.mean(inferred == hidden_regimes))


def mean_predictive_logical_error(
    trace,
    hidden_regimes,
    logical_joint,
):
    """Exact mean error of the posterior-predictive hard decoder."""
    errors = [
        exact_target_logical_error(
            trace[round_index],
            logical_joint,
            int(true_regime),
        )
        for round_index, true_regime in enumerate(
            hidden_regimes,
            start=1,
        )
    ]
    return float(np.mean(errors))


def map_model_correction(
    weights,
    logical_joint,
    syndrome_index,
    candidates,
):
    """Choose a recovery using the most probable current noise regime."""
    map_model = int(np.argmax(weights))
    logical_class = int(np.argmax(
        logical_joint[map_model, syndrome_index]
    ))
    return candidates[logical_class]


def main():
    distance = 7
    models = [
        (0.005, 0.0),   # quiet regime: low-rate independent X errors
        (0.020, 0.030), # burst regime: noisier and 3% correlated bursts
    ]
    model_names = ("quiet", "burst")
    prior = np.array([0.99, 0.01])
    hazard = 0.001
    transition = np.array([
        [1.0 - hazard, hazard],
        [hazard, 1.0 - hazard],
    ])
    segments = [
        (0, 500),
        (1, 1_000),
        (0, 1_000),
        (1, 1_000),
    ]

    syndromes = list(product((0, 1), repeat=distance - 1))
    syndrome_to_index = {
        syndrome_bits: index
        for index, syndrome_bits in enumerate(syndromes)
    }
    allowed_bursts = frozenset(
        int(mask) for mask in burst_masks(distance, 4)
    )
    syndrome_probabilities, logical_joint = build_model_tables(
        distance,
        models,
        syndromes,
        allowed_bursts,
    )

    hidden_regimes, observations = simulate_regime_stream(
        segments,
        syndrome_probabilities,
        np.random.default_rng(10701),
    )
    static_trace = static_bayesian_filter(
        observations,
        prior,
        syndrome_probabilities,
    )
    switching_trace = switching_bayesian_filter(
        observations,
        prior,
        syndrome_probabilities,
        transition,
    )

    static_accuracy = mean_tracking_accuracy(
        static_trace,
        hidden_regimes,
    )
    switching_accuracy = mean_tracking_accuracy(
        switching_trace,
        hidden_regimes,
    )
    static_error = mean_predictive_logical_error(
        static_trace,
        hidden_regimes,
        logical_joint,
    )
    switching_error = mean_predictive_logical_error(
        switching_trace,
        hidden_regimes,
        logical_joint,
    )

    print("Switching Bayesian decoder for nonstationary noise")
    print(f"models (p, burst rate): {models}")
    print(f"per-round hazard h:     {hazard:.6f}")
    print(f"expected dwell time:    {1.0 / hazard:.1f} rounds")
    print(f"stream length:          {len(observations)} rounds")

    print("\nSelected filtering checkpoints")
    print(
        "round   true regime   static P(burst)"
        "   switching P(burst)   switching logical error"
    )
    print("-" * 86)
    checkpoints = (
        0,
        500,
        514,
        550,
        1_500,
        1_543,
        1_600,
        2_000,
        2_500,
        2_528,
        2_550,
        3_500,
    )
    for round_index in checkpoints:
        true_regime = int(
            hidden_regimes[max(round_index - 1, 0)]
        )
        switching_logical_error = exact_target_logical_error(
            switching_trace[round_index],
            logical_joint,
            true_regime,
        )
        print(
            f"{round_index:5d}"
            f"   {model_names[true_regime]:12s}"
            f"   {static_trace[round_index, 1]:15.6f}"
            f"   {switching_trace[round_index, 1]:18.6f}"
            f"   {switching_logical_error:.12e}"
        )

    print("\nFirst MAP crossing after each true switch")
    print("new regime   boundary   static delay   switching delay")
    print("-" * 62)
    for boundary, new_regime in (
        (500, 1),
        (1_500, 0),
        (2_500, 1),
    ):
        static_delay = first_map_crossing_delay(
            static_trace,
            boundary,
            new_regime,
        )
        switching_delay = first_map_crossing_delay(
            switching_trace,
            boundary,
            new_regime,
        )
        static_text = (
            "never" if static_delay is None else str(static_delay)
        )
        print(
