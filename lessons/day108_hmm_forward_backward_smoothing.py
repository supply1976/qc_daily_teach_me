"""Day 108: Forward-backward smoothing for a quantum-noise HMM."""

from itertools import product

import numpy as np

from day94_mixture_importance_sampling import burst_masks
from day96_noise_aware_ml_decoder import (
    qiskit_recovery_fidelity,
    syndrome_candidates,
)
from day106_bayesian_model_averaged_decoder import (
    build_model_tables,
    exact_target_logical_error,
)
from day107_switching_bayesian_decoder import (
    first_map_crossing_delay,
    map_model_correction,
    mean_tracking_accuracy,
    simulate_regime_stream,
    switching_bayesian_filter,
)


def backward_messages(
    observations,
    syndrome_probabilities,
    transition,
):
    """Compute beta_t(z)=P(s_{t+1:T}|z_t=z), with rescaling."""
    round_count = len(observations)
    messages = np.ones((round_count + 1, transition.shape[0]))

    # observations[t] is s_{t+1}; transition maps z_t to z_{t+1}.
    for time_index in range(round_count - 1, -1, -1):
        next_evidence = (
            syndrome_probabilities[:, observations[time_index]]
            * messages[time_index + 1]
        )
        messages[time_index] = transition @ next_evidence

        # Scaling does not change the final normalized smoother and avoids
        # underflow for long syndrome streams.
        messages[time_index] /= np.sum(messages[time_index])

    return messages


def forward_backward_smoother(
    observations,
    prior,
    syndrome_probabilities,
    transition,
):
    """Return filtering and smoothed posteriors for every hidden regime."""
    filtering = switching_bayesian_filter(
        observations,
        prior,
        syndrome_probabilities,
        transition,
    )
    backward = backward_messages(
        observations,
        syndrome_probabilities,
        transition,
    )

    smoothing = filtering * backward
    smoothing /= np.sum(smoothing, axis=1, keepdims=True)
    return filtering, smoothing


def mean_map_logical_error(
    posterior_trace,
    hidden_regimes,
    logical_joint,
):
    """Exact mean error when MAP regime selects its matching decoder."""
    model_basis = np.eye(posterior_trace.shape[1])
    errors = []
    for round_index, true_regime in enumerate(
        hidden_regimes,
        start=1,
    ):
        map_regime = int(np.argmax(posterior_trace[round_index]))
        errors.append(exact_target_logical_error(
            model_basis[map_regime],
            logical_joint,
            int(true_regime),
        ))
    return float(np.mean(errors))


def main():
    distance = 7
    models = [
        (0.005, 0.0),
        (0.020, 0.030),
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
    filtering, smoothing = forward_backward_smoother(
        observations,
        prior,
        syndrome_probabilities,
        transition,
    )

    filtering_accuracy = mean_tracking_accuracy(
        filtering,
        hidden_regimes,
    )
    smoothing_accuracy = mean_tracking_accuracy(
        smoothing,
        hidden_regimes,
    )
    filtering_mistakes = int(np.sum(
        np.argmax(filtering[1:], axis=1) != hidden_regimes
    ))
    smoothing_mistakes = int(np.sum(
        np.argmax(smoothing[1:], axis=1) != hidden_regimes
    ))
    filtering_error = mean_map_logical_error(
        filtering,
        hidden_regimes,
        logical_joint,
    )
    smoothing_error = mean_map_logical_error(
        smoothing,
        hidden_regimes,
        logical_joint,
    )

    print("HMM forward-backward smoothing for quantum-noise regimes")
    print(f"models (p, burst rate): {models}")
    print(f"hazard rate:            {hazard:.6f}")
    print(f"stream length:          {len(observations)} rounds")

    print("\nFiltering versus smoothing near true switches")
    print(
        "round   true regime   filtering P(burst)"
        "   smoothing P(burst)"
    )
    print("-" * 70)
    checkpoints = (
        490,
        500,
        501,
        505,
        510,
        514,
        1_500,
        1_501,
        1_509,
        1_510,
        1_520,
        1_543,
        2_500,
        2_501,
        2_505,
        2_510,
        2_528,
    )
    for round_index in checkpoints:
        true_regime = int(hidden_regimes[round_index - 1])
        print(
            f"{round_index:5d}"
            f"   {model_names[true_regime]:12s}"
            f"   {filtering[round_index, 1]:18.6f}"
            f"   {smoothing[round_index, 1]:18.6f}"
        )

    print("\nFirst MAP crossing after each true switch")
    print("new regime   first round   filter delay   smoother delay")
    print("-" * 65)
    for boundary, new_regime in (
        (500, 1),
        (1_500, 0),
        (2_500, 1),
    ):
        filter_delay = first_map_crossing_delay(
            filtering,
            boundary,
            new_regime,
        )
        smoother_delay = first_map_crossing_delay(
            smoothing,
            boundary,
            new_regime,
        )
        print(
            f"{model_names[new_regime]:10s}"
            f"   {boundary + 1:11d}"
            f"   {filter_delay:12d}"
            f"   {smoother_delay:14d}"
        )

    print("\nWhole-stream regime inference")
    print(f"filtering accuracy:       {filtering_accuracy:.9f}")
    print(f"smoothing accuracy:       {smoothing_accuracy:.9f}")
    print(f"filtering MAP mistakes:   {filtering_mistakes}")
    print(f"smoothing MAP mistakes:   {smoothing_mistakes}")

    print("\nExact logical error of the MAP-regime decoder")
    print(f"filtering logical error:  {filtering_error:.12e}")
    print(f"smoothing logical error:  {smoothing_error:.12e}")
    print(
        "error reduction:           "
        f"{filtering_error / smoothing_error:.3f}x"
    )

    # At round 1510, the online filter still believes the previous burst
    # regime, while future quiet syndromes make the smoother choose quiet.
    demonstration_round = 1_510
    quiet_error = 0b1110000
    burst_error = quiet_error ^ ((1 << distance) - 1)
    shared_syndrome = tuple(
        ((burst_error >> qubit) & 1)
        ^ ((burst_error >> (qubit + 1)) & 1)
        for qubit in range(distance - 1)
    )
    syndrome_index = syndrome_to_index[shared_syndrome]
    candidates = syndrome_candidates(shared_syndrome)
    filtering_correction = map_model_correction(
        filtering[demonstration_round],
        logical_joint,
        syndrome_index,
        candidates,
    )
    smoothing_correction = map_model_correction(
        smoothing[demonstration_round],
        logical_joint,
        syndrome_index,
        candidates,
    )

    print("\nQiskit recovery at an ambiguous historical round")
    print(f"demonstration round:       {demonstration_round}")
    print(f"true quiet error:          {quiet_error:07b}")
    print(
        "compatible corrections:   "
        f"{candidates[0]:07b}, {candidates[1]:07b}"
    )
    print(
        "filtering correction:      "
        f"{filtering_correction:07b}"
    )
    print(
        "filtering fidelity:        "
        f"{qiskit_recovery_fidelity(distance, quiet_error, filtering_correction):.9f}"
    )
    print(
        "smoothing correction:      "
        f"{smoothing_correction:07b}"
    )
    print(
        "smoothing fidelity:        "
        f"{qiskit_recovery_fidelity(distance, quiet_error, smoothing_correction):.9f}"
    )

    print("\nInterpretation")
    print(
        "Filtering is causal: it uses syndromes only up to the current "
        "round and is suitable for real-time recovery."
    )
    print(
        "Smoothing is noncausal: later syndromes revise earlier latent "
        "regimes, which is useful for calibration and offline analysis."
    )


if __name__ == "__main__":
    main()
