"""Day 109: Viterbi decoding of a hidden quantum-noise trajectory."""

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
    map_model_correction,
    simulate_regime_stream,
)
from day108_hmm_forward_backward_smoothing import (
    forward_backward_smoother,
)


def viterbi_path(
    observations,
    prior,
    syndrome_probabilities,
    transition,
):
    """Most probable complete hidden path, evaluated in log space."""
    round_count = len(observations)
    model_count = len(prior)
    log_transition = np.log(transition)
    log_emission = np.log(syndrome_probabilities)

    best_score = np.empty((round_count, model_count))
    predecessor = np.empty((round_count, model_count), dtype=int)

    # z_0 is distributed as prior; z_1 is reached through one transition.
    initial_scores = (
        np.log(prior)[:, None] + log_transition
    )
    predecessor[0] = np.argmax(initial_scores, axis=0)
    best_score[0] = (
        np.max(initial_scores, axis=0)
        + log_emission[:, observations[0]]
    )

    for time_index in range(1, round_count):
        candidate_scores = (
            best_score[time_index - 1, :, None]
            + log_transition
        )
        predecessor[time_index] = np.argmax(
            candidate_scores,
            axis=0,
        )
        best_score[time_index] = (
            np.max(candidate_scores, axis=0)
            + log_emission[:, observations[time_index]]
        )

    path = np.empty(round_count, dtype=int)
    path[-1] = int(np.argmax(best_score[-1]))
    for time_index in range(round_count - 1, 0, -1):
        path[time_index - 1] = predecessor[
            time_index,
            path[time_index],
        ]

    return path, best_score


def hidden_path_log_score(
    path,
    observations,
    prior,
    syndrome_probabilities,
    transition,
):
    """Log joint probability of observations and a proposed hidden path."""
    log_transition = np.log(transition)
    log_emission = np.log(syndrome_probabilities)

    score = np.max(
        np.log(prior) + log_transition[:, path[0]]
    )
    score += log_emission[path[0], observations[0]]

    for time_index in range(1, len(path)):
        score += log_transition[
            path[time_index - 1],
            path[time_index],
        ]
        score += log_emission[
            path[time_index],
            observations[time_index],
        ]
    return float(score)


def change_points(path):
    """Return one-based rounds at which a decoded regime changes."""
    return np.flatnonzero(path[1:] != path[:-1]) + 2


def mean_path_logical_error(
    path,
    hidden_regimes,
    logical_joint,
):
    """Exact mean logical error when path state selects the decoder."""
    model_basis = np.eye(logical_joint.shape[0])
    errors = [
        exact_target_logical_error(
            model_basis[int(decoded_regime)],
            logical_joint,
            int(true_regime),
        )
        for decoded_regime, true_regime in zip(
            path,
            hidden_regimes,
        )
    ]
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
    viterbi, _ = viterbi_path(
        observations,
        prior,
        syndrome_probabilities,
        transition,
    )

    filtering_path = np.argmax(filtering[1:], axis=1)
    marginal_map_path = np.argmax(smoothing[1:], axis=1)
    paths = {
        "truth": hidden_regimes,
        "filtering": filtering_path,
        "smoothing": marginal_map_path,
        "Viterbi": viterbi,
    }

    print("Viterbi decoding of a hidden quantum-noise trajectory")
    print(f"models (p, burst rate): {models}")
    print(f"hazard rate:            {hazard:.6f}")
    print(f"stream length:          {len(observations)} rounds")

    print("\nDecoded change points")
    print("method       number of switches   switch rounds")
    print("-" * 70)
    for name, path in paths.items():
        switches = change_points(path)
        print(
            f"{name:11s}   {len(switches):18d}   "
            f"{switches.tolist()}"
        )

    print("\nWhole-path regime accuracy")
    print("method       accuracy       wrong rounds")
    print("-" * 48)
    for name, path in paths.items():
        if name == "truth":
            continue
        mistakes = int(np.sum(path != hidden_regimes))
        accuracy = float(np.mean(path == hidden_regimes))
        print(f"{name:11s}   {accuracy:.9f}   {mistakes:12d}")

    marginal_score = hidden_path_log_score(
        marginal_map_path,
        observations,
        prior,
        syndrome_probabilities,
        transition,
    )
    viterbi_score = hidden_path_log_score(
        viterbi,
        observations,
        prior,
        syndrome_probabilities,
        transition,
    )
    print("\nJoint path score")
    print(f"marginal-MAP path: {marginal_score:.9f}")
    print(f"Viterbi path:      {viterbi_score:.9f}")
    print(f"Viterbi advantage: {viterbi_score - marginal_score:.9f} nat")

    filtering_error = mean_path_logical_error(
        filtering_path,
        hidden_regimes,
        logical_joint,
    )
    smoothing_error = mean_path_logical_error(
        marginal_map_path,
        hidden_regimes,
        logical_joint,
    )
    viterbi_error = mean_path_logical_error(
        viterbi,
        hidden_regimes,
        logical_joint,
    )
    print("\nExact logical error of each regime-selected decoder")
    print(f"filtering:    {filtering_error:.12e}")
    print(f"smoothing:    {smoothing_error:.12e}")
    print(f"Viterbi:      {viterbi_error:.12e}")

    print("\nWhere marginal smoothing and Viterbi disagree")
    print("round range    truth   smoothing   Viterbi")
    print("-" * 52)
    disagreements = (
        (505, 510),
        (1_503, 1_508),
        (2_501, 2_504),
    )
    for start, stop in disagreements:
        print(
            f"{start:4d}-{stop:<4d}"
            f"      {model_names[hidden_regimes[start - 1]]:6s}"
            f"   {model_names[marginal_map_path[start - 1]]:9s}"
            f"   {model_names[viterbi[start - 1]]:7s}"
        )

    # Round 1503 is quiet.  Pointwise smoothing still marginally prefers
    # burst, but the globally most probable Viterbi path has already changed.
    demonstration_round = 1_503
    quiet_error = 0b1110000
    burst_error = quiet_error ^ ((1 << distance) - 1)
    shared_syndrome = tuple(
        ((burst_error >> qubit) & 1)
        ^ ((burst_error >> (qubit + 1)) & 1)
        for qubit in range(distance - 1)
    )
    syndrome_index = syndrome_to_index[shared_syndrome]
    candidates = syndrome_candidates(shared_syndrome)

    smoothing_correction = map_model_correction(
        smoothing[demonstration_round],
        logical_joint,
        syndrome_index,
        candidates,
    )
    viterbi_weights = np.eye(len(models))[
        viterbi[demonstration_round - 1]
    ]
    viterbi_correction = map_model_correction(
        viterbi_weights,
        logical_joint,
        syndrome_index,
        candidates,
    )

    print("\nQiskit recovery where the two offline methods disagree")
    print(f"demonstration round:        {demonstration_round}")
    print(f"smoothed P(burst):          {smoothing[demonstration_round, 1]:.9f}")
    print(f"true quiet error:           {quiet_error:07b}")
    print(
        "smoothing correction:       "
        f"{smoothing_correction:07b}"
    )
    print(
        "smoothing fidelity:         "
        f"{qiskit_recovery_fidelity(distance, quiet_error, smoothing_correction):.9f}"
    )
    print(
        "Viterbi correction:         "
        f"{viterbi_correction:07b}"
    )
    print(
        "Viterbi fidelity:           "
        f"{qiskit_recovery_fidelity(distance, quiet_error, viterbi_correction):.9f}"
    )

    print("\nInterpretation")
    print(
        "Marginal smoothing maximizes each P(z_t|s_1:T) separately; "
        "Viterbi maximizes one joint P(z_1:T,s_1:T)."
    )
    print(
        "Viterbi gives the most coherent MAP trajectory, but that does "
        "not guarantee the smallest application-specific logical loss."
    )


if __name__ == "__main__":
    main()
