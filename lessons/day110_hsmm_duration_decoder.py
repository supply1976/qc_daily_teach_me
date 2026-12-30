"""Day 110: Explicit-duration HSMM decoding for quantum-noise regimes."""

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
from day109_hmm_viterbi_decoder import (
    change_points,
    viterbi_path,
)


def duration_log_probabilities(
    minimum_duration,
    maximum_duration,
    means,
    standard_deviations,
):
    """Truncated Gaussian log P(duration | regime), normalized per regime."""
    lengths = np.arange(minimum_duration, maximum_duration + 1)
    log_probabilities = []
    for mean, standard_deviation in zip(
        means,
        standard_deviations,
    ):
        values = -0.5 * (
            (lengths - mean) / standard_deviation
        ) ** 2
        values -= np.log(np.sum(np.exp(values)))
        log_probabilities.append(values)
    return lengths, np.asarray(log_probabilities)


def hsmm_viterbi_path(
    observations,
    prior,
    syndrome_probabilities,
    segment_transition,
    minimum_duration,
    maximum_duration,
    duration_means,
    duration_standard_deviations,
):
    """Find the best path when every segment has an explicit duration prior."""
    round_count = len(observations)
    model_count = len(prior)
    durations, log_duration = duration_log_probabilities(
        minimum_duration,
        maximum_duration,
        duration_means,
        duration_standard_deviations,
    )
    log_transition = np.log(segment_transition)
    log_prior = np.log(prior)

    # prefix[m, t] is the log emission likelihood for observations [0:t).
    prefix = np.zeros((model_count, round_count + 1))
    log_emission = np.log(syndrome_probabilities)
    for model_index in range(model_count):
        prefix[model_index, 1:] = np.cumsum(
            log_emission[model_index, observations]
        )

    best_score = np.full(
        (round_count + 1, model_count),
        -np.inf,
    )
    segment_start = np.full(
        (round_count + 1, model_count),
        -1,
        dtype=int,
    )
    previous_model = np.full(
        (round_count + 1, model_count),
        -1,
        dtype=int,
    )

    for end in range(1, round_count + 1):
        largest_duration = min(maximum_duration, end)
        if largest_duration < minimum_duration:
            continue

        active_durations = np.arange(
            minimum_duration,
            largest_duration + 1,
        )
        starts = end - active_durations
        duration_offsets = active_durations - minimum_duration

        for model_index in range(model_count):
            segment_scores = (
                prefix[model_index, end]
                - prefix[model_index, starts]
                + log_duration[model_index, duration_offsets]
            )
            candidate_scores = np.full(
                len(starts),
                -np.inf,
            )
            candidate_previous = np.full(
                len(starts),
                -1,
                dtype=int,
            )

            first_segment = starts == 0
            candidate_scores[first_segment] = (
                log_prior[model_index]
                + segment_scores[first_segment]
            )

            later_segment = ~first_segment
            if np.any(later_segment):
                previous_scores = (
                    best_score[starts[later_segment], :]
                    + log_transition[:, model_index]
                )
                candidate_previous[later_segment] = np.argmax(
                    previous_scores,
                    axis=1,
                )
                candidate_scores[later_segment] = (
                    segment_scores[later_segment]
                    + np.max(previous_scores, axis=1)
                )

            best_duration_index = int(np.argmax(candidate_scores))
            best_score[end, model_index] = (
                candidate_scores[best_duration_index]
            )
            segment_start[end, model_index] = starts[
                best_duration_index
            ]
            previous_model[end, model_index] = candidate_previous[
                best_duration_index
            ]

    path = np.empty(round_count, dtype=int)
    end = round_count
    model_index = int(np.argmax(best_score[end]))
    segments = []
    while end > 0:
        start = int(segment_start[end, model_index])
        if start < 0:
            raise RuntimeError(
                "No valid HSMM path: adjust duration bounds."
            )
        path[start:end] = model_index
        segments.append((start, end, model_index))
        model_index = int(previous_model[end, model_index])
        end = start

    return path, list(reversed(segments)), best_score[round_count]


def mean_path_logical_error(
    path,
    hidden_regimes,
    logical_joint,
):
    """Exact mean logical error after selecting a model for each round."""
    model_basis = np.eye(logical_joint.shape[0])
    errors = [
        exact_target_logical_error(
            model_basis[int(decoded_model)],
            logical_joint,
            int(true_model),
        )
        for decoded_model, true_model in zip(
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

    # A reactive HMM baseline. Its large per-round hazard can explain a
    # short fluctuation as a regime switch.
    hmm_hazard = 0.05
    hmm_transition = np.array([
        [1.0 - hmm_hazard, hmm_hazard],
        [hmm_hazard, 1.0 - hmm_hazard],
    ])

    # HSMM uses a duration prior instead of paying a transition penalty on
    # every single round. The segment transition is used only at boundaries.
    minimum_duration = 200
    maximum_duration = 1_200
    duration_means = (700.0, 1_000.0)
    duration_standard_deviations = (400.0, 300.0)
    segment_transition = np.array([
        [0.10, 0.90],
        [0.90, 0.10],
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

    hmm_path, _ = viterbi_path(
        observations,
        prior,
        syndrome_probabilities,
        hmm_transition,
    )
    hsmm_path, hsmm_segments, hsmm_terminal_score = hsmm_viterbi_path(
        observations,
        prior,
        syndrome_probabilities,
        segment_transition,
        minimum_duration,
        maximum_duration,
        duration_means,
        duration_standard_deviations,
    )

    print("HSMM duration-aware decoding for quantum-noise regimes")
    print(f"models (p, burst rate):        {models}")
    print(f"HMM per-round hazard:          {hmm_hazard:.6f}")
    print(
        "HSMM duration range:           "
        f"[{minimum_duration}, {maximum_duration}]"
    )
    print(f"HSMM duration means:           {duration_means}")
    print(f"stream length:                 {len(observations)} rounds")

    print("\nDecoded change points")
    print("truth: ", (change_points(hidden_regimes)).tolist())
    print("HMM:   ", (change_points(hmm_path)).tolist())
    print("HSMM:  ", (change_points(hsmm_path)).tolist())
    print("HSMM segments (one-based inclusive ends):")
    for start, end, model_index in hsmm_segments:
        print(
            f"  [{start + 1:4d}, {end:4d}]"
            f"  {model_names[model_index]}"
        )

    print("\nWhole-stream regime inference")
    print("method   accuracy       wrong rounds")
    print("-" * 44)
    for name, path in (("HMM", hmm_path), ("HSMM", hsmm_path)):
        accuracy = float(np.mean(path == hidden_regimes))
        mistakes = int(np.sum(path != hidden_regimes))
        print(f"{name:6s}   {accuracy:.9f}   {mistakes:12d}")

    hmm_error = mean_path_logical_error(
        hmm_path,
        hidden_regimes,
        logical_joint,
    )
    hsmm_error = mean_path_logical_error(
        hsmm_path,
        hidden_regimes,
        logical_joint,
    )
    print("\nExact logical error of regime-selected decoder")
    print(f"HMM logical error:  {hmm_error:.12e}")
    print(f"HSMM logical error: {hsmm_error:.12e}")
    print(f"reduction:          {hmm_error / hsmm_error:.3f}x")
    print(f"HSMM terminal scores: {hsmm_terminal_score}")

    # During the short HMM false excursion, the real regime is burst but
    # HMM says quiet. The duration prior keeps the burst segment intact.
    demonstration_round = 830
    true_burst_error = 0b0001111
    shared_syndrome = tuple(
        ((true_burst_error >> qubit) & 1)
        ^ ((true_burst_error >> (qubit + 1)) & 1)
        for qubit in range(distance - 1)
    )
    syndrome_index = syndrome_to_index[shared_syndrome]
    candidates = syndrome_candidates(shared_syndrome)
    hmm_weights = np.eye(len(models))[hmm_path[demonstration_round - 1]]
    hsmm_weights = np.eye(len(models))[hsmm_path[demonstration_round - 1]]
    hmm_correction = map_model_correction(
        hmm_weights,
        logical_joint,
        syndrome_index,
        candidates,
    )
    hsmm_correction = map_model_correction(
        hsmm_weights,
        logical_joint,
        syndrome_index,
        candidates,
    )

    print("\nQiskit recovery during the HMM false excursion")
    print(f"demonstration round:        {demonstration_round}")
    print(f"true regime:                {model_names[hidden_regimes[demonstration_round - 1]]}")
    print(f"HMM regime:                 {model_names[hmm_path[demonstration_round - 1]]}")
    print(f"HSMM regime:                {model_names[hsmm_path[demonstration_round - 1]]}")
    print(f"true burst error:           {true_burst_error:07b}")
    print(
        "compatible corrections:     "
        f"{candidates[0]:07b}, {candidates[1]:07b}"
    )
    print(f"HMM correction:             {hmm_correction:07b}")
    print(
        "HMM logical fidelity:       "
        f"{qiskit_recovery_fidelity(distance, true_burst_error, hmm_correction):.9f}"
    )
    print(f"HSMM correction:            {hsmm_correction:07b}")
    print(
        "HSMM logical fidelity:      "
        f"{qiskit_recovery_fidelity(distance, true_burst_error, hsmm_correction):.9f}"
    )

    print("\nInterpretation")
    print(
        "HMM pays a transition cost every round; a large hazard can create "
        "short, implausible regime fragments."
    )
    print(
        "HSMM pays a duration probability per segment, so the decoder can "
        "encode physical knowledge such as minimum calibration dwell time."
    )


if __name__ == "__main__":
    main()
