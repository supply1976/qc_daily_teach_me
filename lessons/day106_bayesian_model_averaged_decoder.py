"""Day 106: Bayesian model averaging for an adaptive quantum decoder."""

from itertools import product

import numpy as np

from day94_mixture_importance_sampling import burst_masks
from day96_noise_aware_ml_decoder import (
    error_probability,
    qiskit_recovery_fidelity,
    syndrome_candidates,
)
from day104_sequential_noise_drift_detection import syndrome_distribution


def normalize_log_weights(log_weights):
    shifted = log_weights - np.max(log_weights)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def build_model_tables(
    distance,
    models,
    syndromes,
    allowed_bursts,
):
    """Precompute P_m(s) and the two joint logical-class probabilities."""
    syndrome_probabilities = []
    logical_joint = np.empty(
        (len(models), len(syndromes), 2),
        dtype=float,
    )
    for model_index, (iid_rate, burst_rate) in enumerate(models):
        _, model_syndrome_probability = syndrome_distribution(
            distance,
            iid_rate,
            burst_rate,
            allowed_bursts,
        )
        syndrome_probabilities.append(model_syndrome_probability)
        for syndrome_index, syndrome_bits in enumerate(syndromes):
            logical_joint[model_index, syndrome_index] = [
                error_probability(
                    candidate,
                    distance,
                    iid_rate,
                    burst_rate,
                    allowed_bursts,
                )
                for candidate in syndrome_candidates(syndrome_bits)
            ]
    return np.array(syndrome_probabilities), logical_joint


def averaged_logical_posterior(weights, logical_joint, syndrome_index):
    """Posterior predictive P(L|s,D), averaging joint probabilities."""
    averaged_joint = np.einsum(
        "m,mc->c",
        weights,
        logical_joint[:, syndrome_index],
    )
    return averaged_joint / np.sum(averaged_joint)


def exact_target_logical_error(weights, logical_joint, target_model_index):
    """Exact logical error of the model-averaged hard decoder."""
    predicted_joint = np.einsum("m,msc->sc", weights, logical_joint)
    chosen_classes = np.argmax(predicted_joint, axis=1)
    true_joint = logical_joint[target_model_index]
    error = 0.0
    for syndrome_index, chosen_class in enumerate(chosen_classes):
        error += true_joint[syndrome_index, 1 - chosen_class]
    return float(error)


def posterior_trace(
    observed_indices,
    prior,
    syndrome_probabilities,
    checkpoints,
):
    """Update model probabilities and store selected time snapshots."""
    log_weights = np.log(prior)
    snapshots = {0: normalize_log_weights(log_weights)}
    checkpoint_set = set(checkpoints)
    for time_index, syndrome_index in enumerate(observed_indices, start=1):
        log_weights += np.log(
            syndrome_probabilities[:, syndrome_index]
        )
        if time_index in checkpoint_set:
            snapshots[time_index] = normalize_log_weights(log_weights)
    return snapshots


def decoder_switch_times(
    trials,
    maximum_rounds,
    prior,
    syndrome_probabilities,
    logical_joint,
    target_model_index,
    burst_syndrome_index,
    rng,
):
    """Rounds until the averaged decoder begins correcting the burst class."""
    switch_times = []
    target_syndrome_probability = syndrome_probabilities[target_model_index]
    for _ in range(trials):
        observations = rng.choice(
            len(target_syndrome_probability),
            size=maximum_rounds,
            p=target_syndrome_probability,
        )
        log_weights = np.log(prior)
        for time_index, syndrome_index in enumerate(observations, start=1):
            log_weights += np.log(
                syndrome_probabilities[:, syndrome_index]
            )
            weights = normalize_log_weights(log_weights)
            posterior = averaged_logical_posterior(
                weights,
                logical_joint,
                burst_syndrome_index,
            )
            if posterior[1] > posterior[0]:
                switch_times.append(time_index)
                break
    return np.array(switch_times)


def main():
    distance = 7
    source_model = (0.02, 0.0)
    true_target = (0.02, 0.01)
    models = [source_model] + [
        (iid_rate, burst_rate)
        for iid_rate in (0.015, 0.020, 0.030)
        for burst_rate in (0.001, 0.003, 0.010, 0.030)
    ]
    source_prior = 0.999
    checkpoints = (0, 10, 25, 50, 100, 200, 500, 1_000, 2_000)
    rng_trace = np.random.default_rng(10601)
    rng_trials = np.random.default_rng(10602)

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
    source_model_index = models.index(source_model)
    target_model_index = models.index(true_target)

    prior = np.full(
        len(models),
        (1.0 - source_prior) / (len(models) - 1),
    )
    prior[source_model_index] = source_prior

    observations = rng_trace.choice(
        len(syndromes),
        size=max(checkpoints),
        p=syndrome_probabilities[target_model_index],
    )
    snapshots = posterior_trace(
        observations,
        prior,
        syndrome_probabilities,
        checkpoints,
    )

    burst_error = 0b0001111
    burst_syndrome = tuple(
        (burst_error >> qubit) & 1
        ^ (burst_error >> (qubit + 1)) & 1
        for qubit in range(distance - 1)
    )
    burst_syndrome_index = syndrome_to_index[burst_syndrome]
    burst_candidates = syndrome_candidates(burst_syndrome)

    source_only = np.zeros(len(models))
    source_only[source_model_index] = 1.0
    target_only = np.zeros(len(models))
    target_only[target_model_index] = 1.0
    source_error = exact_target_logical_error(
        source_only,
        logical_joint,
        target_model_index,
    )
    oracle_error = exact_target_logical_error(
        target_only,
        logical_joint,
        target_model_index,
    )

    print("Bayesian model-averaged decoding after quantum-noise drift")
    print(f"number of noise models:       {len(models)}")
    print(f"source prior probability:     {source_prior:.6f}")
    print(f"source model (p, r):          {source_model}")
    print(f"hidden target (p, r):         {true_target}")
    print(f"source-decoder logical error: {source_error:.12e}")
    print(f"oracle-decoder logical error: {oracle_error:.12e}")

    print("\nSequential Bayesian adaptation")
    print(
        "round   P(source)   P(target)   model entropy"
        "   P(burst|s)   exact logical error   MAP model"
    )
    print("-" * 112)
    for checkpoint in checkpoints:
        weights = snapshots[checkpoint]
        entropy = -float(np.sum(
            weights * np.log2(np.clip(weights, 1.0e-300, 1.0))
        ))
        burst_posterior = averaged_logical_posterior(
            weights,
            logical_joint,
            burst_syndrome_index,
        )
        logical_error = exact_target_logical_error(
            weights,
            logical_joint,
            target_model_index,
        )
        print(
            f"{checkpoint:5d}"
            f"   {weights[source_model_index]:9.6f}"
            f"   {weights[target_model_index]:9.6f}"
            f"      {entropy:9.6f}"
            f"     {burst_posterior[1]:9.6f}"
            f"     {logical_error:.12e}"
            f"   {models[int(np.argmax(weights))]}"
        )

    before_weights = snapshots[0]
    after_weights = snapshots[100]
    before_posterior = averaged_logical_posterior(
        before_weights,
        logical_joint,
        burst_syndrome_index,
    )
    after_posterior = averaged_logical_posterior(
        after_weights,
        logical_joint,
        burst_syndrome_index,
    )
    before_correction = burst_candidates[int(np.argmax(before_posterior))]
    after_correction = burst_candidates[int(np.argmax(after_posterior))]

    print("\nQiskit recovery before and after adaptation")
    print(f"true burst error:              {burst_error:07b}")
    print(f"compatible corrections:       {burst_candidates[0]:07b}, {burst_candidates[1]:07b}")
    print(
        "round 0 posterior/correction: "
        f"{before_posterior} / {before_correction:07b}"
    )
    print(
        "round 0 logical fidelity:     "
        f"{qiskit_recovery_fidelity(distance, burst_error, before_correction):.9f}"
    )
    print(
        "round 100 posterior/correction: "
        f"{after_posterior} / {after_correction:07b}"
    )
    print(
        "round 100 logical fidelity:     "
        f"{qiskit_recovery_fidelity(distance, burst_error, after_correction):.9f}"
    )

    switch_times = decoder_switch_times(
        trials=2_000,
        maximum_rounds=2_000,
        prior=prior,
        syndrome_probabilities=syndrome_probabilities,
        logical_joint=logical_joint,
        target_model_index=target_model_index,
        burst_syndrome_index=burst_syndrome_index,
        rng=rng_trials,
    )
    print("\nAdaptation-time distribution (2,000 target streams)")
    print(f"streams switched within 2,000: {len(switch_times) / 2000:.3%}")
    print(f"median switch time:            {np.median(switch_times):.1f} rounds")
    print(f"mean switch time:              {np.mean(switch_times):.1f} rounds")
    print(
        "10% / 90% switch quantiles:   "
        f"{np.quantile(switch_times, 0.1):.1f} / "
        f"{np.quantile(switch_times, 0.9):.1f} rounds"
    )

    print("\nInterpretation")
    print(
        "Bayesian model averaging combines candidate error generators at "
        "the joint-probability level instead of committing to one model."
    )
    print(
        "The decoder can make the correct burst decision before the exact "
        "target model has accumulated most of the posterior mass."
    )


if __name__ == "__main__":
    main()
