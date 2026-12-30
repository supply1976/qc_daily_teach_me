# Quantum Computing Daily Lessons

每日一小節量子運算 Python 練習，以繁體中文註解、Qiskit 與少量 NumPy 為主。

## 安裝

建議使用 Python virtual environment：

```bash
python -m venv .venv

# Linux / WSL
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 執行

```bash
python lessons/day01_qubit_superposition.py
```

所有範例均使用本地 statevector 模擬，不需要 IBM Quantum 帳號。

## 課程索引

| Day | 主題 | 程式 |
|---:|---|---|
| 01 | Qubit、疊加態與量測 | `lessons/day01_qubit_superposition.py` |
| 02 | 相位與量子干涉 | `lessons/day02_quantum_interference.py` |
| 03 | Bloch sphere 與單 qubit 旋轉 | `lessons/day03_bloch_sphere_rotations.py` |
| 04 | 兩個 qubit、張量積與位元順序 | `lessons/day04_tensor_product.py` |
| 05 | 量子糾纏與 Bell state | `lessons/day05_bell_entanglement.py` |
| 06 | 量測、投影與量子態塌縮 | `lessons/day06_measurement_collapse.py` |
| 07 | 密度矩陣、量子 coherence 與古典混合 | `lessons/day07_density_matrix.py` |
| 08 | 量子雜訊、Kraus operators 與 phase damping | `lessons/day08_phase_damping.py` |
| 09 | 單 qubit 量子態斷層掃描 | `lessons/day09_single_qubit_tomography.py` |
| 10 | 部分跡、約化密度矩陣與糾纏熵 | `lessons/day10_partial_trace_entanglement.py` |
| 11 | Schmidt decomposition、SVD 與糾纏強度 | `lessons/day11_schmidt_decomposition.py` |
| 12 | CHSH inequality、Bell nonlocality 與有限 shots | `lessons/day12_chsh_inequality.py` |
| 13 | 量子隱形傳態、條件分支與 fidelity | `lessons/day13_quantum_teleportation.py` |
| 14 | 量子超密編碼、Bell basis 與兩個 classical bits | `lessons/day14_superdense_coding.py` |
| 15 | Bernstein–Vazirani、phase kickback 與 hidden string | `lessons/day15_bernstein_vazirani.py` |
| 16 | 量子傅立葉轉換、相位梯度與 inverse QFT | `lessons/day16_quantum_fourier_transform.py` |
| 17 | 量子相位估計、controlled powers 與 eigenphase | `lessons/day17_quantum_phase_estimation.py` |
| 18 | QPE spectral measurement、eigenstate projection 與 entropy | `lessons/day18_qpe_spectral_measurement.py` |
| 19 | Hamiltonian time evolution、Larmor precession 與守恆量 | `lessons/day19_hamiltonian_time_evolution.py` |
| 20 | 非對易 Hamiltonian、Lie–Trotter 與精度—深度取捨 | `lessons/day20_trotterization.py` |
| 21 | 二階 Suzuki–Trotter、Ising dynamics 與糾纏熵 | `lessons/day21_suzuki_trotter_ising.py` |
| 22 | VQE、variational principle 與 parameter-shift gradient | `lessons/day22_vqe_parameter_shift.py` |
| 23 | 有限 shots、Pauli measurement grouping 與 VQE loss noise | `lessons/day23_finite_shot_vqe.py` |
| 24 | SPSA、simultaneous perturbation 與 noisy VQE optimization | `lessons/day24_spsa_noisy_vqe.py` |
| 25 | Barren plateau、global cost 與梯度方差尺度 | `lessons/day25_barren_plateau.py` |
| 26 | Quantum natural gradient、QFIM 與 Bloch-sphere 幾何 | `lessons/day26_quantum_natural_gradient.py` |
| 27 | Quantum Circuit Born Machine、KL loss 與相關分布生成 | `lessons/day27_quantum_circuit_born_machine.py` |
| 28 | Sample-based MMD、Hamming kernel 與三 qubit QCBM | `lessons/day28_mmd_qcbm.py` |
| 29 | Quantum fidelity kernel、Hamming 幾何與 SWAP test | `lessons/day29_quantum_fidelity_kernel.py` |
| 30 | Hadamard test、複數 expectation value 與 ancilla 干涉 | `lessons/day30_hadamard_test.py` |
| 31 | Hadamard-test autocorrelation、Fourier spectral function 與能譜 | `lessons/day31_spectral_function.py` |
| 32 | Quantum Krylov diagonalization、generalized eigenproblem 與 conditioning | `lessons/day32_quantum_krylov.py` |
| 33 | Krylov overlap regularization、canonical orthogonalization 與 noisy null space | `lessons/day33_krylov_regularization.py` |
| 34 | Imaginary-time ground-state filtering 與 variational QITE | `lessons/day34_imaginary_time_evolution.py` |
| 35 | Thermofield double、Gibbs thermal state 與 purification | `lessons/day35_thermofield_double.py` |
| 36 | Variational free-energy minimization、relative entropy 與 thermal-state learning | `lessons/day36_variational_free_energy.py` |
| 37 | Quantum Boltzmann machine、Ising energy model 與 correlated sampling | `lessons/day37_quantum_boltzmann_machine.py` |
| 38 | Transverse-field QBM、non-commuting Gibbs state 與 imaginary-time Trotterization | `lessons/day38_transverse_field_qbm.py` |
| 39 | Non-commuting QBM training、quantum moment matching 與 multi-basis identifiability | `lessons/day39_noncommuting_qbm_training.py` |
| 40 | Shot-based QBM training、multi-basis measurement 與 stochastic gradients | `lessons/day40_shot_based_qbm_training.py` |
| 41 | Readout-error mitigation、calibration matrix 與 bias–variance tradeoff | `lessons/day41_readout_error_mitigation.py` |
| 42 | Zero-noise extrapolation、unitary folding 與 mitigation sampling overhead | `lessons/day42_zero_noise_extrapolation.py` |
| 43 | Probabilistic error cancellation、quasiprobability 與 exponential sampling cost | `lessons/day43_probabilistic_error_cancellation.py` |
| 44 | Symmetry verification、Bell-parity postselection 與 undetectable errors | `lessons/day44_symmetry_verification.py` |
| 45 | Virtual distillation、density-matrix powers 與 coherent-error floor | `lessons/day45_virtual_distillation.py` |
| 46 | Pauli twirling、randomized compiling 與 coherent-error accumulation | `lessons/day46_pauli_twirling.py` |
| 47 | Randomized benchmarking、Clifford twirling 與 average gate fidelity | `lessons/day47_randomized_benchmarking.py` |
| 48 | Interleaved randomized benchmarking、decay-rate ratio 與 target-gate fidelity | `lessons/day48_interleaved_randomized_benchmarking.py` |
| 49 | Noise unitarity、Pauli transfer matrix 與 coherent–stochastic error diagnosis | `lessons/day49_noise_unitarity.py` |
| 50 | Quantum process tomography、affine Bloch map 與 noise-channel reconstruction | `lessons/day50_process_tomography.py` |
| 51 | CPTP projection、Choi physicality 與 constrained process tomography | `lessons/day51_cptp_projection.py` |
| 52 | Gate-set tomography、SPAM bias 與 gauge ambiguity | `lessons/day52_gate_set_tomography_gauge.py` |
| 53 | Long-sequence GST、coherent-error amplification 與 optimal germ length | `lessons/day53_long_sequence_gst.py` |
| 54 | Robust phase estimation、多尺度 phase unwrapping 與 alias resolution | `lessons/day54_robust_phase_estimation.py` |
| 55 | Bayesian quantum phase estimation、posterior update 與 multimodal aliasing | `lessons/day55_bayesian_phase_estimation.py` |
| 56 | Bayesian experimental design、expected information gain 與 adaptive calibration | `lessons/day56_bayesian_experiment_design.py` |
| 57 | Fisher information、Cramér–Rao bound 與 resource-aware optimal sequence length | `lessons/day57_fisher_information.py` |
| 58 | Fisher information matrix、multiparameter identifiability 與 D-optimal Ramsey design | `lessons/day58_fisher_information_matrix.py` |
| 59 | Multiparameter quantum estimation、measurement incompatibility 與 precision tradeoff | `lessons/day59_multiparameter_incompatibility.py` |
| 60 | SIC-POVM、Naimark dilation 與單設定 qubit tomography | `lessons/day60_sic_povm.py` |
| 61 | Maximum-likelihood tomography、physicality constraint 與 cross-entropy fitting | `lessons/day61_maximum_likelihood_tomography.py` |
| 62 | Bayesian quantum tomography、credible intervals 與 posterior prediction | `lessons/day62_bayesian_tomography.py` |
| 63 | Sequential Monte Carlo、ESS-triggered resampling 與 Metropolis rejuvenation | `lessons/day63_sequential_monte_carlo.py` |
| 64 | Adaptive Bayesian tomography、expected information gain 與量測軸設計 | `lessons/day64_adaptive_tomography.py` |
| 65 | Classical shadows、隨機 Pauli measurements 與多 observable 預測 | `lessons/day65_classical_shadows.py` |
| 66 | Locally biased classical shadows、Hamiltonian-aware basis allocation 與 variance reduction | `lessons/day66_locally_biased_shadows.py` |
| 67 | Derandomized classical shadows、greedy Pauli coverage 與 deterministic measurement scheduling | `lessons/day67_derandomized_shadows.py` |
| 68 | Classical-shadow U-statistics、purity 與 Rényi-2 entropy | `lessons/day68_shadow_purity_u_statistic.py` |
| 69 | Subsystem classical shadows、Rényi-2 entanglement entropy 與 symmetry averaging | `lessons/day69_shadow_entanglement_entropy.py` |
| 70 | Mixed-state entanglement、PPT criterion 與 classical-shadow Bell witness | `lessons/day70_shadow_entanglement_witness.py` |
| 71 | Entanglement purification、bilateral CNOT 與 fidelity–yield tradeoff | `lessons/day71_entanglement_purification.py` |
| 72 | Noisy entanglement purification、fidelity ceiling 與 purification window | `lessons/day72_noisy_entanglement_purification.py` |
| 73 | Entanglement swapping、Bell-measurement feed-forward 與 repeater correlation decay | `lessons/day73_entanglement_swapping.py` |
| 74 | Heralded repeater links、quantum-memory decoherence 與 cutoff trade-off | `lessons/day74_repeater_memory_cutoff.py` |
| 75 | Hashing bound、coherent information 與 distillable-entanglement rate | `lessons/day75_distillable_entanglement_rate.py` |
| 76 | Quantum erasure channel、coherent information 與 no-cloning capacity threshold | `lessons/day76_quantum_erasure_channel.py` |
| 77 | Three-qubit bit-flip code、stabilizer syndrome 與 coherent recovery | `lessons/day77_three_qubit_bit_flip_code.py` |
| 78 | Three-qubit phase-flip code、Hadamard basis change 與 X-type stabilizers | `lessons/day78_three_qubit_phase_flip_code.py` |
| 79 | Nine-qubit Shor code、degenerate syndromes 與任意單一 Pauli error correction | `lessons/day79_shor_code.py` |
| 80 | Five-qubit perfect code、quantum Hamming bound 與 perfect syndrome packing | `lessons/day80_five_qubit_perfect_code.py` |
| 81 | Knill–Laflamme condition、error subspace orthogonality 與 correctable Kraus span | `lessons/day81_knill_laflamme_condition.py` |
| 82 | Logical amplitude damping、entanglement fidelity 與 first-order error suppression | `lessons/day82_logical_amplitude_damping.py` |
| 83 | Noisy syndrome measurement、多輪多數決與 fault-tolerant decoding 的入口 | `lessons/day83_repeated_syndrome_measurement.py` |
| 84 | Space-time syndrome decoding、hidden Markov model 與 Viterbi inference | `lessons/day84_spacetime_viterbi_decoder.py` |
| 85 | Bayesian syndrome filtering、forward–backward smoothing 與 posterior uncertainty | `lessons/day85_bayesian_syndrome_smoothing.py` |
| 86 | Baum–Welch EM、syndrome-only noise calibration 與 latent-variable learning | `lessons/day86_em_noise_learning.py` |
| 87 | Heterogeneous hardware noise、vector EM calibration 與 model mismatch | `lessons/day87_heterogeneous_noise_em.py` |
| 88 | Correlated burst errors、factorized-prior failure 與 syndrome likelihood fitting | `lessons/day88_correlated_burst_noise.py` |
| 89 | Space-time detection events、spatial/temporal signatures 與 matching-graph weights | `lessons/day89_spacetime_detection_events.py` |
| 90 | Minimum-weight matching、bitmask dynamic programming 與 greedy-decoder failure | `lessons/day90_minimum_weight_matching.py` |
| 91 | Repetition-code distance scaling、logical error suppression 與 threshold | `lessons/day91_repetition_code_distance_scaling.py` |
| 92 | Rare-event importance sampling、likelihood ratio 與 logical error estimation | `lessons/day92_rare_event_importance_sampling.py` |
| 93 | Adaptive importance sampling、weighted cross entropy 與 learned rare-event proposal | `lessons/day93_adaptive_importance_sampling.py` |
| 94 | Mixture importance sampling、multimodal logical failures 與 defensive mode coverage | `lessons/day94_mixture_importance_sampling.py` |
| 95 | Autoregressive error generator、weighted Markov learning 與 correlated rare events | `lessons/day95_autoregressive_error_generator.py` |
| 96 | Noise-aware maximum-likelihood decoding、correlated priors 與 structured-error correction | `lessons/day96_noise_aware_ml_decoder.py` |
| 97 | Bayesian posterior-predictive decoding、Beta noise calibration 與 parameter uncertainty | `lessons/day97_bayesian_noise_decoder.py` |
| 98 | Decision-aware sequential calibration、posterior confidence 與 decoder stopping rule | `lessons/day98_decision_aware_calibration.py` |
| 99 | Decision-focused Bayesian experiment design、Beta–Binomial information gain 與 calibration cost | `lessons/day99_decision_focused_experiment_design.py` |
| 100 | Soft logical decoding、log-likelihood ratio 與 selective uncertainty control | `lessons/day100_soft_decoding_logical_llr.py` |
| 101 | Decoder confidence calibration、reliability diagram 與 temperature scaling | `lessons/day101_decoder_confidence_calibration.py` |
| 102 | Split conformal decoding、set-valued corrections 與 finite-sample coverage | `lessons/day102_conformal_decoder_sets.py` |
| 103 | Importance-weighted conformal decoding、noise drift 與 density-ratio correction | `lessons/day103_importance_weighted_conformal.py` |
| 104 | Sequential syndrome likelihood、Page CUSUM 與 quantum-noise drift detection | `lessons/day104_sequential_noise_drift_detection.py` |
| 105 | Multi-hypothesis GLR-CUSUM、unknown noise drift 與 post-alarm model identification | `lessons/day105_glr_cusum_unknown_drift.py` |
| 106 | Bayesian model averaging、posterior-predictive decoding 與 online drift adaptation | `lessons/day106_bayesian_model_averaged_decoder.py` |
| 107 | Switching Bayesian decoder、Markov hazard 與 nonstationary noise tracking | `lessons/day107_switching_bayesian_decoder.py` |
| 108 | HMM forward–backward smoothing、offline noise inference 與 Qiskit recovery | `lessons/day108_hmm_forward_backward_smoothing.py` |
| 109 | HMM Viterbi decoding、joint MAP trajectory 與 task-specific logical loss | `lessons/day109_hmm_viterbi_decoder.py` |
| 110 | HSMM explicit-duration decoding、dwell-time prior 與 quantum recovery | `lessons/day110_hsmm_duration_decoder.py` |

## 命名慣例

後續每日課程使用：

```text
lessons/dayNN_topic_name.py
```

每個檔案可獨立執行，並印出量子電路、statevector、機率或量測結果。
