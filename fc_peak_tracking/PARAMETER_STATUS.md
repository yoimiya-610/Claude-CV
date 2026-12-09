# Parameter status

**Every value in `configs/default.yaml` is an initial heuristic parameter (`parameter_status.default: initial_heuristic_unvalidated`). None has been validated against independent experimental ground truth, and none is a validated optimum.**

Tags: `SPEC` = initial value suggested by the specification; `IMPL` = implementation choice made during development; `PHYS` = physical constant or textbook relation (reference value, not a tuned threshold). A tag does not mean validated.

| parameter | value | source tag | note |
|---|---|---|---|
| `algorithm.name` | `physics_constrained_fc_tracking` | - |  |
| `algorithm.version` | `'0.1.0'` | - |  |
| `algorithm.deterministic` | `true` | - |  |
| `parameter_status.default` | `initial_heuristic_unvalidated` | - |  |
| `parameter_status.validated` | `[]` | - |  |
| `parameter_status.validation_evidence` | `{}` | - |  |
| `input.potential_unit` | `V` | - |  |
| `input.current_unit` | `A` | - |  |
| `input.current_sign` | `anodic_positive` | - |  |
| `input.prefer_instrument_raw` | `true` | - |  |
| `input.allow_pdf_vector` | `true` | - |  |
| `input.reference_default` | `as_exported` | - | never assumed to be vs. Li/Li+ |
| `preprocessing.split_scan_direction` | `true` | - |  |
| `preprocessing.direction.vertex_min_prominence_mV` | `50.0` | IMPL | [IMPL] min potential excursion that defines a scan reversal |
| `preprocessing.direction.hold_threshold_mV` | `0.02` | IMPL | [IMPL] /dE/ per sample below this = hold / plateau sample |
| `preprocessing.direction.min_hold_points` | `5` | IMPL | [IMPL] consecutive hold samples needed to mark a hold segment |
| `preprocessing.direction.min_branch_span_mV` | `100.0` | IMPL | [IMPL] shorter branches are not analysed |
| `preprocessing.direction.partial_branch_fraction` | `0.8` | IMPL | [IMPL] span below this fraction of the cycle window -> partial |
| `preprocessing.cycle_pairing` | `anodic_then_cathodic` | - | Fc+ reduced on the sweep that follows the oxidation sweep |
| `preprocessing.cycle_selection` | `configured_or_all` | - |  |
| `preprocessing.primary_cycle_rule` | `last_complete` | IMPL | [IMPL] first_complete / last_complete / configured |
| `preprocessing.selected_cycle` | `null` | - | integer cycle key when primary_cycle_rule = configured |
| `preprocessing.stitch_closed_loop` | `auto` | - | auto (PDF closed paths only) / always / never |
| `preprocessing.stitch_tolerance_mV` | `5.0` | IMPL | [IMPL] end/start potential gap allowed for stitching |
| `preprocessing.ir_correction` | `metadata_only` | - | none / metadata_only |
| `preprocessing.resample_uniform_potential` | `true` | - |  |
| `preprocessing.potential_step_mV` | `2.0` | SPEC | [SPEC] |
| `preprocessing.interpolation` | `linear` | - | linear / pchip |
| `preprocessing.max_gap_mV` | `10.0` | IMPL | [IMPL] no interpolation across larger gaps |
| `preprocessing.smoothing.enabled` | `true` | - |  |
| `preprocessing.smoothing.method` | `savitzky_golay` | - |  |
| `preprocessing.smoothing.window_mV` | `15.0` | SPEC | [SPEC] |
| `preprocessing.smoothing.polyorder` | `3` | SPEC | [SPEC] |
| `preprocessing.smoothing.sensitivity_windows_mV` | `[9.0, 25.0]` | IMPL | [IMPL] alternative windows for stability check |
| `preprocessing.smoothing.position_tolerance_mV` | `8.0` | IMPL | [IMPL] peak counted as stable if found within this distance |
| `preprocessing.noise.method` | `robust_mad` | - |  |
| `preprocessing.noise.estimator` | `second_difference` | IMPL | [IMPL] MAD of 2nd differences of raw samples / sqrt(6) |
| `preprocessing.noise.min_points` | `30` | IMPL | [IMPL] |
| `preprocessing.noise.noise_floor_A` | `null` | - | instrument-specific; required if estimate invalid |
| `preprocessing.noise.diagnostic_relative_floor` | `1.0e-4` | IMPL | [IMPL] fraction of branch current range; DIAGNOSTIC ONLY, |
| `preprocessing.noise.trust_pdf_vector_noise` | `false` | - | digitised vector paths do not carry instrument noise |
| `preprocessing.baseline.enabled` | `true` | - |  |
| `preprocessing.baseline.method` | `adaptive` | - | adaptive / asls / masked_polynomial / none |
| `preprocessing.baseline.prefer_matched_blank` | `true` | - |  |
| `preprocessing.baseline.preserve_raw_signal` | `true` | - |  |
| `preprocessing.baseline.asls.stiffness_window_mV` | `150.0` | IMPL | [IMPL] lambda = (window/step)^4 |
| `preprocessing.baseline.asls.asymmetry` | `0.01` | IMPL | [IMPL] |
| `preprocessing.baseline.asls.iterations` | `25` | IMPL | [IMPL] |
| `preprocessing.baseline.masked_polynomial.degree` | `1` | IMPL | [IMPL] |
| `preprocessing.baseline.masked_polynomial.mask_width_factor` | `1.5` | IMPL | [IMPL] mask = peak +/- factor * half-prominence width |
| `preprocessing.baseline.masked_polynomial.iterations` | `3` | IMPL | [IMPL] |
| `preprocessing.baseline.sensitivity.alt_method` | `stiffer_asls` | IMPL | stiffer_asls / masked_polynomial / none  [IMPL] |
| `preprocessing.baseline.sensitivity.alt_stiffness_factor` | `3.0` | IMPL | [IMPL] stiffer AsLS smoothness multiplier |
| `preprocessing.baseline.sensitivity.position_tolerance_mV` | `10.0` | IMPL | [IMPL] BASELINE_SENSITIVE if alt baseline moves peak more |
| `preprocessing.baseline.sensitivity.current_rel_tolerance` | `0.30` | IMPL | [IMPL] or changes residual peak current more (relative) |
| `preprocessing.baseline.background_dominated_ratio` | `3.0` | IMPL | [IMPL] baseline variation across peak / residual prominence |
| `peak_detection.adaptive_prominence` | `true` | - |  |
| `peak_detection.min_prominence_A` | `null` | - | derive from noise unless calibrated |
| `peak_detection.min_snr` | `3.0` | SPEC | [SPEC] candidate generation only, not chemical identity |
| `peak_detection.min_width_mV` | `null` | - | configure from validation |
| `peak_detection.min_distance_mV` | `null` | - |  |
| `peak_detection.detect_shoulder_peaks` | `true` | - | P3: derivative-based HINTS only; no fitted candidates |
| `peak_detection.shoulder_min_snr` | `5.0` | IMPL | [IMPL] |
| `peak_detection.exclude_turning_points` | `true` | - |  |
| `peak_detection.edge_exclusion_mV` | `20.0` | SPEC | [SPEC] |
| `peak_detection.edge_warning_factor` | `2.0` | IMPL | [IMPL] peak within factor x exclusion zone -> EDGE_TRUNCATED |
| `peak_detection.absolute_search_window_V` | `null` | - | no universal fixed window, e.g. [2.8, 3.6] for one batch |
| `peak_detection.prominence_saturation_snr` | `5.0` | SPEC | [SPEC] P0 = 5 x noise |
| `peak_detection.raw_refine_half_window_mV` | `10.0` | IMPL | [IMPL] map processed peak back onto raw samples |
| `peak_detection.raw_match_tolerance_mV` | `10.0` | IMPL | [IMPL] residual peak also visible in raw signal if within |
| `peak_detection.uncertainty_fit_half_window_mV` | `12.0` | IMPL | [IMPL] local quadratic fit for E_uncertainty_V |
| `peak_detection.max_candidates_per_branch` | `25` | IMPL | [IMPL] most prominent kept; pruning recorded |
| `physical_constraints.electron_number` | `1` | PHYS | [PHYS] |
| `physical_constraints.temperature_K_default` | `298.15` | PHYS | [PHYS] used for theory comparison only; flagged as assumed |
| `physical_constraints.peak_separation.ideal_mV` | `57.0` | PHYS | [PHYS] 2.218 RT/nF at 298.15 K (reference, not threshold) |
| `physical_constraints.peak_separation.expected_mV` | `80.0` | SPEC | [SPEC] mu, initial for 5 mV/s batch |
| `physical_constraints.peak_separation.tolerance_mV` | `60.0` | SPEC | [SPEC] sigma |
| `physical_constraints.peak_separation.review_above_mV` | `150.0` | SPEC | [SPEC] LARGE_PEAK_SEPARATION |
| `physical_constraints.peak_separation.review_below_mV` | `40.0` | SPEC | [SPEC] SMALL_PEAK_SEPARATION |
| `physical_constraints.current_ratio.expected` | `1.0` | PHYS | [PHYS] |
| `physical_constraints.current_ratio.log_sigma` | `0.7` | SPEC | [SPEC] |
| `physical_constraints.current_ratio.min_residual_snr` | `3.0` | IMPL | [IMPL] residual peak current below this x noise -> ratio missing |
| `physical_constraints.peak_shape.template` | `theoretical_reversible` | - | theoretical_reversible / none |
| `physical_constraints.peak_shape.similarity` | `centered_cosine` | - | cosine / centered_cosine (raw cosine saturates for positive peaks) |
| `physical_constraints.peak_shape.leading_window_mV` | `120.0` | IMPL | [IMPL] window before the peak in scan direction |
| `physical_constraints.peak_shape.trailing_window_mV` | `60.0` | IMPL | [IMPL] window after the peak |
| `physical_constraints.peak_shape.max_width_stretch` | `2.0` | IMPL | [IMPL] bounded broadening (kinetics / iR); prevents over-fitting |
| `physical_constraints.peak_shape.stretch_steps` | `11` | IMPL | [IMPL] |
| `physical_constraints.peak_shape.min_window_fraction` | `0.6` | IMPL | [IMPL] shape missing if less of the window is available |
| `scoring.peak_separation` | `0.30` | SPEC | [SPEC] |
| `scoring.current_ratio` | `0.20` | SPEC | [SPEC] |
| `scoring.peak_shape` | `0.15` | SPEC | [SPEC] |
| `scoring.prominence` | `0.10` | SPEC | [SPEC] |
| `scoring.composition_continuity` | `0.25` | SPEC | [SPEC] = lambda in the global objective |
| `scoring.missing_feature_policy` | `coverage_penalty` | - |  |
| `scoring.pair_acceptance_cost` | `0.45` | SPEC | [SPEC] tau_pair |
| `scoring.max_pairs_per_cycle` | `400` | IMPL | [IMPL] pruning by L_eff, recorded |
| `global_optimization.enabled` | `true` | - |  |
| `global_optimization.method` | `dynamic_programming` | - |  |
| `global_optimization.continuity_loss` | `huber` | - |  |
| `global_optimization.huber_delta` | `1.5` | SPEC | [SPEC] |
| `global_optimization.half_wave_transition_weight` | `0.70` | SPEC | [SPEC] alpha |
| `global_optimization.transition_center` | `0.50` | SPEC | [SPEC] tau_transition |
| `global_optimization.midpoint_floor_mV` | `25.0` | SPEC | [SPEC] |
| `global_optimization.midpoint_scale_mV_per_fraction` | `250.0` | SPEC | [SPEC] |
| `global_optimization.separation_floor_mV` | `25.0` | SPEC | [SPEC] |
| `global_optimization.separation_scale_mV_per_fraction` | `200.0` | SPEC | [SPEC] |
| `global_optimization.unknown_peak_uncertainty_mV` | `10.0` | SPEC | [SPEC] assumed, not measured |
| `global_optimization.enforce_monotonicity` | `false` | - | must stay false (soft continuity only) |
| `global_optimization.enforce_linearity` | `false` | - | must stay false |
| `global_optimization.allow_missing_states` | `true` | - |  |
| `global_optimization.connect_across_missing` | `false` | - |  |
| `global_optimization.stability_lambdas` | `[0.0, 0.125, 0.25, 0.5]` | IMPL | [IMPL] lambda sensitivity check (0 = local model) |
| `global_optimization.outlier_z` | `3.0` | IMPL | [IMPL] COMPOSITION_OUTLIER threshold on /z_E/ |
| `global_optimization.tie_tolerance` | `1.0e-12` | IMPL | [IMPL] numerical tie threshold for deterministic tie-break |
| `quality_control.min_effective_score_for_acceptance` | `0.65` | SPEC | [SPEC] |
| `quality_control.min_evidence_coverage` | `0.75` | SPEC | [SPEC] |
| `quality_control.min_global_margin` | `0.10` | SPEC | [SPEC] |
| `quality_control.min_local_margin` | `0.10` | SPEC | [SPEC] |
| `quality_control.review_min_pair_score` | `0.45` | IMPL | [IMPL] NULL-optimum with a pair at/above this -> review |
| `quality_control.competition_delta` | `0.15` | IMPL | [IMPL] other pair within this L_eff of selected = competitor |
| `quality_control.low_snr_threshold` | `10.0` | IMPL | [IMPL] LOW_SNR on the selected peaks |
| `quality_control.overlap_distance_factor` | `1.0` | IMPL | [IMPL] other candidate within factor x width -> overlap |
| `quality_control.high_confidence.min_effective_score` | `0.80` | IMPL | [IMPL] |
| `quality_control.high_confidence.min_margin` | `0.25` | IMPL | [IMPL] |
| `quality_control.medium_min_score` | `0.55` | IMPL | [IMPL] review with L_eff >= this -> medium confidence |
| `quality_control.single_peak.min_snr` | `10.0` | IMPL | [IMPL] |
| `quality_control.single_peak.max_pair_separation_mV` | `300.0` | IMPL | [IMPL] opposite candidates beyond this cannot pair |
| `quality_control.allow_ambiguous_assignment` | `true` | - |  |
| `quality_control.allow_single_peak_output` | `true` | - |  |
| `quality_control.allow_rejection` | `true` | - |  |
| `quality_control.retain_alternative_candidates` | `true` | - |  |
| `quality_control.require_review_for_shoulder_only` | `true` | - |  |
| `quality_control.flag_severity.HIGH_CONFIDENCE` | `info` | - |  |
| `quality_control.flag_severity.LARGE_PEAK_SEPARATION` | `blocker` | - |  |
| `quality_control.flag_severity.SMALL_PEAK_SEPARATION` | `blocker` | - |  |
| `quality_control.flag_severity.MULTIPLE_OXIDATION_PEAKS` | `warning` | - |  |
| `quality_control.flag_severity.MULTIPLE_REDUCTION_PEAKS` | `warning` | - |  |
| `quality_control.flag_severity.BACKGROUND_DOMINATED` | `blocker` | - |  |
| `quality_control.flag_severity.BASELINE_SENSITIVE` | `blocker` | - |  |
| `quality_control.flag_severity.SMOOTHING_SENSITIVE` | `warning` | - |  |
| `quality_control.flag_severity.LOW_SNR` | `blocker` | - |  |
| `quality_control.flag_severity.NOISE_ESTIMATE_UNRELIABLE` | `blocker` | - |  |
| `quality_control.flag_severity.POSSIBLE_PEAK_OVERLAP` | `warning` | - |  |
| `quality_control.flag_severity.SHOULDER_ONLY` | `blocker` | - |  |
| `quality_control.flag_severity.EDGE_TRUNCATED` | `blocker` | - |  |
| `quality_control.flag_severity.MISSING_OXIDATION_PEAK` | `warning` | - |  |
| `quality_control.flag_severity.MISSING_REDUCTION_PEAK` | `warning` | - |  |
| `quality_control.flag_severity.COMPOSITION_OUTLIER` | `warning` | - |  |
| `quality_control.flag_severity.GLOBAL_LOCAL_DISAGREEMENT` | `warning` | - |  |
| `quality_control.flag_severity.LAMBDA_SENSITIVE` | `warning` | - |  |
| `quality_control.flag_severity.AMBIGUOUS_ASSIGNMENT` | `blocker` | - |  |
| `quality_control.flag_severity.NO_RELIABLE_PAIR` | `warning` | - |  |
| `quality_control.flag_severity.IR_UNCORRECTED` | `warning` | - |  |
| `quality_control.flag_severity.REFERENCE_UNKNOWN` | `warning` | - |  |
| `quality_control.flag_severity.LOCAL_ONLY` | `info` | - |  |
| `quality_control.flag_severity.PDF_DIGITIZED` | `warning` | - |  |
| `quality_control.flag_severity.INCOMPLETE_CYCLE` | `warning` | - |  |
| `quality_control.flag_severity.CURRENT_UNIT_UNKNOWN` | `warning` | - |  |
| `quality_control.calibration_blocking_flags` | `[REFERENCE_UNKNOWN, CURRENT_UNIT_UNKNOWN]` | - |  |
| `output.oxidation_potential` | `true` | - |  |
| `output.reduction_potential` | `true` | - |  |
| `output.half_wave_potential` | `true` | - |  |
| `output.peak_separation` | `true` | - |  |
| `output.heuristic_score` | `true` | - |  |
| `output.qc_flags` | `true` | - |  |
| `output.annotated_cv` | `true` | - |  |
| `output.diagnostic_plots` | `true` | - |  |
| `output.family_plots` | `true` | - |  |
| `output.save_raw_and_processed` | `true` | - |  |
| `output.save_all_candidates` | `true` | - |  |
| `output.save_config_snapshot` | `true` | - |  |
| `output.max_alternatives` | `5` | - |  |
| `output.figure_formats` | `[png, svg]` | - |  |
| `output.dpi` | `150` | - |  |
| `output.oxidation_color` | `'` | - | E81018' |
| `output.reduction_color` | `'` | - | 05A81F' |
| `output.use_hollow_for_review` | `true` | - |  |

Validation still required (spec 14.1): blank CVs, Fc concentration series, scan-rate series, EIS-based Ru, repeat measurements and a stated reference electrode.
