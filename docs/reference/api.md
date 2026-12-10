# Python Reference

See the [PSF measurement reference](stats.md) for the `ao_core.stats` API.

::: ao_core
    options:
      members:
        - __version__

::: ao_core.dispatch
    options:
      members:
        - Backend
        - Precision
        - dispatch
        - fastest_backend
        - Equivalence
        - EquivalenceContext
        - EquivalenceResult
        - compare_arrays
        - equivalence_scope
        - format_equivalence_report

::: ao_core.io
    options:
      members:
        - initialize_result
        - write_observation
        - read_result
        - clear_observation
        - collect_schema_issues

::: ao_core.io.ini
    options:
      members:
        - IniSource
        - ini_to_mapping
        - parse_ini
        - polar_to_cartesian
        - read_ini
        - read_ini_array
        - read_ini_scalar
        - read_ini_source
        - resolve_ini_path

::: ao_core.photometry
    options:
      members:
        - WFSPhotometryConfig
        - magnitudes_to_photon_flux
        - photon_flux_to_magnitudes
        - photon_flux_to_photons_per_frame
        - photons_per_frame_to_photon_flux
        - magnitudes_to_photons_per_frame
        - photons_per_frame_to_magnitudes
        - magnitudes_to_effective_photons_per_second

::: ao_core.models.config
    options:
      members:
        - Configuration
        - AtmosphereConfig
        - DeformableMirrorConfig
        - DetectorConfig
        - FittingConfig
        - LensletConfig
        - LoopConfig
        - NaturalGuideStar
        - Pupil
        - SourceConfig
        - TelescopeConfig
        - load_ao_configuration

::: ao_core.models.atmosphere
    options:
      members:
        - frozen_flow_frequency
        - project_atmosphere
        - von_karman_spectrum

::: ao_core.models.control
    options:
      members:
        - FixedGainIntegrator
        - ScalarFeedback
        - TipTiltControl
        - filter_input
        - integrator_noise_covariance
        - integrator_noise_lags
        - integrator_transition
        - polc_transfer
        - reconstructed_noise_covariance
        - scalar_filter
        - scalar_integrator_transfer
        - settling_cut
        - state_matrix
        - tip_tilt_feedback

::: ao_core.models.ho
    options:
      members:
        - AtmosphericPhaseModel
        - BaseController
        - BaseDm
        - BaseReconstructor
        - BaseWfs
        - ChromaticPhaseModel
        - CommandLayout
        - DelayedResidualController
        - DelayedResidualResponse
        - GaussianDm
        - HoPsfConfiguration
        - HoPsfModel
        - HoPsfPrediction
        - HoPsfRequest
        - LayerSlopeResponse
        - MatrixReconstructor
        - MirrorGeometry
        - PhaseFitReconstructor
        - PreparedController
        - PreparedDm
        - PreparedReconstructor
        - PreparedWfs
        - ProjectedPolcController
        - ShackHartmannWfs
        - SlopeLayout
        - SlopePrior
        - decode_ho_psf

::: ao_core.models
    options:
      members:
        - FullPsfCase
        - FullPsfInputs
        - FullPsfModel
        - FullPsfOutput
        - FullPsfRequest
        - FullPsfPrediction
        - FullPsfUncertainty

::: ao_core.models.ScienceHoLookup
    options:
      members:
        - __call__

::: ao_core.models.NgsHoLookup
    options:
      members:
        - __call__

::: ao_core.models.lo
    options:
      members:
        - AtmosphericTiltCovarianceModel
        - CentroidErrorFourierTable
        - FilteredLoCovariances
        - FourierCentroidErrorBlurModel
        - FourierCentroidErrorDistribution
        - GaussianBlurModel
        - LoBlurModel
        - LoBlurRequest
        - LoInputProvider
        - LoInputs
        - LoSensingDiagnostics
        - LoSensingSettings
        - LowOrderDistribution
        - NgsHoMetrics
        - NgsSensingModel
        - NormalizedCentroidErrorFourierTable
        - SampledCentroidErrorBlurModel
        - SampledCentroidErrorDistribution
        - ResidualComaCovarianceModel
        - centroid_noise_frames
        - prepare_pupil_modes
        - solve_supplied_lo

::: ao_core.models.exposure
    options:
      members:
        - exposure_variance

::: ao_core.models.metrics
    options:
      members:
        - metric_covariance
        - phase_responses

::: ao_core.models.optics
    options:
      members:
        - PupilPairGeometry
        - SuppliedImageModalResponse
        - apply_finite_fov_otfs
        - covariance_matched_displacement_otfs
        - gaussian_covariance_tolerance
        - image_plane_gaussian_otf

::: ao_core.models.pupil
    options:
      members:
        - LocalCubicPupilResponse
        - ModalPupil
        - prepare_modal_pupil
        - pupil_tilt_weights
        - sampled_pupil_fourier

::: ao_core.models.reconstruction
    options:
      members:
        - factor_modal_covariance
        - lo_reconstructor
        - modal_covariance_blocks
        - solve_lo_reconstructor

::: ao_core.models.residual
    options:
      members:
        - FieldCovariance
        - TiltCommandCovariances
        - TiltErrorBreakdown
        - TiltResidualCovariances
        - assemble_tilt_residual_covariances
        - response_covariance
        - source_minus_correction_covariance
        - tilt_error_breakdown
        - wind_aligned_tilt_covariance

::: ao_core.models.sensing
    options:
      members:
        - DirectCentroid
        - PixelSpot
        - centered_measurement_noise
        - centroid_noise_prior
        - clipped_normal_laplace
        - diffraction_calibration
        - lgs_footprint_phase
        - modal_lgs_response
        - optical_mean
        - sample_centroid_errors
        - sensor_response

::: ao_core.models.uncertainty
    options:
      members:
        - MeanPsf
        - SamplingSettings
        - UncertaintyMetricPrediction

::: ao_core.models.RamCache

::: ao_core.models.DiskCache

::: ao_core.models.DiskCachePath
