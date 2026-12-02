"""The authorized one-code Adaptance approximation admission policy."""

import numpy as np

from tools.perceptual_grade.reports.evaluate import assess
from tools.perceptual_grade.reports.hdr_metrics import compare


HDR_WORSENING_LIMIT = 1.0
CONTAINMENT_LIMIT = 8.e-6
AUTO_CONTAINMENT_LIMIT = .01
ALPHA_LIMIT = 2.e-6


def _finite(actual):
    return all(np.isfinite(actual[name]).all()
               for name in ('rgb', 'alpha', 'valid', 'margin', 'saturated'))


def _containment(actual, expected):
    native = actual['rgb'] @ np.linalg.inv(expected['to_scene']).T
    magnitude = np.maximum(1., np.max(abs(native), axis=-1))
    violation = np.maximum(np.max(-native, axis=-1), np.max(native-1024., axis=-1))
    return np.maximum(0., violation)/magnitude


def compare_outputs(display, values, expected, baseline, candidate, space, *, precision='FULL'):
    """Keep raw RGB error diagnostic while enforcing display error and safety."""
    if precision not in ('FULL', 'AUTO'):
        raise ValueError('Expected FULL or AUTO precision')
    baseline_assessment = assess(baseline, expected, values)
    candidate_assessment = assess(candidate, expected, values)
    finite = _finite(baseline) and _finite(candidate)
    hdr = None
    if finite:
        hdr = compare(display.codes(expected['rgb'], space),
                      display.codes(baseline['rgb'], space),
                      display.codes(candidate['rgb'], space), inputs=values,
                      reference_rgb=expected['rgb'], baseline_rgb=baseline['rgb'],
                      candidate_rgb=candidate['rgb'])
    baseline_containment = _containment(baseline, expected)
    candidate_containment = _containment(candidate, expected)
    containment_limit = AUTO_CONTAINMENT_LIMIT if precision == 'AUTO' else CONTAINMENT_LIMIT
    safety = dict(
        finite=bool(finite),
        baseline_alpha_max_absolute=baseline_assessment['alpha_max_absolute'],
        candidate_alpha_max_absolute=candidate_assessment['alpha_max_absolute'],
        changed_alpha_pixels=int(np.count_nonzero(candidate['alpha'] != baseline['alpha'])),
        baseline_validity_mismatches=len(baseline_assessment['validity_mismatches']),
        candidate_validity_mismatches=len(candidate_assessment['validity_mismatches']),
        changed_validity_pixels=int(np.count_nonzero(
            (candidate['valid'] > .5) != (baseline['valid'] > .5))),
        changed_saturation_pixels=int(np.count_nonzero(
            (candidate['saturated'] > .5) != (baseline['saturated'] > .5))),
        baseline_containment_max_normalized=float(np.max(baseline_containment, initial=0.)),
        candidate_containment_max_normalized=float(np.max(candidate_containment, initial=0.)),
        containment_max_worsening_normalized=float(np.max(
            candidate_containment-baseline_containment, initial=0.)),
        baseline_invalid_max_absolute=baseline_assessment['invalid_max_absolute'],
        candidate_invalid_max_absolute=candidate_assessment['invalid_max_absolute'],
    )
    safety_passed = bool(
        finite and safety['baseline_alpha_max_absolute'] <= ALPHA_LIMIT
        and safety['candidate_alpha_max_absolute'] <= ALPHA_LIMIT
        and safety['changed_alpha_pixels'] == 0
        and safety['baseline_validity_mismatches'] == 0
        and safety['candidate_validity_mismatches'] == 0
        and safety['changed_validity_pixels'] == 0
        and safety['changed_saturation_pixels'] == 0
        and safety['baseline_containment_max_normalized'] <= containment_limit
        and safety['candidate_containment_max_normalized'] <= containment_limit
        and (precision != 'AUTO'
             or safety['containment_max_worsening_normalized'] <= CONTAINMENT_LIMIT)
        and safety['baseline_invalid_max_absolute'] == 0.
        and safety['candidate_invalid_max_absolute'] == 0.)
    worsening = None if hdr is None else hdr['candidate']['worsening']['max']
    return dict(passed=bool(safety_passed and worsening is not None
                            and worsening <= HDR_WORSENING_LIMIT),
                safety_passed=safety_passed, safety=safety, hdr=hdr,
                scene_linear_diagnostic=dict(baseline=baseline_assessment,
                                             candidate=candidate_assessment),
                policy=dict(max_signed_hdr_worsening_codes=HDR_WORSENING_LIMIT,
                            raw_final_rgb_limit=1.e-4, raw_final_rgb_precision='diagnostic',
                            raw_local_limit=1.e-5, raw_local_precision='diagnostic',
                            precision=precision, containment_limit=containment_limit,
                            containment_worsening_limit=CONTAINMENT_LIMIT if precision == 'AUTO' else None,
                            alpha_limit=ALPHA_LIMIT))
