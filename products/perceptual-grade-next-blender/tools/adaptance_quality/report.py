"""Measure native Adaptance changes through the pinned ACES HDR display."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from color_tools.kernel import prepare, prepare_linear
from color_tools.kernel.boundary import prepare_boundary
from color_tools.template_build import (
    adaptance_inverse, color_graph, parameter_color, stage2_graph,
)
from tools.perceptual_grade.reports import cases, color_local, full_cases, hdr_metrics, oracle
from tools.perceptual_grade.reports.evaluate import evidence_hashes
from tools.perceptual_grade.reports.gpu_report import _json_values
from tools.perceptual_grade.reports.native import NativeFixture
from . import baseline, policy


class BaselineGraph(baseline.LegacyAdaptance, stage2_graph.ParameterGraph):
    """Same parameter banks, samplers, controls and guards as the candidate."""


def baseline_builder(prepared, tree_type):
    return stage2_graph.build_stage2_group(
        prepared, tree_type, diagnostics=True, graph_type=BaselineGraph,
    )


CANDIDATE_BUILDER = partial(stage2_graph.build_stage2_group, diagnostics=True)


def corpus():
    """Include every full/UI case with active Adaptance and reset identity."""
    return [row for row in (*full_cases.grades(), *full_cases.ui_boundaries())
            if row[0] == 'reset' or np.any(row[3].adaptance)]


def source_identity():
    from color_tools.kernel import stage2_parameters, stage2_bindings, color_resolution

    sources = evidence_hashes()
    sources['quality_sha256'] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), Path(__file__).with_name('live_runner.py'),
                     Path(__file__).with_name('launch.py'),
                     Path(__file__).with_name('admission.py'),
                     *(Path(module.__file__) for module in
            (baseline, policy, stage2_graph, parameter_color, color_graph,
             adaptance_inverse, hdr_metrics,
             stage2_parameters, stage2_bindings, color_resolution)))
    }
    return sources


def _local_builder(graph_type):
    """Use the selected equation in the shared isolated-stage fixture."""
    def build(prepared, tree_type):
        with patch.object(color_local, 'Graph', graph_type):
            return color_local.stage_builder(prepared, tree_type,
                                             isolated=True, stage='adaptance')
    return build


def _local(prepared, expected, tone, settings, context, render):
    from color_tools.perceptual_grade_reference.responses import State
    from color_tools.template_build.graph import Graph

    class LegacyLocal(baseline.LegacyAdaptance, Graph):
        pass

    warp = oracle.chart_warp(tone, settings)
    toned = expected['tone']
    initial = State(toned.q, toned.ja*abs(toned.ja))
    chart_input = next(source for stage, source, _ in
                       color_local.local_color_frames(warp, initial) if stage == 'adaptance')

    # Neutral inputs expose the target itself. Sampling either side of -target
    # stresses endpoint continuity and direction while retaining exact signs.
    height = np.asarray((0., 1.e-8, .01, 1., 12., 80., 150., -12., -80., -150.))
    neutral = np.column_stack((height, np.zeros((len(height), 2))))
    targets = warp._adaptance(neutral, inverse=False)[:, 1:]
    directed = [np.column_stack((height, factor * targets))
                for factor in (-1.0001, -1., -.9999, 0., 1., 2.)]
    directed.append(np.asarray(((1.e-6, 1.e-7, -2.e-7),
                                (1.e4, 1.e5, -1.e5),
                                (-1.e4, -1.e5, 1.e5))))
    extras = warp._state(np.concatenate(directed))
    state = State(np.concatenate((chart_input.q, extras.q)),
                  np.concatenate((chart_input.energy, extras.energy)))
    inputs, rounded = color_local.rounded_state(state)
    reference = color_local.local_color_state(warp, 'adaptance', rounded)

    rows = []
    for variant, graph_type in (('baseline', LegacyLocal), ('candidate', Graph)):
        fixture = NativeFixture(prepared, inputs, context, **render,
                                builder=_local_builder(graph_type))
        try:
            actual = fixture.render()
            metrics = oracle.state_metrics(actual['rgb'], actual['valid'],
                reference.q, reference.energy, rounded.q, rounded.energy)
            finite = all(np.isfinite(actual[name]).all()
                         for name in ('rgb', 'valid', 'saturated'))
            no_false_saturation = bool(np.all(actual['saturated'] <= .5))
            rows.append(dict(variant=variant, samples=len(inputs), state=metrics,
                finite=bool(finite), no_false_saturation=no_false_saturation,
                nodes=actual['stats'],
                passed=bool(finite and no_false_saturation
                            and metrics['significant_sign_mismatches'] == 0)))
        finally:
            fixture.close()
    return rows


def prepared_cases(spaces, smoke, selected=None):
    boundary_cache = {}
    selection = None if selected is None else set(selected)
    for case, linear, tone, color in corpus():
        if selection is not None and case not in selection:
            continue
        if smoke and case not in ('all_active', 'reset'):
            continue
        prepared = prepare(linear, tone, color=color, full_fields=True)
        key = prepared.fl, prepared.aw, prepared.gamma
        if key not in boundary_cache:
            boundary_cache[key] = prepare_boundary(*key)
        for space in spaces:
            values = full_cases.rgba(space, 256 if smoke else 1024)
            current = replace(prepared, space=space, linear=prepare_linear(linear, space),
                              boundary=boundary_cache[key])
            expected = oracle.evaluate_full(values[:, :3], linear, tone, color, space)
            yield case, space, linear, tone, color, values, current, expected


def compare_case(case, space, linear, tone, color, values, prepared, expected,
                 context, render, display):
    outputs = []
    for builder in (baseline_builder, CANDIDATE_BUILDER):
        fixture = NativeFixture(prepared, values, context, **render, builder=builder)
        try:
            outputs.append(fixture.render())
        finally:
            fixture.close()
    assessment = policy.compare_outputs(display, values, expected,
                                        outputs[0], outputs[1], space)
    assessment.update(case=case, space=space, context=context,
                      settings=dict(linear=asdict(linear), tone=asdict(tone),
                                    color=asdict(color)),
                      pixels_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                      baseline_nodes=outputs[0]['stats'],
                      candidate_nodes=outputs[1]['stats'],
                      baseline_render_seconds=outputs[0]['seconds'],
                      candidate_render_seconds=outputs[1]['seconds'])
    if np.any(color.adaptance):
        assessment['local_diagnostics'] = _local(prepared, expected, tone, color,
                                                  context, render)
    else:
        assessment['local_diagnostics'] = []
    return assessment


def write_report(directory, backend, smoke, rows, display, sources, **kwargs):
    stable = sources == source_identity()
    passed = bool(rows and stable and kwargs.get('complete', True)
                  and kwargs.get('error') is None and all(
        record['passed'] and all(local['passed'] for local in record['local_diagnostics'])
        for record in rows))
    report = dict(schema=1, backend=backend, profile='smoke' if smoke else 'full',
                  baseline_revision=baseline.BASELINE_REVISION,
                  baseline='24-round native Adaptance, current parameter transport and guard',
                  reference='Independent float64 chart and guarded export',
                  display=display.metadata, sources=sources, sources_stable_during_run=stable,
                  passed=passed, rows=rows, **kwargs)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'report.json').write_text(json.dumps(_json_values(report), indent=2, allow_nan=False)+'\n')
    lines = ['# Adaptance approximation quality', '',
             f"{backend}, {report['profile']}, {'PASS' if passed else 'FAIL'}.", '',
             'The gate allows at most one fractional full-range 10-bit code of signed worsening after the pinned ACES 2 HDR1000 Rec.2020/PQ transform.',
             'The baseline uses the original native Adaptance equation with the candidate parameter transport and guards.',
             'Raw scene-linear and local-stage errors remain diagnostics.', '',
             '| Case | Space | Context | Max worsening (codes) | Safety | Pass |',
             '|---|---|---|---:|---|---|']
    for result in rows:
        hdr = result['hdr']
        peak = None if hdr is None else hdr['candidate']['worsening']['max']
        lines.append(f"| {result['case']} | {result['space']} | {result['context']} | "
                     f"{peak} | {result['safety_passed']} | {result['passed']} |")
    lines += ['', '| Case | Context | Local variant | Max normalized energy error | Significant sign mismatches | Pass |',
              '|---|---|---|---:|---:|---|']
    for result in rows:
        for local in result['local_diagnostics']:
            metrics = local['state']
            lines.append(f"| {result['case']} | {result['context']} | {local['variant']} | "
                         f"{metrics['energy']:.8g} | {metrics['significant_sign_mismatches']} | "
                         f"{local['passed']} |")
    lines += ['', 'Source hashes, code values, pixel witnesses, safety receipts and raw diagnostics are in report.json.', '']
    (directory/'report.md').write_text('\n'.join(lines))
    return report


def run(directory, *, backend='cpu', smoke=False, selected=None,
        spaces=None, contexts=('compositor', 'shader'), candidate_id='production'):
    import bpy

    if backend not in ('cpu', 'software-gpu'):
        raise ValueError('backend must be cpu or software-gpu')
    if backend == 'software-gpu':
        from tools.perceptual_grade.reports.benchmark import software_gpu_info
        renderer = software_gpu_info()
    else:
        renderer = None
    spaces = tuple(spaces or (('Linear Rec.2020',) if smoke else cases.SPACES))
    if len(set(spaces)) != len(spaces) or len(set(contexts)) != len(contexts) or not contexts:
        raise ValueError('Input spaces and contexts must be nonempty and unique')
    if selected is not None and (not selected or set(selected) - {row[0] for row in corpus()}):
        raise ValueError('Select nonempty known Adaptance quality cases')
    display = hdr_metrics.HDRDisplay(spaces=spaces)
    sources = source_identity()
    rows = []
    for case, space, linear, tone, color, values, prepared, expected in prepared_cases(
            spaces, smoke, selected):
        for context in contexts:
            render = dict(engine='BLENDER_EEVEE' if backend == 'software-gpu' and context == 'shader' else 'CYCLES',
                          device='GPU' if backend == 'software-gpu' and context == 'compositor' else 'CPU',
                          precision='FULL', threads=2)
            result = compare_case(case, space, linear, tone, color, values,
                                  prepared, expected, context, render, display)
            result['candidate_id'] = candidate_id
            rows.append(result)
            peak = None if result['hdr'] is None else result['hdr']['candidate']['worsening']['max']
            print(f"{case} {space} {context}: worsening={peak}, safety={result['safety_passed']}",
                  flush=True)
    return write_report(directory, backend, smoke, rows, display, sources,
                        blender=bpy.app.version_string, renderer=renderer,
                        candidate_id=candidate_id,
                        coverage=dict(samples_per_case=256 if smoke else 1024,
                                      spaces=list(spaces), contexts=list(contexts)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--profile', choices=('smoke', 'full'), default='smoke')
    parser.add_argument('--backend', choices=('cpu', 'software-gpu'), default='cpu')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--spaces', nargs='+', choices=cases.SPACES)
    parser.add_argument('--contexts', nargs='+', choices=('shader', 'compositor'),
                        default=('compositor', 'shader'))
    parser.add_argument('--candidate-id', default='production')
    args = parser.parse_args(argv)
    report = run(args.output_dir, backend=args.backend, smoke=args.profile == 'smoke',
                 selected=args.cases, spaces=args.spaces, contexts=args.contexts,
                 candidate_id=args.candidate_id)
    if not report['passed']:
        raise SystemExit('Adaptance approximation quality gate failed; inspect report.json')


if __name__ == '__main__':
    main()
