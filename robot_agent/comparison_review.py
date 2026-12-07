"""Numerical review of saved paired trajectories and provenance-checked evidence for the Agent."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .data_io import OUTPUTS
from .failure_analysis import contained_path
from .trajectory_diagnostics import diagnose_trajectory


REVIEW_ROOT = OUTPUTS / 'agent_reviews'


def evidence_fingerprint(data):
    paths = {source['path'] for source in data['sources']}
    for pair in data['pairs']:
        for name in ('local', 'diffusion'):
            paths.update(pair[name][key] for key in ('source_summary', 'trajectory'))
    digest = hashlib.sha256()
    for name in sorted(paths):
        path = Path(name).resolve()
        digest.update(path.as_posix().encode('utf-8'))
        with path.open('rb') as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def review_episode(summary, rows, tail_window=30):
    metrics, series = diagnose_trajectory(summary, rows, tail_window=tail_window)
    coverage = series['coverage']  # State zero is the reset state; row k-1 is state k.
    peak = int(np.argmax(coverage))
    drop = float(coverage[peak] - coverage[-1])
    after_peak = np.flatnonzero(coverage[peak:] <= coverage[peak] - .05 + 1e-12)
    first_drop = int(peak + after_peak[0]) if len(after_peak) else None
    reached90 = np.flatnonzero(coverage >= .9)
    worst_step = int(np.argmin(np.diff(coverage))) + 1
    worst_row = rows[worst_step - 1]
    static_object = bool(metrics['tail_block_max_translation'] <= 1.
                         and metrics['tail_block_max_rotation_degrees'] <= 1.
                         and metrics['tail_coverage_range'] <= .0001)
    metrics.update(peak_state_step=peak, peak_to_final_drop=drop,
                   first_90_percent_state_step=int(reached90[0]) if len(reached90) else None,
                   first_5pp_drop_after_peak_state_step=first_drop,
                   steps_from_peak_to_first_5pp_drop=first_drop - peak if first_drop is not None else None,
                   worst_coverage_change_step=worst_step,
                   worst_single_step_coverage_change=float(np.diff(coverage)[worst_step - 1]),
                   worst_step_plan_action_index=int(worst_row['plan_action_index']) if 'plan_action_index' in worst_row else None,
                   worst_step_generated_new_plan=worst_row.get('plan_generated') in (True, 'True') if 'plan_generated' in worst_row else None,
                   static_object_tail=static_object,
                   moving_pusher_static_object_tail=static_object and metrics['tail_max_actual_step'] > 1.,
                   tail_net_gain_at_least_1pp=metrics['tail_coverage_gain'] >= .01)
    return metrics, series


def summarize_review(cases):
    failures = [row for row in cases if not row['diffusion']['metrics']['success']]
    near = [row for row in failures if row['diffusion']['metrics']['final_coverage'] >= .9]
    return {'reviewed_pairs': len(cases), 'failed_episodes': len(failures),
            'near_success_seeds': [r['seed'] for r in near],
            'near_success_moving_pusher_static_object': [r['seed'] for r in near if r['diffusion']['metrics']['moving_pusher_static_object_tail']],
            'near_success_tail_net_gain_at_least_1pp': [r['seed'] for r in near if r['diffusion']['metrics']['tail_net_gain_at_least_1pp']],
            'failure_pusher_and_object_near_static_tail': [r['seed'] for r in failures if r['diffusion']['metrics']['near_static_tail']],
            'failure_pusher_max_step_at_most_1': [r['seed'] for r in failures if r['diffusion']['metrics']['tail_max_actual_step'] <= 1.],
            'failed_peak_to_final_drop_at_least_5pp': [r['seed'] for r in failures if r['diffusion']['metrics']['peak_to_final_drop'] >= .05],
            'relative_regression_seeds': [r['seed'] for r in cases if r['diffusion']['metrics']['final_coverage'] < r['local']['metrics']['final_coverage'] - 1e-12],
            'tail_window': 30,
            'interpretation_limit': 'Numerical observations only; no contact, causal attribution or future success is inferred.'}


def load_saved_review(data):
    pointer = REVIEW_ROOT / data['comparison_id'] / 'latest.json'
    if not pointer.is_file():
        return None
    selected = json.loads(pointer.read_text(encoding='utf-8'))
    path = contained_path(REVIEW_ROOT, selected['review_summary'])
    result = json.loads(path.read_text(encoding='utf-8'))
    if result.get('comparison_id') != data['comparison_id']:
        raise ValueError('Saved review belongs to a different comparison.')
    if result.get('evidence_fingerprint') != evidence_fingerprint(data):
        return None  # Never attach old diagnostics after source evidence changes.
    result['source_review'] = path.as_posix()
    return result
