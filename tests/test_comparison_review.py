"""State/action indexing, distinct motion observations and saved review provenance."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from robot_agent.data_io import OUTPUTS
from robot_agent import comparison_review as review
from robot_agent.model_comparison import comparison_summary, paired_cases


class ComparisonReviewTests(unittest.TestCase):
    def setUp(self):
        base = (OUTPUTS / 'test_tmp').resolve()
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='review_', dir=base)
        self.root = Path(temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(base))
        self.addCleanup(temporary.cleanup)
        self.metadata = self.root / 'metadata.json'
        self.metadata.write_text('{}', encoding='utf-8')
        self.summary = self.root / 'summary.json'
        self.summary.write_text('{}', encoding='utf-8')
        self.trajectory = self.root / 'trajectory.csv'
        self.trajectory.write_text('step,coverage\n1,.4\n', encoding='utf-8')
        case = {'source_summary': str(self.summary), 'trajectory': str(self.trajectory)}
        self.data = {'comparison_id': 'fixture', 'sources': [{'path': str(self.metadata)}], 'seeds': [101],
                     'pairs': [{'seed': 101, 'local': case, 'diffusion': case}]}

    def episode(self, initial=.1):
        values = [.2, .6, .4, .4, .4]
        rows = [{'step': i + 1, 'before_x': i * 2., 'before_y': 0., 'after_x': (i + 1) * 2., 'after_y': 0.,
                 'target_x': i * 2. + 3., 'target_y': 0., 'block_x': 10., 'block_y': 10., 'block_angle': 0.,
                 'coverage': value, 'plan_action_index': i % 8, 'plan_generated': i == 0} for i, value in enumerate(values)]
        summary = {'seed': 101, 'policy': 'model', 'success': False, 'steps_executed': 5, 'initial_coverage': initial,
                   'final_coverage': .4, 'initial_position': [0., 0.], 'initial_block_pose': [10., 10., 0.]}
        return summary, rows

    def test_peak_and_drop_use_post_action_state_numbers(self):
        metrics, _ = review.review_episode(*self.episode(), tail_window=2)
        self.assertEqual(metrics['peak_state_step'], 2)
        self.assertEqual(metrics['first_5pp_drop_after_peak_state_step'], 3)
        self.assertEqual(metrics['steps_from_peak_to_first_5pp_drop'], 1)
        self.assertEqual(metrics['worst_coverage_change_step'], 3)
        self.assertEqual(metrics['worst_step_plan_action_index'], 2)

    def test_initial_state_can_be_the_peak(self):
        metrics, _ = review.review_episode(*self.episode(initial=.8), tail_window=2)
        self.assertEqual(metrics['peak_state_step'], 0)
        self.assertEqual(metrics['first_5pp_drop_after_peak_state_step'], 1)

    def test_pusher_motion_does_not_imply_object_motion(self):
        metrics, _ = review.review_episode(*self.episode(), tail_window=2)
        self.assertTrue(metrics['static_object_tail'])
        self.assertTrue(metrics['moving_pusher_static_object_tail'])
        self.assertFalse(metrics['near_static_tail'])
        self.assertEqual(metrics['tail_mean_actual_step'], 2.)
        self.assertEqual(metrics['tail_block_max_translation'], 0.)

    def test_saved_review_is_ignored_after_any_evidence_file_changes(self):
        folder = self.root / 'fixture'
        folder.mkdir()
        result = {'comparison_id': 'fixture', 'evidence_fingerprint': review.evidence_fingerprint(self.data)}
        (folder / 'review.json').write_text(json.dumps(result), encoding='utf-8')
        (folder / 'latest.json').write_text(json.dumps({'review_summary': 'fixture/review.json'}), encoding='utf-8')
        with patch.object(review, 'REVIEW_ROOT', self.root):
            self.assertIsNotNone(review.load_saved_review(self.data))
            self.trajectory.write_text('step,coverage\n1,.3\n', encoding='utf-8')
            self.assertIsNone(review.load_saved_review(self.data))

    def test_review_pointer_cannot_escape_review_directory(self):
        folder = self.root / 'fixture'
        folder.mkdir()
        (folder / 'latest.json').write_text(json.dumps({'review_summary': '../outside.json'}), encoding='utf-8')
        with patch.object(review, 'REVIEW_ROOT', self.root), self.assertRaises(ValueError):
            review.load_saved_review(self.data)

    def test_tools_attach_review_without_mutating_original_pairs(self):
        saved = {'findings': {'reviewed_pairs': 1}, 'source_review': 'saved-review.json', 'report': 'review.md', 'scope': 'offline',
                 'cases': [{'seed': 101, 'local': {'metrics': {'final_coverage': .2}}, 'diffusion': {'metrics': {'final_coverage': .4}}}]}
        with patch.object(review, 'load_saved_review', return_value=saved):
            self.assertIn('trajectory_review', comparison_summary(self.data))
            result = paired_cases(self.data, [101])
            self.assertEqual(result['cases'][0]['trajectory_review']['diffusion']['final_coverage'], .4)
        self.assertNotIn('trajectory_review', self.data['pairs'][0])


if __name__ == '__main__':
    unittest.main()
