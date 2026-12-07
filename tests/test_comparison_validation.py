"""Regression checks for real GLM output limits, template copying and offline recovery."""

import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from robot_agent.comparison_agent import (
    LEGACY_ASSESSMENT_PLACEHOLDER, LEGACY_NEXT_STEP_PLACEHOLDER, MAX_LIMITATIONS,
    SYSTEM_PROMPT, render_interpretation, validate_interpretation,
)
from robot_agent.data_io import OUTPUTS
from scripts import compare_models


class ComparisonValidationTests(unittest.TestCase):
    def setUp(self):
        self.identifier = 'validation_fixture'
        ids = [f'{self.identifier}/seed_{seed}' for seed in (109, 102, 214)]
        self.data = {'comparison_id': self.identifier, 'recommended_cases': [{'case_id': value} for value in ids]}
        self.events = [{'event': 'tool_result', 'name': 'compare_policy_runs', 'result': {'comparison_id': self.identifier}},
                       {'event': 'tool_result', 'name': 'get_paired_cases', 'result': {'comparison_id': self.identifier, 'cases': [{'case_id': value} for value in ids]}}]
        self.answer = {'status': 'analysis_only', 'comparison_id': self.identifier,
                       'assessment': '新策略在已保存开发场景中整体改善，但局部退步和剩余失败仍需分别分析。',
                       'evidence_case_ids': ids,
                       'unverified_hypotheses': ['执行节奏可能影响部分回落场景，但现有比较无法确定因果贡献。'],
                       'limitations': [f'实际限制说明 {index}' for index in range(6)],
                       'next_steps': ['固定权重、场景和采样设置，只改变回合上限，对比成功率和最终覆盖率。']}

    def validate(self, answer=None):
        return validate_interpretation(json.dumps(self.answer if answer is None else answer, ensure_ascii=False), self.data, self.events)

    def test_six_limitations_are_accepted_without_truncation(self):
        text = '```json\n' + json.dumps(self.answer, ensure_ascii=False) + '\n```'
        result, validation = validate_interpretation(text, self.data, self.events)
        self.assertTrue(validation['passed'])
        self.assertEqual(len(result.limitations), 6)
        self.assertFalse(validation['content_review_required'])

    def test_overlong_list_reports_field_and_actual_length(self):
        self.answer['limitations'] = ['restriction'] * (MAX_LIMITATIONS + 1)
        result, validation = self.validate()
        self.assertIsNone(result)
        self.assertFalse(validation['passed'])
        self.assertEqual(validation['field_errors'][0]['field'], 'limitations')
        self.assertIn(str(MAX_LIMITATIONS), validation['errors'][0])
        self.assertIn(str(MAX_LIMITATIONS + 1), validation['errors'][0])

    def test_bad_json_reports_location(self):
        result, validation = validate_interpretation('{broken', self.data, self.events)
        self.assertIsNone(result)
        self.assertEqual(validation['error_stage'], 'json')
        self.assertIn('1', validation['errors'][0])

    def test_template_copies_are_quality_warnings_not_valid_analysis(self):
        self.answer.update(assessment=LEGACY_ASSESSMENT_PLACEHOLDER, next_steps=[LEGACY_NEXT_STEP_PLACEHOLDER])
        result, validation = self.validate()
        self.assertTrue(validation['passed'])  # Structure/references only.
        self.assertTrue(validation['content_review_required'])
        self.assertEqual(set(validation['quality_issue_fields']), {'assessment', 'next_steps'})
        self.assertEqual(compare_models.interpretation_status(validation), 'needs_content_revision')
        rendered = render_interpretation(result, validation)
        self.assertNotIn(LEGACY_ASSESSMENT_PLACEHOLDER, rendered)
        self.assertNotIn(LEGACY_NEXT_STEP_PLACEHOLDER, rendered)

    def test_fabricated_references_are_still_rejected(self):
        self.answer['evidence_case_ids'] = ['invented/seed_999']
        result, validation = self.validate()
        self.assertIsNone(result)
        self.assertFalse(validation['passed'])

    def test_prompt_uses_current_limit_without_answer_placeholders(self):
        self.assertIn(f'2～{MAX_LIMITATIONS}', SYSTEM_PROMPT)
        self.assertNotIn(LEGACY_ASSESSMENT_PLACEHOLDER, SYSTEM_PROMPT)
        self.assertNotIn(LEGACY_NEXT_STEP_PLACEHOLDER, SYSTEM_PROMPT)

    def test_recheck_preserves_original_files_and_never_connects(self):
        base = (OUTPUTS / 'test_tmp').resolve()
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='recheck_', dir=base)
        source = Path(temporary.name).resolve()
        self.assertTrue(source.is_relative_to(base))
        self.addCleanup(temporary.cleanup)
        response = deepcopy(self.answer)
        response.update(assessment=LEGACY_ASSESSMENT_PLACEHOLDER, next_steps=[LEGACY_NEXT_STEP_PLACEHOLDER])
        original = {'comparison.json': json.dumps(self.data),
                    'model_response.txt': json.dumps(response, ensure_ascii=False),
                    'tool_trace.json': json.dumps({'comparison_id': self.identifier, 'events': self.events}),
                    'validation.json': json.dumps({'passed': False}), 'analysis.md': 'original failed report', 'facts.md': 'original facts'}
        for name, content in original.items():
            (source / name).write_text(content, encoding='utf-8')
        original_bytes = {name: (source / name).read_bytes() for name in original}
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network is forbidden')), \
             patch.object(compare_models, 'run_llm', side_effect=AssertionError('LLM is forbidden')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(compare_models.main(['--recheck', str(source)]), 0, output.getvalue())
        folders = list((source / 'rechecks').iterdir())
        self.assertEqual(len(folders), 1)
        checked = json.loads((folders[0] / 'validation.json').read_text(encoding='utf-8'))
        self.assertTrue(checked['passed'])
        self.assertTrue(checked['content_review_required'])
        record = json.loads((folders[0] / 'recheck.json').read_text(encoding='utf-8'))
        self.assertFalse(record['llm_request_attempted'])
        self.assertEqual(record['status'], 'needs_content_revision')
        for name, content in original_bytes.items():
            self.assertEqual((source / name).read_bytes(), content)


if __name__ == '__main__':
    unittest.main()
