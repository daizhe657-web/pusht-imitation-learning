"""Complete-run comparison, mismatched evidence rejection and the real offline tool loop."""

import contextlib
from copy import deepcopy
import csv
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import httpx2

from robot_agent.data_io import OUTPUTS
from robot_agent import model_comparison as comparison
from scripts import compare_models


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        base = (OUTPUTS / 'test_tmp').resolve()
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='compare_', dir=base)
        self.root = Path(temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(base))
        self.addCleanup(temporary.cleanup)
        self.local, self.diffusion = self.root / 'local', self.root / 'diffusion'
        self.identifier = 'fixture_comparison'
        self.spec = {self.identifier: {'local_root': self.local, 'diffusion_root': self.diffusion}}
        self.registry = patch.dict(comparison.COMPARISONS, self.spec, clear=True)
        self.registry.start(); self.addCleanup(self.registry.stop)
        self.seeds = [100, 101, 102]
        local_metrics = {'cell': 'sequence_execute2', 'episodes': 3, 'successes': 0, 'success_rate': 0.,
                         'mean_final_coverage': 1.4 / 3, 'mean_coverage_gain': 1.1 / 3, 'mean_steps': 300.}
        diffusion_metrics = {'episodes': 3, 'successes': 1, 'success_rate': 1 / 3,
                             'mean_final_coverage': 1.61 / 3, 'mean_coverage_gain': 1.31 / 3, 'mean_steps': 601 / 3}
        entries = []
        for side, finals in (('local', [.2, .9, .3]), ('diffusion', [.96, .5, .15])):
            for seed, final in zip(self.seeds, finals):
                success = final > .95
                count = 1 if success else 300
                directory = (self.local / 'evaluation/sequence_execute2' if side == 'local' else self.diffusion / 'model') / f'seed_{seed}'
                directory.mkdir(parents=True)
                rows = []
                for index in range(count):
                    rows.append({'step': index + 1, 'before_x': 100. + index * .01, 'before_y': 200.,
                                 'after_x': 100. + (index + 1) * .01, 'after_y': 200., 'target_x': 120., 'target_y': 200.,
                                 'block_x': 250. + (index + 1) * .1, 'block_y': 250., 'block_angle': 0.,
                                 'coverage': .1 + (final - .1) * (index + 1) / count,
                                 'success': success and index == count - 1, 'terminated': success and index == count - 1,
                                 'truncated': not success and index == count - 1})
                rows[-1]['coverage'] = final
                with (directory / 'trajectory.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
                summary = {'seed': seed, 'policy': 'model', 'steps_executed': count, 'requested_steps': 300,
                           'environment_max_steps': 300, 'success': success, 'initial_success': False,
                           'initial_coverage': .1, 'final_coverage': final, 'max_coverage': max(.1, final),
                           'coverage_gain': final - .1, 'initial_position': [100., 200.], 'initial_block_pose': [250., 250., 0.],
                           'final_position': [100. + count * .01, 200.], 'initial_state': [100., 200., 250., 250., 0.],
                           'initial_image_sha256': f'fixture-image-{seed}', 'history_steps': 2,
                           'checkpoint': str((self.local if side == 'local' else self.diffusion) / 'weights.pt'),
                           'execution_steps': 2 if side == 'local' else 8, 'action_horizon': 8 if side == 'local' else 16,
                           'action_delta_scale': 1., 'video': None, 'gif_preview': None}
                write_json(directory / 'summary.json', summary)
                if side == 'diffusion':
                    entries.append({'policy': 'model', 'seed': seed, 'episode_summary': str((directory / 'summary.json').relative_to(self.diffusion)),
                                    'steps': count, 'success': success, 'final_coverage': final})
        write_json(self.local / 'protocol.json', {'evaluation_seeds': self.seeds, 'max_steps': 300})
        write_json(self.local / 'experiment.json', {'status': 'complete', 'groups': {'sequence8': {'checkpoint': str(self.local / 'weights.pt'), 'sha256': 'fixture'}}, 'aggregate': [local_metrics]})
        write_json(self.diffusion / 'batch_summary.json', {'status': 'complete', 'policy_backend': 'pretrained_diffusion', 'seeds': self.seeds,
                   'max_steps': 300, 'episodes': entries, 'aggregate': {'model': diffusion_metrics}, 'checkpoint': str(self.diffusion / 'weights.pt'),
                   'checkpoint_sha256': 'fixture', 'denoising_steps': 100, 'batch_size': 3, 'sampler_seed': 42, 'sampling_protocol': 'fixture-only'})

    def build(self):
        return comparison.build_comparison(self.identifier)

    def change_json(self, path, edit):
        data = comparison.read_json(path); edit(data); write_json(path, data)

    def test_complete_populations_and_regressions_are_preserved(self):
        data = self.build()
        self.assertEqual(data['runs']['diffusion']['metrics']['successes'], 1)
        self.assertEqual(data['paired_summary']['better'], 1)
        self.assertEqual(data['paired_summary']['worse'], 2)
        self.assertEqual(data['trajectory_steps_checked'], 1501)
        self.assertEqual([case['seed'] for case in data['recommended_cases']], self.seeds)
        self.assertAlmostEqual(data['runs']['diffusion']['metrics']['mean_final_coverage'], 1.61 / 3)
        self.assertIn('训练数据', comparison.render_comparison(data))
        self.assertFalse(data['new_rollouts_performed'])

    def test_saved_totals_cannot_disagree_with_episode_population(self):
        self.change_json(self.diffusion / 'batch_summary.json', lambda d: d['aggregate']['model'].update(successes=3))
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            self.build()

    def test_different_initial_images_cannot_be_paired(self):
        path = self.diffusion / 'model/seed_100/summary.json'
        self.change_json(path, lambda d: d.update(initial_image_sha256='different-image'))
        with self.assertRaisesRegex(ValueError, 'pairing'):
            self.build()

    def test_duplicate_or_incomplete_populations_are_rejected(self):
        path = self.diffusion / 'batch_summary.json'
        self.change_json(path, lambda d: d['episodes'].append(d['episodes'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.build()
        self.change_json(path, lambda d: d.update(status='evaluating'))
        with self.assertRaisesRegex(ValueError, 'complete'):
            self.build()

    def test_evidence_cannot_escape_registered_directory(self):
        self.change_json(self.diffusion / 'batch_summary.json', lambda d: d['episodes'][0].update(episode_summary='../outside.json'))
        with self.assertRaisesRegex(ValueError, 'leaves'):
            self.build()

    def test_tools_restrict_query_and_do_not_return_all_traces(self):
        from langchain_core.tools import ToolException
        from robot_agent.comparison_agent import make_comparison_tools
        data = self.build()
        summary, cases = make_comparison_tools(data)
        result = summary.invoke({'comparison_id': self.identifier})
        self.assertNotIn('pairs', result)
        for seeds in ([999], [100, 100], [100, 101, 102, 103]):
            with self.assertRaises(ToolException):
                cases.invoke({'comparison_id': self.identifier, 'seeds': seeds})
        with self.assertRaises(ToolException):
            summary.invoke({'comparison_id': '../../other'})

    def test_default_cli_never_calls_network_or_llm(self):
        destination = self.root / 'offline'
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network is forbidden')), \
             patch.object(compare_models, 'run_llm', side_effect=AssertionError('LLM is opt-in')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare_models.main(['--comparison-id', self.identifier, '--output-dir', str(destination)]), 0)
        self.assertFalse(comparison.read_json(destination / 'run.json')['llm_request_attempted'])
        self.assertTrue((destination / 'facts.md').is_file())
        self.assertEqual(comparison.read_json(destination / 'run.json')['status'], 'local_tools_prepared')
        self.assertTrue((destination / 'prepared_report.md').is_file())
        context = comparison.read_json(destination / 'prepared_context.json')
        self.assertFalse(context['llm_request_attempted'])
        trace = comparison.read_json(destination / 'preparation_trace.json')
        self.assertEqual([e['name'] for e in trace['events'] if e['event'] == 'tool_result'], ['compare_policy_runs', 'get_paired_cases'])
        self.assertEqual(len(context['paired_cases']['cases']), 3)

    def test_failure_bands_and_overlapping_progress_loss_are_distinguished(self):
        data = deepcopy(self.build())
        # The low-final-coverage case can also lose prior progress: do not double-count it as another failure.
        data['pairs'][2]['diffusion']['evidence']['max_coverage_gain'] = .4
        result = comparison.build_failure_breakdown(data['pairs'])
        self.assertEqual(result['failed_episodes'], 2)
        self.assertEqual([b['count'] for b in result['final_coverage_bands']], [1, 1, 0])
        self.assertEqual(sum(b['count'] for b in result['final_coverage_bands']), 2)
        self.assertEqual([c['seed'] for c in result['peak_to_final_drop_at_least_5pp']], [102])
        self.assertEqual([c['seed'] for c in result['regressions_against_local']], [101, 102])

    def test_preparation_rejects_a_recommended_id_that_tools_did_not_return(self):
        from robot_agent.comparison_preparation import prepare_comparison
        data = deepcopy(self.build())
        data['recommended_cases'][0]['case_id'] = 'invented_case'
        destination = self.root / 'bad_preparation'; destination.mkdir()
        with self.assertRaises(ValueError):
            prepare_comparison(data, destination)
        self.assertFalse((destination / 'prepared_context.json').exists())

    def test_real_langchain_loop_uses_two_tools_in_three_mock_requests(self):
        for valid in (True, False):
            with self.subTest(valid=valid):
                requests = []
                def reply(client, request, *args, **kwargs):
                    body = json.loads(request.content); requests.append(body)
                    if len(requests) < 3:
                        name = 'compare_policy_runs' if len(requests) == 1 else 'get_paired_cases'
                        arguments = {'comparison_id': self.identifier}
                        if len(requests) == 2:
                            summary = next(json.loads(m['content']) for m in body['messages'] if m['role'] == 'tool')
                            self.assertEqual(summary['scene_count'], 3)
                            arguments['seeds'] = [case['seed'] for case in summary['recommended_cases']]
                        message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'fixture_{len(requests)}', 'type': 'function',
                                   'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
                        reason = 'tool_calls'
                    else:
                        results = [json.loads(m['content']) for m in body['messages'] if m['role'] == 'tool']
                        self.assertEqual(len(results[1]['cases']), 3)
                        answer = {'status': 'analysis_only', 'comparison_id': self.identifier,
                                  'assessment': '新策略在这些已保存场景上整体改善，但仍有相对退步和失败案例。',
                                  'evidence_case_ids': [c['case_id'] for c in results[1]['cases']] if valid else ['invented/seed_999'],
                                  'unverified_hypotheses': ['动作序列的执行方式可能影响结果，目前尚未单独验证。'],
                                  'limitations': ['训练数据与预算没有匹配，不能确定架构贡献。', '仅有重复开发场景，不能证明可靠泛化。'],
                                  'next_steps': ['预先固定新的开发场景与采样设置，再检验剩余失败是否稳定。']}
                        message = {'role': 'assistant', 'content': json.dumps(answer, ensure_ascii=False)}; reason = 'stop'
                    return httpx2.Response(200, request=request, json={'id': 'fixture', 'object': 'chat.completion', 'created': 0,
                           'model': body['model'], 'choices': [{'index': 0, 'message': message, 'finish_reason': reason}]})
                destination = self.root / ('llm_valid' if valid else 'llm_invalid')
                with patch.dict(os.environ, {'ZAI_API_KEY': 'fixture-secret-never-send', 'LANGSMITH_TRACING': 'false', 'LANGCHAIN_TRACING_V2': 'false'}), \
                     patch.object(httpx2.Client, 'send', reply), \
                     patch.object(socket.socket, 'connect', side_effect=AssertionError('Real network is forbidden')), \
                     contextlib.redirect_stdout(io.StringIO()) as output:
                    code = compare_models.main(['--comparison-id', self.identifier, '--output-dir', str(destination), '--llm', '--direct'])
                self.assertEqual(code, 0 if valid else 1, output.getvalue())
                self.assertEqual(len(requests), 3)
                self.assertEqual(comparison.read_json(destination / 'validation.json')['passed'], valid)
                self.assertTrue((destination / 'facts.md').is_file())
                trace = comparison.read_json(destination / 'tool_trace.json')['events']
                self.assertEqual([event['name'] for event in trace if event['event'] == 'tool_result'], ['compare_policy_runs', 'get_paired_cases'])
                for path in destination.iterdir():
                    self.assertNotIn('fixture-secret-never-send', path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
