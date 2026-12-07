"""Local-only selection of the current policy, with historical checkpoints preserved."""

import json
from pathlib import Path
import subprocess
import sys

from .data_io import PROJECT


CONFIG_PATH = PROJECT / 'policy_config.json'
RUNTIME_DIR = PROJECT / 'external/diffusion_runtime'
RUNTIME_PYTHON = RUNTIME_DIR / 'Scripts/python.exe'
OFFICIAL_CHECKPOINT = PROJECT / 'external/pretrained/lerobot_diffusion_pusht_84a7c231/model.safetensors'
LEGACY_CHECKPOINT = PROJECT / 'outputs/history_experiments/history_20261117_104804_349840/two_frame/best.pt'


def select_policy(checkpoint=None, config_path=CONFIG_PATH):
    config = json.loads(Path(config_path).read_text(encoding='utf-8')) if Path(config_path).is_file() else {
        'backend': 'local', 'checkpoint': str(LEGACY_CHECKPOINT)}
    if checkpoint is not None:
        path = Path(checkpoint).resolve()
        backend = 'pretrained_diffusion' if path.suffix == '.safetensors' else 'local'
    else:
        path = Path(config['checkpoint'])
        path = (PROJECT / path).resolve() if not path.is_absolute() else path.resolve()
        backend = config['backend']
    if backend not in ('local', 'pretrained_diffusion'):
        raise ValueError('Unsupported configured policy backend.')
    if backend == 'pretrained_diffusion' and path != OFFICIAL_CHECKPOINT.resolve():
        raise ValueError('Only the pinned, already-cached official diffusion checkpoint is supported.')
    return {'backend': backend, 'checkpoint': path,
            'device': config.get('device', 'cuda') if backend == 'pretrained_diffusion' else 'cpu',
            'sampler_seed': config.get('sampler_seed', 42),
            'scope': 'external pretrained working policy' if backend == 'pretrained_diffusion' else 'local trained policy'}


def use_isolated_runtime(module, selection, argv=None):
    """CLI convenience only; executes existing local Python and never installs/downloads."""
    if selection['backend'] != 'pretrained_diffusion' or Path(sys.prefix).resolve() == RUNTIME_DIR.resolve():
        return
    if not RUNTIME_PYTHON.is_file():
        raise FileNotFoundError('The offline diffusion runtime is missing. No installation or download was attempted.')
    command = [str(RUNTIME_PYTHON), '-m', module, *(sys.argv[1:] if argv is None else argv)]
    result = subprocess.run(command, cwd=PROJECT)
    raise SystemExit(result.returncode)
