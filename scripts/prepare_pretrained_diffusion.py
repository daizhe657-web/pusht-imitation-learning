"""Download the official PushT model and its model-card source revision to D-drive workspace."""

import ast
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from robot_agent.data_io import PROJECT


MODEL_REPOSITORY = 'lerobot/diffusion_pusht'
MODEL_REVISION = '84a7c23178445c6bbf7e1a884ff497017910f653'
MODEL_SIZE = 1050862408
MODEL_SHA256 = '995d14d35db57d95c35ad9704c3d79c8612b7bc45f3877e5c46c2cdc516856a8'
SOURCE_REVISION = '3c0a209'
MODEL_DIR = PROJECT / 'external/pretrained/lerobot_diffusion_pusht_84a7c231'
SOURCE_DIR = PROJECT / 'external/lerobot_3c0a209'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_small(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        with urlopen(url, timeout=45) as response:
            data = response.read()
        temporary = destination.with_suffix(destination.suffix + '.download')
        temporary.write_bytes(data)
        temporary.replace(destination)
    return sha(destination)


def download_weights():
    destination = MODEL_DIR / 'model.safetensors'
    if destination.is_file():
        if destination.stat().st_size != MODEL_SIZE or sha(destination) != MODEL_SHA256:
            raise ValueError('Existing official checkpoint does not match the pinned digest.')
        print('Verified existing official checkpoint.', flush=True)
        return
    temporary = destination.with_suffix('.safetensors.download')
    offset = temporary.stat().st_size if temporary.exists() else 0
    request = Request(f'https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/model.safetensors',
                      headers={'Range': f'bytes={offset}-'} if offset else {})
    with urlopen(request, timeout=60) as response:
        if offset and response.status != 206:
            offset = 0
        print(f'Downloading official model: {MODEL_SIZE / 1e9:.2f} GB, resume at {offset / 1e6:.1f} MB', flush=True)
        last = time.monotonic()
        with temporary.open('ab' if offset else 'wb') as stream:
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
                offset += len(chunk)
                if time.monotonic() - last >= 10:
                    print(f'  {offset / MODEL_SIZE:.1%} ({offset / 1e6:.1f} MB)', flush=True)
                    last = time.monotonic()
    if temporary.stat().st_size != MODEL_SIZE or sha(temporary) != MODEL_SHA256:
        raise ValueError('Downloaded checkpoint failed size/SHA256 verification.')
    temporary.replace(destination)
    print('Official checkpoint SHA256 verified.', flush=True)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_files = {}
    for name in ('config.json', 'README.md', 'train_config.json'):
        model_files[name] = fetch_small(f'https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/{name}', MODEL_DIR / name)
    # Keep the original code and license intact. Follow only lerobot.* imports,
    # without importing or executing downloaded code during preparation.
    pending = ['lerobot/__init__.py', 'lerobot/__version__.py',
               'lerobot/common/policies/diffusion/modeling_diffusion.py']
    sources = {}
    while pending:
        name = pending.pop()
        if name in sources:
            continue
        url = f'https://raw.githubusercontent.com/huggingface/lerobot/{SOURCE_REVISION}/{name}'
        sources[name] = fetch_small(url, SOURCE_DIR / name)
        tree = ast.parse((SOURCE_DIR / name).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            modules = [node.module] if isinstance(node, ast.ImportFrom) and node.module else (
                [item.name for item in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                if module.startswith('lerobot.'):
                    candidate = module.replace('.', '/') + '.py'
                    if candidate not in sources:
                        pending.append(candidate)
    sources['LICENSE'] = fetch_small(f'https://raw.githubusercontent.com/huggingface/lerobot/{SOURCE_REVISION}/LICENSE', SOURCE_DIR / 'LICENSE')
    sources['pyproject.toml'] = fetch_small(f'https://raw.githubusercontent.com/huggingface/lerobot/{SOURCE_REVISION}/pyproject.toml', SOURCE_DIR / 'pyproject.toml')
    manifest = {'model_repository': MODEL_REPOSITORY, 'model_revision': MODEL_REVISION,
                'model_size': MODEL_SIZE, 'model_sha256': MODEL_SHA256,
                'source_repository': 'https://github.com/huggingface/lerobot', 'source_revision': SOURCE_REVISION,
                'source_matches_model_card_training_commit': True, 'source_files_sha256': sources,
                'model_files_sha256': model_files, 'model_dir': str(MODEL_DIR), 'source_dir': str(SOURCE_DIR),
                'purpose': 'External pretrained inference reference, not trained on the local frozen split.'}
    (MODEL_DIR / 'provenance.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Pinned official policy source: {len(sources)} files.', flush=True)
    download_weights()
    print('Prepared:', MODEL_DIR, flush=True)


if __name__ == '__main__':
    main()
