"""The v10 launcher must enable its released two-player turn handling."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts.openpoker_service import build_manifest


@pytest.mark.parametrize('version', ['v8', 'v9', 'v10'])
def test_released_launcher_heads_up_support(tmp_path, version):
    release = tmp_path / 'release'
    for name in ('scripts/openpoker_client.py', 'artifacts/large-open/table-train-001.json'):
        p = release / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{}')
    checkpoint, book = tmp_path / 'checkpoint.json', tmp_path / 'book.json'
    checkpoint.write_text('{}')
    book.write_text('{}')
    args = SimpleNamespace(release=release, version=version, python=Path(sys.executable),
                           checkpoint=checkpoint, opponent_stats=tmp_path / 'stats.json',
                           profile_book=book, run_dir=tmp_path / 'run')
    argv = build_manifest(args)['arguments']
    assert ('--heads-up-guard' in argv) is (version == 'v10')
    if version == 'v10':
        assert argv[argv.index('--guard-price-cap') + 1] == '0.35'
        assert '--fish-exploit' in argv
