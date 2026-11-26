"""クラウド用の軽量プライベートリポジトリ（iinumac/keiba_cloud）へ同期する。

`keiba_core` の Git 追跡済みファイルから `data/html/` を除いた一式（約 56MB）を
単一スナップショットとして `main` ブランチへ push する。
Antigravity Remote Agents は軽量なこちらを clone して予想を実行する。

使い方:
    python3 scripts/sync_cloud_repo.py --dry-run
    python3 scripts/sync_cloud_repo.py
    python3 scripts/sync_cloud_repo.py --repo iinumac/keiba_cloud
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OWNER = 'iinumac'
DEFAULT_REPO = 'keiba_cloud'
EXCLUDE_PREFIXES = ('data/html/',)


def _credential_helper(owner: str) -> str:
    return (
        f'!f() {{ test "$1" = get && {{ echo username={owner}; '
        f'echo "password=$(gh auth token --user {owner})"; }}; }}; f'
    )


def _run(cmd: List[str], cwd: Path) -> str:
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f'コマンド失敗: {" ".join(cmd)}\nstdout: {p.stdout}\nstderr: {p.stderr}'
        )
    return p.stdout


def _collect_targets() -> Tuple[List[Path], int]:
    """Git 追跡済みファイルから除外対象を除いた相対パス一覧と除外件数を返す。"""
    raw = subprocess.run(
        ['git', '-C', str(ROOT), 'ls-files', '-z'],
        capture_output=True,
        check=True,
    ).stdout
    entries = [p for p in raw.decode('utf-8').split('\0') if p]
    targets: List[Path] = []
    excluded = 0
    for rel in entries:
        if any(rel.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
            excluded += 1
            continue
        full = ROOT / rel
        if full.is_file():
            targets.append(Path(rel))
    return targets, excluded


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='軽量クラウド用リポジトリへ同期する')
    parser.add_argument('--dry-run', action='store_true', help='対象件数とサイズだけ表示して終了')
    parser.add_argument('--repo', default=f'{DEFAULT_OWNER}/{DEFAULT_REPO}', help='送信先 owner/repo')
    parser.add_argument('--message', default='', help='コミットメッセージ')
    args = parser.parse_args(argv)

    if '/' not in args.repo:
        sys.exit(f'--repo は owner/name 形式で指定してください: {args.repo}')
    owner, repo = args.repo.split('/', 1)

    targets, excluded = _collect_targets()
    total_bytes = sum((ROOT / rel).stat().st_size for rel in targets)
    size_mb = total_bytes / (1024 * 1024)
    print(f'同期対象: {len(targets):,} ファイル（合計 {size_mb:.1f} MB / 除外 {excluded:,} 件）')

    if args.dry_run:
        return 0

    short_sha = _run(['git', 'rev-parse', '--short', 'HEAD'], ROOT).strip()
    user_name = _run(['git', 'config', 'user.name'], ROOT).strip() or owner
    user_email = _run(['git', 'config', 'user.email'], ROOT).strip() or f'{owner}@users.noreply.github.com'
    commit_msg = args.message or f'Sync from keiba_core ({short_sha})'
    remote_url = f'https://{owner}@github.com/{owner}/{repo}.git'

    with tempfile.TemporaryDirectory(prefix='keiba_cloud_sync_') as tmp:
        stage = Path(tmp)
        for rel in targets:
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)

        _run(['git', 'init', '-b', 'main'], stage)
        _run(['git', 'config', 'user.name', user_name], stage)
        _run(['git', 'config', 'user.email', user_email], stage)
        _run(['git', 'config', 'credential.helper', ''], stage)
        _run(['git', 'config', '--add', 'credential.helper', _credential_helper(owner)], stage)
        _run(['git', 'add', '.'], stage)
        _run(['git', 'commit', '-m', commit_msg], stage)
        _run(['git', 'remote', 'add', 'origin', remote_url], stage)
        _run(['git', 'push', '--force', 'origin', 'main'], stage)

    print(f'同期完了: {len(targets):,} ファイル（{size_mb:.1f} MB） -> https://github.com/{owner}/{repo}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
