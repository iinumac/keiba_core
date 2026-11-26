"""指定レースを最優先で取得・予想して即出力し、出力後に当日の後続レースをバックグラウンド更新する。

使い方:
    python3 scripts/race_now.py 福島8R [--date YYYY-MM-DD]
    python3 scripts/race_now.py 8R [--no-prefetch] [--same-venue]
    python3 scripts/race_now.py 202603030508 --no-fetch
    KEIBA_CLOUD_DIRECT=1 python3 scripts/race_now.py 福島8R --direct

環境ルール:
    手元の端末では netkeiba への取得は必ず keiba.colab_remote（Colab VM）経由で行う。
    レポート出力後に起動したバックグラウンド更新の終了時に colab_remote.stop() を必ず呼ぶ。
    Antigravity Remote Agents 等のクラウド環境では KEIBA_CLOUD_DIRECT=1 と --direct を併用し、
    Colab を介さず直接取得する（後続のバックグラウンド更新は行わない）。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import warnings
warnings.filterwarnings('ignore')

from keiba import colab_remote, config, fast_predict, fetch, shutuba, stages

PID_PATH = config.CACHE_DIR / 'prefetch.pid'
PREFETCH_CHUNK_SIZE = 4


def _load_local_cards(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, list) else []
    except (ValueError, OSError):
        return []


def _stop_running_prefetch() -> None:
    """起動中の前回 prefetch があれば静かに終了させ、Colab セッションを引き継ぐ。"""
    if not PID_PATH.exists():
        return
    try:
        pid = int(PID_PATH.read_text().strip())
    except (ValueError, OSError):
        return
    if pid <= 0 or pid == os.getpid():
        return
    try:
        os.kill(pid, signal.SIGTERM)
        # ロック衝突を避けるため最大2秒だけ終了を待つ
        for _ in range(20):
            try:
                os.kill(pid, 0)
                time.sleep(0.1)
            except ProcessLookupError:
                break
    except ProcessLookupError:
        pass
    except OSError:
        pass


def _should_fetch_all_ids(specs: List[str], local_cards: List[Dict], resolved: List[str]) -> bool:
    """ローカルだけで対象レースIDを十分に解決できているか判定する。"""
    if not resolved:
        return True
    parsed = [fast_predict.parse_race_spec(s) for s in specs]
    if all(p['race_id'] for p in parsed):
        return False
    # 場名未指定（例: '8R'）が含まれるのにローカルの場数が2場未満なら全開催IDを取りに行く
    has_no_venue = any(not p['venue'] for p in parsed)
    if has_no_venue:
        venues = {c.get('venue_name') for c in local_cards if c.get('venue_name')}
        if len(venues) < 2:
            return True
    return False


def _fetch_cards_direct(day: dt.date, race_ids: List[str], fetcher: fetch.Fetcher) -> List[Dict]:
    """クラウド環境から Colab を介さず指定レースの出馬表を直接取得する。"""
    cards: List[Dict] = []
    for rid in race_ids:
        c = shutuba.fetch_race_card(rid, fetcher, with_odds=True)
        if c:
            c['date'] = c.get('date') or day.isoformat()
            cards.append(c)
    return cards


def _run_prefetch(args: List[str]) -> int:
    day = dt.date.today()
    targets: List[str] = []
    same_venue = False
    i = 0
    while i < len(args):
        if args[i] == '--date' and i + 1 < len(args):
            day = dt.date.fromisoformat(args[i + 1]); i += 2
        elif args[i] == '--targets' and i + 1 < len(args):
            targets = [x.strip() for x in args[i + 1].split(',') if x.strip()]; i += 2
        elif args[i] == '--same-venue':
            same_venue = True; i += 1
        else:
            i += 1

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    PID_PATH.write_text(str(my_pid))
    handed_off = False

    def on_term(_signum, _frame):
        nonlocal handed_off
        handed_off = True
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)

    try:
        cards_path = fast_predict.cards_path_for(day)
        local_cards = _load_local_cards(cards_path)
        local_venues = {c.get('venue_name') for c in local_cards if c.get('venue_name')}
        if len(local_cards) < 24 or len(local_venues) < 2:
            all_ids = colab_remote.fetch_race_ids(day)
        else:
            all_ids = [str(c['race_id']) for c in local_cards]

        followup = fast_predict.select_followup_race_ids(
            targets, all_ids, local_cards=local_cards,
            now=dt.datetime.now(), same_venue_only=same_venue,
        )
        print(f'[prefetch {dt.datetime.now():%H:%M:%S}] 対象 {len(followup)} レース: {followup}', flush=True)
        if not followup:
            return 0

        updated_cards: List[Dict] = []
        for idx in range(0, len(followup), PREFETCH_CHUNK_SIZE):
            chunk_ids = followup[idx:idx + PREFETCH_CHUNK_SIZE]
            fresh = colab_remote.fetch_cards(day, race_ids=chunk_ids, with_odds=True)
            for c in fresh:
                c['date'] = day.isoformat()
            if fresh:
                shutuba.save_cards_atomic(cards_path, fresh)
                updated_cards.extend(fresh)
                print(f'[prefetch {dt.datetime.now():%H:%M:%S}] 保存完了 {len(fresh)}R ({chunk_ids})', flush=True)

        if updated_cards:
            stages.score_upcoming(updated_cards)
            print(f'[prefetch {dt.datetime.now():%H:%M:%S}] キャッシュ予熱完了 ({len(updated_cards)}R)', flush=True)
        return 0
    finally:
        still_owner = (
            not handed_off
            and PID_PATH.exists()
            and PID_PATH.read_text().strip() == str(my_pid)
        )
        if still_owner:
            try:
                PID_PATH.unlink()
            except OSError:
                pass
            print(f'[prefetch {dt.datetime.now():%H:%M:%S}] Colab セッションを停止します', flush=True)
            colab_remote.stop()


def _spawn_prefetch(day: dt.date, target_ids: List[str], same_venue: bool) -> Path:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.CACHE_DIR / f'prefetch_{day.isoformat()}.log'
    cmd = [
        sys.executable, str(Path(__file__).resolve()), 'prefetch',
        '--date', day.isoformat(),
        '--targets', ','.join(target_ids),
    ]
    if same_venue:
        cmd.append('--same-venue')
    with open(log_path, 'a', encoding='utf-8') as lf:
        lf.write(f'\n--- {dt.datetime.now().isoformat(timespec="seconds")} targets={target_ids} ---\n')
        lf.flush()
        subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    return log_path


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.exit(__doc__)
    if args[0] == 'prefetch':
        return _run_prefetch(args[1:])

    t_start = time.perf_counter()
    day = dt.date.today()
    no_fetch = False
    no_prefetch = False
    same_venue = False
    direct = False
    out_path: Optional[Path] = None
    specs: List[str] = []

    i = 0
    while i < len(args):
        a = args[i]
        if a == '--date' and i + 1 < len(args):
            day = dt.date.fromisoformat(args[i + 1]); i += 2
        elif a == '--no-fetch':
            no_fetch = True; i += 1
        elif a == '--no-prefetch':
            no_prefetch = True; i += 1
        elif a == '--same-venue':
            same_venue = True; i += 1
        elif a == '--direct':
            direct = True; i += 1
        elif a == '--out' and i + 1 < len(args):
            out_path = Path(args[i + 1]); i += 2
        else:
            specs.append(a); i += 1

    if not specs:
        sys.exit('レースを指定してください（例: 福島8R / 8R / 202603030508）')

    cards_path = fast_predict.cards_path_for(day)
    local_cards = _load_local_cards(cards_path)
    target_ids = fast_predict.resolve_target_race_ids(specs, [], local_cards=local_cards)

    fetched_any = False
    try:
        if not no_fetch:
            if direct:
                fetcher = fetch.Fetcher()
                if _should_fetch_all_ids(specs, local_cards, target_ids):
                    fetched_any = True
                    all_ids = shutuba.race_ids_on(day, fetcher)
                    target_ids = fast_predict.resolve_target_race_ids(specs, all_ids, local_cards=local_cards)
                if not target_ids:
                    sys.exit(f'{day.isoformat()} に該当するレースが見つかりません: {specs}')

                fetched_any = True
                fresh = _fetch_cards_direct(day, target_ids, fetcher)
                if not fresh:
                    sys.exit(f'出馬表を取得できませんでした: {target_ids}')
                local_cards = shutuba.save_cards_atomic(cards_path, fresh)
            else:
                _stop_running_prefetch()
                if _should_fetch_all_ids(specs, local_cards, target_ids):
                    fetched_any = True
                    all_ids = colab_remote.fetch_race_ids(day)
                    target_ids = fast_predict.resolve_target_race_ids(specs, all_ids, local_cards=local_cards)
                if not target_ids:
                    sys.exit(f'{day.isoformat()} に該当するレースが見つかりません: {specs}')

                fetched_any = True
                fresh = colab_remote.fetch_cards(day, race_ids=target_ids, with_odds=True)
                for c in fresh:
                    c['date'] = day.isoformat()
                if not fresh:
                    sys.exit(f'出馬表を取得できませんでした: {target_ids}')
                local_cards = shutuba.save_cards_atomic(cards_path, fresh)
        else:
            if not target_ids:
                sys.exit(f'ローカル ({cards_path}) に該当レースが見つかりません: {specs}')

        card_map = {str(c['race_id']): c for c in local_cards}
        target_cards = [card_map[r] for r in target_ids if r in card_map]
        for c in target_cards:
            c['date'] = c.get('date') or day.isoformat()

        # 対象レースを最優先で計算（ローカルの当日カードがあれば同じ1回でキャッシュ予熱）
        stages.score_upcoming(target_cards, warm=local_cards)
        reports = [fast_predict.predict_race_report(c) for c in target_cards]
        elapsed = time.perf_counter() - t_start

        label = '_'.join(s.replace('/', '_') for s in specs)[:40]
        if out_path is None:
            out_path = ROOT / 'reports' / f'{day.isoformat()}_{label}_now.md'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = (
            f'# {day.isoformat()} 速報予想（{" / ".join(specs)}）\n\n'
            f'出力時間: {dt.datetime.now():%Y-%m-%d %H:%M:%S}（所要 {elapsed:.1f}秒）\n\n'
            + '\n\n---\n\n'.join(reports)
            + '\n'
        )
        out_path.write_text(doc, encoding='utf-8')
        print(doc, flush=True)
        print(f'保存: {out_path}', flush=True)

        if not no_fetch and not direct:
            if no_prefetch:
                colab_remote.stop()
                print('Colab セッションを停止しました。', flush=True)
            else:
                log_path = _spawn_prefetch(day, target_ids, same_venue=same_venue)
                print(
                    f'後続レース（当日の全場）をバックグラウンド更新中（完了後に Colab 自動停止）。'
                    f'ログ: {log_path}',
                    flush=True,
                )
        return 0
    except BaseException:
        if fetched_any and not direct:
            colab_remote.stop()
        raise


if __name__ == '__main__':
    sys.exit(main())
