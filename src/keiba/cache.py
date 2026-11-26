"""履歴計算と当日特徴量のディスクキャッシュ。

全80万行以上のレース結果から作る共通テーブル（スピード指数・ペース・対戦比較・
レースレベル準備）や、当日の予測用キャッシュを `data/cache/` に保存し、
プロセスをまたいだ2回目以降の予想生成を数秒に短縮する。

`replay_day.py` のように `store.read_table` / `store.load_for_features` が
過去日フィルタ等に差し替えられている状態（`not store.is_live_store()`）では
未来リークを防ぐためディスクキャッシュを一切読み書きしない。
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from . import config, store

CACHE_SCHEMA_VERSION = 2
_MEM: Dict[str, Any] = {}


def warehouse_fingerprint(warehouse: Optional[Path] = None) -> str:
    """races / results パーティションの更新時刻とサイズから指紋（12桁）を作る。"""
    base = warehouse or config.WAREHOUSE_DIR
    h = hashlib.sha256(f'v{CACHE_SCHEMA_VERSION}'.encode())
    for table in (store.RACES, store.RESULTS):
        tdir = base / table
        if not tdir.exists():
            continue
        for p in sorted(tdir.glob('year=*/part.parquet')):
            st = p.stat()
            h.update(f'{table}/{p.parent.name}:{st.st_size}:{st.st_mtime_ns};'.encode())
    return h.hexdigest()[:12]


def atomic_pickle_dump(path: Path, obj: Any) -> None:
    """一時ファイル経由のアトミック置換で pickle 保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    try:
        with open(tmp, 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_pickle(path: Path) -> Any:
    """存在する正常な pickle を読み込む。破損・未存在時は None。"""
    if not path.exists():
        return None
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def _prune_old(pattern: str, keep_name: str) -> None:
    """指紋が変わった古いキャッシュファイルを整理する（最大8ファイル残す）。"""
    if not config.CACHE_DIR.exists():
        return
    for p in config.CACHE_DIR.glob(pattern):
        if p.name != keep_name and not p.name.startswith('.'):
            try:
                p.unlink()
            except OSError:
                pass


def _build_shared_history() -> Dict[str, Any]:
    """全履歴から views / tenkai / context が共有するテーブル群を1回で構築する。"""
    from . import context, figure, h2h, pace, race_level, tenkai, views

    races, results = store.load_for_features()
    raw_races, raw_results = store.read_table(store.RACES), store.read_table(store.RESULTS)

    fig = figure.add_figures(results, races).sort_values(['horse_id', 'race_date', 'race_id'])
    fig['horse_id'] = fig['horse_id'].astype(str)
    fig['race_id'] = fig['race_id'].astype(str)

    pc = pace.add_horse_pace_features(results, races)
    pc['horse_id'] = pc['horse_id'].astype(str)
    pc['race_id'] = pc['race_id'].astype(str)

    info = views.build_view_info(pc, fig)
    fig_view = fig[['horse_id', 'race_date', 'surface', 'distance', 'figure', 'l3f_figure']].copy()
    runs = race_level.prepare_runs(raw_races, raw_results)
    h2h_hist = h2h.History(raw_races, raw_results)

    tenkai_data = tenkai.build_tenkai_history(races, results)
    context_runs = context.build_context_runs(pc, fig, raw_races)

    return {
        'info': info,
        'fig': fig_view,
        'runs': runs,
        'h2h': h2h_hist,
        'tenkai_runs': tenkai_data['runs'],
        'course_base': tenkai_data['course_base'],
        'context_runs': context_runs,
    }


def shared_history() -> Dict[str, Any]:
    """共有履歴データ（views / tenkai / context 共用）。ライブストア時のみキャッシュする。"""
    if not store.is_live_store():
        return _build_shared_history()

    fp = warehouse_fingerprint()
    mem = _MEM.get('shared')
    if mem is not None and mem[0] == fp:
        return mem[1]

    path = config.CACHE_DIR / f'shared_hist_{fp}.pkl'
    obj = load_pickle(path)
    if obj is None:
        obj = _build_shared_history()
        atomic_pickle_dump(path, obj)
        _prune_old('shared_hist_*.pkl', path.name)
    _MEM['shared'] = (fp, obj)
    return obj


def load_race_level(as_of, runs: pd.DataFrame):
    """指定日の race_level.fit(runs, as_of) 結果を返す（ライブストア時はキャッシュ）。"""
    from . import race_level

    ts = pd.Timestamp(as_of)
    if not store.is_live_store():
        return race_level.fit(runs, ts)

    fp = warehouse_fingerprint()
    key = (fp, ts.strftime('%Y%m%d'))
    mem_rl = _MEM.setdefault('rl', {})
    if key in mem_rl:
        return mem_rl[key]

    path = config.CACHE_DIR / f'rl_{ts:%Y%m%d}_{fp}.pkl'
    obj = load_pickle(path)
    if obj is None:
        obj = race_level.fit(runs, ts)
        atomic_pickle_dump(path, obj)
    mem_rl[key] = obj
    return obj


def load_upcoming_cache() -> Dict[str, pd.DataFrame]:
    """保存済みの出走表特徴量キャッシュを読む（非ライブ時は空）。"""
    if not store.is_live_store():
        return {}
    fp = warehouse_fingerprint()
    path = config.CACHE_DIR / f'upcoming_{fp}.pkl'
    obj = load_pickle(path)
    return obj if isinstance(obj, dict) else {}


def save_upcoming_cache(new_entries: Dict[str, pd.DataFrame]) -> None:
    """出走表特徴量キャッシュを既存分とマージしてアトミック保存する。"""
    if not new_entries or not store.is_live_store():
        return
    fp = warehouse_fingerprint()
    path = config.CACHE_DIR / f'upcoming_{fp}.pkl'
    cur = load_pickle(path)
    if not isinstance(cur, dict):
        cur = {}
    merged = {**cur, **{str(k): v for k, v in new_entries.items()}}
    atomic_pickle_dump(path, merged)
    _prune_old('upcoming_*.pkl', path.name)
