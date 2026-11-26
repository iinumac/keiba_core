"""指定レースを最優先で取得・予想し、後続レースをバックグラウンド更新するための補助群。"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

from . import config, discovery, shutuba

_ALL_VENUES = sorted(set(discovery.JRA_VENUES.values()), key=len, reverse=True)


def cards_path_for(day: dt.date) -> Path:
    """開催日のローカル出馬表 JSON パス。"""
    return config.DATA_DIR / 'shutuba' / f'{day.isoformat()}_cards.json'


def parse_race_spec(spec: str) -> Dict[str, Optional[object]]:
    """'福島8R' / '8R' / '202603030508' などのレース指定を解析する。"""
    s = unicodedata.normalize('NFKC', str(spec or '')).strip()
    s = re.sub(r'\s+', '', s)
    if not s:
        raise ValueError('レース指定が空です')
    if re.fullmatch(r'\d{12}', s):
        return {'race_id': s, 'venue': discovery.venue_name(s) or None, 'race_num': int(s[-2:])}

    for v in _ALL_VENUES:
        if s.startswith(v):
            rest = s[len(v):]
            if not rest:
                return {'race_id': None, 'venue': v, 'race_num': None}
            m = re.fullmatch(r'(\d{1,2})R?', rest, flags=re.IGNORECASE)
            if m:
                rn = int(m.group(1))
                if 1 <= rn <= 12:
                    return {'race_id': None, 'venue': v, 'race_num': rn}
            raise ValueError(f'レース指定を解釈できません: {spec}')

    m = re.fullmatch(r'(\d{1,2})R?', s, flags=re.IGNORECASE)
    if m:
        rn = int(m.group(1))
        if 1 <= rn <= 12:
            return {'race_id': None, 'venue': None, 'race_num': rn}
    raise ValueError(f'レース指定を解釈できません: {spec}')


def _venue_of(rid: str, card_map: Dict[str, Dict]) -> str:
    c = card_map.get(rid)
    if c and c.get('venue_name'):
        return str(c['venue_name'])
    return discovery.venue_name(rid)


def _race_num_of(rid: str, card_map: Dict[str, Dict]) -> Optional[int]:
    c = card_map.get(rid)
    if c and c.get('race_num') is not None:
        return int(c['race_num'])
    return int(rid[-2:]) if len(rid) >= 2 and rid[-2:].isdigit() else None


def resolve_target_race_ids(specs: List[str], all_race_ids: List[str],
                            local_cards: Optional[List[Dict]] = None) -> List[str]:
    """レース指定一覧から、該当する race_id を出現順（重複なし）で返す。"""
    card_map = {str(c['race_id']): c for c in (local_cards or [])}
    pool = sorted(set(map(str, all_race_ids or [])) | set(card_map))
    out: List[str] = []
    seen = set()

    def add(rid: str):
        if rid not in seen:
            seen.add(rid)
            out.append(rid)

    for raw in specs:
        p = parse_race_spec(raw)
        if p['race_id']:
            add(str(p['race_id']))
            continue
        matched = []
        for rid in pool:
            if p['venue'] and _venue_of(rid, card_map) != p['venue']:
                continue
            if p['race_num'] is not None and _race_num_of(rid, card_map) != p['race_num']:
                continue
            matched.append(rid)
        matched.sort(key=lambda r: (
            (card_map.get(r) or {}).get('start_time') or '99:99',
            _race_num_of(r, card_map) or 99,
            r,
        ))
        for rid in matched:
            add(rid)
    return out


def _approx_start_time(race_num: Optional[int]) -> str:
    if race_num is None:
        return '99:99'
    minutes = 9 * 60 + 20 + race_num * 35
    return f'{minutes // 60:02d}:{minutes % 60:02d}'


def select_followup_race_ids(target_ids: List[str], all_race_ids: List[str],
                             local_cards: Optional[List[Dict]] = None,
                             now: Optional[dt.datetime] = None,
                             same_venue_only: bool = False) -> List[str]:
    """レポート出力後に更新すべき後続の未発走 race_id を発走時刻順に返す。

    既定（same_venue_only=False）では、指定レースに場名が含まれていても
    当日開催されている全場の後続レース（対象レース自身・既発走を除く）を対象にする。
    """
    target_set = {str(r) for r in target_ids}
    card_map = {str(c['race_id']): c for c in (local_cards or [])}
    pool = sorted(set(map(str, all_race_ids or [])) | set(card_map))

    target_venues = {_venue_of(r, card_map) for r in target_set if _venue_of(r, card_map)}
    target_nums = [n for r in target_set if (n := _race_num_of(r, card_map)) is not None]
    min_num = min(target_nums, default=1)
    ref_times = [str(card_map[r]['start_time']) for r in target_set
                 if r in card_map and card_map[r].get('start_time')]
    ref_time = min(ref_times) if ref_times else None

    candidates: List[str] = []
    for rid in pool:
        if rid in target_set:
            continue
        if same_venue_only and target_venues and _venue_of(rid, card_map) not in target_venues:
            continue
        c = card_map.get(rid)
        rn = _race_num_of(rid, card_map)
        if c and c.get('start_time'):
            if now is not None and c.get('date'):
                left = shutuba.minutes_to_post(c, now=now)
                if left is not None and left < -2:
                    continue
            if ref_time is not None and str(c['start_time']) < ref_time:
                continue
        else:
            if rn is not None and rn < min_num:
                continue
        candidates.append(rid)

    return sorted(
        candidates,
        key=lambda r: (
            (card_map.get(r) or {}).get('start_time') or _approx_start_time(_race_num_of(r, card_map)),
            _race_num_of(r, card_map) or 99,
            r,
        ),
    )


def predict_race_report(card: Dict, as_of=None) -> str:
    """1レース分の目線・推奨区分・展開予想・文脈診断・三連複ガイドの Markdown を作る。"""
    from . import context, tenkai, views

    title = f"[{card.get('start_time') or '--:--'}] {card.get('venue_name', '')}{card.get('race_num', '')}R {card.get('race_name', '')}".strip()
    tv = views.race_views(card, as_of=as_of)
    if tv.empty:
        return f'## {title}\n\n- オッズ未発表のため予想を作成できません。'

    sections = [views.to_markdown(card, tv)]
    sim = tenkai.simulate_race(card, as_of=as_of, t_views=tv)
    if sim.get('table') is not None and not sim['table'].empty:
        sections.append(tenkai.to_markdown(card, sim))
    if as_of is not None:
        import pandas as pd
        card_ctx = {**card, 'date': pd.Timestamp(as_of).strftime('%Y-%m-%d')}
    else:
        card_ctx = card
    ctx = context.analyze_race_context(card_ctx, t_views=tv, t_tenkai=sim)
    if ctx is not None and not ctx.empty:
        val = context.assess_race_value(card_ctx, ctx)
        sections.insert(0, val['banner_markdown'])
        sections.append(context.to_markdown(card_ctx, ctx, t_views=tv, t_tenkai=sim))
    return '\n\n'.join(sections)
