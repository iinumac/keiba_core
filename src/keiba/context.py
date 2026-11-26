"""出走馬の「個性・文脈（巻き返し要素・消し要素・前走／前々走コメント）」を評価する。

過去データから画一的に着順や数字だけを評価すると、
- 前走セントライト記念で負けていても明確な敗因（試走で脚余し、太め残り＋稍重ノメり）が
  あり、当日ベスト馬体重に戻って激走した馬（2026年菊花賞 1着 ゴーイントゥスカイ、
  2着 バステール）を拾い落とす。
- 逆に、前走が穴先行の展開利（フロック）だった馬（ジャスティンシカゴ）や、距離限界・
  大幅馬体減を抱えた馬（コンジェスタス、ショウナンハヤナミ、サノノグレーター、
  京都12R ペプチドレオン）を前走着順だけで過大評価してしまう。

このモジュールでは、既存の `views.py`（8つの目線）や `tenkai.py`（展開予想）を壊さずに、
人が最終判断を下すための材料として次の4つを統合・可視化する。

1. **前走・前々走のレース後コメント（騎手・調教師談話）の収集・照合とシグナル抽出**
   - `data/comments/post_race_comments.json` から各馬の前走・前々走・直前コメントを読み込み、
     「試走・脚余し」「馬場不向き」「距離延長プラス」などの【巻き返しサイン】と、
     「距離限界・最後止まった」「展開恵まれ」「手応えなし」などの【消しサイン】を抽出する。
2. **前走・前々走の「走りぶり（通過順・上がり・馬体重・馬場）」の自動言語化**
   - コメントが未登録のレースでも、ウェアハウスの通過順・ペース・上がり3F順位・着差・
     馬体重増減から「後方待機から上がり上位で脚余し」「穴先行粘り込み」「好位から直線失速」
     などの文脈を自動生成する。
3. **馬体重（ベスト好走時との比較・輸送減り・超大型馬）と距離適性の個別診断**
   - 単純な増減だけでなく、「前走太め残りから絞れてベスト好走時体重（ダービー時等）に
     ピタリ戻ったか」と「ベスト体重から逸脱した `-6kg以下` の細化か」を区別する。
4. **「🔥巻き返し特注馬」「🎯展開浮上穴馬」「✂️明確な消し馬」「📋全馬の判断材料一覧」の出力**
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config

COMMENTS_PATH = config.DATA_DIR / 'comments' / 'post_race_comments.json'

# ---------------------------------------------------------------------------
# 1. コメント辞書とキーワード解析
# ---------------------------------------------------------------------------

REBOUND_COMMENT_RULES: List[Tuple[str, float, List[str]]] = [
    ('試走・脚余し', 1.5, [
        '次を考え', '本番を見据', '動きづらかった', '脚を余', '脚は余',
        '仕掛けを待', 'ここは試走', 'いい試走', '本番につながる', 'よく伸びて',
        '大外から長く', '上がり最速', '進路が', '前が壁', '詰まっ', 'スムーズなら',
        '最後の脚は良', '抜群の反応',
    ]),
    ('叩き良化・状態上向き', 1.0, [
        '叩いて', '気配がグンと', '状態はさらに上', '最高の馬体',
        '上積みは相当', '前走とは全然違', '使って動きにキレ', '無駄肉が取れ',
    ]),
    ('距離・コース好転太鼓判', 1.2, [
        '距離はもっと延びて', '距離は延びた方が', '距離が延びる本番', '長距離適性',
        '長距離向き', '3000mはベスト', '3000mの方が', '3000mも問題ない',
        'スタミナ勝負は大歓迎', 'スタミナと長距離', '京都外回りの長距離は合う',
        'マイルだと忙し', 'マイルだと少し', '1400メートルの方が', '1400mかな',
        '左回りのワンターンは相性がいい', 'ベストの条件', '適した条件',
    ]),
]

# p1 / p2（過去走の振り返り）でのみ評価すべき敗因度外視・叩き前状態ワード。
# pre（直前談話）に同じ語が出た場合（「今回が休み明け」「馬体が増えている」「道悪もこなせる」）の誤爆を防ぐ。
REBOUND_PAST_ONLY_RULES: List[Tuple[str, float, List[str]]] = [
    ('前走太め・休み明け叩き良化', 1.0, [
        '休み明け', '久々で', '太め', '余裕残し', '馬体が増え',
    ]),
    ('前走馬場・展開不向き（度外視）', 1.2, [
        '馬場が合わ', 'ノメっ', '渋った馬場', '道悪', '度外視', '前の馬も止まらず',
        '展開が向か', '小回り', '緩い馬場', '重馬場は良くない', '馬場の悪いところ',
        '先行馬が止まらない', '良馬場でやりたい',
    ]),
]

PRE_REBOUND_RULES: List[Tuple[str, float, List[str]]] = [
    ('道悪・タフ馬場適性太鼓判', 0.8, [
        '道悪やタフな馬場もこな', '道悪もこな', 'タフな馬場は合', '重馬場も問題な',
    ]),
]

PRE_CUT_RULES: List[Tuple[str, float, List[str]]] = [
    ('直前馬体・仕上がり懸念', 1.0, [
        '絞れるかが鍵', '仕上がりが鍵', '大幅増で', '太め残り',
    ]),
]

CUT_COMMENT_RULES: List[Tuple[str, float, List[str]]] = [
    ('距離・スタミナ限界示唆', 1.8, [
        '距離が長', '距離の壁', '最後止まっ', '直線で止まっ',
        '余力がなくな', '距離面で気がかり', 'スタミナ的に厳し', 'スタミナ面でどうか',
        '1800mくらいがベスト', '1800〜2000m', '一気の距離延長', '折り合いが鍵',
        '行きたがる', '引っかかっ', '力んで',
    ]),
    ('前走展開・馬場恵まれ（フロック注意）', 1.5, [
        '馬場とスロー', 'ペースが味方', 'うまく噛み合', '奇襲がハマ',
        '展開が向いた', 'スローで自分のリズム', '恵まれ',
    ]),
    ('底割れ・手応え消失・力不足・状態懸念', 1.5, [
        '手応えが怪しく', '手応えがなくな', 'ズルズル後退', '本来の走りではな',
        '見せ場を作れず', '伸びを欠いた', '力不足', 'ワンパンチ足りない',
        '切れ負け', '瞬発力勝負になると厳しい', '改善の余地は残る', '左回りの方が',
    ]),
]


def effective_track_condition(card: Dict) -> Tuple[str, bool]:
    """出馬表の track_condition または info 欄から実効馬場状態と予報フラグを返す。"""
    raw = str(card.get('track_condition') or '').strip()
    if raw == '稍':
        return '稍重', False
    if raw in ('良', '稍重', '重', '不良'):
        return raw, False
    info = str(card.get('info') or '')
    m = re.search(r'(?:馬場状態|馬場|予報|芝|ダート|ダ)\s*[:：]?\s*(稍重|不良|重|稍|良)', info)
    if m:
        val = m.group(1)
        return ('稍重' if val == '稍' else val), True
    return '良', False


def _wdl_stats(df: pd.DataFrame) -> Tuple[str, int, int, int, int, int]:
    """過去走DataFrameから '[1着-2着-3着-着外]' 文字列と件数を返す。"""
    n = len(df)
    if n == 0:
        return '[0-0-0-0]', 0, 0, 0, 0, 0
    w = int((df['fin'] == 1).sum())
    p2 = int((df['fin'] == 2).sum())
    p3 = int((df['fin'] == 3).sum())
    out = n - w - p2 - p3
    return f'[{w}-{p2}-{p3}-{out}]', w, p2, p3, out, n


def load_comments(path: Optional[Path] = None) -> Dict:
    """保存済みのレース後コメントJSONを読み込む。"""
    p = path or COMMENTS_PATH
    if not p.exists():
        return {'by_horse_name': {}, 'by_race_horse': {}}
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        data.setdefault('by_horse_name', {})
        data.setdefault('by_race_horse', {})
        return data
    except Exception:
        return {'by_horse_name': {}, 'by_race_horse': {}}


def save_horse_comment(horse_name: str, p1: Optional[str] = None,
                       p2: Optional[str] = None, pre: Optional[str] = None,
                       path: Optional[Path] = None) -> None:
    """馬名単位で前走（p1）・前々走（p2）・直前（pre）コメントを追記・保存する。"""
    p = path or COMMENTS_PATH
    data = load_comments(p)
    entry = data['by_horse_name'].setdefault(horse_name, {})
    if p1 is not None:
        entry['p1'] = p1
    if p2 is not None:
        entry['p2'] = p2
    if pre is not None:
        entry['pre'] = pre
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def get_horse_comments(horse_name: str, horse_id: str = '',
                       p1_race_id: str = '', p2_race_id: str = '',
                       comments_db: Optional[Dict] = None) -> Dict[str, str]:
    """馬名または (race_id, horse_id) から前走・前々走・直前コメントを取得する。"""
    db = comments_db if comments_db is not None else load_comments()
    out = {'p1': '', 'p2': '', 'pre': ''}
    by_name = db.get('by_horse_name', {}).get(horse_name, {})
    if isinstance(by_name, dict):
        out['p1'] = str(by_name.get('p1') or '')
        out['p2'] = str(by_name.get('p2') or '')
        out['pre'] = str(by_name.get('pre') or '')
    by_rh = db.get('by_race_horse', {})
    if p1_race_id and horse_id and f'{p1_race_id}:{horse_id}' in by_rh:
        c = by_rh[f'{p1_race_id}:{horse_id}']
        out['p1'] = c.get('comment', '') if isinstance(c, dict) else str(c)
    if p2_race_id and horse_id and f'{p2_race_id}:{horse_id}' in by_rh:
        c = by_rh[f'{p2_race_id}:{horse_id}']
        out['p2'] = c.get('comment', '') if isinstance(c, dict) else str(c)
    return out


def analyze_comment_signals(comments: Dict[str, str]) -> Tuple[float, List[str], float, List[str]]:
    """前走・前々走・直前コメントから巻き返し加点と消し加点を抽出する。

    p1/p2（過去走の敗因・振り返り）と pre（直前談話）を分離し、
    直前の仕上がり不安や道悪適性コメントの誤爆を防ぐ。

    Returns:
        (rebound_pts, rebound_tags, cut_pts, cut_tags)
    """
    past_text = ' / '.join(v for v in (comments.get('p1', ''), comments.get('p2', '')) if v)
    pre_text = str(comments.get('pre') or '')
    text_all = ' / '.join(v for v in (past_text, pre_text) if v)
    if not text_all.strip():
        return 0.0, [], 0.0, []

    reb_pts = 0.0
    reb_tags: List[str] = []
    matched_reb_labels = set()
    for label, pts, words in REBOUND_COMMENT_RULES:
        matched = [w for w in words if w in text_all]
        if matched:
            reb_pts += pts
            matched_reb_labels.add(label)
            reb_tags.append(f'💬{label}（「{matched[0]}」）')

    if past_text.strip():
        for label, pts, words in REBOUND_PAST_ONLY_RULES:
            if label == '前走太め・休み明け叩き良化' and '叩き良化・状態上向き' in matched_reb_labels:
                continue
            matched = [w for w in words if w in past_text]
            if matched:
                reb_pts += pts
                reb_tags.append(f'💬{label}（「{matched[0]}」）')

    if pre_text.strip():
        for label, pts, words in PRE_REBOUND_RULES:
            matched = [w for w in words if w in pre_text]
            if matched:
                reb_pts += pts
                reb_tags.append(f'💬{label}（「{matched[0]}」）')

    cut_pts = 0.0
    cut_tags: List[str] = []
    for label, pts, words in CUT_COMMENT_RULES:
        matched = [w for w in words if w in text_all]
        if matched:
            cut_pts += pts
            cut_tags.append(f'💬{label}（「{matched[0]}」）')

    if pre_text.strip():
        for label, pts, words in PRE_CUT_RULES:
            matched = [w for w in words if w in pre_text]
            if matched:
                cut_pts += pts
                cut_tags.append(f'💬{label}（「{matched[0]}」）')

    return round(reb_pts, 2), reb_tags, round(cut_pts, 2), cut_tags


def comment_search_queries(card: Dict) -> List[Dict[str, str]]:
    """出走馬の前走・前々走コメントをWeb検索で拾うためのクエリ一覧を作る。"""
    hist = _context_history()
    runs = hist['runs']
    queries = []
    for h in card.get('horses', []):
        hid = str(h.get('horse_id') or '')
        hname = str(h.get('horse_name') or '')
        sub = runs[runs['horse_id'] == hid].sort_values('race_date')
        if card.get('date'):
            sub = sub[sub['race_date'] < pd.to_datetime(card['date'])]
        p1_name = sub.iloc[-1]['race_name'] if len(sub) >= 1 else ''
        p2_name = sub.iloc[-2]['race_name'] if len(sub) >= 2 else ''
        q_parts = [f'"{hname}"']
        if p1_name:
            q_parts.append(f'"{p1_name}"')
        if p2_name:
            q_parts.append(f'OR "{p2_name}"')
        q_parts.append('コメント OR 談話 OR 敗因')
        queries.append({
            'horse_number': h.get('horse_number'),
            'horse_name': hname,
            'p1_race': p1_name,
            'p2_race': p2_name,
            'query': ' '.join(q_parts),
        })
    return queries


# ---------------------------------------------------------------------------
# 2. 過去走履歴キャッシュ
# ---------------------------------------------------------------------------

_CTX_CACHE: Dict[str, object] = {}


def build_context_runs(pc: pd.DataFrame, fig: pd.DataFrame, raw_races: pd.DataFrame) -> pd.DataFrame:
    """文脈診断用に、ペース・指数・タイム差・上がり順位・レース名を結合した履歴表を作る。"""
    fig_k = fig[['race_id', 'horse_id', 'figure', 'l3f_figure']].copy()
    fig_k['race_id'] = fig_k['race_id'].astype(str)
    fig_k['horse_id'] = fig_k['horse_id'].astype(str)

    out = pc.copy()
    out['race_id'] = out['race_id'].astype(str)
    out['horse_id'] = out['horse_id'].astype(str)
    out = out.merge(fig_k, on=['race_id', 'horse_id'], how='left')

    # レース名・コース区分を結合
    r_meta = raw_races[['race_id', 'race_name', 'venue_name', 'course_type']].copy()
    r_meta['race_id'] = r_meta['race_id'].astype(str)
    for col in ('race_name', 'venue_name', 'course_type'):
        if col in out.columns:
            out = out.drop(columns=[col])
    out = out.merge(r_meta, on='race_id', how='left')

    out['fin'] = pd.to_numeric(out['finish_position'], errors='coerce')
    out['pop'] = pd.to_numeric(out['popularity'], errors='coerce')
    out['odds_num'] = pd.to_numeric(out['odds'], errors='coerce')
    out['dist'] = pd.to_numeric(out['distance'], errors='coerce')
    out['hw'] = pd.to_numeric(out['horse_weight'], errors='coerce')
    out['wc'] = pd.to_numeric(out['weight_change'], errors='coerce')
    out['t_sec'] = pd.to_numeric(out['time_seconds'], errors='coerce')
    out['l3f'] = pd.to_numeric(out['last_3f'], errors='coerce')
    out['c1'] = pd.to_numeric(out['first_corner'], errors='coerce')
    out['c4'] = pd.to_numeric(out['last_corner'], errors='coerce')
    out['gate_num'] = pd.to_numeric(out.get('gate_number'), errors='coerce')
    out['age_num'] = pd.to_numeric(out.get('age'), errors='coerce')

    # 勝ち馬とのタイム差（秒）と上がり順位
    win_t = out.groupby('race_id')['t_sec'].transform('min')
    out['time_diff'] = (out['t_sec'] - win_t).round(2)
    out['l3f_rank'] = out.groupby('race_id')['l3f'].rank(method='min', ascending=True)
    out['race_date'] = pd.to_datetime(out['race_date'])
    uniq_names = {n: _core_race_name(n) for n in out['race_name'].dropna().unique()}
    out['core_race_name'] = out['race_name'].map(uniq_names).fillna('')
    return out.sort_values(['horse_id', 'race_date', 'race_id']).reset_index(drop=True)


def _context_history() -> Dict[str, pd.DataFrame]:
    """ウェアハウスから過去走の通過順・上がり順位・ペース・馬体重・賞金レベルを用意する。"""
    if 'data' in _CTX_CACHE:
        return _CTX_CACHE['data']
    from . import cache
    _CTX_CACHE['data'] = {'runs': cache.shared_history()['context_runs']}
    return _CTX_CACHE['data']


# ---------------------------------------------------------------------------
# 3. 1走ごとの走りぶり要約と、出走馬ごとの文脈評価
# ---------------------------------------------------------------------------

def _summarize_single_run(row: pd.Series) -> Tuple[str, List[str]]:
    """1走分の成績と、そこから読み取れる客観的な走りぶりタグを返す。"""
    rname = str(row.get('race_name') or '')
    venue = str(row.get('venue_name') or '')
    surf = str(row.get('surface') or '')[:1]
    dist = int(row['dist']) if pd.notna(row.get('dist')) else 0
    cond = str(row.get('track_condition') or '')
    fin = int(row['fin']) if pd.notna(row.get('fin')) else 99
    tdiff = float(row['time_diff']) if pd.notna(row.get('time_diff')) else np.nan
    pop = int(row['pop']) if pd.notna(row.get('pop')) else 0
    p_ord = str(row.get('passing_order') or '-')
    l3f = float(row['l3f']) if pd.notna(row.get('l3f')) else np.nan
    l3r = int(row['l3f_rank']) if pd.notna(row.get('l3f_rank')) else 0
    hw = int(row['hw']) if pd.notna(row.get('hw')) else 0
    wc = int(row['wc']) if pd.notna(row.get('wc')) else 0

    diff_str = f'{tdiff:+.1f}秒' if pd.notna(tdiff) else ''
    l3_str = f'上り{l3f:.1f}({l3r}位)' if pd.notna(l3f) and l3r > 0 else ''
    w_str = f'{hw}kg({wc:+d})' if hw > 0 else ''
    base = f'{rname}({venue}{surf}{dist}{cond}) {fin}着({diff_str}/{pop}人) [通過{p_ord} {l3_str} {w_str}]'

    notes: List[str] = []
    pos = float(row['pos']) if pd.notna(row.get('pos')) else 0.5
    c4 = float(row['c4']) if pd.notna(row.get('c4')) else 99.0
    n_horses = float(row['n']) if pd.notna(row.get('n')) and float(row['n']) > 0 else 15.0
    c4_ratio = c4 / n_horses if c4 < 90 else pos
    lvl = float(row['level_score']) if pd.notna(row.get('level_score')) else 2.0

    if fin >= 3 and c4_ratio >= 0.50 and 1 <= l3r <= 3:
        notes.append('後方・中団から上り上位で脚余し')
    if fin <= 3 and pop >= 6 and (c4 <= 4 or c4_ratio <= 0.30):
        notes.append(f'{pop}人気で前目粘り込み(展開利注意)')
    if fin >= 6 and c4 <= 5 and pd.notna(tdiff) and tdiff >= 0.5 and l3r >= 6:
        notes.append('好位追走も直線失速')
    if fin >= 6 and wc >= 6:
        notes.append(f'馬体+{wc}kgの太め残り')
    if fin >= 6 and cond in ('稍重', '重', '不良'):
        notes.append(f'{cond}馬場で敗退')
    if fin <= 4 and lvl >= 5 and pd.notna(tdiff) and tdiff <= 0.3:
        notes.append('G1/G2で僅差好走の地力証明')

    if notes:
        base += ' ⇒ ' + '・'.join(notes)
    return base, notes


def _parse_horse_age(h: Dict) -> int:
    """出馬表の馬エントリから年齢（整数）を取り出す。"""
    if h.get('age') is not None:
        try:
            return int(h['age'])
        except (TypeError, ValueError):
            pass
    m = re.search(r'(\d+)', str(h.get('sex_age') or ''))
    return int(m.group(1)) if m else 0


def _parse_horse_gate(h: Dict) -> int:
    """出馬表の馬エントリから枠番（整数）を取り出す。"""
    for key in ('bracket', 'gate_number'):
        if h.get(key) is not None:
            try:
                return int(h[key])
            except (TypeError, ValueError):
                pass
    return 0


def _assess_horse_aptitude(
    sub_fin: pd.DataFrame,
    race_venue: str,
    race_surf: str,
    race_dist: int,
    race_cond: str,
    cur_hw: float,
    cur_wc: float,
    best_weights: List[int],
    p1_hw: float,
) -> Dict:
    """馬ごとの距離・コース適性、道悪実績、馬体重上限超過を評価する。"""
    same_surf = sub_fin[sub_fin['surface'].astype(str).str.startswith(race_surf[:1])]
    band_min = max(1600, race_dist - 200) if race_dist >= 2000 else max(1000, race_dist - 200)

    venue_band = same_surf[(same_surf['venue_name'] == race_venue) & (same_surf['dist'] >= band_min)]
    exact_dist = same_surf[same_surf['dist'] == race_dist]
    ge_dist = same_surf[same_surf['dist'] >= race_dist]
    band_all = same_surf[same_surf['dist'] >= band_min]
    wins_surf = same_surf[same_surf['fin'] == 1]
    max_win_dist = int(wins_surf['dist'].max()) if not wins_surf.empty else 0

    reb_pts = 0.0
    reb_reasons: List[str] = []
    cut_pts = 0.0
    cut_reasons: List[str] = []

    is_course_fit = False
    is_wet_fit = False
    is_wet_poor = False
    has_ge_top3 = bool(not ge_dist.empty and (ge_dist['fin'] <= 3).any())
    has_venue_top3 = bool(not venue_band.empty and (venue_band['fin'] <= 3).any())
    has_dist_wall = False

    vb_wdl, _, _, _, _, vb_n = _wdl_stats(venue_band)
    if vb_n >= 3 and (venue_band['fin'] <= 3).mean() >= 0.60 and (
        (venue_band['fin'] == 1).any() or ((venue_band['level_score'] >= 4) & (venue_band['fin'] <= 3)).any()
    ):
        reb_pts += 1.2
        reb_reasons.append(f'🏟️{race_venue}{race_surf}{band_min}m+巧者{vb_wdl}')
        is_course_fit = True

    ex_wdl, ex_w, _, _, _, ex_n = _wdl_stats(exact_dist)
    if ex_n >= 2 and ex_w >= 2 and (exact_dist['fin'] <= 3).mean() >= 0.75:
        reb_pts += 1.0
        reb_reasons.append(f'📏同距離{race_dist}m巧者{ex_wdl}')
        is_course_fit = True

    has_ge_graded_top3 = bool(
        not ge_dist.empty and ((ge_dist['level_score'] >= 5) & (ge_dist['fin'] <= 3)).any()
    )
    if race_dist >= 2000 and has_ge_graded_top3:
        reb_pts += 0.8
        reb_reasons.append(f'🏆{race_dist}m以上G1/G2好走実績')

    if (
        race_dist >= 2000
        and len(same_surf) >= 8
        and len(band_all) >= 2
        and (band_all['fin'] == 1).sum() == 0
        and not ((band_all['level_score'] >= 5) & (band_all['fin'] <= 3)).any()
        and not ((ge_dist['level_score'] >= 4) & (ge_dist['fin'] <= 3)).any()
        and 0 < max_win_dist <= race_dist - 400
    ):
        cut_pts += 1.2
        cut_reasons.append(f'⚠️距離の壁({band_min}m以上未勝利・勝ち鞍{max_win_dist}m以下のみ)')
        has_dist_wall = True

    wet_runs = same_surf[same_surf['track_condition'].isin(['稍重', '重', '不良'])]
    wet_wdl, wet_w, wet_p2, _, _, wet_n = _wdl_stats(wet_runs)
    wet_str = f'道悪{wet_wdl}' if wet_n > 0 else f'道悪初(良{len(same_surf)}戦)'
    wet_top2 = bool((wet_w + wet_p2) > 0)
    wet_all_out = bool(wet_n >= 2 and (wet_runs['fin'] <= 3).sum() == 0)

    is_wet_race = race_cond in ('稍重', '重', '不良')
    if is_wet_race:
        if wet_n >= 2 and (wet_runs['fin'] <= 3).mean() >= 0.65 and wet_top2:
            reb_pts += 1.2
            reb_reasons.append(f'🌧️道悪巧者({wet_str})')
            is_wet_fit = True
        elif wet_all_out:
            cut_pts += 1.5
            cut_reasons.append(f'🌧️道悪苦手({wet_str})')
            is_wet_poor = True
        else:
            wet_graded = wet_runs[wet_runs['level_score'] >= 4]
            if len(wet_graded) >= 2 and (wet_graded['fin'] >= 6).all():
                cut_pts += 1.5
                cut_reasons.append(f'🌧️道悪重賞不振({wet_str})')
                is_wet_poor = True

    # 馬体重の好走上限大幅超過（大型化鈍化）と前走比大幅増（+14kg以上）
    if len(best_weights) >= 3 and pd.notna(cur_hw):
        max_bw = max(best_weights)
        heavy_runs = sub_fin[sub_fin['hw'] >= max_bw + 4]
        if cur_hw >= max_bw + 10 and len(heavy_runs) >= 3 and (heavy_runs['fin'] <= 3).sum() == 0:
            cut_pts += 1.8
            cut_reasons.append(
                f'✂️好走上限({max_bw}kg)を+{int(cur_hw - max_bw)}kg超過({max_bw + 4}kg以上時[0-0-0-{len(heavy_runs)}])'
            )

    if pd.notna(cur_wc) and cur_wc >= 14:
        if not best_weights or (pd.notna(cur_hw) and cur_hw >= max(best_weights) - 4):
            cut_pts += 1.5
            cut_reasons.append(f'⚠️前走比+{int(cur_wc)}kgの大幅馬体増(太め残り注意)')

    # コンパクトな適性サマリ文字列
    apt_parts = []
    if vb_n > 0:
        apt_parts.append(f'{race_venue}{band_min}m+{vb_wdl}')
    if ex_n > 0 and race_dist > 0:
        apt_parts.append(f'{race_dist}m{ex_wdl}')
    apt_parts.append(wet_str)

    return {
        'reb_pts': reb_pts,
        'reb_reasons': reb_reasons,
        'cut_pts': cut_pts,
        'cut_reasons': cut_reasons,
        'is_course_fit': is_course_fit,
        'is_wet_fit': is_wet_fit,
        'is_wet_poor': is_wet_poor,
        'wet_debut': (wet_n == 0),
        'wet_top2': wet_top2,
        'wet_all_out': wet_all_out,
        'has_ge_top3': has_ge_top3,
        'has_ge_graded_top3': has_ge_graded_top3,
        'has_venue_top3': has_venue_top3,
        'max_win_dist': max_win_dist,
        'has_dist_wall': has_dist_wall,
        'apt_summary': ' / '.join(apt_parts),
    }


def analyze_race_context(card: Dict, t_views: Optional[pd.DataFrame] = None,
                         t_tenkai: Optional[pd.DataFrame] = None,
                         comments_db: Optional[Dict] = None) -> pd.DataFrame:
    """出馬表の全馬について、巻き返し要素・消し要素・前走／前々走コメント・馬体重・距離/道悪適性を評価する。"""
    from . import tenkai, views
    if t_views is None:
        t_views = views.race_views(card)
    if t_tenkai is None:
        t_tenkai = tenkai.simulate_race(card, t_views=t_views)
    if comments_db is None:
        comments_db = load_comments()

    hist = _context_history()
    runs = hist['runs']

    race_venue = str(card.get('venue_name') or '')
    race_dist = int(card.get('distance') or 0)
    race_surf = 'ダート' if str(card.get('surface') or '').startswith('ダ') else '芝'
    race_cond, _ = effective_track_condition(card)
    race_grade = str(card.get('grade') or '')
    is_graded_long = (race_surf == '芝' and race_dist >= 2500 and race_grade in ('G1', 'G2', 'G3'))
    short_race_name = _core_race_name(str(card.get('race_name') or ''))

    # 市場の見込み（t_views に無ければ単勝オッズから支持率換算）
    odds_mkt_map: Dict[int, float] = {}
    hs_list = [h for h in card.get('horses', []) if h.get('odds') and float(h['odds']) > 0]
    if hs_list:
        from . import market
        probs = market.top3_from_support(np.array([float(h['odds']) for h in hs_list], float))
        odds_mkt_map = {int(h['horse_number']): float(p) for h, p in zip(hs_list, probs) if pd.notna(p)}

    from . import views
    anom_map = {a['horse_number']: a for a in views.odds_anomalies(card, t_views)}

    rows = []
    for h in card.get('horses', []):
        num = int(h['horse_number'])
        hname = str(h.get('horse_name') or '')
        hid = str(h.get('horse_id') or '')
        jockey = str(h.get('jockey_name') or '')
        pop = int(h['popularity']) if h.get('popularity') is not None else 99
        odds = float(h['odds']) if h.get('odds') is not None else np.nan
        cur_hw = float(h['horse_weight']) if h.get('horse_weight') is not None else np.nan
        age = _parse_horse_age(h)
        gate = _parse_horse_gate(h)

        sub = runs[runs['horse_id'] == hid].sort_values('race_date')
        if card.get('date'):
            sub = sub[sub['race_date'] < pd.to_datetime(card['date'])]
        sub_fin = sub[sub['fin'].notna() & (sub['fin'] < 90)]

        p1 = sub_fin.iloc[-1] if len(sub_fin) >= 1 else None
        p2 = sub_fin.iloc[-2] if len(sub_fin) >= 2 else None
        p3 = sub_fin.iloc[-3] if len(sub_fin) >= 3 else None

        # 1. 前走・前々走コメントの取得と解析
        p1_rid = str(p1['race_id']) if p1 is not None else ''
        p2_rid = str(p2['race_id']) if p2 is not None else ''
        cmts = get_horse_comments(hname, hid, p1_rid, p2_rid, comments_db)
        c_reb_pts, c_reb_tags, c_cut_pts, c_cut_tags = analyze_comment_signals(cmts)

        # 2. 前走・前々走の走りぶりテキスト生成
        p1_summary, _ = _summarize_single_run(p1) if p1 is not None else ('初出走・データなし', [])
        p2_summary, _ = _summarize_single_run(p2) if p2 is not None else ('-', [])

        # 3. 馬体重とベスト好走体重の比較
        good_runs = sub_fin[(sub_fin['fin'] <= 3) | ((sub_fin['level_score'] >= 5) & (sub_fin['fin'] <= 4))]
        best_weights = good_runs['hw'].dropna().astype(int).tolist()
        g1_runs = sub_fin[(sub_fin['level_score'] >= 5) & (sub_fin['fin'] <= 4) & sub_fin['hw'].notna()]
        g1_weights = g1_runs['hw'].astype(int).tolist()

        p1_hw = float(p1['hw']) if p1 is not None and pd.notna(p1.get('hw')) else np.nan
        cur_wc = (cur_hw - p1_hw) if (pd.notna(cur_hw) and pd.notna(p1_hw)) else np.nan

        weight_diag = '未発表'
        if pd.notna(cur_hw):
            wc_str = f'{cur_wc:+.0f}kg' if pd.notna(cur_wc) else '±0'
            bw_str = f'好走時:{min(best_weights)}〜{max(best_weights)}kg' if best_weights else '好走歴なし'
            weight_diag = f'{int(cur_hw)}kg ({wc_str} / {bw_str})'

        # 4. 距離・コース・道悪・体重上限超過の自動評価
        apt = _assess_horse_aptitude(
            sub_fin, race_venue, race_surf, race_dist, race_cond,
            cur_hw, cur_wc, best_weights, p1_hw,
        )
        is_repeater = bool(
            len(short_race_name) >= 3
            and ((sub_fin['core_race_name'] == short_race_name) & (sub_fin['fin'] <= 3)).any()
        )

        rebound_score = 0.0
        rebound_reasons: List[str] = []
        cut_score = 0.0
        cut_reasons: List[str] = []

        p1_fin = int(p1['fin']) if p1 is not None and pd.notna(p1.get('fin')) else 99
        p2_fin = int(p2['fin']) if p2 is not None and pd.notna(p2.get('fin')) else 99
        p3_fin = int(p3['fin']) if p3 is not None and pd.notna(p3.get('fin')) else 99

        # コメント由来の加点
        if c_reb_pts > 0:
            rebound_score += c_reb_pts
            rebound_reasons.extend(c_reb_tags)
        if c_cut_pts > 0:
            cut_score += c_cut_pts
            cut_reasons.extend(c_cut_tags)

        # 適性評価由来の加点・減点
        if apt['reb_pts'] > 0:
            rebound_score += apt['reb_pts']
            rebound_reasons.extend(apt['reb_reasons'])
        if apt['cut_pts'] > 0:
            cut_score += apt['cut_pts']
            cut_reasons.extend(apt['cut_reasons'])

        # (A) データ由来の巻き返し要素
        is_best_weight_return = False
        if p1 is not None:
            p1_pos = float(p1['pos']) if pd.notna(p1.get('pos')) else 0.5
            p1_l3r = int(p1['l3f_rank']) if pd.notna(p1.get('l3f_rank')) else 99
            p1_wc = float(p1['wc']) if pd.notna(p1.get('wc')) else 0.0
            p1_cond = str(p1.get('track_condition') or '')
            p1_surf = 'ダート' if str(p1.get('surface') or '').startswith('ダ') else '芝'
            p1_dist = int(p1['dist']) if pd.notna(p1.get('dist')) else race_dist
            p1_pop = int(p1['pop']) if pd.notna(p1.get('pop')) else 99
            p1_c4 = float(p1['c4']) if pd.notna(p1.get('c4')) else 99.0
            p1_n = float(p1['n']) if pd.notna(p1.get('n')) and float(p1['n']) > 0 else 15.0
            p1_c4_ratio = (p1_c4 / p1_n) if p1_c4 < 90 else p1_pos
            p1_tdiff = float(p1['time_diff']) if pd.notna(p1.get('time_diff')) else 0.0
            p1_lvl = float(p1['level_score']) if pd.notna(p1.get('level_score')) else 2.0

            has_graded_proof = bool(
                (p2 is not None and p2_fin <= 4 and float(p2.get('level_score') or 0) >= 4) or
                (p3 is not None and p3_fin <= 4 and float(p3.get('level_score') or 0) >= 4)
            )
            surf_good = sub_fin[(sub_fin['surface'].astype(str).str.startswith(race_surf[:1])) & (sub_fin['fin'] <= 3)]
            has_same_surf_proof = not surf_good.empty

            # ① 前走後方待機・脚余し
            if p1_fin >= 3 and p1_c4_ratio >= 0.50 and 1 <= p1_l3r <= 3:
                pts = 1.5 if p1_fin >= 4 else 1.0
                rebound_score += pts
                rebound_reasons.append(f'📈前走後方(4角{int(p1_c4)}番手)から上り{p1_l3r}位で脚余し')

            # ② 2〜3走前に重賞好走実績あり × 前走敗退からの条件好転
            if p1_fin >= 5 and has_graded_proof:
                if p1_wc >= 4 or p1_cond in ('稍重', '重', '不良'):
                    rebound_score += 1.5
                    exc = []
                    if p1_wc >= 4:
                        exc.append(f'前走+{int(p1_wc)}kg太め')
                    if p1_cond in ('稍重', '重', '不良'):
                        exc.append(f'前走{p1_cond}馬場')
                    rebound_reasons.append(f'📈重賞好走の実力馬が{"・".join(exc)}の敗戦から見直し')

            # ②-b 異馬場（芝⇔ダート）敗退から得意馬場への復帰
            if p1_fin >= 6 and p1_surf != race_surf and has_same_surf_proof:
                rebound_score += 1.2
                rebound_reasons.append(f'📈前走{p1_surf}戦敗退から好走歴のある{race_surf}替わりで見直し')

            # ③ ベスト好走馬体重（特にG1/重賞好走体重）へのピタリ復帰
            if pd.notna(cur_hw) and pd.notna(cur_wc):
                if g1_weights and any(abs(cur_hw - w) <= 2 for w in g1_weights) and cur_wc <= -2:
                    rebound_score += 1.5
                    rebound_reasons.append(f'✨馬体重{int(cur_hw)}kg({cur_wc:+.0f}kg)で重賞/G1好走時体重({g1_weights[0]}kg)にピタリ復帰')
                    is_best_weight_return = True
                elif best_weights and p1_fin >= 5 and p1_wc >= 4 and cur_wc <= -4 and any(abs(cur_hw - w) <= 2 for w in best_weights):
                    rebound_score += 1.2
                    rebound_reasons.append(f'✨前走+{int(p1_wc)}kgから絞れ({cur_wc:+.0f}kg)好走時体重に復帰')
                    is_best_weight_return = True

            # (B) データ由来の消し要素（cut）
            dist_ext = race_dist - p1_dist
            if p1_fin <= 3 and p1_pop >= 6 and (p1_c4 <= 4 or p1_c4_ratio <= 0.30):
                if dist_ext >= 400:
                    cut_score += 2.2
                    cut_reasons.append(f'✂️前走{p1_pop}人気の前目粘り込み(4角{int(p1_c4)}番手)＋今回+{dist_ext}m距離延長(過去勝率9%・単回収49%の危険パターン)')
                else:
                    cut_score += 1.2
                    cut_reasons.append(f'⚠️前走は{p1_pop}人気の先行展開利(4角{int(p1_c4)}番手)')

            if p1_surf == race_surf and race_dist >= p1_dist and p1_fin >= 6 and p1_c4 <= 5 and p1_tdiff >= 0.5 and p1_l3r >= 6:
                cut_score += 2.0
                cut_reasons.append(f'✂️前走4角{int(p1_c4)}番手の好位から直線失速({p1_fin}着/{p1_tdiff:+.1f}秒・上り{p1_l3r}位)でスタミナ/底割れ')

            if is_graded_long:
                if p1_lvl <= 3 and p1_dist <= 2000:
                    cut_score += 2.5
                    cut_reasons.append(f'✂️長距離重賞で前走条件戦2000m以下({p1_dist}m)は過去16年[0-0-0-42]')
                elif p1_fin >= 6 and not has_graded_proof and p1_l3r >= 5:
                    cut_score += 2.0
                    cut_reasons.append(f'✂️前走{p1_fin}着(上り{p1_l3r}位)かつ春の重賞/G1好走実績なし')

            max_dist_run = sub_fin['dist'].max() if not sub_fin.empty else 0
            if race_dist - max_dist_run >= 400:
                longest_runs = sub_fin[sub_fin['dist'] == max_dist_run]
                if not longest_runs.empty and longest_runs.iloc[-1]['l3f_rank'] >= 6 and not has_graded_proof:
                    cut_score += 1.5
                    cut_reasons.append(f'✂️未経験の大幅距離延長(最長{int(max_dist_run)}m→{race_dist}m)＋最長距離で上り鈍化')

            hw_check = cur_hw if pd.notna(cur_hw) else p1_hw
            if is_graded_long and pd.notna(hw_check) and hw_check >= 520:
                cut_score += 1.5
                cut_reasons.append(f'✂️長距離重賞の520kg超大型馬({int(hw_check)}kg / 菊花賞過去16年3着内率5.9%)')

            if pd.notna(cur_wc) and cur_wc <= -6:
                is_returning_to_best = bool(
                    (g1_weights and any(abs(cur_hw - w) <= 2 for w in g1_weights)) or
                    (best_weights and p1_wc >= 6 and any(abs(cur_hw - w) <= 2 for w in best_weights))
                )
                if not is_returning_to_best:
                    cut_score += 1.8
                    cut_reasons.append(f'✂️当日{int(cur_wc)}kg({int(cur_hw)}kg)の大幅馬体減・輸送減り懸念')

        # 5. 展開シミュレーション（tenkai.py）と目線（views.py）の合流
        tk_rank = 99
        tk_mark = ''
        tk_pos = ''
        tk_l3_rank = 99
        is_solo_leader = False
        is_pace_front_adv = False
        n_leaders = int(t_tenkai.get('n_leaders', 0)) if isinstance(t_tenkai, dict) else 0
        tk_df = t_tenkai['table'] if isinstance(t_tenkai, dict) and 'table' in t_tenkai else t_tenkai
        if tk_df is not None and num in tk_df.index:
            tk_row = tk_df.loc[num]
            tk_rank = int(tk_row.get('展開順位', 99))
            tk_mark = str(tk_row.get('展開印', '') or '')
            tk_pos = str(tk_row.get('4角位置', '') or '')
            tk_l3_rank = int(tk_row.get('上がり順位', 99))
            is_solo_leader = bool(tk_row.get('単騎逃げ', False)) or (
                n_leaders == 1 and float(tk_row.get('ハナ率') or 0.0) >= 0.33
            )
            is_pace_front_adv = bool(tk_row.get('展開有利逃げ先行', False)) or (
                is_solo_leader or (tk_rank <= 2 and tk_pos == '前') or ('前残り' in tk_mark)
            )
            if tk_rank <= 3 or '鋭伸・差し届く' in tk_mark:
                rebound_score += 1.2
                rebound_reasons.append(f'🎯展開予想{tk_rank}位(予想上り{tk_l3_rank}位)・{tk_mark or "好位差し"}')
            if '展開逆風' in tk_mark and (cut_score > 0 or (pd.notna(cur_wc) and cur_wc <= -6)):
                cut_score += 0.8
                cut_reasons.append('⚠️ハイペース先行の『展開逆風』重複')

        v_score = 0.0
        v_pick = 0.0
        v_flop = 0.0
        v_free_rank = 99
        v_fig_r3_rank = 99
        v_abil_rank = 99
        v_rec = ''
        v_mkt = odds_mkt_map.get(num, np.nan)
        if t_views is not None and num in t_views.index:
            vr = t_views.loc[num]
            v_score = float(vr.get('補正スコア', 0.0))
            v_pick = float(vr.get('ピックアップ点', 0.0))
            v_flop = float(vr.get('凡走点', 0.0))
            v_free_rank = int(vr.get('市場なし_順', 99)) if pd.notna(vr.get('市場なし_順')) else 99
            v_fig_r3_rank = int(vr.get('指数・近3走_順', 99)) if pd.notna(vr.get('指数・近3走_順')) else 99
            v_abil_rank = int(vr.get('能力_順', 99)) if pd.notna(vr.get('能力_順')) else 99
            v_rec = str(vr.get('推奨', '') or '')
            if pd.notna(vr.get('市場の見込み')):
                v_mkt = float(vr['市場の見込み'])
            if v_pick >= 1.5 - 1e-9 or v_free_rank <= 3 or v_fig_r3_rank <= 2 or v_abil_rank <= 2:
                rebound_score += 1.2
                rebound_reasons.append(f'📊客観能力上位(市場なし{v_free_rank}位/近3走{v_fig_r3_rank}位/ピックアップ{v_pick:.1f})')
                if not is_graded_long and any('好位から直線失速' in r for r in cut_reasons):
                    cut_score = max(0.0, cut_score - 1.5)
            if v_flop >= 2.5:
                cut_score += 1.2
                cut_reasons.append(f'⚠️モデル凡走点が高い({v_flop:.1f}点)')

        has_mkt = pd.notna(v_mkt)
        is_danger_zone = (v_mkt >= 0.25) if has_mkt else (pop <= 5)
        is_axis_zone = (v_mkt >= 0.35 or v_rec in ('◎', '○')) if has_mkt else (pop <= 3)
        is_hole_zone = (v_mkt < 0.30) if has_mkt else (pop >= 4)
        is_core_ability = (v_fig_r3_rank <= 2 and v_abil_rank <= 2) or (v_rec in ('◎', '○'))
        if cut_score >= 2.0 and cut_score > rebound_score:
            if is_danger_zone and not is_core_ability:
                verdict = '⚠️危険人気馬(消し候補)'
            elif is_danger_zone:
                verdict = '△軽視・割引'
            else:
                verdict = '✂️消し'
        elif p1_fin >= 4 and rebound_score >= 2.0:
            verdict = '🔥巻き返し特注'
        elif is_axis_zone and cut_score < 1.5 and (v_score >= 0.30 or tk_rank <= 3):
            verdict = '👑有力軸'
        elif is_hole_zone and (tk_rank <= 3 or v_pick >= 1.5 - 1e-9 or v_free_rank <= 3 or v_fig_r3_rank <= 2 or rebound_score >= 1.5) and cut_score < 1.5:
            verdict = '💡展開・能力穴'
        elif cut_score >= 1.5:
            verdict = '△軽視・割引'
        else:
            verdict = '△連下・押さえ'

        rows.append({
            '馬番': num,
            '馬名': hname,
            '騎手': jockey,
            '年齢': age,
            '枠': gate,
            '人気': pop,
            '単勝': odds,
            '市場の見込み': round(v_mkt, 3) if has_mkt else np.nan,
            '推奨': v_rec,
            'ピックアップ点': round(v_pick, 1),
            '凡走点': round(v_flop, 1),
            '市場なし順': v_free_rank,
            '能力順': v_abil_rank,
            '総合判定': verdict,
            '巻き返し点': round(rebound_score, 1),
            '消し点': round(cut_score, 1),
            '展開順位': tk_rank,
            '展開印': tk_mark,
            '4角位置': tk_pos,
            '単騎逃げ': is_solo_leader,
            '展開有利逃げ先行': is_pace_front_adv,
            '予想上り順位': tk_l3_rank,
            '単複異常乖離': num in anom_map,
            '複勝支持': round(anom_map[num]['place_support'], 3) if num in anom_map else np.nan,
            '補正スコア': round(v_score, 3),
            '馬体重診断': weight_diag,
            '適性・道悪診断': apt['apt_summary'],
            'コース適性': apt['is_course_fit'],
            '道悪適性': apt['is_wet_fit'],
            '道悪初': apt['wet_debut'],
            '道悪連対あり': apt['wet_top2'],
            '道悪連続馬券外': apt['wet_all_out'],
            '道悪苦手': apt['is_wet_poor'],
            '距離壁': apt['has_dist_wall'],
            '同距離以上G1G2好走': apt['has_ge_graded_top3'],
            '同距離以上3着内': apt['has_ge_top3'],
            '当地同距離帯3着内': apt['has_venue_top3'],
            'リピーター': is_repeater,
            '勝ち鞍最長距離': apt['max_win_dist'],
            '体重戻り': is_best_weight_return,
            '当日馬体重': cur_hw,
            '当日増減': cur_wc,
            '前走着順': p1_fin if p1_fin < 90 else None,
            '前走要約': p1_summary,
            '前々走要約': p2_summary,
            '前走コメント': cmts.get('p1', ''),
            '前々走コメント': cmts.get('p2', ''),
            '直前コメント': cmts.get('pre', ''),
            '巻き返し根拠': ' ／ '.join(rebound_reasons),
            '消し根拠': ' ／ '.join(cut_reasons),
        })

    df = pd.DataFrame(rows).set_index('馬番')
    return df


def _core_race_name(name: str) -> str:
    """レース名から回数・グレード括弧・冠名・略称表記ゆれを統一したコア名称を返す。"""
    s = re.sub(r'^第\d+回\s*', '', str(name or ''))
    s = re.sub(r'\((?:G[123I]+|J・?G[123I]+|L|OP|[123]勝|500万|1000万|1600万)\)$', '', s).strip()
    for prefix in (
        '関西TV', '関西テレビ', 'サンスポ賞', 'サンスポ杯', '毎日放送賞',
        '東海テレビ杯', '産経賞', 'デイリー杯', '読売マイラーズ', '日刊スポ賞',
        '報知杯', 'テレビ愛知', '中日新聞', '東京新聞',
    ):
        if s.startswith(prefix) and len(s) > len(prefix) + 1:
            s = s[len(prefix):].strip()
    # 出馬表(race.netkeiba)と過去結果DB(db.netkeiba)の略称・末尾ゆれを正規化
    s = s.replace('ステークス', 'S').replace('カップ', 'C')
    s = re.sub(r'マイルCS(?!南部杯)', 'マイルチャンピオンS', s)
    s = s.replace('東スポ杯', '東京スポーツ杯')
    s = s.replace('朝日杯FS', '朝日フューチュリティ').replace('朝日杯フューチュリティS', '朝日フューチュリティ')
    s = s.replace('阪神JF', '阪神ジュベナイルF')
    s = s.replace('日本ダービー', '東京優駿').replace('オークス', '優駿牝馬')
    s = s.replace('ヴィクトリアM', 'ヴィクトリアマイル')
    s = s.replace('天皇賞・秋', '天皇賞(秋)').replace('天皇賞秋', '天皇賞(秋)')
    s = s.replace('天皇賞・春', '天皇賞(春)').replace('天皇賞春', '天皇賞(春)')
    return s


# ---------------------------------------------------------------------------
# 4. 過去同一レース・同条件の格言 vs 都市伝説 自動検証
# ---------------------------------------------------------------------------

def _calc_proverb_group(sub_df: pd.DataFrame) -> Optional[Dict]:
    """対象データ部分集合の着別度数・3着内率・単勝回収率・平均人気を計算する。"""
    n = int(len(sub_df))
    if n == 0:
        return None
    w = int((sub_df['fin'] == 1).sum())
    p2 = int((sub_df['fin'] == 2).sum())
    p3 = int((sub_df['fin'] == 3).sum())
    out = int(n - w - p2 - p3)
    return {
        'n': n,
        'w': w,
        'p2': p2,
        'p3': p3,
        'out': out,
        'wdl': f'[{w}-{p2}-{p3}-{out}]',
        'win_rate': round(w / n * 100.0, 1),
        'top3_rate': round((w + p2 + p3) / n * 100.0, 1),
        'win_roi': round(float(sub_df['win_ret'].sum()) / n, 1),
        'avg_pop': round(float(sub_df['pop'].mean()), 1) if sub_df['pop'].notna().any() else np.nan,
    }


def _fmt_proverb_group(label: str, g: Dict) -> str:
    """集計辞書を『[w-p2-p3-out] (n頭 / 3着内X% / 単回収Y%)』形式で返す。"""
    return f"{label}: `{g['wdl']}` ({g['n']}頭 / 3着内**{g['top3_rate']:.1f}%** / 単回収**{g['win_roi']:.1f}%**)"


def evaluate_race_proverbs(card: Dict, ctx_df: Optional[pd.DataFrame] = None) -> Dict:
    """過去の同一レース（または同舞台・同クラス条件）データから、格言と都市伝説を自動検証する。"""
    hist = _context_history()
    runs = hist['runs']

    race_venue = str(card.get('venue_name') or '')
    race_dist = int(card.get('distance') or 0)
    race_surf = 'ダート' if str(card.get('surface') or '').startswith('ダ') else '芝'
    race_surf1 = race_surf[:1]
    race_cond, cond_assumed = effective_track_condition(card)
    is_wet_race = race_cond in ('稍重', '重', '不良')
    race_grade = str(card.get('grade') or '')
    short_name = _core_race_name(str(card.get('race_name') or ''))
    band_min = max(1600, race_dist - 200) if race_dist >= 2000 else max(1000, race_dist - 200)

    base = runs[runs['fin'].notna() & (runs['fin'] < 90)].copy()
    if card.get('date'):
        base = base[base['race_date'] < pd.to_datetime(card['date'])]
    base['surf1'] = base['surface'].astype(str).str[:1]

    # 過去同一レースの抽出（条件戦・新馬・未勝利は同舞台条件へフォールバック）
    generic_pat = r'(未勝利|新馬|1勝クラス|2勝クラス|3勝クラス|500万|1000万|1600万|障害)'
    same_race = pd.DataFrame()
    if len(short_name) >= 3 and not re.search(generic_pat, short_name):
        name_mask = base['core_race_name'] == short_name
        if not name_mask.any():
            name_mask = base['core_race_name'].str.contains(re.escape(short_name), na=False)
        same_race = base[
            name_mask & (base['surf1'] == race_surf1) & (base['dist'].sub(race_dist).abs() <= 200)
        ]

    if not same_race.empty and same_race['race_id'].nunique() >= 5:
        target = same_race.copy()
        n_races = int(target['race_id'].nunique())
        scope_label = f'過去同一レース「{short_name}」({n_races}回・延べ{len(target)}頭)'
    else:
        cond_pool = base[
            (base['venue_name'] == race_venue) & (base['surf1'] == race_surf1) & (base['dist'] == race_dist)
        ]
        if race_grade in ('G1', 'G2', 'G3') and cond_pool[cond_pool['level_score'] >= 4]['race_id'].nunique() >= 8:
            target = cond_pool[cond_pool['level_score'] >= 4].copy()
            n_races = int(target['race_id'].nunique())
            scope_label = f'{race_venue}{race_surf}{race_dist}m 重賞・OP({n_races}戦・延べ{len(target)}頭)'
        else:
            target = cond_pool.copy()
            n_races = int(target['race_id'].nunique())
            scope_label = f'{race_venue}{race_surf}{race_dist}m 同舞台({n_races}戦・延べ{len(target)}頭)'

    if target.empty:
        return {
            'scope_label': '過去データなし',
            'n_races': 0,
            'n_runners': 0,
            'base_stats': None,
            'is_wet_race': is_wet_race,
            'race_cond': race_cond,
            'real_proverbs': [],
            'urban_legends': [],
            'table_rows': [],
            'markdown': '',
        }

    # 過去出走馬の事前成績を一括マップ化して高速集計
    hids = set(target['horse_id'].astype(str).unique())
    hist_sub = base[base['horse_id'].astype(str).isin(hids)].sort_values(['race_date', 'race_id'])
    hist_map = {str(k): g for k, g in hist_sub.groupby(hist_sub['horse_id'].astype(str), sort=False)}

    records = []
    for row in target.itertuples(index=False):
        sub = hist_map.get(str(row.horse_id))
        prior = sub[sub['race_date'] < row.race_date] if sub is not None else base.iloc[0:0]
        ps = prior[prior['surf1'] == race_surf1]

        wins = ps[ps['fin'] == 1]
        max_win = float(wins['dist'].max()) if not wins.empty else np.nan
        wet_p = ps[ps['track_condition'].isin(('稍重', '重', '不良'))]
        wet_n = len(wet_p)
        wet_top2 = bool((wet_p['fin'] <= 2).any()) if wet_n > 0 else False
        wet_top3 = bool((wet_p['fin'] <= 3).any()) if wet_n > 0 else False

        fin_i = int(row.fin)
        odds_v = float(row.odds_num) if pd.notna(row.odds_num) else np.nan
        win_ret = (odds_v * 100.0) if (fin_i == 1 and pd.notna(odds_v)) else 0.0

        records.append({
            'fin': fin_i,
            'pop': float(row.pop) if pd.notna(row.pop) else np.nan,
            'win_ret': win_ret,
            'age': int(row.age_num) if pd.notna(row.age_num) else 0,
            'gate': int(row.gate_num) if pd.notna(row.gate_num) else 0,
            'same_venue': (str(row.venue_name or '') == race_venue),
            'hw': float(row.hw) if pd.notna(row.hw) else np.nan,
            'wc': float(row.wc) if pd.notna(row.wc) else np.nan,
            'is_wet_target': str(row.track_condition or '') in ('稍重', '重', '不良'),
            'has_ge_top3': bool(((ps['dist'] >= race_dist) & (ps['fin'] <= 3)).any()),
            'has_band_win': bool(((ps['dist'] >= band_min) & (ps['fin'] == 1)).any()),
            'short_wins_only': bool((not wins.empty) and pd.notna(max_win) and (max_win <= race_dist - 400)),
            'has_venue_band_top3': bool(((ps['venue_name'] == race_venue) & (ps['dist'] >= band_min) & (ps['fin'] <= 3)).any()),
            'is_repeater': bool(len(short_name) >= 3 and ((prior['core_race_name'] == short_name) & (prior['fin'] <= 3)).any()),
            'wet_top2': wet_top2,
            'wet_all_out_2plus': (wet_n >= 2 and not wet_top3),
        })

    tdf = pd.DataFrame(records)
    base_stats = _calc_proverb_group(tdf)

    # 出走表（今回の該当馬リスト）
    def _cur_list(mask_col: Optional[str] = None, cond_fn=None) -> List[str]:
        if ctx_df is None or ctx_df.empty:
            return []
        res = []
        for num, r in ctx_df.iterrows():
            ok = bool(r.get(mask_col, False)) if mask_col else bool(cond_fn(r))
            if ok:
                res.append(f"{num}{r['馬名']}")
        return res

    cur_ge_top3 = _cur_list('同距離以上3着内')
    cur_ge_none = _cur_list(cond_fn=lambda r: not bool(r.get('同距離以上3着内', False)))
    cur_band_win = _cur_list(cond_fn=lambda r: int(r.get('勝ち鞍最長距離') or 0) >= band_min)
    cur_dist_wall = _cur_list('距離壁')
    cur_venue_top3 = _cur_list('当地同距離帯3着内')
    cur_rep = _cur_list('リピーター')
    cur_age5p = _cur_list(cond_fn=lambda r: int(r.get('年齢') or 0) >= 5)
    cur_gate8 = _cur_list(cond_fn=lambda r: int(r.get('枠') or 0) == 8)
    cur_gate7 = _cur_list(cond_fn=lambda r: int(r.get('枠') or 0) == 7)
    cur_wet_fit = _cur_list('道悪連対あり') if (ctx_df is not None and '道悪連対あり' in ctx_df.columns) else _cur_list('道悪適性')
    cur_wet_all_out = _cur_list('道悪連続馬券外') if (ctx_df is not None and '道悪連続馬券外' in ctx_df.columns) else _cur_list('道悪苦手')
    if ctx_df is not None and '道悪連対あり' in ctx_df.columns and '道悪連続馬券外' in ctx_df.columns:
        cur_wet_fresh = _cur_list(cond_fn=lambda r: (not bool(r.get('道悪連対あり', False))) and (not bool(r.get('道悪連続馬券外', False))))
    else:
        cur_wet_fresh = _cur_list(cond_fn=lambda r: bool(r.get('道悪初', False)) or (not bool(r.get('道悪適性', False)) and not bool(r.get('道悪苦手', False))))
    cur_hw500 = _cur_list(cond_fn=lambda r: pd.notna(r.get('当日馬体重')) and float(r['当日馬体重']) >= 500)
    cur_wc10 = _cur_list(cond_fn=lambda r: pd.notna(r.get('当日増減')) and float(r['当日増減']) >= 10)

    real_proverbs: List[Dict] = []
    urban_legends: List[Dict] = []
    table_rows: List[Dict] = []

    def _add_row(cat: str, cond_label: str, g: Optional[Dict], cur: List[str], relevant: bool = True) -> None:
        if g is None:
            return
        table_rows.append({
            'category': cat,
            'cond_label': cond_label,
            **g,
            'current_horses': cur,
            'relevant': relevant,
        })

    # --- 検証1: 同距離以上の3着内実績 ---
    g_ge = _calc_proverb_group(tdf[tdf['has_ge_top3']])
    g_no_ge = _calc_proverb_group(tdf[~tdf['has_ge_top3']])
    _add_row('距離実績', f'{race_dist}m以上3着内あり', g_ge, cur_ge_top3)
    _add_row('距離実績', f'{race_dist}m以上3着内なし', g_no_ge, cur_ge_none)
    if g_ge and g_no_ge and g_ge['n'] >= 10 and g_no_ge['n'] >= 10:
        claim = f'「同距離({race_dist}m)以上での好走実績が不可欠」'
        finding = f"{_fmt_proverb_group('実績あり', g_ge)} vs {_fmt_proverb_group('実績なし', g_no_ge)}"
        if g_ge['top3_rate'] >= g_no_ge['top3_rate'] * 1.3 and (g_ge['top3_rate'] - g_no_ge['top3_rate']) >= 5.0:
            real_proverbs.append({'title': f'{race_dist}m以上の好走実績重視', 'proverb_text': claim, 'finding': finding, 'current_horses': cur_ge_top3})
        elif abs(g_ge['top3_rate'] - g_no_ge['top3_rate']) < 3.0 or g_ge['top3_rate'] < g_no_ge['top3_rate']:
            urban_legends.append({'title': f'{race_dist}m未経験＝即割引は思い込み', 'proverb_text': claim, 'finding': finding, 'current_horses': cur_ge_none})

    # --- 検証2: 距離の壁（勝ち鞍すべて短い距離のみ） ---
    if race_dist >= 1800:
        g_band_w = _calc_proverb_group(tdf[tdf['has_band_win']])
        g_short_w = _calc_proverb_group(tdf[tdf['short_wins_only']])
        _add_row('距離の壁', f'{band_min}m以上の勝ち鞍あり', g_band_w, cur_band_win)
        _add_row('距離の壁', f'勝ち鞍すべて{race_dist - 400}m以下', g_short_w, cur_dist_wall)
        if g_band_w and g_short_w and g_short_w['n'] >= 10:
            claim = f'「勝ち鞍が{race_dist - 400}m以下のみの馬は{race_dist}mで距離の壁」'
            finding = f"{_fmt_proverb_group(f'{band_min}m+勝利', g_band_w)} vs {_fmt_proverb_group(f'{race_dist - 400}m以下勝のみ', g_short_w)}"
            if g_short_w['top3_rate'] <= g_band_w['top3_rate'] * 0.75 and g_short_w['win_roi'] < 60.0:
                real_proverbs.append({'title': '短距離勝ち止まり馬の距離の壁', 'proverb_text': claim, 'finding': finding, 'current_horses': cur_dist_wall, 'cur_label': f'今回の{race_dist - 400}m以下勝のみ(要注意)'})
            elif g_short_w['top3_rate'] >= g_band_w['top3_rate']:
                urban_legends.append({'title': '短い距離の勝ち鞍のみでも通用', 'proverb_text': claim, 'finding': finding, 'current_horses': cur_dist_wall, 'cur_label': f'今回の{race_dist - 400}m以下勝のみ'})

    # --- 検証3: 当地コース適性 & リピーター ---
    g_vband = _calc_proverb_group(tdf[tdf['has_venue_band_top3']])
    g_novb = _calc_proverb_group(tdf[~tdf['has_venue_band_top3']])
    _add_row('舞台適性', f'{race_venue}{race_surf}{band_min}m+ 3着内あり', g_vband, cur_venue_top3)
    _add_row('舞台適性', f'{race_venue}{race_surf}{band_min}m+ 3着内なし', g_novb, [])
    if g_vband and g_novb and g_vband['n'] >= 10 and g_novb['n'] >= 10:
        claim = f'「{race_venue}{race_surf}{band_min}m+の適性（コース巧者）が直結する」'
        finding = f"{_fmt_proverb_group('当地実績あり', g_vband)} vs {_fmt_proverb_group('なし', g_novb)}"
        if g_vband['top3_rate'] >= g_novb['top3_rate'] * 1.3 and (g_vband['top3_rate'] - g_novb['top3_rate']) >= 5.0:
            real_proverbs.append({'title': f'{race_venue}コース適性重視', 'proverb_text': claim, 'finding': finding, 'current_horses': cur_venue_top3})
        elif g_vband['top3_rate'] < g_novb['top3_rate']:
            urban_legends.append({'title': f'{race_venue}コース実績神話', 'proverb_text': claim, 'finding': finding, 'current_horses': cur_venue_top3})

    g_rep = _calc_proverb_group(tdf[tdf['is_repeater']])
    if g_rep and g_rep['n'] >= 5:
        _add_row('リピーター', '過去同レース3着内あり', g_rep, cur_rep)
        if base_stats and g_rep['top3_rate'] >= base_stats['top3_rate'] * 1.3:
            real_proverbs.append({
                'title': '同レース・リピーターの好走',
                'proverb_text': '「同じレースの好走歴（リピーター）は何度でも走る」',
                'finding': _fmt_proverb_group('同レース好走歴あり', g_rep),
                'current_horses': cur_rep,
            })

    # --- 検証4: 年齢傾向（3歳・4歳 vs 5歳以上） ---
    g_a3 = _calc_proverb_group(tdf[tdf['age'] == 3])
    g_a4 = _calc_proverb_group(tdf[tdf['age'] == 4])
    g_a5 = _calc_proverb_group(tdf[tdf['age'] >= 5])
    _add_row('年齢', '3歳馬', g_a3, _cur_list(cond_fn=lambda r: int(r.get('年齢') or 0) == 3))
    _add_row('年齢', '4歳馬', g_a4, _cur_list(cond_fn=lambda r: int(r.get('年齢') or 0) == 4))
    _add_row('年齢', '5歳以上', g_a5, cur_age5p)
    young_rates = [g['top3_rate'] for g in (g_a3, g_a4) if g and g['n'] >= 10]
    if young_rates and g_a5 and g_a5['n'] >= 15 and base_stats:
        best_y = max(young_rates)
        y_parts = []
        if g_a3 and g_a3['n'] >= 10:
            y_parts.append(_fmt_proverb_group('3歳', g_a3))
        if g_a4 and g_a4['n'] >= 10:
            y_parts.append(_fmt_proverb_group('4歳', g_a4))
        finding = f"{' / '.join(y_parts)} vs {_fmt_proverb_group('5歳以上', g_a5)}"
        if (best_y - g_a5['top3_rate']) >= 8.0 and g_a5['top3_rate'] <= base_stats['top3_rate'] * 0.7:
            real_proverbs.append({
                'title': '3・4歳中心／5歳以上の壁',
                'proverb_text': '「ピークを過ぎた5歳以上は苦戦し、3・4歳が中心」',
                'finding': finding,
                'current_horses': cur_age5p,
                'cur_label': '今回の5歳以上(苦戦ゾーン)',
            })
        elif g_a5['top3_rate'] >= best_y * 0.9:
            urban_legends.append({
                'title': '高齢（5歳以上）割引は不要',
                'proverb_text': '「5歳以上は衰えで割引」',
                'finding': finding,
                'current_horses': cur_age5p,
                'cur_label': '今回の5歳以上',
            })

    # --- 検証5: 枠順神話（開催場の8枠 vs 全体/内枠） ---
    tv = tdf[tdf['same_venue']]
    base_v = _calc_proverb_group(tv)
    g_12 = _calc_proverb_group(tv[tv['gate'].isin((1, 2))])
    g_36 = _calc_proverb_group(tv[tv['gate'].isin((3, 4, 5, 6))])
    g_7 = _calc_proverb_group(tv[tv['gate'] == 7])
    g_8 = _calc_proverb_group(tv[tv['gate'] == 8])
    _add_row('枠順', f'{race_venue} 1〜2枠', g_12, _cur_list(cond_fn=lambda r: int(r.get('枠') or 0) in (1, 2)))
    _add_row('枠順', f'{race_venue} 3〜6枠', g_36, [])
    _add_row('枠順', f'{race_venue} 7枠', g_7, cur_gate7)
    _add_row('枠順', f'{race_venue} 8枠', g_8, cur_gate8)
    if base_v and g_8 and g_8['n'] >= 10:
        g7_txt = f" / {_fmt_proverb_group('7枠', g_7)}" if g_7 and g_7['n'] >= 10 else ''
        finding = f"{_fmt_proverb_group(f'{race_venue}8枠', g_8)}{g7_txt}（{race_venue}全体3着内{base_v['top3_rate']:.1f}%）"
        if g_8['top3_rate'] < base_v['top3_rate'] - 5.0 and g_12 and g_8['top3_rate'] < g_12['top3_rate'] - 5.0:
            real_proverbs.append({
                'title': f'{race_venue}8枠不利',
                'proverb_text': f'「{race_venue}{race_surf}{race_dist}mの大外8枠はロスが大きく不利」',
                'finding': finding,
                'current_horses': cur_gate8,
            })
        elif g_8['top3_rate'] >= base_v['top3_rate'] - 3.0 or g_8['win_roi'] >= 70.0:
            urban_legends.append({
                'title': f'{race_venue}『8枠＝即不利』は都市伝説',
                'proverb_text': f'「大外8枠に入っただけで割引が必要」',
                'finding': finding,
                'current_horses': cur_gate8,
            })

    # --- 検証6: 道悪適性（稍重〜不良の過去開催） ---
    tw = tdf[tdf['is_wet_target']]
    if len(tw) >= 10:
        g_w_good = _calc_proverb_group(tw[tw['wet_top2']])
        g_w_fresh = _calc_proverb_group(tw[(~tw['wet_top2']) & (~tw['wet_all_out_2plus'])])
        g_w_bad = _calc_proverb_group(tw[tw['wet_all_out_2plus']])
        _add_row('道悪', '道悪開催×道悪連対実績あり', g_w_good, cur_wet_fit, relevant=is_wet_race)
        _add_row('道悪', '道悪開催×道悪2着内なし(初/1戦のみ)', g_w_fresh, cur_wet_fresh, relevant=is_wet_race)
        _add_row('道悪', '道悪開催×道悪2戦以上連続馬券外', g_w_bad, cur_wet_all_out, relevant=is_wet_race)

        if g_w_bad and g_w_bad['n'] >= 4 and g_w_bad['top3_rate'] <= 5.0:
            real_proverbs.append({
                'title': '道悪2戦以上全敗馬の苦戦',
                'proverb_text': '「重・稍重で既に2度以上馬券外に敗れた道悪苦手馬は本番でも割引」',
                'finding': _fmt_proverb_group('道悪2戦以上連続馬券外', g_w_bad),
                'current_horses': cur_wet_all_out,
            })
        if g_w_good and g_w_fresh and g_w_good['n'] >= 10 and g_w_fresh['n'] >= 10:
            finding = f"{_fmt_proverb_group('道悪2着内なし/初', g_w_fresh)} vs {_fmt_proverb_group('道悪連対あり', g_w_good)}"
            if g_w_fresh['top3_rate'] >= g_w_good['top3_rate'] - 3.0:
                urban_legends.append({
                    'title': '『道悪未実績・初挑戦は消し』は都市伝説',
                    'proverb_text': '「稍重・重馬場では道悪連対実績がない馬は買えず、道悪巧者だけを買えばよい」',
                    'finding': finding,
                    'current_horses': cur_wet_fresh,
                })
            elif (g_w_good['top3_rate'] - g_w_fresh['top3_rate']) >= 8.0:
                real_proverbs.append({
                    'title': '道悪での実績馬優位',
                    'proverb_text': '「道悪では過去の道悪好走実績がそのまま通用する」',
                    'finding': finding,
                    'current_horses': cur_wet_fit,
                })

    # --- 検証7: 馬体重神話（500kg以上の大型馬 / +10kg以上の大幅増） ---
    g_hw500 = _calc_proverb_group(tdf[tdf['hw'] >= 500])
    g_hw450 = _calc_proverb_group(tdf[(tdf['hw'] >= 450) & (tdf['hw'] < 500)])
    g_wc10 = _calc_proverb_group(tdf[tdf['wc'] >= 10])
    _add_row('馬体重', '500kg以上の大型馬', g_hw500, cur_hw500)
    _add_row('馬体重', '450〜498kg', g_hw450, [])
    _add_row('馬体重', '前走比+10kg以上増', g_wc10, cur_wc10)
    if g_hw500 and g_hw450 and g_hw500['n'] >= 10 and g_hw450['n'] >= 10:
        finding = f"{_fmt_proverb_group('500kg以上', g_hw500)} vs {_fmt_proverb_group('450〜498kg', g_hw450)}"
        if g_hw500['top3_rate'] >= g_hw450['top3_rate'] and g_hw500['win_roi'] >= 100.0:
            urban_legends.append({
                'title': '『500kg超の大型馬はキレ負け/割引』は都市伝説',
                'proverb_text': f'「{race_surf}{race_dist}mでは500kgを超える大型馬は重くて不利」',
                'finding': finding,
                'current_horses': cur_hw500,
            })
        elif g_hw500['top3_rate'] < g_hw450['top3_rate'] - 6.0:
            real_proverbs.append({
                'title': '500kg超の大型馬苦戦',
                'proverb_text': f'「{race_surf}{race_dist}mでは500kg超の大型馬が苦戦しやすい」',
                'finding': finding,
                'current_horses': cur_hw500,
            })
    if g_wc10 and g_wc10['n'] >= 10 and base_stats:
        if g_wc10['top3_rate'] < base_stats['top3_rate'] - 5.0:
            real_proverbs.append({
                'title': '当日+10kg以上の急増注意',
                'proverb_text': '「当日+10kg以上の大幅馬体増は太め残りになりやすい」',
                'finding': f"{_fmt_proverb_group('前走比+10kg以上', g_wc10)}（全体3着内{base_stats['top3_rate']:.1f}%）",
                'current_horses': cur_wc10,
            })
        elif g_wc10['top3_rate'] >= base_stats['top3_rate']:
            urban_legends.append({
                'title': '+10kg増＝即太め残りは思い込み',
                'proverb_text': '「前走比+10kg以上は太めで買えない」',
                'finding': f"{_fmt_proverb_group('前走比+10kg以上', g_wc10)}（全体3着内{base_stats['top3_rate']:.1f}%）",
                'current_horses': cur_wc10,
            })

    # Markdown整形
    cond_note = f"{race_cond}馬場" + ("（※出馬表または当日データからの推定含む）" if cond_assumed else "")
    lines = [
        f"\n#### 0. 📚 過去データで検証する『このレースの格言 vs 都市伝説』",
        f"- **検証対象**：{scope_label}（今回想定馬場：**{cond_note}** / 全体3着内率 **{base_stats['top3_rate']:.1f}%**）",
    ]
    if real_proverbs:
        lines.append("\n**✅ データで裏付けられた『本当の格言・セオリー』**")
        for item in real_proverbs:
            lbl = item.get('cur_label') or '今回該当'
            cur_s = f" → {lbl}：`{', '.join(item['current_horses'])}`" if item['current_horses'] else ''
            lines.append(f"- **{item['title']}**：{item['proverb_text']}")
            lines.append(f"  - 実測：{item['finding']}{cur_s}")
    if urban_legends:
        lines.append("\n**💡 実は当てはまらない『都市伝説・思い込み注意』**")
        for item in urban_legends:
            lbl = item.get('cur_label') or '今回該当'
            cur_s = f" → {lbl}：`{', '.join(item['current_horses'])}`" if item['current_horses'] else ''
            lines.append(f"- **{item['title']}**：{item['proverb_text']}")
            lines.append(f"  - 実測：{item['finding']}{cur_s}")

    if table_rows:
        lines.append("\n| 分類 | 検証条件 | 過去度数 | 頭数 | 3着内率 | 単回収率 | 今回の該当馬 |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for tr in table_rows:
            mark = '★' if (tr['category'] == '道悪' and is_wet_race) else ''
            cur_str = ', '.join(tr['current_horses'][:8]) + (' ほか' if len(tr['current_horses']) > 8 else '')
            if not cur_str:
                cur_str = '-'
            lines.append(
                f"| {mark}{tr['category']} | {tr['cond_label']} | `{tr['wdl']}` | {tr['n']}頭 | "
                f"{tr['top3_rate']:.1f}% | {tr['win_roi']:.1f}% | {cur_str} |"
            )

    return {
        'scope_label': scope_label,
        'n_races': n_races,
        'n_runners': int(len(tdf)),
        'base_stats': base_stats,
        'is_wet_race': is_wet_race,
        'race_cond': race_cond,
        'real_proverbs': real_proverbs,
        'urban_legends': urban_legends,
        'table_rows': table_rows,
        'markdown': '\n'.join(lines),
    }


def _is_pu15_hole(r: pd.Series) -> bool:
    """市場の見込み30%未満（欠損時は4番人気以下）かつピックアップ点1.5の穴馬か判定する。"""
    if float(r.get('ピックアップ点') or 0.0) < 1.5 - 1e-9:
        return False
    mkt = r.get('市場の見込み')
    if pd.notna(mkt):
        return float(mkt) < 0.30 - 1e-9
    return int(r.get('人気') or 99) >= 4


def _is_pu_single_class(card: Dict) -> bool:
    """ピックアップ任意単複（複勝中心）の対象クラス（未勝利〜2勝）か判定する。"""
    grade = str(card.get('grade') or '').upper()
    if grade in ('G1', 'G2', 'G3', 'OP', 'L'):
        return False
    from . import parse, shutuba
    prize = shutuba._first_prize(card.get('condition'))
    if prize is not None:
        return parse.classify_race_level(prize)[1] <= 3
    rname = str(card.get('race_name') or '')
    if any(k in rname for k in ('未勝利', '1勝', '2勝')):
        return True
    return not any(k in rname for k in ('3勝', 'オープン', 'OP', 'ステークス', '記念'))


def _split_exclusions(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """完全消し(is_excluded)・展開緩和(pace_relaxed)・生消し(raw_excluded)のbool列を返す。"""
    raw_excluded = df.apply(
        lambda r: (str(r.get('推奨') or '') == '✕')
        or (
            str(r.get('総合判定') or '') in ('⚠️危険人気馬(消し候補)', '✂️消し', '△軽視・割引')
            and float(r.get('消し点') or 0.0) >= 2.5
        ),
        axis=1,
    )
    pace_adv = (
        df['展開有利逃げ先行'].fillna(False).astype(bool)
        if '展開有利逃げ先行' in df.columns
        else pd.Series(False, index=df.index)
    )
    pace_relaxed = raw_excluded & pace_adv
    is_excluded = raw_excluded & (~pace_relaxed)
    return is_excluded, pace_relaxed, raw_excluded


def _select_axis_row(df: pd.DataFrame, is_excluded: pd.Series, raw_excluded: pd.Series) -> Tuple[int, pd.Series]:
    """三連複・妙味度評価で使う軸馬1頭を選ぶ（展開緩和された✕は軸にしない）。"""
    axis_pool = df[~raw_excluded].copy()
    if axis_pool.empty:
        axis_pool = df[~is_excluded].copy()
    if axis_pool.empty:
        axis_pool = df.copy()

    honmei = axis_pool[(axis_pool['推奨'] == '◎') & (axis_pool['凡走点'] < 2.5)]
    if honmei.empty:
        honmei = axis_pool[axis_pool['凡走点'] < 2.5]
    if honmei.empty:
        honmei = axis_pool
    honmei = honmei.sort_values(['補正スコア', '巻き返し点', '人気'], ascending=[False, False, True])
    axis_num = int(honmei.index[0])
    return axis_num, df.loc[axis_num]


def _partner_priority_score(r: pd.Series, is_wet_race: bool) -> float:
    """三連複の相手候補を選ぶための優先スコアを算出する。"""
    score = float(r.get('補正スコア') or 0.0) * 100.0
    rec = str(r.get('推奨') or '')
    if rec == '☆':
        score += 6.0
    elif _is_pu15_hole(r):
        # 2025〜2026年検証で無印/▲△のPU1.5穴は3着内率・回収率とも優秀なため☆と同格級に引き上げる
        score += 5.0
    if bool(r.get('コース適性', False)):
        score += 5.0
    pop = int(r.get('人気') or 99)
    m_free = int(r.get('市場なし順') or 99)
    m_abil = int(r.get('能力順') or 99)
    if 4 <= pop <= 8 and (m_free <= 2 or m_abil <= 2) and bool(r.get('同距離以上G1G2好走', False)):
        score += 4.0
    if is_wet_race and bool(r.get('道悪適性', False)):
        score += 3.0
    tk_rank = int(r.get('展開順位') or 99)
    if tk_rank <= 3 and float(r.get('消し点') or 0.0) < float(r.get('巻き返し点') or 0.0):
        score += 3.0
    if m_free <= 3 or m_abil <= 2:
        score += 1.5
    if bool(r.get('体重戻り', False)):
        score += 1.5
    if float(r.get('消し点') or 0.0) >= 2.0:
        score -= 1.5
    if rec == '✕' and bool(r.get('展開有利逃げ先行', False)):
        # 展開緩和で残した✕は2列目本線ではなく3列目押さえ枠に収める
        score -= 8.0
    return round(score, 2)


def _partner_reason_tags(r: pd.Series, is_wet_race: bool) -> List[str]:
    """相手候補の採用理由を短いタグ一覧にまとめる。"""
    tags: List[str] = []
    rec = str(r.get('推奨') or '')
    if rec == '☆':
        tags.append('☆穴目線')
    elif _is_pu15_hole(r):
        tags.append('📌PU1.5穴')
    if rec == '✕' and bool(r.get('展開有利逃げ先行', False)):
        tags.append('⚠️✕単騎逃げ警戒' if bool(r.get('単騎逃げ', False)) else '⚠️✕展開警戒')
    if bool(r.get('コース適性', False)):
        tags.append('🏟️コース・同距離巧者')
    if bool(r.get('同距離以上G1G2好走', False)):
        tags.append('🏆G1/G2実績')
    if is_wet_race and bool(r.get('道悪適性', False)):
        tags.append('🌧️道悪巧者')
    if int(r.get('展開順位') or 99) <= 3:
        tags.append(f"🎯展開{int(r['展開順位'])}位")
    if int(r.get('市場なし順') or 99) <= 3:
        tags.append(f"📊市場なし{int(r['市場なし順'])}位")
    if int(r.get('能力順') or 99) <= 2:
        tags.append(f"⚡能力{int(r['能力順'])}位")
    if bool(r.get('体重戻り', False)):
        tags.append('✨体重戻り')
    return tags


def assess_race_value(card: Dict, ctx_df: pd.DataFrame) -> Dict:
    """レースの妙味度（S積極狙い / A絞り込み好機 / B標準・少額 / C見送り推奨）を判定する。"""
    is_g1 = str(card.get('grade') or '').upper() == 'G1'
    title = f"[{card.get('start_time') or '--:--'}] {card.get('venue_name', '')}{card.get('race_num', '')}R {card.get('race_name', '')}".strip()
    if ctx_df.empty or not (ctx_df['推奨'].fillna('') != '').any():
        banner = (
            f"### 🎯 レース妙味度サマリ：{title}\n\n"
            "- **判定**：**C：見送り推奨（新馬戦・過去指数なし）**\n"
            "- **推奨方針**：過去走データが揃っていないため見送り推奨（ケン）"
        )
        return {
            'tier': 'C',
            'label': 'C：見送り推奨（新馬戦・過去指数なし）',
            'action': '見送り（ケン）推奨',
            'reasons': ['過去走データが揃わない新馬戦'],
            'is_g1': is_g1,
            'banner_markdown': banner,
        }

    is_excluded, pace_relaxed, raw_excluded = _split_exclusions(ctx_df)
    axis_num, axis_row = _select_axis_row(ctx_df, is_excluded, raw_excluded)
    has_honmei = (str(axis_row.get('推奨') or '') == '◎')

    pace_adv = (
        ctx_df['展開有利逃げ先行'].fillna(False).astype(bool)
        if '展開有利逃げ先行' in ctx_df.columns
        else pd.Series(False, index=ctx_df.index)
    )
    true_batsu = (ctx_df['推奨'].fillna('') == '✕') & (~pace_adv)
    has_true_batsu = bool(true_batsu.any())
    has_hoshi_pu = bool(
        ((ctx_df['推奨'].fillna('') == '☆') & (pd.to_numeric(ctx_df['ピックアップ点'], errors='coerce').fillna(0) >= 1.5 - 1e-9)).any()
    )
    has_pu_hole = bool(ctx_df.apply(_is_pu15_hole, axis=1).any())
    has_anom = bool(ctx_df['単複異常乖離'].fillna(False).any()) if '単複異常乖離' in ctx_df.columns else False

    odds_s = pd.to_numeric(ctx_df['単勝'], errors='coerce')
    fav1_odds = float(odds_s.min()) if odds_s.notna().any() else np.nan

    if has_honmei and (has_true_batsu or has_hoshi_pu):
        tier = 'S'
        label = 'S：積極狙い'
        action = '三連複 7点（1-2-5）または 9点（1-2-6）で勝負'
    elif has_honmei or (pd.notna(fav1_odds) and fav1_odds <= 3.5 and has_true_batsu and has_hoshi_pu):
        tier = 'A'
        label = 'A：絞り込み好機'
        action = '軸信頼・堅め寄り。三連複 6点（1-4流し）〜7点（1-2-5）の超絞り込み向き'
    elif pd.notna(fav1_odds) and fav1_odds <= 4.0 and (has_true_batsu or has_hoshi_pu):
        tier = 'B'
        label = 'B：標準・少額'
        action = '波乱含み。7点（1-2-5）少額向き'
    else:
        tier = 'C'
        label = 'C：見送り推奨'
        action = '見送り（ケン）または超少額推奨'

    reasons: List[str] = []
    ax_odds = f"{axis_row['単勝']}倍" if pd.notna(axis_row.get('単勝')) else '-'
    reasons.append(f"軸：{axis_num}番 {axis_row['馬名']}（推奨 `{axis_row['推奨'] or '-'}` / {ax_odds}）")
    if has_true_batsu:
        b_names = [f"{int(n)}{r['馬名']}({int(r['人気'])}人)" for n, r in ctx_df[true_batsu].iterrows()]
        reasons.append(f"消せる✕あり（{'・'.join(b_names[:3])}）")
    else:
        reasons.append('展開非有利の✕なし')
    if has_hoshi_pu:
        reasons.append('☆×PU1.5あり')
    elif has_pu_hole:
        reasons.append('穴PU1.5あり（☆以外）')
    else:
        reasons.append('穴PU1.5なし')
    if pd.notna(fav1_odds):
        if fav1_odds > 4.0:
            reasons.append(f'1番人気 {fav1_odds:.1f}倍の大混戦')
        elif fav1_odds < 2.0:
            reasons.append(f'1番人気 {fav1_odds:.1f}倍の堅軸戦')
    if pace_relaxed.any():
        reasons.append(f"展開緩和✕ {int(pace_relaxed.sum())}頭（3列目警戒）")
    if has_anom:
        reasons.append('⚠️単複オッズ異常乖離馬あり')
    if is_g1:
        reasons.append('G1特別枠（任意12/15点も併記）')

    banner = '\n'.join([
        f"### 🎯 レース妙味度サマリ：{title}",
        '',
        f"- **妙味度判定**：**{label}** → {action}",
        f"- **判断材料**：{' / '.join(reasons)}",
    ])
    return {
        'tier': tier,
        'label': label,
        'action': action,
        'reasons': reasons,
        'is_g1': is_g1,
        'banner_markdown': banner,
    }


def _build_trio_guide(card: Dict, ctx_df: pd.DataFrame) -> str:
    """目線・展開・適性・馬体重の総合文脈から、三連複10点以内標準＆ピックアップ任意単複ガイドを組み立てる。"""
    from itertools import combinations

    if ctx_df.empty or len(ctx_df) < 3:
        return ''

    race_cond, _ = effective_track_condition(card)
    is_wet_race = race_cond in ('稍重', '重', '不良')

    df = ctx_df.copy()
    is_excluded, pace_relaxed, raw_excluded = _split_exclusions(df)
    clean_df = df[~is_excluded].copy()
    if clean_df.empty:
        clean_df = df.copy()

    # 1. 軸馬選定（展開緩和された✕は軸にはしない）
    axis_num, axis_row = _select_axis_row(df, is_excluded, raw_excluded)

    # 軸の頭固定リスク点検（展開逆風・道悪初・スロー懸念・単複オッズ異常乖離）
    axis_text = ' '.join(str(axis_row.get(k) or '') for k in ('展開印', '消し根拠', '前走コメント', '直前コメント'))
    axis_caution: List[str] = []
    if '展開逆風' in axis_text:
        axis_caution.append('展開逆風あり')
    if is_wet_race and bool(axis_row.get('道悪初', False)):
        axis_caution.append(f'{race_cond}馬場が初体験')
    if 'スロー' in axis_text:
        axis_caution.append('スロー瞬発力勝負懸念')
    if bool(axis_row.get('単複異常乖離', False)):
        axis_caution.append('単複オッズ異常乖離（複勝支持低・過信注意）')

    # 2. 相手候補（軸・完全消し除外を除く上位6頭。展開緩和の✕と無印PU1.5も評価対象）
    opps = clean_df.drop(index=[axis_num], errors='ignore').copy()
    opps['_p_score'] = opps.apply(lambda r: _partner_priority_score(r, is_wet_race), axis=1)
    opps = opps.sort_values(['_p_score', '補正スコア', '人気'], ascending=[False, False, True])
    top_opps = opps.head(6)
    opp_nums = [int(x) for x in top_opps.index]
    col2_nums = opp_nums[:2]
    col2_wide = opp_nums[:3]

    # 要注意の消し候補・危険人気馬（完全消しのみ）
    has_mkt_col = '市場の見込み' in df.columns and df['市場の見込み'].notna().any()
    fav_risk = (df['市場の見込み'].fillna(0) >= 0.25) if has_mkt_col else (df['人気'] <= 5)
    excluded_df = df[is_excluded | ((~pace_relaxed) & fav_risk & (df['消し点'] >= 2.0))].sort_values(
        ['人気', '消し点'], ascending=[True, False]
    )

    val = assess_race_value(card, df)
    lines = ["\n#### 5. 🎯 買い方ガイド（妙味度・三連複10点以内標準＆ピックアップ任意単複）"]
    lines.append(f"- **レース妙味度**：**{val['label']}**（{val['action']}）")
    if val['tier'] == 'C':
        lines.append("  - ⚠️ **見送り（ケン）推奨**：大混戦または妙味要素不足のため、無理に買わず見送り（または超少額）を推奨します。")

    axis_pop = f"{int(axis_row['人気'])}人({axis_row['単勝']}倍)" if pd.notna(axis_row['単勝']) else '-'
    lines.append(
        f"- **軸候補**：**{axis_num}番 {axis_row['馬名']}**（{axis_pop} / 推奨 `{axis_row['推奨'] or '-'}` / "
        f"補正 `{axis_row['補正スコア']*100:.1f}%` / 適性：`{axis_row['適性・道悪診断']}`）"
    )
    if axis_caution:
        lines.append(
            f"  - ⚠️ **買い方注意（{'・'.join(axis_caution)}）**：取りこぼしも想定し、頭固定（馬単・三連単1着固定）より **『三連複1頭軸』中心** が安全です。"
        )

    if pace_relaxed.any():
        rel_items = []
        for rn, rr in df[pace_relaxed].sort_values(['人気', '展開順位']).iterrows():
            rel_tag = '単騎逃げ' if bool(rr.get('単騎逃げ', False)) else f"展開{int(rr['展開順位'])}位・前"
            rel_items.append(f"{rn}{rr['馬名']}({int(rr['人気'])}人/{rel_tag})")
        lines.append(f"- **展開警戒（完全消しから3列目押さえへ緩和）**：{'、'.join(rel_items)}")

    if not excluded_df.empty:
        ex_items = []
        for ex_n, ex_r in excluded_df.iterrows():
            if int(ex_n) == axis_num:
                continue
            reason_s = ex_r['消し根拠'] or ex_r['適性・道悪診断']
            ex_items.append(f"{ex_n}{ex_r['馬名']}({int(ex_r['人気'])}人): {reason_s}")
        if ex_items:
            lines.append("- **消し・割引（買い目から外す優先候補）**：")
            for item in ex_items[:5]:
                lines.append(f"  - {item}")

    lines.append(f"- **相手上位{len(opp_nums)}頭（適性・無バイアス順位・展開・PU1.5統合スコア順）**：")
    for rank_i, onum in enumerate(opp_nums, 1):
        orow = top_opps.loc[onum]
        role = '2列目本線' if rank_i <= 2 else ('3列目標準' if rank_i <= 5 else '3列目穴広げ')
        opop = f"{int(orow['人気'])}人({orow['単勝']}倍)" if pd.notna(orow['単勝']) else '-'
        tags = ' / '.join(_partner_reason_tags(orow, is_wet_race)) or orow['総合判定']
        lines.append(
            f"  - [{role}] **{onum}番 {orow['馬名']}**（{opop} / {tags} / 優先点 `{orow['_p_score']:.1f}`）"
        )

    # 買い目組立て：G1以外は10点以内（7点・9点・6点）を標準、G1のみ12点・15点も併記
    opp5 = opp_nums[:5]
    opp4 = opp_nums[:4]
    if len(col2_nums) >= 2 and len(opp5) >= 3:
        f7 = {tuple(sorted((axis_num, a, b))) for a in col2_nums for b in opp5 if a != b}
        c2_s = '-'.join(str(x) for x in col2_nums)
        o5_s = '-'.join(str(x) for x in opp5)
        lines.append(
            f"- **買い目① 三連複 フォーメーション（{len(f7)}点・標準/最多回収型）**：`{axis_num} − {c2_s} − {o5_s}`"
        )
    if len(col2_nums) >= 2 and len(opp_nums) >= 6:
        f9 = {tuple(sorted((axis_num, a, b))) for a in col2_nums for b in opp_nums if a != b}
        c2_s = '-'.join(str(x) for x in col2_nums)
        opp_s = '-'.join(str(x) for x in opp_nums)
        lines.append(
            f"- **買い目② 三連複 フォーメーション（{len(f9)}点・穴広げ/Sランク向き）**：`{axis_num} − {c2_s} − {opp_s}`"
        )
    if len(opp4) >= 2:
        t6 = [tuple(sorted((axis_num, a, b))) for a, b in combinations(opp4, 2)]
        o4_s = '-'.join(str(x) for x in opp4)
        lines.append(
            f"- **買い目③ 三連複 1頭軸流し（{len(t6)}点・Aランク超絞り込み向き）**：`{axis_num} − {o4_s}`"
        )
    if val['is_g1'] and len(opp_nums) >= 3:
        opp_s = '-'.join(str(x) for x in opp_nums)
        if len(col2_wide) >= 2:
            f12 = {tuple(sorted((axis_num, a, b))) for a in col2_wide for b in opp_nums if a != b}
            c2w_s = '-'.join(str(x) for x in col2_wide)
            lines.append(
                f"- **G1任意広げ① 三連複 フォーメーション（{len(f12)}点）**：`{axis_num} − {c2w_s} − {opp_s}`"
            )
        t15 = [tuple(sorted((axis_num, a, b))) for a, b in combinations(opp_nums, 2)]
        lines.append(
            f"- **G1任意広げ② 三連複 1頭軸流し（{len(t15)}点）**：`{axis_num} − {opp_s}`"
        )
    if col2_nums:
        lines.append(
            f"- **押さえ（任意）**：ワイド `{axis_num} − {' / '.join(str(x) for x in col2_nums)}`（{len(col2_nums)}点）"
        )

    # ピックアップ任意単複（複勝中心）ガイド：PU1.5全体から未勝利〜2勝・単勝30倍未満・市場15〜30%を抽出
    pu_holes = df[df.apply(_is_pu15_hole, axis=1)].copy()
    if not pu_holes.empty:
        in_class = _is_pu_single_class(card)
        single_cands = []
        non_single_cands = []
        for pnum, pr in pu_holes.sort_values(['市場の見込み', '単勝'], ascending=[False, True]).iterrows():
            p_odds = float(pr['単勝']) if pd.notna(pr.get('単勝')) else np.nan
            p_mkt = float(pr['市場の見込み']) if pd.notna(pr.get('市場の見込み')) else np.nan
            is_anom = bool(pr.get('単複異常乖離', False))
            in_mkt_band = (0.15 - 1e-9 <= p_mkt < 0.30 - 1e-9) if pd.notna(p_mkt) else (pd.notna(p_odds) and 6.0 <= p_odds < 30.0)
            if in_class and pd.notna(p_odds) and p_odds < 30.0 and in_mkt_band and not is_anom:
                single_cands.append((int(pnum), pr))
            else:
                non_single_cands.append((int(pnum), pr))

        if single_cands:
            c_strs = []
            for pnum, pr in single_cands:
                mkt_s = f"市場{pr['市場の見込み']*100:.0f}%" if pd.notna(pr.get('市場の見込み')) else ''
                rec_s = pr['推奨'] or '無印'
                c_strs.append(f"**{pnum}番 {pr['馬名']}**（{int(pr['人気'])}人/{pr['単勝']}倍/{rec_s}/{mkt_s}/凡走{pr['凡走点']:.1f}）")
            lines.append(
                f"- **🎯 ピックアップ穴・任意単複（複勝中心）候補（未勝利〜2勝・単勝30倍未満・市場15〜30%）**：{'、'.join(c_strs)}"
            )
            lines.append(
                "  - ※5,138R検証で同人気基準比+15〜20ptの優位ゾーン（長期複勝目安85〜90%）。ベタ買い100%超保証ではないため少額・複勝中心の任意枠。"
            )
        if non_single_cands:
            ns_strs = [f"{pnum}{pr['馬名']}({int(pr['人気'])}人/{pr['単勝']}倍)" for pnum, pr in non_single_cands[:4]]
            lines.append(
                f"- **（参考）単複対象外のPU1.5穴**：{'、'.join(ns_strs)}（単勝30倍以上/市場15%未満/3勝・OP・重賞は三連複3列目ヒモ専任推奨）"
            )

    return '\n'.join(lines)


_build_trio_15_guide = _build_trio_guide


# ---------------------------------------------------------------------------
# 5. Markdown レポート出力（多角的な判断材料の表示）
# ---------------------------------------------------------------------------

def to_markdown(card: Dict, ctx_df: Optional[pd.DataFrame] = None,
                t_views: Optional[pd.DataFrame] = None,
                t_tenkai: Optional[pd.DataFrame] = None) -> str:
    """巻き返し特注馬・展開浮上穴馬・明確な消し馬・格言検証・三連複15点ガイドをMarkdownにする。"""
    if ctx_df is None:
        ctx_df = analyze_race_context(card, t_views=t_views, t_tenkai=t_tenkai)

    title = f"{card.get('venue_name', '')}{card.get('race_num', '')}R {card.get('race_name', '')}".strip()
    lines = [f"### 🔍 出走馬の個性・文脈・前走コメント総合診断：{title}"]

    # 0. 過去同一レース・同条件の格言 vs 都市伝説
    proverbs = evaluate_race_proverbs(card, ctx_df=ctx_df)
    if proverbs.get('markdown'):
        lines.append(proverbs['markdown'])

    # 1. 🔥 前走敗退からの巻き返し特注馬
    reb = ctx_df[(ctx_df['前走着順'].fillna(99) >= 4) & (ctx_df['巻き返し点'] >= 2.0) & (ctx_df['消し点'] < ctx_df['巻き返し点'])].sort_values(
        ['巻き返し点', '補正スコア'], ascending=[False, False]
    )
    lines.append("\n#### 1. 🔥 前走敗退からの『巻き返し特注馬』（前走の敗因が明確＆今回好転）")
    if reb.empty:
        lines.append("- 該当なし")
    else:
        for num, r in reb.iterrows():
            pop_s = f"{int(r['人気'])}人気({r['単勝']}倍)" if pd.notna(r['単勝']) else ''
            apt_s = f" / {r['適性・道悪診断']}" if r.get('適性・道悪診断') else ''
            lines.append(f"- **{num}番 {r['馬名']}**（{r['騎手']} / {pop_s} / 前走{int(r['前走着順'])}着 → **巻き返し点 `{r['巻き返し点']}`** / {r['馬体重診断']}{apt_s}）")
            lines.append(f"  - **好転・巻き返し根拠**：{r['巻き返し根拠']}")
            lines.append(f"  - **前走の走り**：{r['前走要約']}")
            if r['前走コメント']:
                lines.append(f"  - **前走コメント**：「{r['前走コメント']}」")
            if r['前々走コメント']:
                lines.append(f"  - **前々走コメント**：「{r['前々走コメント']}」")
            if r['直前コメント']:
                lines.append(f"  - **直前コメント**：「{r['直前コメント']}」")

    # 2. 🎯 展開・能力からの浮上穴馬（展開上位またはピックアップで消し要素がない馬）
    has_mkt_col = '市場の見込み' in ctx_df.columns and ctx_df['市場の見込み'].notna().any()
    hole_mask = (ctx_df['市場の見込み'].fillna(1.0) < 0.30) if has_mkt_col else (ctx_df['人気'] >= 4)
    value_horses = ctx_df[
        (ctx_df['総合判定'].isin(['💡展開・能力穴', '🔥巻き返し特注'])) &
        hole_mask
    ].sort_values(['展開順位', '巻き返し点', '補正スコア'], ascending=[True, False, False])
    lines.append("\n#### 2. 🎯 展開・能力から浮上する注目穴馬（市場の見込み30%未満）")
    if value_horses.empty:
        lines.append("- 該当なし")
    else:
        for num, r in value_horses.iterrows():
            pop_s = f"{int(r['人気'])}人気({r['単勝']}倍)" if pd.notna(r['単勝']) else ''
            tk_s = f"展開予想{int(r['展開順位'])}位({r['展開印']})" if r['展開順位'] < 90 else ''
            apt_s = f" / {r['適性・道悪診断']}" if r.get('適性・道悪診断') else ''
            lines.append(
                f"- **{num}番 {r['馬名']}**（{r['騎手']} / {pop_s} / {r['総合判定']} / {tk_s} / 補正スコア `{r['補正スコア']*100:.1f}%`{apt_s}）"
            )
            if r['巻き返し根拠']:
                lines.append(f"  - **狙い目**：{r['巻き返し根拠']}")
            if r['前走コメント']:
                lines.append(f"  - **前走コメント**：「{r['前走コメント']}」")

    # 3. ✂️ 明確な消し要素・危険な人気馬リスト
    cuts = ctx_df[ctx_df['総合判定'].isin(['⚠️危険人気馬(消し候補)', '✂️消し'])].sort_values(
        ['人気', '消し点'], ascending=[True, False]
    )
    lines.append("\n#### 3. ✂️ 明確な消し要素・危険サイン該当馬（フロック・距離限界・大幅馬体減・底割れ）")
    if cuts.empty:
        lines.append("- 該当なし")
    else:
        for num, r in cuts.iterrows():
            pop_s = f"{int(r['人気'])}人気({r['単勝']}倍)" if pd.notna(r['単勝']) else ''
            apt_s = f" / {r['適性・道悪診断']}" if r.get('適性・道悪診断') else ''
            lines.append(f"- **{num}番 {r['馬名']}**（{r['騎手']} / {pop_s} / **{r['総合判定']}** [消し点 `{r['消し点']}`] / {r['馬体重診断']}{apt_s}）")
            lines.append(f"  - **消し・危険根拠**：{r['消し根拠']}")
            lines.append(f"  - **前走の走り**：{r['前走要約']}")
            if r['前走コメント']:
                lines.append(f"  - **前走コメント**：「{r['前走コメント']}」")

    # 4. 📋 全出走馬の判断材料サマリ表
    lines.append("\n#### 4. 📋 全出走馬の判断材料一覧（馬体重・適性・展開・巻き返し／消しスコア・前走／前々走）")
    lines.append("| 馬番 | 馬名(騎手) | 人気(単勝) | 総合判定 | 巻返点 | 消し点 | 展開順 | 適性・道悪 | 馬体重診断 | 前走・前々走の文脈と主な根拠 |")
    lines.append("|---:|---|---:|---|---:|---:|---:|---|---|---|")
    for num, r in ctx_df.iterrows():
        pop_s = f"{int(r['人気'])}人({r['単勝']})" if pd.notna(r['単勝']) else '-'
        tk_s = f"{int(r['展開順位'])}位" + (f"({r['展開印']})" if r['展開印'] else '') if r['展開順位'] < 90 else '-'
        apt_s = str(r.get('適性・道悪診断') or '-')
        reason_parts = []
        if r['巻き返し根拠']:
            reason_parts.append(r['巻き返し根拠'])
        if r['消し根拠']:
            reason_parts.append(r['消し根拠'])
        if not reason_parts:
            reason_parts.append(r['前走要約'])
        lines.append(
            f"| {num} | **{r['馬名']}**({r['騎手']}) | {pop_s} | **{r['総合判定']}** | "
            f"{r['巻き返し点']:.1f} | {r['消し点']:.1f} | {tk_s} | {apt_s} | {r['馬体重診断']} | {' / '.join(reason_parts)} |"
        )

    # 5. 🎯 買い方ガイド（妙味度・三連複10点以内標準＆ピックアップ任意単複）
    guide = _build_trio_guide(card, ctx_df)
    if guide:
        lines.append(guide)

    return '\n'.join(lines)
