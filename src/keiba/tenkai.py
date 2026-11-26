"""展開予想（道中のペース → 最終コーナーの配置 → そこからの伸び脚 → ゴール時の着差）。

## 基本の恒等式

どのレース・どの馬でも、走破タイムは次の2つに厳密に分かれる。

    走破タイム = 残り600m（最終コーナー付近）の通過時計 + 上がり3F（残り600mの時計）

したがって、最終コーナー（残り600m）での先頭馬の通過時計を基準にすると、

    ゴール時の対4角先頭秒数 = 4角での先頭からの遅れ（Δt_4角） + 上がり3F（L_3F）

これが最も小さい馬が1着になり、馬どうしの差がそのままゴール時の着差（秒・馬身）になる
（1馬身 ≒ 0.16秒）。

## 3段階の予測（2022〜2024年の全レースで係数を推定）

1. **道中のペース（pace_z・ハイ/ミドル/スロー・前半3F）**
   - 出走馬の過去のハナ主張率（1角1番手率）と先行馬（4角先頭から0.35秒以内）の頭数から、
     今回のレースの `pace_z`（正＝スロー、負＝ハイ）と前半3Fタイムを予測する。

2. **最終コーナー（残り600m）の配置（Δt_4角・馬身差・隊列図）**
   - 各馬の過去の `gap_600 = (走破タイム − 上がり3F) − レース内最小値`（直近3走平均と前走）に、
     距離変化（延長は前目、短縮は後ろ目：-0.035秒/200m）と枠順を加味し、レース内の先頭を
     0.00秒として各馬の「4角での先頭からの秒差（馬身差）」と予想隊列図を作る。

3. **そこからの伸び脚（予想上がり3F）と馬場バイアス補正（front_bias）**
   - コース基準の上がり3Fから、各馬の距離変換済み上がり指数（`上がり指数・近3走`）と
     地力（`指数・近3走`・`能力`）を引き、さらに **「ペース×位置取りの負荷」** を加える。
   - 2022〜2024年の実績では、`pace_z` が +1.0（スロー）になるとき、上がり3Fは
     前（-0.85秒）・中（-0.60秒）・後ろ（-0.49秒）だけ速くなり、スローでは前が後ろより
     1σあたり **0.36秒（約2.3馬身）** 上がりの面でも有利になる（ハイでは逆に後ろが0.36秒有利）。
   - さらに開幕週の前残り馬場や外差し馬場を人が調整できるよう、`front_bias`（秒、正なら前残り、
     負なら差し有利）を4角位置に応じて加減できる。
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

SEC_PER_LENGTH = 0.16
"""1馬身あたりの秒数（約0.16秒）。"""

PACE_SLOPES = {'前': -0.85, '中': -0.60, '後ろ': -0.49}
"""pace_z（正＝スロー、負＝ハイ）1.0 あたりの上がり3F秒数の変化（2022〜2024年推定）。"""

REL_PACE_SLOPES = {'前': -0.25, '中': 0.00, '後ろ': +0.11}
"""中団を基準にした、pace_z 1.0 あたりの位置取り別の上がり3F損得（秒）。
スロー（pace_z > 0）なら前が -0.25秒速く（有利）、後ろが +0.11秒遅く（不利）なる。"""

DIST_GAP_SLOPE = -0.035
"""距離が200m延びるごとの4角秒差の変化（延びるほど前目＝秒差が縮まる）。"""

GATE_GAP_SLOPE = 0.08
"""内枠（0.0）と大外枠（1.0）の4角秒差の差（外枠ほどコースロス等でわずかに後ろ）。"""

_TENKAI_CACHE: Dict[str, object] = {}


def build_tenkai_history(races: pd.DataFrame, results: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """2023年以降の走歴から 600m地点秒差・コーナー順位・コース基準タイムを作る。"""
    from . import pace

    races_sub = races[races['year'] >= 2023].copy()
    rids = set(races_sub['race_id'].astype(str))
    res_sub = results[results['race_id'].astype(str).isin(rids)].copy()
    rp = pace.add_race_pace(races_sub)
    r_cols = ['race_id', 'pace_first3f', 'pace_last3f', 'pace_z', 'pace']
    df = res_sub.merge(rp[[c for c in r_cols if c in rp.columns]], on='race_id', how='left')
    df['race_date'] = pd.to_datetime(df['race_date'])
    df['horse_id'] = df['horse_id'].astype(str)
    df['race_id'] = df['race_id'].astype(str)

    t_sec = pd.to_numeric(df['time_seconds'], errors='coerce')
    l3_sec = pd.to_numeric(df['last_3f'], errors='coerce')
    t_pre = t_sec - l3_sec
    df['gap_600'] = (t_pre - t_pre.groupby(df['race_id']).transform('min')).clip(lower=0.0, upper=4.0)
    n = df.groupby('race_id')['horse_number'].transform('size')
    df['c1_pos'] = pd.to_numeric(df['first_corner'], errors='coerce')
    df['c4_pos'] = pd.to_numeric(df['last_corner'], errors='coerce')
    df['c1_ratio'] = df['c1_pos'] / n
    df['c4_ratio'] = df['c4_pos'] / n
    df['is_c1_lead'] = (df['c1_pos'] == 1).astype(float).where(df['c1_pos'].notna())
    df['is_c4_lead'] = (df['c4_pos'] == 1).astype(float).where(df['c4_pos'].notna())
    df['l3_sec'] = l3_sec

    runs = df[['horse_id', 'race_id', 'race_date', 'surface', 'distance',
               'gap_600', 'c1_pos', 'c4_pos', 'c1_ratio', 'c4_ratio',
               'is_c1_lead', 'is_c4_lead', 'l3_sec', 'passing_order']].sort_values(['horse_id', 'race_date', 'race_id'])

    # コース（競馬場×芝ダ×距離）ごとの前半3F・上がり3Fの中央値
    rp_clean = rp.dropna(subset=['pace_first3f', 'pace_last3f']).copy()
    rp_clean['f3'] = pd.to_numeric(rp_clean['pace_first3f'], errors='coerce')
    rp_clean['l3'] = pd.to_numeric(rp_clean['pace_last3f'], errors='coerce')
    course_base = rp_clean.groupby(['surface', 'distance'])[['f3', 'l3']].median().reset_index()

    return {'runs': runs, 'course_base': course_base}


def _tenkai_history() -> Dict[str, pd.DataFrame]:
    """過去走ごとの 600m地点秒差（gap_600）・コーナー順位・コース基準タイムを控える。"""
    if 'data' in _TENKAI_CACHE:
        return _TENKAI_CACHE['data']
    from . import cache
    h = cache.shared_history()
    out = {'runs': h['tenkai_runs'], 'course_base': h['course_base']}
    _TENKAI_CACHE['data'] = out
    return out


def _formation_string(df: pd.DataFrame) -> str:
    """予想4角秒差から、JRA風の隊列文字列（例: (*3,11) 6,15 - 4,2,10 = 12）を作る。"""
    s = df.sort_values(['4角秒差', '馬番'])
    groups = []
    cur = []
    prev_gap = None
    for num, row in s.iterrows():
        g = float(row['4角秒差'])
        if prev_gap is None:
            cur = [str(num)]
        elif g - prev_gap <= 0.12:  # 約0.7馬身以内は並走グループ
            cur.append(str(num))
        else:
            groups.append((prev_gap, cur))
            cur = [str(num)]
        prev_gap = g
    if cur:
        groups.append((prev_gap, cur))

    parts = []
    for i, (gap, nums) in enumerate(groups):
        if i == 0:
            head = f"(*{','.join(nums)})" if len(nums) > 1 else f"*{nums[0]}"
            parts.append(head)
        else:
            prev_g = groups[i - 1][0]
            diff = gap - prev_g
            sep = ' = ' if diff >= 0.75 else (' - ' if diff >= 0.32 else ' ')
            grp = f"({','.join(nums)})" if len(nums) > 1 else nums[0]
            parts.append(sep + grp)
    return ''.join(parts)


def simulate_race(card: Dict, as_of=None, front_bias: float = 0.0,
                  pace_override: Optional[str] = None,
                  t_views: Optional[pd.DataFrame] = None) -> Dict:
    """1レースの展開（道中ペース・4角配置・上がり3F・ゴール着差）をシミュレーションする。

    Args:
        card: shutuba.fetch_race_card の辞書。
        as_of: 判定日（省略時は card['date']）。その日より前のデータだけを使う。
        front_bias: 馬場の前残りバイアス（秒）。
            +0.3 なら4角先頭の馬が最後方に対して +0.3秒（約2馬身）恵まれる（開幕週の前残り等）。
            -0.3 なら外差し馬場で後ろが +0.3秒恵まれる。
        pace_override: 'ハイ' / 'ミドル' / 'スロー' を手動指定したいときに渡す。
        t_views: 計算済みの views.race_views(card) があれば渡せる。
    """
    from . import shutuba, views
    as_of = pd.Timestamp(as_of or card.get('date') or pd.Timestamp.today().date())
    surf = shutuba.SURFACE_TO_WAREHOUSE.get(card.get('surface'), card.get('surface'))
    dist = float(card.get('distance') or 1600)

    if t_views is None:
        t_views = views.race_views(card, as_of=as_of)
    if t_views.empty:
        return {'table': pd.DataFrame(), 'pace_label': 'ミドル', 'pace_z': 0.0}

    hid_map = {h['horse_number']: str(h.get('horse_id')) for h in card.get('horses', [])}
    gate_map = {h['horse_number']: h.get('gate_number') or h['horse_number'] for h in card.get('horses', [])}

    th = _tenkai_history()
    runs = th['runs']
    past = runs[(runs['horse_id'].isin(set(hid_map.values()))) & (runs['race_date'] < as_of)]
    # 同じ芝ダの走歴があれば優先し、無ければ全走歴を使う
    past_same = past[past['surface'] == surf] if surf in ('芝', 'ダート') else past

    n_horses = len(t_views)

    rows = []
    for num, r in t_views.iterrows():
        hid = hid_map.get(num, '')
        h_all = past[past['horse_id'] == hid]
        h_sub = past_same[past_same['horse_id'] == hid]
        if h_sub.empty:
            h_sub = h_all

        tail3 = h_sub.tail(3)
        last1 = h_all.tail(1)
        g_r3 = tail3['gap_600'].mean() if not tail3.empty else np.nan
        g_p1 = last1['gap_600'].iloc[0] if not last1.empty else np.nan
        c4_r3 = tail3['c4_ratio'].mean() if not tail3.empty else np.nan
        lead_r3 = tail3['is_c1_lead'].mean() if not tail3.empty else 0.0
        prev_dist = float(last1['distance'].iloc[0]) if not last1.empty and pd.notna(last1['distance'].iloc[0]) else dist
        p1_pass = str(last1['passing_order'].iloc[0]) if not last1.empty and pd.notna(last1['passing_order'].iloc[0]) else '—'

        # 過去の4角秒差（直近3走70%＋前走30%）
        if pd.notna(g_r3) and pd.notna(g_p1):
            raw_gap = 0.70 * g_r3 + 0.30 * g_p1
        elif pd.notna(g_r3):
            raw_gap = g_r3
        else:
            raw_gap = 0.75  # 初出走等の初期値（中団）

        dist_Units = (dist - prev_dist) / 200.0
        gate_r = (gate_map.get(num, num) - 1) / max(n_horses - 1, 1)
        pred_gap = raw_gap + DIST_GAP_SLOPE * dist_Units + GATE_GAP_SLOPE * (gate_r - 0.5)
        # ハナ主張率が高い馬は先頭を取りやすい
        if lead_r3 >= 0.33:
            pred_gap -= 0.12 * lead_r3

        rows.append({
            '馬番': num,
            '馬名': r['馬名'],
            '人気': r['人気'],
            '単勝': r['単勝'],
            '脚質': r.get('脚質') or '',
            '推奨': r.get('推奨') or '',
            '前走通過': p1_pass,
            'ハナ率': float(lead_r3 or 0.0),
            '_raw_gap': pred_gap,
            '_c4_r3': c4_r3,
            '指数・近3走': r.get('指数・近3走', np.nan),
            '上がり指数・近3走': r.get('上がり指数・近3走', np.nan),
            '能力': r.get('能力', np.nan),
            '補正スコア': r.get('補正スコア', np.nan),
        })

    df = pd.DataFrame(rows).set_index('馬番')
    # レース内の先頭馬を 0.00秒 に揃える
    df['4角秒差'] = (df['_raw_gap'] - df['_raw_gap'].min()).round(2)
    df['4角馬身差'] = (df['4角秒差'] / SEC_PER_LENGTH).round(1)
    df['4角予想順'] = df['4角秒差'].rank(method='min').astype(int)

    # 1. 道中ペースの予測
    # ハナ主張馬（ハナ率>=33%）の数と、4角秒差0.35秒（約2馬身）以内の先行馬の数から予測
    n_leaders = int((df['ハナ率'] >= 0.33).sum())
    n_stalkers = int((df['4角秒差'] <= 0.35).sum())
    # 標準的な先行馬比率（頭数の25%）との差から pace_z（正＝スロー、負＝ハイ）を算出
    expected_front = max(n_horses * 0.25, 2.0)
    pace_z = float(np.clip((expected_front - (n_stalkers + 0.7 * max(n_leaders - 1, 0))) * 0.35, -1.5, 1.5))
    if pace_override in ('ハイ', 'ミドル', 'スロー'):
        pace_label = pace_override
        pace_z = -0.8 if pace_override == 'ハイ' else (0.8 if pace_override == 'スロー' else 0.0)
    else:
        pace_label = 'ハイ' if pace_z < -0.40 else ('スロー' if pace_z > 0.40 else 'ミドル')

    # コース基準の前半3F・上がり3F
    cb = th['course_base']
    cb_sub = cb[(cb['surface'] == surf) & (cb['distance'] == dist)]
    base_f3 = float(cb_sub['f3'].iloc[0]) if not cb_sub.empty else (34.8 if surf == '芝' else 35.5)
    base_l3 = float(cb_sub['l3'].iloc[0]) if not cb_sub.empty else (35.0 if surf == '芝' else 37.2)
    pred_first3f = round(base_f3 + 0.45 * pace_z, 1)

    # 2. 4角位置の区分（前 / 中 / 後ろ）
    pos_grp = np.select([df['4角秒差'] <= 0.35, df['4角秒差'] >= 0.85], ['前', '後ろ'], '中')
    df['4角位置'] = pos_grp

    # 3. そこからの伸び脚（予想上がり3F秒数）
    # 基準上がり3F − 上がり指数(近3走) − 0.30×地力(能力・近3走指数) + ペース負荷 − 馬場バイアス
    l3fig = df['上がり指数・近3走'].fillna(df['上がり指数・近3走'].median())
    if l3fig.isna().all():
        l3fig = pd.Series(0.0, index=df.index)
    ab = df['能力'].fillna(df['能力'].median())
    if ab.isna().all():
        ab = pd.Series(0.0, index=df.index)
    ab_centered = ab - ab.mean()
    fig_r3 = df['指数・近3走'].fillna(df['指数・近3走'].median())
    if fig_r3.isna().all():
        fig_r3 = pd.Series(0.0, index=df.index)
    fig_centered = fig_r3 - fig_r3.mean()
    power_centered = 0.6 * ab_centered + 0.4 * fig_centered

    # 4角秒差 0.0秒(先頭)=-0.25、0.50秒(中団)=0.00、1.10秒以上(後方)=+0.18 を連続補間
    # （0.35秒境界での階段ジャンプをなくす）
    slopes = np.interp(df['4角秒差'].to_numpy(float), [0.0, 0.50, 1.10], [-0.25, 0.0, 0.18])
    pace_effect = pd.Series(slopes * pace_z, index=df.index)
    # 馬場バイアス補正（front_bias > 0 なら4角先頭ほど上がりが実質速くなる＝止まらない）
    max_gap = max(float(df['4角秒差'].max()), 0.5)
    front_weight = 1.0 - (df['4角秒差'] / max_gap).clip(0, 1)
    bias_adj = -front_bias * front_weight

    # 4角で前に行きすぎた馬の自然な脚色減衰と、後ろで脚を溜めた馬の末脚ボーナス
    # （l3f_figure は位置取り中立なので、実際の4角位置に応じた基準上がり差を戻す）
    pos_natural = -0.35 * (df['4角秒差'] - df['4角秒差'].mean())

    pred_l3f = (base_l3 - 0.55 * l3fig - 0.30 * power_centered
                + pos_natural + pace_effect + bias_adj + 0.35 * (-pace_z))
    df['予想上がり3F'] = pred_l3f.round(2)
    df['上がり順位'] = df['予想上がり3F'].rank(method='min').astype(int)

    # 4. ゴール時の予想時計差（4角秒差 + 予想上がり3F）
    goal_raw = df['4角秒差'] + df['予想上がり3F']
    df['ゴール差(秒)'] = (goal_raw - goal_raw.min()).round(2)
    df['ゴール馬身差'] = (df['ゴール差(秒)'] / SEC_PER_LENGTH).round(1)
    df['展開順位'] = df['ゴール差(秒)'].rank(method='min').astype(int)

    # 展開の恩恵・向きの判定
    benefit = -(pace_effect + bias_adj)  # 正なら展開・馬場が味方
    is_solo_leader = (n_leaders == 1) & (df['ハナ率'] >= 0.33)
    raw_mark = np.select(
        [(df['4角位置'] == '前') & (benefit >= 0.08),
         (df['4角位置'] != '前') & (df['上がり順位'] <= 3) & (df['展開順位'] <= 5),
         benefit <= -0.10],
        ['前残り恵まれ', '鋭伸・差し届く', '展開逆風'],
        ''
    )
    df['展開印'] = np.where(
        is_solo_leader,
        np.where(raw_mark == '前残り恵まれ', '単騎逃げ・前残り', '単騎逃げ'),
        raw_mark,
    )
    df['単騎逃げ'] = is_solo_leader
    df['展開有利逃げ先行'] = (
        is_solo_leader
        | ((df['展開順位'] <= 2) & (df['4角位置'] == '前'))
        | (raw_mark == '前残り恵まれ')
    )

    formation = _formation_string(df)
    return {
        'table': df.drop(columns=['_raw_gap', '_c4_r3']),
        'pace_label': pace_label,
        'pace_z': round(pace_z, 2),
        'pred_first3f': pred_first3f,
        'base_last3f': round(base_l3, 1),
        'n_leaders': n_leaders,
        'n_stalkers': n_stalkers,
        'front_bias': front_bias,
        'formation': formation,
    }


def to_markdown(card: Dict, sim: Dict) -> str:
    """展開予想の結果を人が読みやすい Markdown に整形する。"""
    df = sim['table']
    if df.empty:
        return '（展開予想の対象データがありません）'
    title = (f"### 展開予想：{card.get('venue_name', '')}{card.get('race_num', '')}R "
             f"{card.get('race_name') or ''}（{card.get('surface') or ''}{card.get('distance') or ''}m・{len(df)}頭）")
    bias_str = (f" / 馬場補正: 前残り{sim['front_bias']:+.2f}秒"
                if abs(sim.get('front_bias', 0)) > 1e-9 else " / 馬場補正: なし(0.00秒)")
    L = [
        title,
        '',
        f"- **予想ペース**：**{sim['pace_label']}**（ペース指数 `{sim['pace_z']:+.2f}` / "
        f"予想前半3F `{sim['pred_first3f']:.1f}秒` / ハナ候補 `{sim['n_leaders']}頭`・先行勢 `{sim['n_stalkers']}頭`{bias_str}）",
        f"- **最終コーナー（残り600m）予想隊列**：`(進行方向 ←)  {sim['formation']}`",
        '',
        '#### 1. 最終コーナー（残り600m）の配置マップ（先頭からの秒差・馬身差）',
        '',
        '| 4角帯 | 先頭からの差 | 馬番・馬名（人気・前走通過） |',
        '|---|---|---|',
    ]
    bands = [
        ('逃・先頭 (0.0〜0.2秒)', (0.0, 0.21)),
        ('好位・先行 (0.2〜0.5秒)', (0.21, 0.51)),
        ('中団前目 (0.5〜0.9秒)', (0.51, 0.91)),
        ('中団後ろ (0.9〜1.3秒)', (0.91, 1.31)),
        ('後方・追込 (1.3秒〜)', (1.31, 99.0)),
    ]
    for b_name, (lo, hi) in bands:
        sub = df[(df['4角秒差'] >= lo) & (df['4角秒差'] < hi)].sort_values(['4角秒差', '馬番'])
        if sub.empty:
            L.append(f'| {b_name} | — | （なし） |')
        else:
            gap_str = f"+{sub['4角秒差'].min():.2f}〜+{sub['4角秒差'].max():.2f}秒（{sub['4角馬身差'].min():.1f}〜{sub['4角馬身差'].max():.1f}馬身）"
            h_str = '、'.join(
                f"**{n} {r['馬名']}**（{int(r['人気'])}人気・+{r['4角秒差']:.2f}秒/前走`{r['前走通過']}`）"
                for n, r in sub.iterrows()
            )
            L.append(f'| {b_name} | {gap_str} | {h_str} |')

    L += [
        '',
        '#### 2. 4角位置 ＋ そこからの伸び脚（予想上がり3F）＝ ゴール予想着差（展開順位順）',
        '',
        '| 展開順 | 馬番 | 馬名 | 人気 | 単勝 | 推奨 | 4角位置(秒差/馬身) | 予想上がり3F(順) | ゴール差(馬身) | 展開印 | 補正スコア |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for n, r in df.sort_values(['ゴール差(秒)', '予想上がり3F']).iterrows():
        c4_str = f"{r['4角位置']} +{r['4角秒差']:.2f}秒 ({r['4角馬身差']:.1f}馬身)"
        l3_str = f"{r['予想上がり3F']:.2f}秒 ({int(r['上がり順位'])}位)"
        g_str = '先頭 (1着予想)' if r['ゴール差(秒)'] == 0 else f"+{r['ゴール差(秒)']:.2f}秒 ({r['ゴール馬身差']:.1f}馬身)"
        sc_str = f"{r['補正スコア'] * 100:.1f}%" if pd.notna(r['補正スコア']) else '—'
        L.append(
            f"| **{int(r['展開順位'])}** | {n} | {r['馬名']} | {int(r['人気'])} | {r['単勝']} | "
            f"{r['推奨']} | {c4_str} | {l3_str} | **{g_str}** | {r['展開印']} | {sc_str} |"
        )
    return '\n'.join(L)
