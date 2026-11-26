"""いろいろな目線で、出走馬の上位1〜3番手を並べる。

最後に馬を選んで組み合わせるのは人。そのための材料として、物差しの違う評価を
横に並べる。どれか1つで決めるより、人気の外にいる馬が見えやすい。

    目線                 何を見ているか
    市場あり             買い目用モデルの3着内確率（オッズ込みの総合評価）
    市場なし             オッズを使わないモデルの3着内確率（能力だけの評価。レース内の合計を3に揃える）
    指数・近3走          馬場・ペースを補正したタイムの直近3走平均（figure）。指数はどれも、同じ
                         芝・ダートの過去走を今回の距離に変換してから出す（_figure_summary）
    指数・最高           同じく過去最高値（能力の天井）
    市場の見込み         単勝・複勝オッズとレースの形から見た、市場の3着内見込み
    前走パフォーマンス   前走のレースレベル − 勝ち馬との差（race_level）
    能力                 過去2年の対戦をつないだ地力（race_level）
    対戦比較             直接・間接の対戦から見た、他の馬に先着する確率の平均（h2h）

人気4番以下なのに、どれかの目線で3番手以内に入った馬を「人気の割に評価が高い」とする。

上がり指数（上がり3Fを補正したものの直近3走平均）は目線から外した。市場の見込みに足しても
上積みが小さく、指数の目線と一緒に入れると上積みが無くなる（2026-10-07、2026年で検証）。
値は凡走フラグ（上がり指数がメンバー内で下位）の判定にだけ使う。

全履歴を使う計算（指数・レースレベル・対戦比較）は重いので、1回目に作って
プロセス内に控える。判定日ごとに作り直すのはレースレベルの解き直しだけ。
"""

from __future__ import annotations

import pickle
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

VIEWS = ['市場あり', '市場なし', '指数・近3走', '指数・最高',
         '市場の見込み', '前走パフォーマンス', '能力', '対戦比較']

_CACHE: Dict[str, object] = {}


def build_view_info(pc: pd.DataFrame, fig: pd.DataFrame) -> pd.DataFrame:
    """フラグ・脚質用の走ごと情報を組み立てる。"""
    t_ = pd.to_numeric(pc['time_seconds'], errors='coerce')
    fin = pd.to_numeric(pc['finish_position'], errors='coerce')
    t5 = t_.where(fin == 5).groupby(pc['race_id']).transform('min')
    info = pd.DataFrame({'horse_id': pc['horse_id'], 'race_id': pc['race_id'], 'race_date': pc['race_date'],
                         'surface': pc['surface'], 'level_score': pc['level_score'], 'fin': fin,
                         'pop': pd.to_numeric(pc['popularity'], errors='coerce'),
                         'spread5': t5 - t_.groupby(pc['race_id']).transform('min'),
                         'pos': pc['pos'], 'l3f_vs_pos': pc['l3f_vs_pos'],
                         'last_pos': pd.to_numeric(pc['last_corner'], errors='coerce') / pc['n']})
    fig_k = fig.assign(race_id=fig['race_id'].astype(str))[['horse_id', 'race_id', 'figure']]
    return info.merge(fig_k, on=['horse_id', 'race_id'], how='left').sort_values(['horse_id', 'race_date', 'race_id'])


def _history():
    """全履歴から作るもの（指数・レースレベルの走歴・対戦の索引）。"""
    if 'hist' in _CACHE:
        return _CACHE['hist']
    from . import cache
    h = cache.shared_history()
    out = {'info': h['info'], 'fig': h['fig'], 'runs': h['runs'], 'h2h': h['h2h']}
    _CACHE['hist'] = out
    return out


def _free_model():
    """市場なしモデル。無ければ学習して models/model_free.pkl に保存する。"""
    if 'free' in _CACHE:
        return _CACHE['free']
    from . import config, stages, store
    from .features import build_features, C04_CONFIG
    path = config.MODEL_DIR / 'model_free.pkl'
    if path.exists():
        bundle = pickle.load(open(path, 'rb'))
    else:
        import lightgbm as lgb
        races, results = store.load_for_features()
        df = build_features(races, results, C04_CONFIG)
        feats = [c for c in dict.fromkeys(stages.MARKET_FREE_FEATURES) if c in df.columns]
        tr = df[(df['year'] <= stages.TRAIN_END_YEAR) & (df['is_debut'] == 0)]
        m = lgb.train(stages.STRATEGY_PARAMS, lgb.Dataset(stages.model_input(tr, feats), tr['is_top3']),
                      num_boost_round=stages.STRATEGY_ROUNDS)
        bundle = {'model': m, 'features': feats, 'config': 'C04',
                  'train_end_year': stages.TRAIN_END_YEAR}
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        pickle.dump(bundle, open(path, 'wb'))
    _CACHE['free'] = bundle
    return bundle


FIGURE_DISTANCE_RANGE = 400
"""距離の変換の係数が無いときに使う、過去走の距離の幅（今回の距離 ± この値）。"""


def _figure_summary(fig: pd.DataFrame, horse_ids: List[str], as_of,
                    surface=None, distance=None) -> pd.DataFrame:
    """指数（近3走平均・最高・上がり近3走平均）。過去走を今回の距離に変換してから集計する。

    全過去走をそのまま使うと、ダート1800m戦で1年前のダート1200mの指数が「最高」として拾われる
    （2026-10-10 京都7R アーデルリーベ: ダート1800mの指数は0.2〜0.3台なのに、
    ダート1200mの1.373で指数・最高がメンバー1位、ピックアップに載った）。

    同じ芝ダの過去走を、figure.converted_summary で今回の距離での見込みに直す
    （距離が離れた走りほど割り引かれる）。同じ芝ダの過去走が無い馬（初芝・初ダート）は空欄。
    2025年以降で、全過去走・±400m に絞る方式より、レース内の3着内との関係も
    市場に足したときの上積みも大きい（scripts/figure_transfer.py）。

    変換の係数（models/figure_transfer.json）が無ければ、同じ芝ダで ±FIGURE_DISTANCE_RANGE m 以内の
    過去走（無ければ同じ芝ダの全距離）で集計する。surface が芝・ダートでない（障害など）か
    渡されないときは全過去走をそのまま使う。
    """
    from . import figure
    f = fig[fig['horse_id'].isin(horse_ids) & (fig['race_date'] < pd.Timestamp(as_of))]
    cols = ['指数・近3走', '指数・最高', '上がり指数・近3走']
    transfer = _transfer()
    if surface in ('芝', 'ダート') and distance is not None and pd.notna(distance) and transfer:
        tg = pd.DataFrame({'horse_id': horse_ids, 'race_date': pd.Timestamp(as_of),
                           'surface': surface, 'distance': float(distance)}).drop_duplicates('horse_id')
        c = figure.converted_summary(tg, f, transfer).set_index('horse_id')
        return c[['fig_r3', 'fig_best', 'l3fig_r3']].set_axis(cols, axis=1)
    if surface in ('芝', 'ダート'):
        same = f[f['surface'] == surface]
        if distance is not None and pd.notna(distance):
            near = same[(pd.to_numeric(same['distance'], errors='coerce') - float(distance)).abs()
                        <= FIGURE_DISTANCE_RANGE]
            same = pd.concat([near, same[~same['horse_id'].isin(set(near['horse_id']))]])
        f = same.sort_values(['horse_id', 'race_date'])
    g = f.groupby('horse_id')
    return pd.DataFrame({
        cols[0]: g['figure'].apply(lambda x: x.dropna().tail(3).mean()),
        cols[1]: g['figure'].max(),
        cols[2]: g['l3f_figure'].apply(lambda x: x.dropna().tail(3).mean())})


def _transfer():
    if 'transfer' not in _CACHE:
        from . import figure
        _CACHE['transfer'] = figure.load_transfer()
    return _CACHE['transfer']


PERCENT_VIEWS = {'市場あり', '市場なし', '市場の見込み', '対戦比較'}
"""確率として%で表示する目線。それ以外は1000mあたりの秒。"""


def deviation(x: pd.Series) -> pd.Series:
    """偏差値。そのレースの出走馬の中で、平均50・標準偏差1つぶんが10。

    目線ごとに単位が違っても同じ物差しで比べられる。1番手と2番手の
    偏差値の差を見れば、抜けているのか団子なのかが分かる。
    """
    sd = x.std()
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(50.0, index=x.index).where(x.notna())
    return 50 + 10 * (x - x.mean()) / sd


def _fmt(v: str, x) -> str:
    if pd.isna(x):
        return '—'
    return f'{x * 100:.1f}%' if v in PERCENT_VIEWS else f'{x:+.2f}秒'


def _add_flag_inputs(t: pd.DataFrame, card: Dict, info: pd.DataFrame, as_of, hs: Dict) -> None:
    """flags.COLUMNS の値を t に足す（すべてレースより前の情報）。"""
    from . import market, shutuba
    from .parse import classify_race_level
    t['fig_best_rank'] = t['指数・最高'].rank(ascending=False, method='min')
    t['l3fig_r3_rank'] = t['上がり指数・近3走'].rank(ascending=False, method='min')
    t['fig_r3_gap'] = t['指数・近3走'] - t['指数・近3走'].max()
    past = info[info['horse_id'].isin(set(t['horse_id'])) & (info['race_date'] < as_of)]
    last = past.groupby('horse_id').tail(1).set_index('horse_id')
    t['fig_p1'] = t['horse_id'].map(last['figure'])
    t['style'] = t['horse_id'].map(past.groupby('horse_id')['pos'].mean())
    t['p1_l3f_vs_pos'] = t['horse_id'].map(last['l3f_vs_pos'])
    t['days_since_last'] = (as_of - t['horse_id'].map(last['race_date'])).dt.days
    surf = shutuba.SURFACE_TO_WAREHOUSE.get(card.get('surface'), card.get('surface'))
    prev_surf = t['horse_id'].map(last['surface'])
    t['surface_change'] = (prev_surf != surf).astype(float).where(prev_surf.notna())
    prize = shutuba._first_prize(card.get('condition'))
    level = classify_race_level(prize)[1] if prize is not None else np.nan
    prev_level = t['horse_id'].map(last['level_score'])
    t['level_up'] = (level > prev_level).astype(float).where(prev_level.notna() & pd.notna(level))
    t['prev_fin'] = t['horse_id'].map(last['fin'])
    t['p1_gap'] = t['prev_fin'] - t['horse_id'].map(last['pop'])
    t['p1_spread5'] = t['horse_id'].map(last['spread5'])
    if '市場の見込み' in t:
        pmin = np.array([_pos_float(hs[n].get('place_min')) for n in t.index], float)
        pmax = np.array([_pos_float(hs[n].get('place_max')) for n in t.index], float)
        if np.isfinite(pmin).all() and np.isfinite(pmax).all():
            t['place_vs_win'] = np.log(market.place_support(pmin, pmax)
                                       / np.clip(market.top3_from_support(t['単勝'].to_numpy(float)), 1e-4, 1))


def _pos_float(val) -> float:
    """正の有限数だけ float に変換し、0以下・欠損・異常値は NaN に落とす。"""
    if val is None:
        return np.nan
    try:
        x = float(val)
        return x if (np.isfinite(x) and x > 0) else np.nan
    except (TypeError, ValueError):
        return np.nan


ODDS_ANOMALY_MIN_WIN = 3.0
ODDS_ANOMALY_MAX_RATIO = 1.8
ODDS_ANOMALY_MIN_WIN_T3 = 0.25
ODDS_ANOMALY_MAX_PSUP_RATIO = 0.65


def odds_anomalies(card: Dict, t: Optional[pd.DataFrame] = None) -> List[Dict]:
    """単勝と複勝オッズの極端な乖離（一時的な大口単勝偏り）を検知する。

    単勝 3.0倍以上 かつ（単勝/複勝下限 <= 1.8 または 単勝換算3着内率 >= 25% かつ 複勝支持/単勝換算 <= 0.65）
    に該当する馬のリストを返す（誤検知の多い 2倍台の本命は除外）。
    """
    horses = [
        h for h in (card.get('horses') or [])
        if _pos_float(h.get('odds')) > 0
        and _pos_float(h.get('place_min')) > 0
        and _pos_float(h.get('place_max')) > 0
    ]
    if len(horses) < 5:
        return []

    from . import market
    w = np.array([float(h['odds']) for h in horses], float)
    pmin = np.array([float(h['place_min']) for h in horses], float)
    pmax = np.array([float(h['place_max']) for h in horses], float)
    w_t3 = np.clip(market.top3_from_support(w), 1e-4, 1.0)
    p_sup = market.place_support(pmin, pmax)

    out: List[Dict] = []
    for i, h in enumerate(horses):
        ratio = w[i] / pmin[i]
        is_ratio_anom = (w[i] >= ODDS_ANOMALY_MIN_WIN and ratio <= ODDS_ANOMALY_MAX_RATIO)
        is_sup_anom = (
            w[i] >= ODDS_ANOMALY_MIN_WIN
            and w_t3[i] >= ODDS_ANOMALY_MIN_WIN_T3
            and (p_sup[i] / w_t3[i]) <= ODDS_ANOMALY_MAX_PSUP_RATIO
        )
        if is_ratio_anom or is_sup_anom:
            out.append({
                'horse_number': int(h['horse_number']),
                'horse_name': str(h.get('horse_name') or ''),
                'odds': float(w[i]),
                'place_min': float(pmin[i]),
                'place_max': float(pmax[i]),
                'ratio': float(ratio),
                'win_top3': float(w_t3[i]),
                'place_support': float(p_sup[i]),
            })
    return out


def race_views(card: Dict, as_of=None) -> pd.DataFrame:
    """1レース分。馬ごとに各目線の値と順位を持つ表を返す。

    card は shutuba.fetch_race_card の結果（オッズ入り。date が入っていること）。
    """
    from . import flags, h2h, market, race_level, stages
    as_of = pd.Timestamp(as_of or card['date'])
    hs = {h['horse_number']: h for h in card['horses'] if h.get('odds')}
    if not hs:
        return pd.DataFrame()
    nums = sorted(hs)
    t = pd.DataFrame({'馬番': nums,
                      '馬名': [hs[n]['horse_name'] for n in nums],
                      '騎手': [hs[n].get('jockey_name') for n in nums],
                      '人気': [hs[n].get('popularity') for n in nums],
                      '単勝': [hs[n].get('odds') for n in nums],
                      'horse_id': [str(hs[n].get('horse_id')) for n in nums]}).set_index('馬番')
    rid = str(card['race_id'])

    hist = _history()
    from . import features, shutuba
    fs = _figure_summary(hist['fig'], list(t['horse_id']), as_of,
                         surface=shutuba.SURFACE_TO_WAREHOUSE.get(card.get('surface'), card.get('surface')),
                         distance=card.get('distance'))
    for c in fs.columns:
        t[c] = t['horse_id'].map(fs[c])

    # 市場あり・市場なし・除外の印（score_upcoming の特徴量を使い回す）
    scored = stages.score_upcoming([card]).get(rid)
    t['印'] = ''
    if scored is not None:
        t['市場あり'] = pd.Series(dict(zip(scored['horse_number'], scored['score'])))
        up = stages._UPCOMING_CACHE[rid].copy()
        up = up[up['horse_number'].isin(nums)].copy()
        announced = pd.to_numeric(
            pd.Series([hs[n].get('horse_weight') for n in up['horse_number']], index=up.index),
            errors='coerce',
        )
        up['horse_weight'] = announced.fillna(up['horse_weight'])
        if 'prev_horse_weight' in up.columns:
            hw_valid = pd.to_numeric(up['horse_weight'], errors='coerce').where(lambda x: x > 0)
            up['weight_change_calc'] = hw_valid - up['prev_horse_weight']
        up['n_runners'] = len(up)
        up = features.add_field_relative_features(up)
        up_idx = up.set_index('horse_number')

        has_past = (up_idx['is_debut'] == 0).reindex(t.index).fillna(False)
        if t['指数・近3走'].notna().any() and has_past.sum() >= 3:
            free = _free_model()
            raw = pd.Series(
                free['model'].predict(stages.model_input(up, free['features'])),
                index=up['horse_number'],
            ).reindex(t.index).where(has_past)
            # 市場なしの確率は頭数を見ていない（少頭数で低く、多頭数で高く出る）。3着内は3頭なので
            # 合計が3になるよう揃えると、頭数によるずれがほぼ消える（2026年で AUC 0.755→0.777）
            t['市場なし'] = (raw * 3 / raw.sum()).clip(upper=0.99)
        else:
            t['市場なし'] = np.nan
        t['印'] = [('過大評価' if up_idx.loc[n, '_over'] else '実績が薄い' if up_idx.loc[n, '_thin'] else '')
                  if n in up_idx.index else '' for n in t.index]

    from . import market
    pmin = np.array([_pos_float(hs[n].get('place_min')) for n in nums], float)
    pmax = np.array([_pos_float(hs[n].get('place_max')) for n in nums], float)
    pops = np.array([_pos_float(hs[n].get('popularity')) for n in nums], float)
    if np.isfinite(pmin).all() and np.isfinite(pmax).all() and np.isfinite(pops).all():
        t['市場の見込み'] = market.market_top3(t['単勝'].to_numpy(float), pmin, pmax, pops)

    runs = hist['runs']
    if _CACHE.get('rl_as_of') != as_of:
        from . import cache
        _CACHE['rl'] = cache.load_race_level(as_of, runs)
        _CACHE['rl_as_of'] = as_of
    level, ability = _CACHE['rl']
    past = runs[(runs['date'] < as_of) & runs['horse_id'].isin(t['horse_id'])]
    prev = past.sort_values('date').groupby('horse_id').tail(1).set_index('horse_id')
    perf = prev['race_id'].map(level) - prev['behind']
    t['前走パフォーマンス'] = t['horse_id'].map(perf)
    t['前走'] = t['horse_id'].map(prev['race_name'].str.replace(r'^第\d+回', '', regex=True))
    t['能力'] = t['horse_id'].map(ability)

    table, _ = h2h.rank(hist['h2h'], list(t['horse_id']), as_of)
    # 比較できる相手が1頭もいない馬（新馬など）は 0.5 になり、同点の1番手が並んでしまう
    table = table[table['known'] > 0]
    t['対戦比較'] = t['horse_id'].map(table.set_index('horse_id')['score'])

    _add_flag_inputs(t, card, hist['info'], as_of, hs)
    t['脚質'] = running_style(t['horse_id'], hist['info'], as_of)
    fl, pk = flags.flop_flags(t), flags.pickup_flags(t)
    t['凡走重み'] = flags.flop_score(fl)
    t['凡走点'] = flags.flop_points(t['凡走重み'])
    t['ピックアップ重み'] = flags.pickup_score(pk)
    t['ピックアップ点'] = flags.pickup_points(t['ピックアップ重み'])
    t['凡走フラグ'] = [flags.describe(r, fl) for _, r in t.iterrows()]
    t['ピックアップフラグ'] = [flags.describe(r, pk) for _, r in t.iterrows()]
    base = t['市場の見込み'] if '市場の見込み' in t else pd.Series(
        market.top3_from_support(t['単勝'].to_numpy(float)), index=t.index)
    t['補正スコア'] = flags.calibrated(base, t['ピックアップ重み'], t['凡走重み'])

    for v in VIEWS:
        if v in t:
            t[f'{v}_順'] = t[v].rank(ascending=False, method='min')
            t[f'{v}_偏差値'] = deviation(t[v])
    rank_cols = [f'{v}_順' for v in VIEWS if f'{v}_順' in t]
    t['上位の目線の数'] = (t[rank_cols] <= 3).sum(axis=1)
    mkt_p = _market_prob(t)
    is_hole = (mkt_p < REC_LONGSHOT_MKT_PICK - 1e-9) if mkt_p.notna().any() else (t['人気'] >= 4)
    t['人気の割に評価が高い'] = is_hole & (t['上位の目線の数'] > 0)
    t['推奨'] = recommend(t)
    return t.drop(columns=['horse_id'])


def top3_table(t: pd.DataFrame) -> pd.DataFrame:
    """目線ごとの1〜3番手。値と偏差値、その目線の平均・標準偏差も付ける。"""
    rows = []
    for v in VIEWS:
        if f'{v}_順' not in t or v not in t:
            continue
        top = t.sort_values(f'{v}_順').head(3)
        row = {'目線': v, '平均': _fmt(v, t[v].mean()),
               '標準偏差': (f'{t[v].std() * 100:.1f}pt' if v in PERCENT_VIEWS else f'{t[v].std():.2f}秒')}
        for i, (n, r) in enumerate(top.iterrows()):
            row[f'{i + 1}番手'] = (f"{n} {r['馬名']}{r.get('推奨') or ''}（{int(r['人気'])}人気）"
                                 f"{_fmt(v, r[v])}・偏差値{r[f'{v}_偏差値']:.0f}")
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(card: Dict, t: pd.DataFrame) -> str:
    """表示用。推奨区分・全馬の一覧・目線ごとのランキング・ピックアップ・要注意・差し・追込型のリスト。"""
    from . import flags

    def pct(x):
        return '—' if pd.isna(x) else f'{x * 100:.1f}%'
    head = (f"### [{card.get('start_time')}] {card['venue_name']}{card['race_num']}R "
            f"{card['race_name']}（{card.get('surface')}{card.get('distance')}m・{len(t)}頭）")
    rec = t[t['推奨'] != ''] if '推奨' in t else t.iloc[:0]
    L = [head, '', '**推奨区分**（◎本命・信頼軸 ○対抗・有力 ▲単穴・好走圏 △連下・相手押さえ ☆特注穴 ✕危険な人気馬）', '']
    for mark in (RECOMMEND_ORDER if not rec.empty else []):
        g = rec[rec['推奨'] == mark].sort_values('補正スコア', ascending=False)
        if not g.empty:
            L.append(f"- {mark} {RECOMMEND_LABELS[mark]}：" + '、'.join(
                f"{n} {r['馬名']}（{int(r['人気'])}人気・凡走点{r['凡走点']:.1f}）" for n, r in g.iterrows()))
    if rec.empty:
        L.append('- 該当なし')
    anoms = odds_anomalies(card, t) if card.get('horses') else []
    if anoms:
        L += ['', '**⚠️ 単複オッズ異常乖離（一時的な単勝偏り注意）**', '']
        for a in anoms:
            L.append(
                f"- {a['horse_number']} {a['horse_name']}（単勝{a['odds']:.1f}倍 / 複勝{a['place_min']:.1f}〜{a['place_max']:.1f}倍・比{a['ratio']:.2f}）："
                f"単勝換算{a['win_top3']*100:.1f}% に対し 複勝支持{a['place_support']*100:.1f}%（複勝市場の評価が大きく低いため過信注意）"
            )
    L += ['', '**1. 全馬の一覧**（補正スコア順。確率はすべて3着内）', '',
          '| 馬番 | 馬名 | 推奨 | 人気 | 単勝 | 脚質 | 市場あり | 市場なし | 市場の見込み | 補正スコア | ピックアップ点 | 凡走点 | 印 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n, r in t.sort_values('補正スコア', ascending=False).iterrows():
        L.append(f"| {n} | {r['馬名']} | {r.get('推奨') or ''} | {int(r['人気'])} | {r['単勝']} | {r.get('脚質') or ''} | "
                 f"{pct(r.get('市場あり'))} | {pct(r.get('市場なし'))} | "
                 f"{pct(r.get('市場の見込み'))} | {pct(r['補正スコア'])} | {r['ピックアップ点']:.1f} | "
                 f"{r['凡走点']:.1f} | {r['印']} |")
    L += ['', '**2. 目線ごとのランキング**', '',
          '| 目線 | 平均 | 標準偏差 | 1番手 | 2番手 | 3番手 |', '|---|---|---|---|---|---|']
    for _, r in top3_table(t).iterrows():
        L.append(f"| {r['目線']} | {r['平均']} | {r['標準偏差']} | {r.get('1番手', '')} | "
                 f"{r.get('2番手', '')} | {r.get('3番手', '')} |")
    pick = picked(t)
    L += ['', '**3. ピックアップ**（指数(最高)がメンバー内で上位、かつ指数(近3走)がトップに近い）', '']
    for n, r in pick.sort_values('人気').iterrows():
        L.append(f"- {n} {r['馬名']}（{int(r['人気'])}人気）")
    if pick.empty:
        L.append('- 該当なし')
    warn = cautioned(t)
    L += ['', f'**4. 要注意**（市場の見込み{int(flags.CAUTION_MARKET_MIN * 100)}%以上で凡走点{flags.CAUTION_POINTS}以上）', '']
    for n, r in warn.sort_values(['凡走点', '人気'], ascending=[False, True]).iterrows():
        note = '　※能力トップのため相手推奨' if r.get('能力_順') == 1 else ''
        L.append(f"- {n} {r['馬名']}（{int(r['人気'])}人気・{r['凡走点']:.1f}点）：{r['凡走フラグ']}{note}")
    if warn.empty:
        L.append('- 該当なし')
    closers = t[t['脚質'].isin(['差し', '追込'])] if '脚質' in t else t.iloc[:0]
    L += ['', '**5. 差し・追込型**（補正スコア順。直線の長いコースでは、ここから1頭は3着内に来やすい）', '']
    for n, r in closers.sort_values('補正スコア', ascending=False).iterrows():
        L.append(f"- {n} {r['馬名']}（{int(r['人気'])}人気・{r['脚質']}・補正スコア{r['補正スコア'] * 100:.1f}%）")
    if closers.empty:
        L.append('- 該当なし')
    return '\n'.join(L)


STYLE_MIN_RUNS = 3
STYLE_BANDS = [(0.25, '先行'), (0.5, '中団'), (0.75, '差し'), (1.01, '追込')]
"""脚質の区切り。過去の4コーナー位置（前からの順位÷頭数）の平均で分ける。

直線が長いコースほど、差し・追込型（平均0.5以上）が3着内に入るレースが増える。
レース前に分かる脚質で数えて、芝では直線300〜340mで40%、450m以上で50〜52%のレースで1頭以上入る
（2010年以降。scripts/straight_closers.py）。オッズもこれを織り込んでいるので、
数字は変えず、組み立ての材料として印だけ付ける。"""


def running_style(horse_ids: pd.Series, info: pd.DataFrame, as_of) -> pd.Series:
    """脚質（先行・中団・差し・追込）。過去に STYLE_MIN_RUNS 走以上ない馬は空欄。"""
    past = info[info['horse_id'].isin(set(horse_ids)) & (info['race_date'] < as_of)].dropna(subset=['last_pos'])
    g = past.groupby('horse_id')['last_pos']
    avg = g.mean().where(g.size() >= STYLE_MIN_RUNS)

    def label(x):
        if pd.isna(x):
            return ''
        return next(name for edge, name in STYLE_BANDS if x < edge)
    return horse_ids.map(avg).map(label)


RECOMMEND_ORDER = ['◎', '○', '▲', '△', '☆', '✕']
RECOMMEND_LABELS = {
    '◎': '本命・信頼軸',
    '○': '対抗・有力',
    '▲': '単穴・好走圏',
    '△': '連下・相手押さえ',
    '☆': '特注穴',
    '✕': '危険な人気馬',
}
REC_AXIS_TOP, REC_AXIS_DEV, REC_AXIS_FLOP = 2, 65, 1.0
REC_AXIS_MIN_SCORE = 0.50
REC_RISK_FLOP, REC_RISK_POP = 2.0, 4
REC_RISK_MKT_MIN = 0.30
REC_LONGSHOT_POP, REC_LONGSHOT_FIG_TOP = 5, 2
REC_LONGSHOT_MKT_STRICT, REC_LONGSHOT_MKT_PICK = 0.25, 0.30
"""推奨区分の条件（◎→○→▲→△の順、☆は左に非該当の特注穴、✕は危険な人気馬）。

    ◎ 本命・信頼軸    (補正スコア1位 or 市場あり偏差値65以上) かつ 補正スコア50%以上 かつ 凡走点1.0未満 かつ 実力裏付け
                      （大混戦の1番手＝補正スコア50%未満は ○ へ降格）
    ○ 対抗・有力      ◎以外で (補正スコア2位以内 or 市場あり偏差値60以上) かつ 凡走点1.0未満 かつ (実力2位以内 or ピックアップ)
    ▲ 単穴・好走圏    ◎○以外で 補正スコア3位以内 かつ 凡走点1.5未満 かつ (実力2位以内 or ピックアップ)
    △ 連下・相手押さえ ◎○▲以外で (凡走点2.0以上だが実力トップ) または (補正スコア4位以内 かつ 凡走点2.0未満 かつ 実力3位以内/ピックアップ)
    ☆ 特注穴          左の条件（◎○▲△）に該当しないが特注
                      （市場の見込み25%未満 & 指数2位以内 & 凡走点0、または 市場の見込み30%未満 & ピックアップ/指数近3走1位 & 凡走点1.0未満）
    ✕ 危険な人気馬    市場の見込み30%以上 かつ 凡走点2.0以上（上記に当たらない馬）

新馬戦（過去の指数も能力も全員欠損のレース）には推奨区分を付けない。"""


def _market_prob(t: pd.DataFrame) -> pd.Series:
    """市場の見込み（3着内確率）。無ければ単勝オッズから換算し、どちらも無ければ NaN。"""
    if '市場の見込み' in t and t['市場の見込み'].notna().any():
        return pd.to_numeric(t['市場の見込み'], errors='coerce')
    if '単勝' in t and t['単勝'].notna().any():
        from . import market
        odds = pd.to_numeric(t['単勝'], errors='coerce').to_numpy(float)
        return pd.Series(market.top3_from_support(odds), index=t.index)
    return pd.Series(np.nan, index=t.index, dtype=float)


def recommend(t: pd.DataFrame) -> pd.Series:
    """推奨区分（◎・○・▲・△・☆・✕、当たらなければ空文字）。"""
    def col(name):
        return t[name] if name in t else pd.Series(np.nan, index=t.index)

    # 新馬戦（過去の指数も能力も全員欠損のレース）は推奨区分を付けない
    if not (col('指数・近3走_順').notna().any() or col('能力_順').notna().any()):
        return pd.Series('', index=t.index)

    flop = col('凡走点').fillna(0)
    pop = col('人気')
    cal = col('補正スコア')
    s_rank = cal.rank(ascending=False, method='min')
    m_dev = col('市場あり_偏差値')
    f_r3 = col('指数・近3走_順')
    f_best = col('指数・最高_順')
    abil = col('能力_順')
    free_r = col('市場なし_順')
    pick = (col('ピックアップ点').fillna(0) >= 1.5 - 1e-9) if 'ピックアップ点' in t else (
        (f_best <= 5) & (f_r3 <= 2)
    )
    mkt = _market_prob(t)
    has_mkt = mkt.notna().any()

    top2_cnt = ((free_r <= 2).astype(int) + (abil <= 2).astype(int)
                + (f_r3 <= 2).astype(int) + (f_best <= 2).astype(int))
    top3_cnt = ((free_r <= 3).astype(int) + (abil <= 3).astype(int)
                + (f_r3 <= 3).astype(int) + (f_best <= 3).astype(int))
    top_ability = ((abil == 1) | (f_best == 1) | (f_r3 == 1) | (top2_cnt >= 3))
    risky = flop >= REC_RISK_FLOP - 1e-9

    c_honmei = (
        ((s_rank == 1) | (m_dev >= REC_AXIS_DEV))
        & (cal >= REC_AXIS_MIN_SCORE - 1e-9)
        & (flop < REC_AXIS_FLOP - 1e-9)
        & ((top3_cnt >= 1) | pick)
    )
    c_taiko = (~c_honmei) & ((s_rank <= REC_AXIS_TOP) | (m_dev >= 60)) & (flop < REC_AXIS_FLOP - 1e-9) & ((top2_cnt >= 1) | pick)
    c_tanana = (~c_honmei) & (~c_taiko) & (s_rank <= 3) & (flop < 1.5 - 1e-9) & ((top2_cnt >= 1) | pick)
    c_renka = (~c_honmei) & (~c_taiko) & (~c_tanana) & (
        (risky & top_ability)
        | ((s_rank <= 4) & (flop < REC_RISK_FLOP - 1e-9) & ((top3_cnt >= 1) | pick))
    )
    left = c_honmei | c_taiko | c_tanana | c_renka

    fig_top = (f_r3 <= REC_LONGSHOT_FIG_TOP) | (f_best <= REC_LONGSHOT_FIG_TOP)
    is_long_strict = (mkt < REC_LONGSHOT_MKT_STRICT - 1e-9) if has_mkt else (pop >= REC_LONGSHOT_POP)
    is_long_pick = (mkt < REC_LONGSHOT_MKT_PICK - 1e-9) if has_mkt else (pop >= 4)
    c_hoshi = (~left) & (
        (is_long_strict & fig_top & (flop.abs() < 1e-9))
        | (is_long_pick & (pick | (f_r3 == 1)) & (flop < REC_AXIS_FLOP - 1e-9))
    )
    is_fav_risk = (mkt >= REC_RISK_MKT_MIN - 1e-9) if has_mkt else (pop <= REC_RISK_POP)
    c_batsu = (~left) & (~c_hoshi) & risky & (~top_ability) & is_fav_risk

    return pd.Series(
        np.select([c_honmei, c_taiko, c_tanana, c_renka, c_hoshi, c_batsu],
                  ['◎', '○', '▲', '△', '☆', '✕'], ''),
        index=t.index,
    )


def picked(t: pd.DataFrame) -> pd.DataFrame:
    """ピックアップリストに載る馬（指数のピックアップが両方立った馬）。"""
    from . import flags
    return t[t['ピックアップ重み'] >= flags.PICKUP_LIST_MIN - 1e-9]


def cautioned(t: pd.DataFrame) -> pd.DataFrame:
    """要注意リストに載る馬（市場の見込みが高く凡走点が高い馬）。"""
    from . import flags
    mkt = _market_prob(t)
    mask_fav = (mkt >= flags.CAUTION_MARKET_MIN - 1e-9) if mkt.notna().any() else (t['人気'] <= flags.CAUTION_POP)
    return t[mask_fav & (t['凡走点'] >= flags.CAUTION_POINTS - 1e-9)]
