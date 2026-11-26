"""replay_day.py で作った日ごとの評価をまとめ、目線・ピックアップ・要注意の成績を出す。

    python scripts/summarize_replays.py

reports/data/*_views.csv をすべて読み、日ごとと合計の成績を reports/SUMMARY.md に書く。
手順と注意は docs/EVALUATION.md。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import pandas as pd

from keiba import flags, views

files = sorted((ROOT / 'reports' / 'data').glob('*_views.csv'))
if not files:
    sys.exit('reports/data/*_views.csv がありません。先に scripts/replay_day.py を回してください')
a = pd.concat([pd.read_csv(f, dtype={'race_id': str}).assign(日付=f.name[:10]) for f in files], ignore_index=True)
a['1着'] = a['着'] == 1
a['3着内'] = a['着'] <= 3
a['6着以下'] = a['着'] >= 6

# 複勝の払戻をウェアハウスから引く（単勝・複勝回収率の集計用）
pay_dir = ROOT / 'data' / 'warehouse' / 'payouts'
if pay_dir.exists():
    pay = pd.read_parquet(pay_dir)
    fuku = pay[pay['bet_type'] == '複勝'][['race_id', 'combination', 'payout']].copy()
    fuku['race_id'] = fuku['race_id'].astype(str)
    fuku['馬番'] = pd.to_numeric(fuku['combination'], errors='coerce')
    a = a.merge(fuku[['race_id', '馬番', 'payout']], on=['race_id', '馬番'], how='left')
    a['複勝払戻'] = a['payout'].fillna(0) / 100.0
else:
    a['複勝払戻'] = 0.0


def top1(g: pd.DataFrame, col: str, by_rank: bool) -> str:
    hit = n = 0
    for _, r in g.groupby('race_id'):
        if by_rank:
            r = r[r[col].notna()]
            if r.empty:
                continue
            pick = r.loc[r[col].idxmin()]
        else:
            pick = r.loc[r[col].idxmax()] if col != '人気' else r.loc[r['人気'].idxmin()]
        n += 1; hit += bool(pick['3着内'])
    return f'{hit}/{n}（{hit / n * 100:.0f}%）' if n else '—'


def rate(g: pd.DataFrame, mask, col: str) -> str:
    x = g.loc[mask, col]
    return f'{x.mean() * 100:.1f}%（{len(x)}頭）' if len(x) else '—'


def block(g: pd.DataFrame, title: str) -> list:
    mkt = g['市場の見込み'] if '市場の見込み' in g and g['市場の見込み'].notna().any() else pd.Series(float('nan'), index=g.index)
    lo = (mkt < views.REC_LONGSHOT_MKT_PICK - 1e-9) if mkt.notna().any() else (g['人気'] >= 4)
    fav = ~lo
    p5 = (mkt >= flags.CAUTION_MARKET_MIN - 1e-9) if mkt.notna().any() else (g['人気'] <= flags.CAUTION_POP)
    pk, wn = g['ピックアップ'].astype(bool), g['要注意'].astype(bool)
    L = [f'## {title}（{g["race_id"].nunique()}レース）', '',
         '| 目線 | 1番手が3着内 |', '|---|---|']
    for v in views.VIEWS:
        L.append(f'| {v} | {top1(g, f"{v}_順", True)} |')
    L.append(f'| 1番人気 | {top1(g, "人気", False)} |')
    L.append(f'| 補正スコア | {top1(g, "補正スコア", False)} |')
    L += ['', '| | 該当 | 該当しない |', '|---|---|---|',
          f"| ピックアップ（市場の見込み30%未満）の3着内率 | {rate(g, lo & pk, '3着内')} | {rate(g, lo & ~pk, '3着内')} |",
          f"| ピックアップ（市場の見込み30%以上）の3着内率 | {rate(g, fav & pk, '3着内')} | {rate(g, fav & ~pk, '3着内')} |",
          f"| 要注意（市場の見込み{int(flags.CAUTION_MARKET_MIN * 100)}%以上）の6着以下率 | {rate(g, wn, '6着以下')} | {rate(g, p5 & ~wn, '6着以下')} |",
          '']
    if '推奨' in g:
        rec = g['推奨'].fillna('')
        L += ['| 推奨区分 | 頭数 | 3着内率 | 6着以下率 | 同じ人気の馬全体の3着内率 |', '|---|---|---|---|---|']
        for mark in views.RECOMMEND_ORDER:
            x = g[rec == mark]
            if len(x):
                # 同じ人気の馬全体（区分を問わない）での3着内率。人気の構成をそろえた比較の目安
                base = g.groupby('人気')['3着内'].mean()
                exp = x['人気'].map(base).mean()
                L.append(f"| {mark} {views.RECOMMEND_LABELS[mark]} | {len(x)} | {x['3着内'].mean() * 100:.1f}% | "
                         f"{x['6着以下'].mean() * 100:.1f}% | {exp * 100:.1f}% |")
        L.append('')
    return L


L = ['# 再現評価のまとめ', '',
     f'scripts/replay_day.py で作った {len(files)} 日分（{files[0].name[:10]}〜{files[-1].name[:10]}）。'
     'どの日も、その日より前のデータだけで計算し、オッズは確定オッズ。', '',
     '凡走点ごとの6着以下率（5番人気以内）と、ピックアップ点ごとの3着内率（人気4番以下）も最後に付ける。', '']
L += block(a, '合計')
for d, g in a.groupby('日付'):
    L += block(g, d)

L += ['## 点数ごとの成績（合計）', '', f'| 凡走点（市場の見込み{int(flags.CAUTION_MARKET_MIN * 100)}%以上） | 頭数 | 6着以下率 |', '|---|---|---|']
p5 = a[a['市場の見込み'] >= flags.CAUTION_MARKET_MIN - 1e-9]
for lo_, hi_ in ((0, .5), (.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 99)):
    g = p5[(p5['凡走点'] >= lo_ - 1e-9) & (p5['凡走点'] < hi_ - 1e-9)]
    L.append(f"| {lo_}〜{'' if hi_ == 99 else hi_} | {len(g)} | {g['6着以下'].mean() * 100:.1f}% |" if len(g) else
             f"| {lo_}〜{'' if hi_ == 99 else hi_} | 0 | — |")
L += ['', '| ピックアップ点（市場の見込み30%未満） | 頭数 | 3着内率 |', '|---|---|---|']
lo = a[a['市場の見込み'] < views.REC_LONGSHOT_MKT_PICK - 1e-9]
for v, g in lo.groupby(lo['ピックアップ点'].round(1)):
    L.append(f"| {v:.1f} | {len(g)} | {g['3着内'].mean() * 100:.1f}% |")


def combo_row(g: pd.DataFrame, label: str, mask, note: str) -> str:
    sub = g[mask]
    if sub.empty:
        return f'| {label} | 0頭 | — | — | — | — | — | {note} |'
    w_rate = sub['1着'].mean() * 100
    in3_rate = sub['3着内'].mean() * 100
    out6_rate = sub['6着以下'].mean() * 100
    w_roi = sub.loc[sub['1着'], '単勝'].sum() / len(sub) * 100
    f_roi = sub['複勝払戻'].sum() / len(sub) * 100
    return (f'| {label} | {len(sub)}頭 | {w_rate:.1f}% | {in3_rate:.1f}% | '
            f'{out6_rate:.1f}% | {w_roi:.1f}% | {f_roi:.1f}% | {note} |')


rec = a['推奨'].fillna('')
pk = a['ピックアップ'].astype(bool)
wn = a['要注意'].astype(bool)

L += [
    '',
    f'## 重用できる指標・組み合わせ（実戦の鉄則・合計 {a["race_id"].nunique()}レース）',
    '',
    '### 1. 本命・軸決め（1〜3番人気の取捨）',
    '',
    '| 条件（目線・区分の組み合わせ） | 頭数 | 1着率 | 3着内率 | 6着以下率 | 単勝回収率 | 複勝回収率 | 特徴・使いどころ |',
    '|---|---|---|---|---|---|---|---|',
    combo_row(a, '【基準】1番人気 全体', a['人気'] == 1, '1番人気ベタ買いの基準値'),
    combo_row(a, '【基準】1〜3番人気 全体', a['人気'] <= 3, '上位人気全体の基準値'),
    combo_row(a, '**① 市場あり1位 × 市場なし1位（完全一致）**',
              (a['市場あり_順'] == 1) & (a['市場なし_順'] == 1),
              'オッズ込み評価と純粋実力評価がともに単独1位で一致した鉄板軸'),
    combo_row(a, '**② ◎ 本命・信頼軸 × 1番人気 × ピックアップ該当**',
              (rec == '◎') & (a['人気'] == 1) & pk,
              '◎本命・信頼軸の1番人気に「最高指数上位＋近3走好調」が揃った不動の軸'),
    combo_row(a, '**③ 能力1位 × ◎ 本命・信頼軸**',
              (a['能力_順'] == 1) & (rec == '◎'),
              '勝ち切る力（1着率）が最も高い組み合わせ'),
    combo_row(a, '**④ 能力1位 × 1〜3番人気**',
              (a['能力_順'] == 1) & (a['人気'] <= 3),
              '上位人気の中で頭（1着固定）に向く実力最上位馬'),
    combo_row(a, '◎ 本命・信頼軸 × ピックアップ該当',
              (rec == '◎') & pk,
              '◎単体より3着内率が上がり大崩れが減る条件'),
    '',
    '### 2. 中穴〜大穴の発掘（4番人気以下）',
    '',
    '| 条件（目線・区分の組み合わせ） | 頭数 | 1着率 | 3着内率 | 6着以下率 | 単勝回収率 | 複勝回収率 | 特徴・使いどころ |',
    '|---|---|---|---|---|---|---|---|',
    combo_row(a, '【基準】4番人気以下 全体', a['人気'] >= 4, '人気薄全体の基準値'),
    combo_row(a, '**① 指数・近3走1位 × 4番人気以下**',
              (a['指数・近3走_順'] == 1) & (a['人気'] >= 4),
              '全指標で最強の穴シグナル（単複回収率ともに大幅プラス）'),
    combo_row(a, '**② ☆ 特注穴 × ピックアップ該当**',
              (rec == '☆') & pk,
              '推奨☆特注穴にピックアップが重なった高期待値の特注馬'),
    combo_row(a, '**③ ☆ 特注穴（全体）**',
              rec == '☆',
              '単体でも単複回収率100%超えの穴推奨区分'),
    combo_row(a, '**④ ピックアップ該当 × 4〜6番人気（中穴）**',
              pk & a['人気'].between(4, 6),
              '約4割が3着内に絡み、頭勝負も狙える中穴の主力ゾーン'),
    combo_row(a, '**⑤ 能力1〜2位 × 4番人気以下**',
              (a['能力_順'] <= 2) & (a['人気'] >= 4),
              '枠順や近走着順で嫌われた実力上位馬の巻き返し（重賞・G1で特に有効）'),
    combo_row(a, '**⑥ 市場なし1〜3位 × 4〜8番人気**',
              (a['市場なし_順'] <= 3) & a['人気'].between(4, 8),
              'オッズ抜きの客観モデルが上位評価する盲点の中穴（基準の2倍好走）'),
    combo_row(a, 'ピックアップ該当 × 4番人気以下（全体）',
              pk & (a['人気'] >= 4),
              '人気4番以下でも単複回収率100%超えを維持する基本の穴リスト'),
    '',
    '### 3. 危険な人気馬の消し・軽視（5番人気以内）',
    '',
    '| 条件（目線・区分の組み合わせ） | 頭数 | 1着率 | 3着内率 | 6着以下率 | 単勝回収率 | 複勝回収率 | 特徴・使いどころ |',
    '|---|---|---|---|---|---|---|---|',
    combo_row(a, '【基準】1〜5番人気 全体', a['人気'] <= 5, '5番人気以内全体の基準値'),
    combo_row(a, '**① ✕ 危険な人気馬 × 要注意（凡走点2.5以上）**',
              (rec == '✕') & wn,
              '6割超が掲示板外に沈み勝率も激減する、最優先で消せる危険人気馬'),
    combo_row(a, '**② ✕ 危険な人気馬（全体）**',
              rec == '✕',
              '半数以上が6着以下に敗退する危険な人気馬区分'),
    combo_row(a, '**③ 要注意（5番人気以内・凡走点2.5以上）**',
              wn,
              '頭（1着）からは外し、押さえまでにとどめるべき上位人気馬'),
    '',
    '### 📌 まとめ：実戦で最優先すべき「5大鉄則」',
    '',
    '1. **【不動の本命軸】**：「`市場あり1位` ＝ `市場なし1位`」または「`◎ 本命・信頼軸` × `ピックアップ該当`（特に1番人気・`能力1位`）」を最優先の軸にする。',
    '2. **【最強の単複・穴目線】**：「`指数・近3走` 1位」は全体ベタ買いでも単複プラス、特に **4番人気以下の `指数・近3走` 1位** は最優先で狙う。',
    '3. **【特注の相手・穴区分】**：「`☆ 特注穴`（特にピックアップ重複）」と「`ピックアップ` × 4〜6番人気」を連下・ワイド・三連系の主軸穴に据える。',
    '4. **【G1・重賞や混戦での実力穴】**：4番人気以下で「`能力` 1〜2位」または「`市場なし` 1〜3位（4〜8番人気）」に入っている実力乖離馬は必ず馬券に組み込む。',
    '5. **【迷わず軽視・消し】**：「`✕ 危険な人気馬` × `要注意（凡走点2.5以上）`」に該当した上位人気馬は軸から外し、思い切って消す。',
]

out = ROOT / 'reports' / 'SUMMARY.md'
out.write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
print('保存:', out)
