# AGENTS.md

AI エージェント向けの入口。人向けの説明は README.md。

## このリポジトリ

中央競馬の3着内予想。netkeiba から集めたレース結果を Parquet のウェアハウス（`data/warehouse/`）に
ため、モデルと「目線」（物差しの違う評価）・ピックアップ・要注意のリストを出す。
コードは `src/keiba/`、検証用のスクリプトは `scripts/`、文書は `docs/`、評価の結果は `reports/`。

## 頼まれることが多い作業

- **特定レースの予想をすぐに出す** → `scripts/race_now.py <レース指定>`（例：`福島8R`, `8R`, `202603030508`）を使う。
  指定レースだけを Colab 経由で最速取得してレポートを先に出力し、当日の全場の後続レース更新とキャッシュ予熱は出力後にバックグラウンド実行する（セッション停止も自動）
- **過去の開催日で予想ロジックを評価する** → `docs/EVALUATION.md` の手順どおりに行う
  （`scripts/replay_day.py <日付>` → `scripts/summarize_replays.py`）

## 必ず守ること

- **netkeiba に手元の端末から直接アクセスしない**（IPを制限されたことがある）。取得は
  `keiba.colab_remote`（Colab の VM）を通す。`KEIBA_ALLOW_LOCAL_FETCH=1` で制限を外さない
- Colab でも大量に取らない（1回に数日分まで）。使い終わったセッションは止める
  （`colab_remote.stop()`、確認は `colab sessions`）
- 秘密情報（トークン・パスワード・認証コード）をコマンドや `colab --env` に書かない。
  Colab へのログインが切れていたら、人に頼む
- 予想ロジックの数字（`src/keiba/flags.py` の境目・重み、`src/keiba/views.py` のリストの条件）は
  頼まれない限り変えない。変えたほうがよい根拠があれば提案にとどめる
- 評価で未来の情報を使わない（評価する日以降の結果・オッズを入れない）
- コードを変えたら `python3 tests/test_pipeline.py` を回し、「✅ すべて成功」を確かめる
- コミット・push は頼まれたときだけ。`data/shutuba/*_weekend.json` と `flop_explore.csv` は
  コミットしない。push 先は個人アカウント（このリポジトリの git 設定で済んでいる）

## 書き方

- 説明・コメント・レポートは日本語。数字には頭数・レース数を添える
- 文書の言葉は、競馬の用語以外はやさしく（「3着内率」「人気」「市場の見込み」など既存の言い方に合わせる）

## クラウド環境（Antigravity Remote Agents）での実行

- **依存パッケージの導入**: `pip install -r requirements.txt`（未導入のとき）
- **疎通確認**:
  `KEIBA_CLOUD_DIRECT=1 python3 -c "import sys; sys.path.insert(0,'src'); from keiba import fetch; print(fetch.Fetcher().diagnose())"`
- **速報予想**:
  `KEIBA_CLOUD_DIRECT=1 python3 scripts/race_now.py <レース指定> --direct`
- **注意**: クラウド環境でも大量取得はしない（指定レースのみ。レート制御 1秒/req は維持）。手元のローカル端末では引き続き `--direct` / `KEIBA_CLOUD_DIRECT=1` を使わず Colab 経由にする
- **クラウド用軽量リポジトリへの同期（ローカルから実行）**: `python3 scripts/sync_cloud_repo.py`（`data/html/` を除いた約56MBを `iinumac/keiba_cloud` へ同期）
