# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

**NeMo Trainers** - NVIDIA NeMo Framework をサブモジュールとして統合した LLM 統一トレーニングフレームワーク。
単一コマンド `uv run trainer.py --config <config>` で全ての学習アルゴリズムを実行可能。

**対応アルゴリズム**: GRPO（強化学習）, DPO（選好学習）, SFT（ファインチューニング）, Pretrain（事前学習）

**バックエンド**: DTensor（FSDP2）または Megatron（Megatron-Core）を config で選択

## 言語設定

- **思考・推論**: 英語で行う
- **コード**: 英語（変数名，関数名，コメント，docstring）
- **ユーザーとのやり取り**: 日本語で出力

## アーキテクチャ

```
trainer.py                     # 統一エントリーポイント（algorithm検出→ルーティング）
    ↓
nemo-trainers/                 # アルゴリズムラッパー（Python パッケージ）
├── sft.py                     # SFT: nemo_rl.algorithms.sft.sft_train をラップ
├── grpo.py                    # GRPO: nemo_rl.algorithms.grpo.grpo_train をラップ
├── dpo.py                     # DPO: nemo_rl.algorithms.dpo.dpo_train をラップ
├── pretrain.py                # Pretrain: NeMo AutoModel / Megatron-Bridge
└── utils.py                   # configure_backend() でバックエンド設定を管理
    ↓
submodules/                    # Git サブモジュール（NeMo 各ツール）
├── nemo-rl/                   # GRPO/DPO/SFT 実装
├── nemo-automodel/            # DTensor バックエンド
└── megatron-bridge/           # Megatron バックエンド
```

**データフロー**: config YAML → trainer.py → algorithm wrapper → NeMo submodule

## よく使うコマンド

```bash
# 環境セットアップ
git submodule update --init --recursive  # サブモジュール初期化
uv sync                                   # 依存関係インストール
uv sync --all-extras                      # 開発依存含む全インストール

# データ準備（学習前に必須）
./scripts/prepare_data.sh nvidia/OpenMathInstruct-2   # GRPO用
./scripts/prepare_data.sh squad                        # SFT用
./scripts/prepare_data.sh nvidia/HelpSteer3            # DPO用
./scripts/prepare_data.sh <dataset> --max-samples 1000 # サンプル数制限

# 学習実行（全アルゴリズム共通）
uv run trainer.py --config configs/grpo_qwen2.5_1.5b_math.yaml
uv run trainer.py --config configs/sft_llama3_8b.yaml
uv run trainer.py --config configs/dpo_llama3_8b_helpsteer.yaml
uv run trainer.py --config configs/pretrain_llama3_8b_dtensor.yaml

# CLI オーバーライド
uv run trainer.py --config <config> cluster.gpus_per_node=4 grpo.max_num_steps=50000

# 評価
./scripts/eval.sh configs/eval_math.yaml

# リント・フォーマット
ruff check .
ruff format .

# サブモジュール更新
git submodule update --remote                    # 全サブモジュール
git submodule update --remote submodules/nemo-rl # 特定のみ
```

## 設定ファイル形式

全ての config は同一構造。`algorithm` と `backend` で学習方式を指定：

```yaml
algorithm: grpo    # sft, grpo, dpo, pretrain のいずれか
backend: dtensor   # dtensor (FSDP2) または megatron (Megatron-Core)

grpo:              # アルゴリズム固有設定
  num_prompts_per_step: 32
  max_num_steps: 100000

policy:            # モデル・学習設定
  model_name: Qwen/Qwen2.5-1.5B
  train_global_batch_size: 64
  dtensor_cfg: ...   # または megatron_cfg

data:              # ローカル JSONL を指定（HuggingFace ID は不可）
  dataset_path: "data/datasets/openmathinstruct2/train.jsonl"

cluster:           # GPU/ノード設定
  gpus_per_node: 8
  num_nodes: 1

checkpointing:     # チェックポイント設定
logger:            # W&B 等のロギング設定
```

## ディレクトリ構造

```
configs/              # YAML設定（命名: {algorithm}_{model}_{task}.yaml）
nemo-trainers/        # アルゴリズムラッパー（Pythonパッケージ）
submodules/           # NeMo Gitサブモジュール
data/                 # データセット（datasets/に保存，gitignore）
scripts/              # ユーティリティスクリプト
outputs/              # チェックポイント・ログ
environments/         # カスタム報酬環境（GRPO用）
```

---

## 開発方針

### コーディング原則
- **シンプルさを最優先** - 複雑なコードより読みやすいコードを選ぶ
- **単一責任** - 1つの関数/クラスは1つのことだけを行う
- **早期リターン** - ネストを浅く保つ
- **型ヒント必須** - すべての関数に型アノテーション
- **英語でコーディング** - 変数名，関数名，コメント，docstringはすべて英語

### ライブラリ管理
- **uvを使用**（pip直接使用は禁止）
- 依存関係は `pyproject.toml` で管理
- 各ライブラリの機能・制約を `.claude/docs/libraries/` に文書化
- ライブラリ間の依存関係・競合に注意

### 情報収集
- **最新情報はWeb検索を活用** - ライブラリの仕様変更，ベストプラクティスは常に確認
- 公式ドキュメント，GitHub Issues，Discussionsを参照
- 不明点は推測せず，必ず調査する

---

## Claude Code 拡張機能

### Agents（自動委譲）

| エージェント | 用途 | トリガー例 |
|-------------|------|-----------|
| **code-reviewer** | コード変更後のレビュー | 「レビューして」「チェックして」 |
| **lib-researcher** | ライブラリ調査・文書化 | 「このライブラリについて調べて」 |
| **debugger** | エラー調査・修正 | 「エラーが出た」「動かない」 |
| **refactorer** | リファクタリング | 「シンプルにして」「整理して」 |

### Commands（明示的呼び出し）

| コマンド | 用途 |
|---------|------|
| `/research-lib` | ライブラリを調査してドキュメント化 |
| `/simplify` | 指定コードをシンプルにリファクタリング |
| `/update-design` | 会話から設計ドキュメントを更新 |
| `/update-lib-docs` | ライブラリドキュメントを最新化 |

---

## ドキュメント参照

@.claude/docs/DESIGN.md を参照（設計決定・アーキテクチャ・実装方針）

@.claude/docs/libraries/ を参照（各ライブラリの機能・制約・使用パターン）

## 記憶の整理（自動）

会話中に以下が発生したら，即座に適切な場所に記録する：

| 検出したら | 記録先 |
|-----------|--------|
| 設計決定・方針決定 | `.claude/docs/DESIGN.md` |
| ライブラリの制約発見 | `.claude/docs/libraries/{name}.md` |
| プロジェクト固有のルール | この `CLAUDE.md` に追記 |

記録後は「📝 記録しました」のように簡潔に報告する。

## 注意事項

- データは必ずローカル JSONL に準備してから学習（HuggingFace ID 直接指定は不可）
- system_prompt は YAML 内にインライン記述，chat template は tokenizer 組み込みを使用
- サブモジュールの変更は上流リポジトリに影響するため慎重に
