# NeMo RL

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| バージョン | 0.5.0rc0 |
| ライセンス | Apache 2.0 |
| 公式ドキュメント | https://docs.nvidia.com/nemo/rl/latest/index.html |
| GitHub | https://github.com/NVIDIA-NeMo/RL |
| PyPI | nemo-rl (pip installable) |
| NGC Container | nvcr.io/nvidia/nemo-rl:v0.4.0 |

## 概要

NeMo RL は NVIDIA NeMo Framework の一部として開発されたオープンソースのポストトレーニングライブラリ。LLM（大規模言語モデル）や VLM（視覚言語モデル）向けの強化学習手法を、1 GPU から数千 GPU まで柔軟にスケーリングできる設計。

### 主な特徴

- **柔軟性**: モジュラー設計で容易なカスタマイズと統合
- **Ray ベースの効率的リソース管理**: 異なるハードウェア構成に対応
- **Hackable**: 研究プロトタイプ用のネイティブ PyTorch パス
- **高性能**: Megatron Core による大規模モデルの並列化サポート
- **HuggingFace 統合**: 事前学習済みモデルの容易な活用

## インストール

```bash
# リポジトリのクローン（サブモジュール含む）
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
cd nemo-rl

# uv を使用した仮想環境作成
uv venv

# 実行（uv run を使用）
uv run python examples/run_grpo_math.py
```

### 必要な環境変数

```bash
export HF_HOME=/path/to/huggingface/cache
export WANDB_API_KEY=your_wandb_key
export HF_DATASETS_CACHE=/path/to/datasets/cache  # オプション

# Llama モデル使用時
huggingface-cli login
```

## サポートアルゴリズム

### 1. GRPO (Group Relative Policy Optimization)

数学的推論タスクで実績のある主要アルゴリズム。

```python
# 基本的な起動コマンド
uv run python examples/run_grpo_math.py

# カスタム設定
uv run python examples/run_grpo_math.py \
  --config examples/configs/grpo_math_1B.yaml \
  cluster.gpus_per_node=8
```

**損失関数**:
```
L(theta) = E[min(r*A, clip(r, 1-eps, 1+eps)*A)] - beta * D_KL(pi_theta || pi_ref)
```

**主要パラメータ**:
- `num_prompts_per_step`: ステップあたりのプロンプト数
- `num_generations_per_prompt`: プロンプトあたりの生成数
- `ratio_clip_eps`: PPO スタイルのクリッピング閾値
- `kl_penalty_coeff`: KL ペナルティ係数

### 2. DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization)

GRPO を拡張した安定的な RL 訓練アルゴリズム。

**4つの改良点**:
1. **Clip-Higher**: エントロピー崩壊の防止
2. **Dynamic Sampling**: 訓練効率と安定性の向上
3. **Token-Level Policy Gradient Loss**: 長い CoT シナリオ向け
4. **Overlong Reward Shaping**: 報酬ノイズの低減

```yaml
grpo:
  use_dynamic_sampling: true
  batch_multiplier: 3
  reward_shaping:
    enabled: true
    overlong_buffer_length: 4096
```

### 3. SFT (Supervised Fine-Tuning)

教師ありファインチューニング。

```bash
uv run python examples/run_sft.py
```

**サポートデータセット**:
- SQuAD
- OpenAssistant
- OpenMathInstruct-2
- ResponseDataset（カスタム JSONL）
- OpenAI 形式（ツールコール対応）

**LoRA サポート** (DTensor v2 / Megatron):
```yaml
policy:
  dtensor_cfg:
    lora_cfg:
      enabled: true
      dim: 8
      alpha: 32
```

### 4. DPO (Direct Preference Optimization)

選好データを用いた RL-free アライメント。

```bash
uv run python examples/run_dpo.py
```

### 5. RM (Reward Model) Training

Bradley-Terry 報酬モデルの訓練。

```bash
uv run python examples/run_rm.py
```

### 6. On-policy Distillation

学生モデルがオンポリシーでシーケンスを生成し、教師モデルと KL で整列。

```bash
uv run python examples/run_distillation_math.py
```

## アーキテクチャ

### 分散訓練の抽象化

```
+-----------------------------------------------------------------+
|                    Single Controller                             |
|              (Python main process - Ray)                         |
+-------------+---------------------------------------------------+
              |
    +---------+---------+
    v                   v
+------------+   +------------+
| Virtual    |   | Virtual    |
| Cluster A  |   | Cluster B  |
| (Policy)   |   | (Gen/Env)  |
+-----+------+   +-----+------+
      |                |
      v                v
+------------+   +------------+
| Worker     |   | Worker     |
| Group      |   | Group      |
| (HF/Mcore) |   | (vLLM)     |
+------------+   +------------+
```

### RayVirtualCluster

GPU/CPU リソースの論理的な分離を提供:

```python
class RayVirtualCluster:
    """
    Ray placement groups を使用した仮想分散クラスタ。
    - Bundle: リソース割り当て単位（例: 1ノード4GPU）
    - Worker: 計算を実行するプロセス
    - Colocation: 複数 WorkerGroup のリソース共有
    """
```

### RayWorkerGroup

並列実行される Ray Actor のグループ管理:

```python
class RayWorkerGroup:
    """
    分散 Ray worker プロセスのグループ管理。
    - Worker の作成と配置
    - 分散訓練環境変数の設定（rank, world_size 等）
    - 並列メソッド実行と結果収集
    """
```

## Training Backends

### DTensor (FSDP2)

PyTorch ネイティブの次世代分散訓練:

```yaml
policy:
  dtensor_cfg:
    enabled: true
    tensor_parallel_size: 2
    sequence_parallel: true
    activation_checkpointing: true
```

**サポート並列化**:
- FSDP2 (Fully Sharded Data Parallel)
- TP (Tensor Parallelism)
- SP (Sequence Parallelism)
- CP (Context Parallelism)

### Megatron

NVIDIA の高性能訓練フレームワーク (100B+ パラメータ向け):

```yaml
policy:
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 4
    pipeline_model_parallel_size: 2
    context_parallel_size: 2
```

**サポート並列化**: 6D (TP/PP/CP/SP/EP/FSDP)

**優先度**: Megatron > DTensor（両方有効時）

## Generation Backends

### vLLM

高スループット推論エンジン:

```yaml
policy:
  generation:
    backend: vllm
    vllm_cfg:
      tensor_parallel_size: 2
      gpu_memory_utilization: 0.8
      max_model_len: 16384
```

### Megatron Inference

訓練と推論間の重み変換不要:

```yaml
policy:
  generation:
    backend: megatron
    mcore_generation_config:
      buffer_size_gb: 20
      num_cuda_graphs: 16
      max_tokens: 16384
```

## Environment Integration

### 組み込み環境

| 環境 | 用途 |
|------|------|
| MathEnvironment | 数学的推論タスクの評価 |
| CodeEnvironment | コード生成と実行の評価 |
| CodeJaccardEnvironment | テキスト類似度ベースの報酬 |
| RewardModelEnvironment | 訓練済み報酬モデルによるスコアリング |

### カスタム環境の登録

```python
from nemo_rl.environments.utils import register_env

register_env(
    env_name="my_custom_env",
    actor_class_fqn="my_module.MyEnvironmentActor"
)
```

## パフォーマンス最適化

### Sequence Packing

可変長シーケンスを効率的にパック（2-3倍の高速化）:

```yaml
policy:
  sequence_packing:
    enabled: true
    train_mb_tokens: 2048
    algorithm: "modified_first_fit_decreasing"
```

### Dynamic Batching

類似長のシーケンスをグループ化:

```yaml
policy:
  dynamic_batching:
    enabled: true
    train_mb_tokens: 4096
    sequence_length_round: 64
```

**注意**: Sequence Packing と Dynamic Batching は排他的

### FP8 訓練

Megatron Core の FP8 訓練と vLLM の FP8 生成をサポート:

```yaml
policy:
  megatron_cfg:
    fp8: true
  generation:
    vllm_cfg:
      quantization: fp8
```

## チェックポイント管理

### 保存形式

| 形式 | 用途 |
|------|------|
| Torch DCP | 効率的な中間チェックポイント |
| HuggingFace | 推論・評価用 |
| Megatron | Megatron 継続訓練用 |

### 変換

```bash
# DCP -> HuggingFace
uv run python examples/converters/convert_dcp_to_hf.py \
    --config results/grpo/step_170/config.yaml \
    --dcp-ckpt-path results/grpo/step_170/policy/weights/ \
    --hf-ckpt-path results/grpo/hf

# Megatron -> HuggingFace
uv run --extra mcore python examples/converters/convert_megatron_to_hf.py \
    --config results/grpo/step_170/config.yaml \
    --megatron-ckpt-path results/grpo/step_170/policy/weights/iter_0000000 \
    --hf-ckpt-path results/grpo/hf
```

## 制約・注意点

### 重要な制約

- **Python 3.12+** が必要
- **uv** によるパッケージ管理（pip 直接使用禁止）
- サブモジュール初期化必須: `git submodule update --init --recursive`
- DTensor + CP では Sequence Packing 未サポート (WIP)
- Megatron + PP では Dynamic Batching 未サポート

### メモリ断片化対策

FlashAttention2 非対応モデルでの OOM 対策:

```bash
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 uv run python examples/run_dpo.py
```

## 本プロジェクトでの使用パターン

### 推奨パターン

```python
# GRPO 訓練の基本構造
# examples/run_grpo_math.py を参照

# uv run を使用（推奨）
uv run python script.py
```

### 避けるべきパターン

```python
# 仮想環境の直接アクティベート（非推奨）
source .venv/bin/activate  # NG
```

## トラブルシューティング

### エラー: "CUDA out of memory"

**原因**: バッチサイズまたはシーケンス長が大きすぎる

**解決策**:
```yaml
policy:
  sequence_packing:
    enabled: true
  train_global_batch_size: 32  # 減らす
```

### エラー: "Ray connection failed"

**原因**: Ray クラスタ未初期化

**解決策**:
```bash
sbatch --nodes=2 ray.sub
```

### サブモジュール未初期化エラー

```
ModuleNotFoundError: No module named 'megatron'
```

**解決**:
```bash
git submodule update --init --recursive
NRL_FORCE_REBUILD_VENVS=true uv run examples/run_grpo.py
```

## 関連ファイル（本プロジェクト）

- `submodules/nemo-rl/` - NeMo RL ソースコード
- `submodules/nemo-rl/examples/` - 実行スクリプト例
- `submodules/nemo-rl/examples/configs/` - 設定ファイル例
- `submodules/nemo-gym/` - 環境ライブラリ

## 参考リンク

- [公式ドキュメント](https://docs.nvidia.com/nemo/rl/latest/index.html)
- [GitHub リポジトリ](https://github.com/NVIDIA-NeMo/RL)
- [GRPO 論文](https://arxiv.org/abs/2402.03300)
- [DAPO 論文](https://arxiv.org/pdf/2503.14476)
- [DPO 論文](https://arxiv.org/pdf/2305.18290)
