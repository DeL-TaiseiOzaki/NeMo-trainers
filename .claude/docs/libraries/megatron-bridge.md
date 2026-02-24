# Megatron Bridge

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| ライセンス | Apache 2.0 |
| 用途 | Megatron-LM と NeMo の統合ブリッジ |
| 依存 | Megatron-Core, NeMo Framework |

## 概要

Megatron Bridgeは、NVIDIA Megatron-LMの高性能並列化機能をNeMoエコシステムで利用するためのブリッジライブラリ。100B+パラメータモデルの効率的な訓練を可能にする。

### 主な特徴

- **6D並列化**: TP/PP/CP/SP/EP/FSDP の完全サポート
- **チェックポイント変換**: Megatron ⇔ HuggingFace 相互変換
- **推論最適化**: CUDA Graph、FP8サポート
- **NeMo RL統合**: ポリシー訓練バックエンドとして利用可能

## 並列化サポート

### Tensor Parallelism (TP)

モデルの層を複数GPUに分割:

```yaml
policy:
  megatron_cfg:
    tensor_model_parallel_size: 4
```

### Pipeline Parallelism (PP)

モデルを層単位で分割:

```yaml
policy:
  megatron_cfg:
    pipeline_model_parallel_size: 2
    virtual_pipeline_model_parallel_size: 4  # Interleaved PP
```

### Context Parallelism (CP)

長いシーケンスを複数GPUで並列処理:

```yaml
policy:
  megatron_cfg:
    context_parallel_size: 2
```

### Expert Parallelism (EP)

MoEモデルのエキスパート分散:

```yaml
policy:
  megatron_cfg:
    expert_model_parallel_size: 4
```

## チェックポイント変換

### Megatron -> HuggingFace

```bash
uv run python examples/converters/convert_megatron_to_hf.py \
    --config results/grpo/step_170/config.yaml \
    --megatron-ckpt-path results/grpo/step_170/policy/weights/iter_0000000 \
    --hf-ckpt-path results/grpo/hf
```

### HuggingFace -> Megatron

```bash
uv run python examples/converters/convert_hf_to_megatron.py \
    --model-name meta-llama/Llama-3.2-3B-Instruct \
    --output-path /path/to/megatron/checkpoint
```

## 推論最適化

### CUDA Graphs

```yaml
policy:
  generation:
    backend: megatron
    mcore_generation_config:
      num_cuda_graphs: 16
      max_tokens: 16384
```

### FP8 量子化

```yaml
policy:
  megatron_cfg:
    fp8: true
    fp8_margin: 0
    fp8_format: hybrid
```

## NeMo RL統合

### ポリシーバックエンドとして使用

```yaml
policy:
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 4
    pipeline_model_parallel_size: 2
  generation:
    backend: megatron
```

**優先度**: DTensorとMegatron両方有効時はMegatronが優先

## 制約・注意点

### 重要な制約

- サブモジュール初期化必須: `git submodule update --init --recursive`
- PP使用時はDynamic Batching未サポート
- FP8は Hopper/Ada 以降のGPU必要

### 必要なハードウェア

- TP: GPU数 >= tensor_model_parallel_size
- PP: GPU数 >= pipeline_model_parallel_size
- 合計GPU数 = TP × PP × DP

## トラブルシューティング

### ModuleNotFoundError: No module named 'megatron'

**解決**:
```bash
git submodule update --init --recursive
NRL_FORCE_REBUILD_VENVS=true uv run examples/run_grpo.py
```

### PP + CP の組み合わせエラー

**原因**: PP と CP の同時使用に制限あり
**解決**: どちらか一方のみ使用

## 関連ファイル

- `submodules/megatron-bridge/` - Megatron Bridgeサブモジュール
- `submodules/nemo-rl/nemo_rl/models/megatron/` - Megatron統合コード

## 参考リンク

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [Megatron-Core](https://github.com/NVIDIA/Megatron-Core)
- [NeMo Framework](https://github.com/NVIDIA/NeMo)
