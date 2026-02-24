# NeMo AutoModel

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| ライセンス | Apache 2.0 |
| 用途 | モデル自動ロード・変換ユーティリティ |
| 依存 | HuggingFace Transformers, NeMo Framework |

## 概要

NeMo AutoModelは、HuggingFaceモデルをNeMoエコシステムで簡単に利用するための自動ロード・変換ユーティリティ。モデルアーキテクチャの自動検出と適切なバックエンドへの変換を行う。

### 主な特徴

- **自動検出**: モデルアーキテクチャの自動識別
- **シームレス変換**: HuggingFace -> NeMo/Megatron
- **チェックポイント管理**: 効率的な保存・復元
- **マルチバックエンド**: DTensor/Megatron両対応

## サポートモデル

### LLMアーキテクチャ

| モデル | DTensor | Megatron |
|--------|---------|----------|
| LLaMA 2/3 | OK | OK |
| Qwen 2/2.5 | OK | OK |
| Mistral | OK | OK |
| Gemma 2 | OK | OK |
| Phi-3 | OK | - |

### VLMアーキテクチャ

| モデル | DTensor | Megatron |
|--------|---------|----------|
| LLaVA | OK | - |
| Qwen2-VL | OK | - |

## 基本的な使用方法

### モデルのロード

```python
from nemo_automodel import AutoModelForCausalLM

# HuggingFaceモデルの自動ロード
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    torch_dtype="bfloat16"
)
```

### NeMo RL での使用

```yaml
policy:
  model_name: "meta-llama/Llama-3.2-3B-Instruct"
  tokenizer:
    name: "meta-llama/Llama-3.2-3B-Instruct"
```

## チェックポイント変換

### DCP (Distributed Checkpoint) -> HuggingFace

```bash
uv run python examples/converters/convert_dcp_to_hf.py \
    --config results/grpo/step_170/config.yaml \
    --dcp-ckpt-path results/grpo/step_170/policy/weights/ \
    --hf-ckpt-path results/grpo/hf
```

### AutoModel チェックポイント

```python
from nemo_rl.utils.automodel_checkpoint import AutoModelCheckpoint

# 保存
checkpoint = AutoModelCheckpoint(model, optimizer)
checkpoint.save("/path/to/checkpoint")

# 復元
checkpoint.load("/path/to/checkpoint")
```

## 設定オプション

### DTensor バックエンド

```yaml
policy:
  model_name: "Qwen/Qwen2.5-7B-Instruct"
  dtensor_cfg:
    enabled: true
    tensor_parallel_size: 2
```

### Megatron バックエンド

```yaml
policy:
  model_name: "meta-llama/Llama-3.2-3B-Instruct"
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 4
```

## 制約・注意点

### 重要な制約

- HuggingFace Transformers 4.40+ 必要
- 一部モデルはMegatron未対応
- VLMはDTensorのみサポート

### キャッシュ管理

```bash
export HF_HOME=/path/to/huggingface/cache
export HF_DATASETS_CACHE=/path/to/datasets/cache
```

## トラブルシューティング

### モデルが見つからない

**原因**: HuggingFace認証が必要なモデル

**解決**:
```bash
huggingface-cli login
```

### アーキテクチャ未対応エラー

**原因**: サポートされていないモデルアーキテクチャ

**解決**: サポートモデル一覧を確認、または手動変換

## 関連ファイル

- `submodules/nemo-automodel/` - NeMo AutoModelサブモジュール
- `submodules/nemo-rl/nemo_rl/utils/automodel_checkpoint.py` - チェックポイント管理

## 参考リンク

- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [NeMo Framework](https://github.com/NVIDIA/NeMo)
