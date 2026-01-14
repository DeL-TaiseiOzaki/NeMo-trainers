# Transformer Engine

> 最終更新: 2026-01-03

## 基本情報

| 項目 | 内容 |
|------|------|
| バージョン | 2.8.0 |
| ライセンス | Apache 2.0 |
| 公式ドキュメント | https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html |
| GitHub | https://github.com/NVIDIA/TransformerEngine |
| PyPI | https://pypi.org/project/transformer-engine/ |

## 概要

NVIDIA Transformer Engine は、Transformer モデルの FP8 トレーニングを可能にするライブラリ。
Hopper (H100) 以降の GPU で FP8 精度を活用し、高速化とメモリ効率化を実現する。

## インストール

### uv を使用（推奨）

```bash
uv add transformer_engine[pytorch]
```

### pyproject.toml の設定

```toml
[tool.uv]
no-build-isolation-package = [
    "transformer-engine-torch",
    "transformer-engine",
]

override-dependencies = [
    "transformer-engine[pytorch]==2.8.0",
]

[tool.uv.extra-build-dependencies]
transformer-engine = [{ requirement = "torch", match-runtime = true }]
transformer-engine-torch = [{ requirement = "torch", match-runtime = true }]
```

## コア機能

### 機能1: FP8 トレーニング

FP8 精度での混合精度トレーニングを提供。

```python
import transformer_engine.pytorch as te

# FP8 Linear層
linear = te.Linear(in_features, out_features)

# FP8 コンテキストマネージャー
with te.fp8_autocast(enabled=True):
    output = model(input)
```

### 機能2: Fused Attention

効率的な Attention 実装を提供。

```python
from transformer_engine.pytorch import DotProductAttention

attention = DotProductAttention(
    num_attention_heads=32,
    kv_channels=128,
    attention_dropout=0.1,
)
```

## 制約・注意点

### ⚠️ 重要な制約

- **GPU 要件**: FP8 は Hopper (H100) 以降でのみ利用可能
- **Python バージョン**: Python 3.12+ 対応（3.13 も可）
- **CUDA バージョン**: CUDA 12.x 推奨
- **ソースビルド必須**: Python 3.13 など一部環境では wheel が無くソースビルドが必要

### システム依存関係

ソースビルド時に以下のシステムライブラリが必要：

| ライブラリ | パッケージ名 (Ubuntu) | 用途 |
|-----------|---------------------|------|
| CUDA Toolkit | `cuda-toolkit-12-x` | CUDA 開発環境 |
| cuDNN | `cudnn-cuda-12` | Deep Learning primitives |
| NCCL | `libnccl-dev`, `libnccl2` | Multi-GPU 通信 |

### 他ライブラリとの互換性

- **flash-attn**: バージョン 2.8.1 を推奨（TE + vLLM 両方と互換）
- **torch**: 2.9.0 が nemo-rl 標準
- **vllm**: 0.11.2 と互換

## トラブルシューティング

### エラー: "ModuleNotFoundError: No module named 'hatchling'"

**原因**: `--no-build-isolation` 使用時に hatchling が見つからない

**解決策**:
```toml
# pyproject.toml
[tool.uv.extra-build-dependencies]
nemo-trainers = ["hatchling"]
```

CLI で `--no-build-isolation` フラグを使わず、`pyproject.toml` の設定に任せる：
```bash
# NG
uv add --no-build-isolation transformer_engine[pytorch]

# OK
uv add transformer_engine[pytorch]
```

### エラー: "Could not find a package configuration file provided by 'CUDAToolkit'"

**原因**: CUDA Toolkit がインストールされていない、または CMake が検出できない

**解決策**:
```bash
# CUDA 環境変数を確認
echo $CUDA_HOME
nvcc --version

# 環境変数を設定（必要に応じて）
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
```

### エラー: "fatal error: nccl.h: No such file or directory"

**原因**: NCCL 開発ヘッダーがインストールされていない

**解決策**:
```bash
sudo apt-get update
sudo apt-get install -y libnccl-dev libnccl2
```

### エラー: "transformer-engine @ git+https://..." からビルド失敗

**原因**: 依存関係チェーンが GitHub ソースを参照している

**解決策**: `override-dependencies` で PyPI バージョンを強制
```toml
# pyproject.toml
[tool.uv]
override-dependencies = [
    "transformer-engine[pytorch]==2.8.0",
]
```

### エラー: "The package does not have an extra named 'pytorch'"

**原因**: transformer-engine のメタパッケージ構造の問題（無視して良い）

**解決策**: 警告は無視可能。`transformer-engine-torch` が正しくインストールされていれば OK

## 本プロジェクトでの使用パターン

### nemo-rl との統合

nemo-rl は `automodel` および `mcore` の optional dependencies で transformer-engine を使用：

```yaml
# config 例
policy:
  dtensor_cfg:
    use_fp8: true  # FP8 有効化
```

### 推奨パターン

- nemo-rl の標準バージョン（2.8.0）を使用
- `override-dependencies` でバージョンを固定
- ソースビルドが必要な場合はシステム依存関係を事前にインストール

## 関連ファイル

- `submodules/nemo-rl/pyproject.toml` - nemo-rl での TE 設定
- `pyproject.toml` - 本プロジェクトでの設定

## 参考リンク

- [Transformer Engine Documentation](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html)
- [NeMo RL GitHub](https://github.com/NVIDIA-NeMo/RL)
- [TransformerEngine GitHub Issues](https://github.com/NVIDIA/TransformerEngine/issues)
