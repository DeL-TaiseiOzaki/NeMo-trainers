# NeMo Gym

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| バージョン | 0.1.1 |
| ライセンス | Apache 2.0 |
| GitHub | https://github.com/NVIDIA-NeMo/Gym |
| 用途 | LLM強化学習用の環境・報酬システム |

## 概要

NeMo Gymは、NeMo RLと連携してLLMの強化学習訓練に必要な環境と報酬関数を提供するライブラリ。数学推論、コード生成、一般的なタスクなど、様々なドメインの評価環境を提供する。

### 主な特徴

- **NeMo RL統合**: シームレスな環境連携
- **マルチドメイン**: 数学、コード、一般タスク対応
- **カスタマイズ可能**: 独自の報酬関数定義が可能
- **スケーラブル**: Ray Actorベースの分散評価

## 組み込み環境

### MathEnvironment

数学的推論タスクの評価:

```python
from nemo_gym.environments import MathEnvironment

env_config = {
    "verifier_type": "symbolic",  # または "neural"
    "timeout": 30,
    "max_retries": 3
}

env = MathEnvironment(env_config)
```

**対応ベンチマーク**:
- GSM8K
- MATH
- AIME

### CodeEnvironment

コード生成と実行の評価:

```python
from nemo_gym.environments import CodeEnvironment

env_config = {
    "sandbox": "docker",
    "timeout": 60,
    "memory_limit": "1g"
}

env = CodeEnvironment(env_config)
```

### RewardModelEnvironment

訓練済み報酬モデルによる評価:

```yaml
env:
  reward_model:
    enabled: true
    model_name: "path/to/reward/model"
    precision: "bfloat16"
```

## 報酬関数

### 組み込み報酬

```python
from nemo_gym.rewards import (
    BinaryReward,        # 正解/不正解の二値報酬
    GradedReward,        # 段階的な報酬
    ProcessReward,       # 過程重視の報酬
)
```

### カスタム報酬の定義

```python
from nemo_gym.rewards.base import BaseReward

class CustomReward(BaseReward):
    def compute(self, response: str, reference: str) -> float:
        # カスタム報酬ロジック
        return score
```

## NeMo RLとの統合

### 環境の登録

```python
from nemo_rl.environments.utils import register_env

register_env(
    env_name="custom_math",
    actor_class_fqn="nemo_gym.environments.MathEnvironment"
)
```

### GRPO設定での使用

```yaml
env:
  env_name: "math"
  config:
    verifier_type: "symbolic"
    timeout: 30
```

## 制約・注意点

### 重要な制約

- NeMo RL 0.4.0+ が必要
- コード実行環境にはDockerが必要
- 一部の数学検証にSymPyが必要

### パフォーマンス特性

- Ray Actorによる並列評価
- バッチ処理による効率化

## 関連ファイル

- `submodules/nemo-gym/` - NeMo Gymサブモジュール
- `submodules/nemo-gym/nemo_gym/environments/` - 環境実装
- `submodules/nemo-gym/nemo_gym/rewards/` - 報酬関数

## 参考リンク

- [GitHub](https://github.com/NVIDIA-NeMo/Gym)
- [NeMo RL ドキュメント](https://docs.nvidia.com/nemo/rl/latest/index.html)
