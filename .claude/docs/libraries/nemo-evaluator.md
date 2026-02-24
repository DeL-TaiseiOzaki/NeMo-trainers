# NeMo Evaluator

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| バージョン | 0.1.59 |
| ライセンス | Apache 2.0 |
| GitHub | https://github.com/NVIDIA-NeMo/Evaluator |
| 用途 | LLMモデル評価・ベンチマーク |

## 概要

NeMo Evaluatorは、LLMモデルの性能を評価するためのベンチマークフレームワーク。標準的なベンチマークスイートの実行と、カスタム評価タスクの定義をサポートする。

### 主な特徴

- **標準ベンチマーク**: MMLU, GSM8K, MATH, HumanEval等
- **カスタム評価**: 独自の評価タスク定義可能
- **分散評価**: マルチGPU/ノードでの並列評価
- **NeMo RL統合**: 訓練中の評価に対応

## サポートベンチマーク

### 推論・知識

| ベンチマーク | 説明 |
|-------------|------|
| MMLU | 多分野知識テスト |
| MMLU-Pro | MMLU強化版 |
| GPQA | 大学院レベルQ&A |
| ARC | 科学的推論 |

### 数学

| ベンチマーク | 説明 |
|-------------|------|
| GSM8K | 小学校レベルの数学 |
| MATH | 高校〜大学レベル数学 |
| AIME | 数学オリンピック問題 |

### コード

| ベンチマーク | 説明 |
|-------------|------|
| HumanEval | Python関数生成 |
| MBPP | Pythonプログラミング |
| LiveCodeBench | 実践的コーディング |

## 基本的な使用方法

### 評価の実行

```bash
uv run python -m nemo_evaluator.evaluate \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --benchmark mmlu \
    --output results/eval
```

### 設定ファイルでの指定

```yaml
evaluation:
  benchmarks:
    - mmlu
    - gsm8k
    - math
  batch_size: 32
  num_fewshot: 5
```

## NeMo RL統合

### 訓練中の評価

```yaml
eval:
  enabled: true
  interval_steps: 100
  benchmarks:
    - gsm8k
    - math
  batch_size: 32
```

### 評価データセットの指定

```python
from nemo_rl.data.datasets.eval_datasets import (
    AIME,
    GPQA,
    MATH,
    MMLU,
    MMLUPro,
)

eval_datasets = [MATH(), AIME()]
```

## カスタム評価

### 評価タスクの定義

```python
from nemo_evaluator.tasks import BaseTask

class CustomTask(BaseTask):
    name = "custom_task"

    def evaluate(self, model, sample):
        response = model.generate(sample["prompt"])
        return self.score(response, sample["answer"])

    def score(self, response, reference):
        # スコアリングロジック
        return {"accuracy": accuracy, "f1": f1}
```

## 評価メトリクス

### 標準メトリクス

- **Accuracy**: 正解率
- **Pass@k**: k回試行での成功率（コード）
- **Exact Match**: 完全一致率
- **BLEU/ROUGE**: テキスト類似度

### カスタムメトリクス

```python
from nemo_evaluator.metrics import BaseMetric

class CustomMetric(BaseMetric):
    def compute(self, predictions, references):
        return {"custom_score": score}
```

## 制約・注意点

### 重要な制約

- 一部ベンチマークはライセンスにより再配布不可
- 大規模評価にはマルチGPU推奨
- Few-shot評価は追加メモリ必要

### パフォーマンス

- バッチ処理による効率化
- vLLMバックエンドで高速推論

## トラブルシューティング

### ベンチマークデータが見つからない

**原因**: データセットがダウンロードされていない

**解決**:
```bash
# HuggingFaceからダウンロード
python -c "from datasets import load_dataset; load_dataset('hendrycks/test')"
```

### メモリ不足

**解決**:
```yaml
evaluation:
  batch_size: 8  # 減らす
  max_length: 2048  # 短く
```

## 関連ファイル

- `submodules/nemo-evaluator/` - NeMo Evaluatorサブモジュール
- `submodules/nemo-rl/nemo_rl/evals/` - NeMo RL評価統合

## 参考リンク

- [GitHub](https://github.com/NVIDIA-NeMo/Evaluator)
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
