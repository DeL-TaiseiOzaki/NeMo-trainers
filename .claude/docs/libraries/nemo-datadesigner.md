# NeMo Data Designer

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| バージョン | 0.2.2 |
| ライセンス | Apache 2.0 |
| GitHub | https://github.com/NVIDIA-NeMo/DataDesigner |
| 用途 | 合成データ生成・設計 |

## 概要

NeMo Data Designerは、LLM訓練用の高品質な合成データを生成するためのフレームワーク。データセットの設計、生成、品質管理を統合的に行える。

### 主な特徴

- **合成データ生成**: LLMを使用した高品質データ生成
- **品質管理**: 自動フィルタリングと検証
- **多様性確保**: 多様なデータ分布の生成
- **NeMo統合**: NeMo Curator/RLとの連携

## データ生成パイプライン

### 基本的な流れ

```
シード入力 -> プロンプト生成 -> LLM生成 -> 品質フィルタ -> 出力
```

### 生成パイプラインの定義

```python
from nemo_datadesigner import Pipeline, GenerationStage, FilterStage

pipeline = Pipeline([
    GenerationStage(
        model="gpt-4",
        prompt_template="Generate a {task_type} question about {topic}",
    ),
    FilterStage(
        criteria=["quality", "diversity", "safety"]
    )
])
```

## 生成タスク

### 指示データ生成

```yaml
generation:
  task: instruction
  config:
    topics: ["math", "coding", "reasoning"]
    difficulty_levels: [1, 2, 3, 4, 5]
    num_samples: 10000
```

### 選好データ生成

```yaml
generation:
  task: preference
  config:
    response_pairs: 2
    criteria: ["helpfulness", "harmlessness", "honesty"]
```

### 会話データ生成

```yaml
generation:
  task: conversation
  config:
    turns: [2, 3, 4, 5]
    personas: ["assistant", "expert", "tutor"]
```

## 品質管理

### 自動フィルタリング

```python
from nemo_datadesigner.filters import (
    QualityFilter,
    DiversityFilter,
    SafetyFilter,
    DeduplicationFilter,
)

filters = [
    QualityFilter(threshold=0.8),
    DiversityFilter(min_diversity=0.7),
    SafetyFilter(block_unsafe=True),
    DeduplicationFilter(similarity_threshold=0.9),
]
```

### 検証メトリクス

- **品質スコア**: LLMによる品質評価
- **多様性指標**: n-gram多様性、埋め込み分散
- **安全性チェック**: 有害コンテンツ検出

## NeMo Curator連携

### 生成後のキュレーション

```python
from nemo_curator.pipeline import Pipeline
from nemo_datadesigner import GeneratedDataReader

# 生成データを NeMo Curator で処理
curator_pipeline = Pipeline(name="post_generation")
curator_pipeline.add_stage(GeneratedDataReader("output/"))
curator_pipeline.add_stage(QualityClassifier())
```

## 設定例

### 数学データ生成

```yaml
generation:
  task: math_instruction
  model: "meta-llama/Llama-3.2-70B-Instruct"
  config:
    topics: ["algebra", "geometry", "calculus"]
    difficulty: [3, 4, 5]
    include_solution: true
    solution_format: "step_by_step"
    num_samples: 50000

filters:
  - type: quality
    threshold: 0.85
  - type: correctness
    verifier: symbolic
  - type: diversity
    min_unique_ratio: 0.8
```

### コードデータ生成

```yaml
generation:
  task: code_instruction
  model: "codellama/CodeLlama-34b-Instruct"
  config:
    languages: ["python", "javascript", "rust"]
    task_types: ["implementation", "debugging", "optimization"]
    num_samples: 30000

filters:
  - type: syntax_check
  - type: execution_test
    timeout: 30
```

## 制約・注意点

### 重要な制約

- 生成にはLLM APIアクセスが必要
- 大規模生成には相応のAPI費用
- 品質は元モデルの能力に依存

### ベストプラクティス

- シードデータの品質を確保
- 多段階フィルタリングを使用
- 人手によるサンプル検証を実施

## トラブルシューティング

### 生成品質が低い

**原因**: プロンプトテンプレートが不適切

**解決**:
- Few-shot例を追加
- より詳細な指示を記述
- モデルをアップグレード

### 多様性が不足

**原因**: シードデータの偏り

**解決**:
- シードトピックを拡張
- 温度パラメータを調整
- 多様性フィルタの閾値を上げる

## 関連ファイル

- `submodules/nemo-datadesigner/` - NeMo Data Designerサブモジュール

## 参考リンク

- [GitHub](https://github.com/NVIDIA-NeMo/DataDesigner)
- [合成データ生成論文](https://arxiv.org/abs/2308.12950)
