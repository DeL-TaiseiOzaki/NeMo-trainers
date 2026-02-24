# NeMo Curator

> 最終更新: 2026-01-21

## 基本情報

| 項目 | 内容 |
|------|------|
| バージョン | 1.0.0rc0.dev0 |
| ライセンス | Apache 2.0 |
| 公式ドキュメント | https://docs.nvidia.com/nemo/curator/latest/ |
| GitHub | https://github.com/NVIDIA-NeMo/Curator |
| PyPI | https://pypi.org/project/nemo-curator/ |
| Python | >=3.10, <3.13 |

## 概要

NeMo Curatorは、NVIDIA NeMoエコシステムの一部として、LLMトレーニング用データのGPUアクセラレーテッドキュレーションを行うためのライブラリ。テキスト、画像、動画、音声の4つのモダリティに対応し、ラップトップからマルチノードクラスタまでスケーラブルに動作する。

### 主な特徴

- **マルチモーダル対応**: テキスト、画像、動画、音声
- **GPUアクセラレーション**: NVIDIA RAPIDS (cuDF, cuML, cuGraph) + Ray
- **スケーラビリティ**: 単一GPU - マルチノードクラスタ
- **高性能**: CPU比で16倍高速なファジー重複除去、40%低いTCO

## インストール

```bash
# 基本インストール (uvを使用、NVIDIA PyPIインデックスが必要)
uv pip install --extra-index-url https://pypi.nvidia.com nemo-curator

# モダリティ別インストール
uv pip install --extra-index-url https://pypi.nvidia.com "nemo-curator[text_cuda12]"
uv pip install --extra-index-url https://pypi.nvidia.com "nemo-curator[image_cuda12]"
uv pip install --extra-index-url https://pypi.nvidia.com "nemo-curator[video_cuda12]"
uv pip install --extra-index-url https://pypi.nvidia.com "nemo-curator[audio_cuda12]"
uv pip install --extra-index-url https://pypi.nvidia.com "nemo-curator[all]"

# Dockerコンテナ
docker pull nvcr.io/nvidia/nemo-curator:25.09
```

## アーキテクチャ

### レイヤー構造

```
User Layer:       Pipeline -> ProcessingStage X->Y -> ProcessingStage Y->Z
                        |
Orchestration:    BaseExecutor Interface
                        |
Backend Layer:    XennaExecutor (Production) | RayActorPoolExecutor (Experimental)
                        |
Adaptation:       Xenna Adapter | Ray Actor Adapter
                        |
Execution:        Cosmos-Xenna (Streaming/Batch) | Ray Actor Pool
```

### コアコンポーネント

1. **Task**: パイプラインを流れるデータの基本単位(バッチ)
2. **ProcessingStage**: タスクを受け取り変換を行う処理ユニット
3. **Pipeline**: ステージの集合体、処理フロー全体を定義
4. **Executor**: パイプラインの実行を制御するオーケストレーター

## コア機能

### 1. データパイプライン

```python
from nemo_curator.pipeline import Pipeline
from nemo_curator.core.client import RayClient
from nemo_curator.backends.xenna import XennaExecutor

# Ray クライアントの開始
ray_client = RayClient()
ray_client.start()

# パイプラインの作成
pipeline = Pipeline(
    name="text_curation",
    description="Text data curation pipeline"
)

# ステージの追加
pipeline.add_stage(stage1)
pipeline.add_stage(stage2)

# 実行
executor = XennaExecutor()
results = pipeline.run(executor)
```

### 2. 処理ステージ

```python
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources

class WordCountStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    name = "WordCountStage"
    resources = Resources(cpus=1.0)
    batch_size = 1

    def process(self, task: DocumentBatch) -> DocumentBatch:
        task.data["word_count"] = task.data["text"].str.split().str.len()
        return task
```

### 3. リソース指定

```python
from nemo_curator.stages.resources import Resources

# CPU only
resources = Resources(cpus=1.0)

# Single GPU with memory specification
resources = Resources(cpus=1.0, gpu_memory_gb=10.0)

# Multi-GPU
resources = Resources(cpus=2.0, gpus=2.0)

# Video processing with NVDEC/NVENC
resources = Resources(cpus=1.0, gpus=1.0, nvdecs=1, nvencs=1)
```

## テキストキュレーション機能

### 品質フィルタリング

30以上のヒューリスティックフィルタが利用可能:

```python
from nemo_curator.stages.text.filters import (
    WordCountFilter,           # 単語数フィルタ
    NonAlphaNumericFilter,     # 非英数字比率フィルタ
    SymbolsToWordsFilter,      # シンボル/単語比率フィルタ
    RepeatedLinesFilter,       # 重複行フィルタ
    FastTextLangId,            # 言語識別
    FastTextQualityFilter,     # 品質スコアフィルタ
)
```

### 重複除去

3種類の重複除去方式:

#### ファジー重複除去 (MinHash LSH)

```python
from nemo_curator.stages.deduplication.fuzzy.workflow import FuzzyDeduplicationWorkflow

workflow = FuzzyDeduplicationWorkflow(
    cache_path="/path/to/cache",
    output_path="/path/to/output",
    input_path="/path/to/input",
    char_ngrams=24,      # 推奨: >= 20
    num_bands=20,
    minhashes_per_band=13,
)

workflow.run()
```

### 分類器

```python
from nemo_curator.stages.text.classifiers import (
    DomainClassifier,           # ドメイン分類
    QualityClassifier,          # 品質分類
    AegisClassifier,            # 安全性分類
)
```

## 画像キュレーション

```python
from nemo_curator.stages.image import (
    ImageReaderStage,      # DALI使用の高性能画像読み込み
    ImageEmbeddingStage,   # CLIP埋め込み生成
    AestheticFilterStage,  # 美的品質フィルタ
    NSFWFilterStage,       # NSFW検出
)
```

## 動画キュレーション

```python
from nemo_curator.stages.video import (
    FixedStrideClipping,   # 固定間隔分割
    TransNetV2Clipping,    # シーン検出による分割
    MotionFilter,          # モーションベースフィルタ
    InternVideo2Embedding, # InternVideo2埋め込み
)
```

## 音声キュレーション

```python
from nemo_curator.stages.audio import (
    ASRInferenceStage,     # 自動音声認識
    WERFilterStage,        # Word Error Rate フィルタ
    DurationFilterStage,   # 長さフィルタ
)
```

## 制約・注意点

### 重要な制約

- **Linuxのみサポート**: macOS/Windowsは非対応
- **Python 3.10-3.12のみ**: 3.13以降は未対応
- **GPUはCUDA 12.x必須**: CUDA 11.xは非対応
- **Ray依存**: Daskから完全移行済み

### パフォーマンス特性

- **ファジー重複除去**: 8TB RedPajama v2で16倍高速化 (CPU比)
- **char_ngrams**: >= 20 を推奨（5%の偽陽性防止）

## 本プロジェクトでの使用パターン

### Submoduleとしての参照

本プロジェクトでは `submodules/nemo-curator/` にNeMo Curatorをサブモジュールとして配置。

### 推奨パターン

```python
from nemo_curator.core.client import RayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.backends.xenna import XennaExecutor

with RayClient() as client:
    pipeline = Pipeline(name="my_pipeline")
    results = pipeline.run(XennaExecutor())
```

### 避けるべきパターン

```python
# NG: processでモデルをロードしない
def process(self, task):
    model = load_model(...)  # タスクごとにロード = 非効率

# NG: char_ngrams < 20 の使用
workflow = FuzzyDeduplicationWorkflow(char_ngrams=5)  # 偽陽性多
```

## トラブルシューティング

### エラー: "NeMo-Curator currently only supports Linux systems"

**解決策**: Dockerコンテナを使用
```bash
docker run --gpus all -it nvcr.io/nvidia/nemo-curator:25.09
```

### メモリ不足 (OOM)

**解決策**:
```python
stage.batch_size = 1
stage = stage.with_(resources=Resources(gpu_memory_gb=8.0))
```

## 関連ファイル

- `submodules/nemo-curator/` - NeMo Curatorサブモジュール
- `submodules/nemo-curator/nemo_curator/stages/` - 処理ステージ
- `submodules/nemo-curator/tutorials/` - チュートリアル

## 参考リンク

- [公式ドキュメント](https://docs.nvidia.com/nemo/curator/latest/)
- [GitHub](https://github.com/NVIDIA-NeMo/Curator)
- [NGC Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-curator)
