# 大規模言語モデル（LLM）講義 - Databricks ハンズオン（2026年版）

大学の講義（90分）で使う、Databricks 上で LLM を動かすハンズオン教材です。Foundation Model API の基本から、Structured Output、Function Calling とエージェントループ、オープンモデルのファインチューニング、MLflow による評価までを扱います。

> 2025年版は [`v2025` タグ](../../tree/v2025) から参照できます。

## 構成

| Exercise | 内容 | 実行環境 | 目安 |
|---|---|---|---|
| 1 | Chat Completion API の基本、システムプロンプト、Temperature、推論モデルの `reasoning_effort` | サーバーレス（CPU）環境バージョン 6 | 約3分 |
| 2 | Structured Output による情報抽出、SQL の AI 関数（`ai_query` / `ai_classify` / `ai_extract`）でテーブルを一括処理 | サーバーレス（CPU）環境バージョン 6 | 約2.5分 |
| 3 | Function Calling、ツールを繰り返し呼ぶエージェントループ | サーバーレス（CPU）環境バージョン 6 | 約3.5分 |
| 4 | Hugging Face の小型モデル（Gemma 3 270M）を GPU で動かす | AI Runtime（GPU: A10）ベース環境 AI v6 | 約4分 |
| 5 | LoRA ファインチューニング（「ござる」口調に変える） | AI Runtime（GPU: A10）ベース環境 AI v6 | 約5.5分 |
| 6 | MLflow でファインチューニング前後のモデルを評価・比較し、Unity Catalog に登録 | AI Runtime（GPU: A10）ベース環境 AI v6 | 約9分 |
| 7（おまけ） | LLM が書いた原稿を、日本語 TTS の Irodori-TTS で読み上げる。ボイスデザインと、蒸留モデル（40→4ステップ）の比較 | AI Runtime（GPU: A10）ベース環境 AI v6 | 約4分 |

目安は 2026年12月4日に Free Edition で上から通しで実行したときの時間です（ライブラリのインストールを含む）。

## 実行環境

### Exercise 1〜3（Free Edition でそのまま動く）
1. [Databricks Free Edition](https://www.databricks.com/jp/learn/free-edition) に登録する
2. このリポジトリをワークスペースに取り込む（「ワークスペース」→「作成」→「Git フォルダー」に `https://github.com/hiouchiy/llm-on-databricks` を指定）
3. ノートブックを開き、コンピュートで **サーバーレス** を選ぶ。右側の「環境」パネルで **環境バージョン 6** を選ぶ

### Exercise 4〜7（GPU が必要）
- コンピュートで **サーバーレス GPU（AI Runtime）**、アクセラレータ **A10**、ベース環境 **AI v6** を選ぶ
- Free Edition では、**LinkedIn で本人確認したアカウントだけ** が AI Runtime を使えます。本人確認していない場合は、講義中は講師のデモを見て、あとで各自実行してください
- Hugging Face のトークンは不要です（`unsloth/gemma-3-270m-it` はライセンス同意なしで取得できます）
- Exercise 6 は Exercise 5 で保存したアダプターを使います。Exercise 5 を実行していない場合は、リポジトリ同梱の `gemma-3-270m-finetuned/` を使います
- Exercise 7 は [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（MIT）の推論コードを GitHub から取得し、`Aratako/Irodori-TTS-v4.1-Small` と `-v4.1-Small-MF` を使います。生成した音声には電子透かし（SilentCipher）が入ります。実在の人物へのなりすましには使わないでください

## 使用するモデル（Exercise 1〜3）

Free Edition で使えるオープンモデルから、毎回ランダムに1つ選びます。

| エンドポイント | 種類 | Ex1 | Ex2 | Ex3 |
|---|---|:-:|:-:|:-:|
| `databricks-gpt-oss-120b` | 推論モデル（MoE） | ✓ | ✓ | ✓ |
| `databricks-gpt-oss-20b` | 推論モデル（MoE） | ✓ | ✓ | ✓ |
| `databricks-qwen3-next-80b-a3b-instruct` | 通常モデル（MoE） | ✓ | ✓ | ✓ |
| `databricks-llama-4-maverick` | 通常モデル（MoE） | ✓ | ✓ | ✓ |
| `databricks-gemma-3-12b` | 通常モデル | ✓ | ✓ | − |

- `databricks-qwen35-122b-a10b` は思考の量を抑えられず、短い質問でも回答までに時間がかかるため候補から外しています
- `databricks-gemma-3-12b` はツールの実行結果を返す2往復目（multi-turn tool calls）に対応していないため、Exercise 3 の候補から外しています

## 2025年版からの主な変更

**共通**
- ライブラリは 2026年12月4日時点の最新版を `%pip install --upgrade` で入れる
- OpenAI 互換クライアントを、非推奨になった `get_open_ai_client()` から `databricks_openai.DatabricksOpenAI` に変更
- モデルごとの返り値の違い（gpt-oss / Qwen3.5 の思考ブロック）を吸収する `get_text()` を追加。2025年版のコードは、gpt-oss が選ばれると返り値の形が変わったためエラーになっていた

**Exercise 1**: 推論モデルの `reasoning_effort` を比べるステップと、MLflow トレース（`mlflow.openai.autolog()`）を追加
**Exercise 2**: `ai_query()` の `responseFormat` による構造化出力、`ai_classify` / `ai_extract` / `ai_analyze_sentiment` を追加。ストリーミングのセルを、何度実行してもやり直せるように修正
**Exercise 3**: ツールを呼ばなくなるまで繰り返すエージェントループ（ハーネス）を追加。都市名が英語で渡されても動くようにモック関数を修正
**Exercise 4**: バッチ推論のパディングを左詰めに修正（右詰めのままだと正しく生成できなかった）
**Exercise 5**: 4bit 量子化をやめて BF16 で学習（270M なら GPU に余裕で載り、AI v6 には bitsandbytes が入っていない）。trl / transformers 5 の API に追従
**Exercise 7（新規）**: LLM × 音声合成のおまけ。Foundation Model API で原稿を作り、Irodori-TTS で読み上げる。A10 で 6.5秒の音声を、通常モデル（40ステップ）は 1.14秒、蒸留モデル（4ステップ）は 0.28秒で生成した
**Exercise 6**: ほぼ全面的に書き直し
- 日本語向けに BLEU / ROUGE を文字単位で計算
- 独自の LLM-as-a-Judge を MLflow 3 のスコアラー（Correctness / RelevanceToQuery / Guidelines）に置き換え
- モデル登録を stage から Unity Catalog のエイリアス（`@champion`）に変更

## 検証したバージョン（2026年12月4日）

| 環境 | 主なライブラリ |
|---|---|
| サーバーレス 環境バージョン 6（Python 3.12.3） | databricks-openai 0.19.0、openai 2.54.0、databricks-sdk 0.172.0、pydantic 2.14.4、mlflow-skinny 3.18.0 |
| AI Runtime ベース環境 AI v6（Python 3.12.3、CUDA 13.0） | torch 2.11.0+cu130（同梱）、transformers 5.26.0、accelerate 1.16.0、peft 0.22.0、trl 1.19.0、datasets 5.2.0、mlflow 3.18.0、evaluate 0.4.6、sacrebleu 2.6.0、rouge-score 0.1.2、bert-score 0.3.13、huggingface_hub 2.5.0 |

- Exercise 7 は AI v6 の torch 2.11 に合わせて torchaudio 2.11.0（cu130）を入れます。Irodori-TTS が使う `descript-audiotools` は古い protobuf を要求するので `--no-deps` で入れ、tensorboard に合わせて `protobuf>=6.33.6` に上げています
- openai は最新が 3.x ですが、`databricks-openai` が `openai<3` を要求するため 2.54.0 になります
- torch は AI v6 に同梱の 2.11.0+cu130 を使います（CUDA のビルドを合わせるためと、授業中に数GBのダウンロードが発生するのを避けるため）

## Free Edition での制約と回避方法

| 症状 | 原因 | 対応 |
|---|---|---|
| Exercise 4〜7 で GPU を選べない | Free Edition の AI Runtime は本人確認済みアカウントのみ | LinkedIn で本人確認する。できない場合は講師のデモを見る |
| Exercise 6 で `mlflow.genai.evaluate` が失敗する | Free Edition の GPU 環境からトレースの保存先に接続できない | ノートブックではスコアラーを直接呼び、結果を `log_metrics` / `log_table` で記録している。`mlflow.genai.evaluate` の書き方は末尾に CPU 用の参考として掲載 |
| Exercise 6 の Model Serving が作れない | Free Edition では GPU の Serving エンドポイントを作れない | コード例のみ掲載 |
| 推論モデルの回答が途中で切れる / 空になる | 思考のトークンも `max_tokens` に含まれる | `max_tokens` を大きめにする |
| 環境バージョン 5 以降で `dbutils.notebook.entry_point` が使えない | Py4J ゲートウェイが無効になった | `WorkspaceClient().current_user.me()` などを使う |

## 参考資料

- [Databricks Foundation Model APIs](https://docs.databricks.com/aws/ja/machine-learning/foundation-model-apis/)
- [サポートされているモデル](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/supported-models)
- [Structured Outputs](https://docs.databricks.com/aws/ja/machine-learning/model-serving/structured-outputs)
- [Function Calling](https://docs.databricks.com/aws/ja/machine-learning/model-serving/function-calling)
- [AI 関数](https://docs.databricks.com/aws/ja/large-language-models/ai-functions)
- [AI Runtime（サーバーレス GPU）](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/)
- [Free Edition の制限](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)
- [サーバーレス環境バージョン](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/)
- [MLflow 3 GenAI の評価](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [Gemma 3 Model Card](https://huggingface.co/google/gemma-3-270m-it)
- [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) / [v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) / [v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF)
- [Irodori-TTS を Databricks でサービングする例](https://github.com/hiouchiy/model-irodori-tts-on-databricks)
- [Attention is All You Need (2017)](https://arxiv.org/abs/1706.03762)
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)

## ライセンス

MIT ライセンスです。詳細は [LICENSE](LICENSE) を参照してください。

## 謝辞

- Databricks 公式ドキュメントとサンプルコード
- Google Gemma 3 チームによるモデルとドキュメント
- Hugging Face Transformers / PEFT / TRL
- Databricks Dolly 15k 日本語訳（kunishou 氏）と gozarinne 版（bbz662bbz 氏）
- MLflow 開発チームとコミュニティ
- Irodori-TTS（Aratako 氏）
