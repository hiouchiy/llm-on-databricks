# 大規模言語モデル（LLM）講義 ハンズオン教材（2026年版）

大学の講義「大規模言語モデル（LLM）の理論と実践」で使うハンズオン（実際に手を動かして学ぶ演習）の教材です。
**プログラミングや AI の経験がなくても進められる** ように、各ノートブックの中に説明を詳しく書いています。

> 2025年版の教材は [`v2025` タグ](../../tree/v2025) から見られます。

---

## このハンズオンで体験すること

ChatGPT のような AI の中身は **LLM（大規模言語モデル）** と呼ばれるプログラムです。このハンズオンでは、LLM を自分のプログラムから呼び出して、次のことを試します。

- LLM に質問して答えを受け取る。口調や答え方を変えてみる
- LLM の答えを、表のような整った形（データ）で受け取る
- LLM に「道具（ツール）」を使わせて、天気や在庫を調べさせる
- 小さな LLM を自分で動かし、話し方を学習させて変える（講師のデモ）
- LLM が書いた原稿を、AI の声で読み上げさせる（おまけ）
- LLM に文章を書かせず、「どれを選ぶか」の判断だけを確率で返させる（おまけ）

すべて **Databricks Free Edition**（無料で使える Databricks）の上で動きます。

---

## 教材の一覧

| No. | 内容 | 使うコンピューター | 講義での扱い | 時間の目安 |
|---|---|---|---|---|
| 1 | LLM を呼び出してみる（口調の指定、答えのばらつき、会話の続け方、「考える量」の調整） | CPU（だれでも使える） | 全員で実行 | 約5分 |
| 2 | LLM の答えを、決まった形のデータで受け取る（Structured Output）／表のデータをまとめて処理する | CPU（だれでも使える） | 全員で実行 | 約5分 |
| 3 | LLM に道具を使わせる（Function Calling）／道具を何度も使わせる仕組み | CPU（だれでも使える） | 全員で実行 | 約5分 |
| 4 | 小さな LLM（Gemma 3 270M）を自分で動かす | GPU（要本人確認） | 講師のデモ | 約4分 |
| 5 | 小さな LLM に話し方を学習させる（「ござる」口調にする） | GPU（要本人確認） | 講師のデモ | 約6分 |
| 6 | 学習の前と後で、LLM の答えを点数で比べる | GPU（要本人確認） | 講師のデモ | 約9分 |
| 7（おまけ） | LLM が書いた原稿を、AI の声（Irodori-TTS）で読み上げる | GPU（要本人確認） | 講師のデモ | 約4分 |
| 8（おまけ） | LLM に文章を書かせず、判断だけを確率で受け取る（OpenJev） | CPU（だれでも使える）。GPU でも可 | 時間があれば各自 | CPU で約5分 |

時間の目安は、2026年12月に Free Edition で実際に上から順に実行したときのものです。最初のインストールの時間も含みます。

---

## はじめる前に知っておくとよい言葉

| 言葉 | 意味 |
|---|---|
| LLM（大規模言語モデル） | 大量の文章を学習して、文章の続きを作れるようになった AI。ChatGPT などの中身にあたる |
| プロンプト | LLM に渡す指示や質問の文章 |
| Databricks | データの分析や AI の開発をするためのサービス。ブラウザだけで使える |
| ノートブック | 説明の文章と、プログラム（コード）を交互に並べて書ける画面。上から順に実行しながら進める |
| セル | ノートブックの中の1つ1つの枠。コードのセルを選んで **Shift + Enter** を押すと実行される |
| CPU / GPU | どちらもコンピューターの計算をする部品。GPU は同じ種類の計算を大量に同時にこなすのが得意で、AI の計算が速くなる |
| サーバーレス | 自分でコンピューターを用意しなくても、Databricks が計算用のコンピューターを貸してくれる仕組み |

ほかの言葉は、各ノートブックの中で出てきたときに説明しています。

---

## はじめ方

> 画面ごとの詳しい手順と、各 Exercise で「正しく動いたときの見え方」は [ハンズオン手順書（docs/HANDSON_GUIDE.md）](docs/HANDSON_GUIDE.md) にまとめています。一人で進めるときは、こちらを見ながら進めてください。

### 1. Databricks Free Edition に登録する
1. [Databricks Free Edition のページ](https://www.databricks.com/jp/learn/free-edition) を開き、「無料でサインアップ」を押します
2. メールアドレスを入力すると、確認のコードがメールで届きます。そのコードを入力すると、自分専用の Databricks（ワークスペース）ができます
3. 画面が英語のときは、右上の自分のアイコン → 「Settings」→「User」の「Preferences」→「Language」で日本語に変えられます

### 2. この教材を Databricks に取り込む
1. 画面左のメニューから **ワークスペース** を開きます
2. 右上の **作成** → **Gitフォルダ** を選びます
3. 「GitリポジトリのURL」に `https://github.com/hiouchiy/llm-on-databricks` を入れて **Gitフォルダを作成** を押します
4. `llm-on-databricks` というフォルダができ、その中に `Exercise1` 〜 `Exercise8` のノートブックが入ります

### 3. ノートブックを開いて実行する（Exercise 1〜3、8）
1. `Exercise1` を開きます
2. 画面右上の **Serverless**（または **接続**）を押し、**Serverless** を選びます
3. 「選択された環境バージョン」のお知らせが出たら × で閉じます（「環境v2を維持」は押さない）。環境は自動で最新の **6** になります。画面右端の **環境** のアイコンで、基本環境が **Standard v6** になっていることを確かめられます
4. ノートブックの説明を読みながら、セルを **上から順に1つずつ** 実行します（セルを選んで Shift + Enter）

途中のセルから実行すると、前のセルで用意したものが見つからずにエラー（`NameError`）になります。そのときは、いちばん上のセルからやり直してください。

### 4. GPU を使うノートブック（Exercise 4〜7）
- Exercise 4〜7 は GPU が必要です。Free Edition では、**LinkedIn のアカウントで本人確認をした人だけ** が GPU を使えます
- 本人確認していない人は、講義中は講師のデモを見てください。本人確認ができたら、講義のあとで各自実行できます
- GPU を使うときは、**Serverless**（または **接続**）で **Serverless GPU** を選び、アクセラレータ（GPU の種類）を **A10**、環境パネルのベース環境を **AI v6** にします

---

## うまく動かないとき

### まずは Genie Code に聞く

Databricks には、AI のアシスタント **Genie Code** が組み込まれています。エラーが出たら、まず Genie Code に直してもらいましょう。

1. **エラーの原因を調べてもらう**：エラーが出たセルの下にある **「診断エラー」**（英語の画面では「Diagnose Error」）を押すと、右側に Genie Code が開き、原因の説明と、直したコードが提案されます
2. **中身を確かめてから決める**：提案を使うなら **「承認」**、使わないなら **「拒否」** を押します。上のセルを実行し忘れたときは、提案を使わずに、いちばん上のセルから順に実行し直すのが正しい直し方です
3. **分からないことを質問する**：画面右上の Genie Code のアイコンを押して質問します（例：「このエラーの意味を、初心者向けに説明して」）

セルの中で **Cmd + I**（Windows は **Ctrl + I**）を押すと、そのセルについて直接頼めます。`/fix` で直し方の提案、`/explain` でコードの説明が出ます。
Genie Code の提案も間違えることがあるので、何を変えたかを見てから実行してください。

### よくあるエラーと対処

| 困ったこと | 考えられる原因と対処 |
|---|---|
| `NameError` が出る | 前のセルを実行していません。いちばん上のセルから順に実行し直してください |
| `ModuleNotFoundError` が出る | 最初の「ライブラリのインストール」のセルを実行していないか、途中で Python が再起動されています。上から順に実行し直してください |
| インストールのセルで赤い文字やオレンジ色の警告が出る | 多くは問題のない表示です。セルが最後まで終われば、そのまま次に進んでください |
| LLM の答えが空になる、途中で切れる | 「考える」タイプの LLM（推論モデル）が、考えるだけで答えの長さの上限（`max_tokens`）に達した可能性があります。その数字を大きくして実行し直してください |
| GPU を選べない | Free Edition の GPU は、LinkedIn で本人確認したアカウントだけが使えます |
| しばらく待っても終わらない | 初回はモデルのダウンロードに数分かかります。それでも終わらないときは、セルを止めて（■ボタン）実行し直してください |
| 「1日の利用上限」に関するメッセージが出る | Free Edition には1日に使える計算量の上限があります。翌日にもう一度試してください |

---

## Exercise 1〜3 で使う LLM

Databricks の **Foundation Model API**（Databricks が用意している LLM を、プログラムから呼び出せるサービス）で、Free Edition でも使える次のモデルから、実行のたびにランダムに1つ選びます。

| モデル（エンドポイント名） | 開発元 | 種類 | Ex1 | Ex2 | Ex3 |
|---|---|---|:-:|:-:|:-:|
| `databricks-gpt-oss-120b` | OpenAI | 推論モデル | ✓ | ✓ | ✓ |
| `databricks-gpt-oss-20b` | OpenAI | 推論モデル | ✓ | ✓ | ✓ |
| `databricks-qwen3-next-80b-a3b-instruct` | Alibaba | 通常のモデル | ✓ | ✓ | ✓ |
| `databricks-llama-4-maverick` | Meta | 通常のモデル | ✓ | ✓ | ✓ |
| `databricks-gemma-3-12b` | Google | 通常のモデル | ✓ | ✓ | − |

- **推論モデル**: 答える前に、順を追って考える過程をはさむモデル。難しい問題に強い一方で、時間がかかります
- `databricks-qwen35-122b-a10b` も Free Edition で使えますが、考える量を抑えられず短い質問でも答えが出るまでに時間がかかるため、候補から外しています
- `databricks-gemma-3-12b` は、道具を使った結果を受け取って会話を続けることができないため、Exercise 3 の候補から外しています

---

## おまけの教材で使うオープンモデルとライセンス

「オープンモデル」とは、中身（モデルの重み）が公開されていて、だれでもダウンロードして動かせるモデルのことです。ただし、使ってよい範囲は **ライセンス**（利用の条件）によって決まっています。この教材では学習・研究のために使います。実際のサービスで使う場合は、それぞれのライセンスを必ず確認してください。

| 教材 | 使うもの | ライセンス |
|---|---|---|
| Exercise 4〜6 | [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m-it)（Google。教材では同じ中身の `unsloth/gemma-3-270m-it` を使用） | Gemma Terms of Use |
| Exercise 5〜6 | 学習データ [databricks-dolly-15k-ja-gozarinnemon](https://huggingface.co/datasets/bbz662bbz/databricks-dolly-15k-ja-gozarinnemon) | CC BY-SA 3.0 |
| Exercise 7 | [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（[v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)、[v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF)） | MIT |
| Exercise 8 | [SemIf（旧名 OpenJev）](https://github.com/TheoLeeCJ/SemIf-OpenJev) | MIT |
| Exercise 8 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) と、その [GGUF 版](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF) | Apache 2.0 |

- Exercise 7 で作った音声には、AI が作ったことが後から分かる **電子透かし**（SilentCipher）が入ります。実在の人の声をまねて、本人になりすますような使い方はしないでください
- SemIf は個人の研究プロジェクトで、TypeSafe AI 社の Jev とは関係ありません

---

## 講師・教材を管理する人向けの情報

### 実行環境とバージョン（2026年12月に検証）

| 環境 | 使ったノートブック | 主なライブラリ |
|---|---|---|
| サーバーレス 環境バージョン 6（Python 3.12.3） | Ex1〜3、Ex8（CPU） | databricks-openai 0.19.0、openai 2.54.0、databricks-sdk 0.172.0、pydantic 2.14.4、mlflow-skinny 3.18.0、llama-cpp-python（CPU 用のビルド済みパッケージ） |
| AI Runtime（A10）ベース環境 AI v6（Python 3.12.3、CUDA 13.0） | Ex4〜7、Ex8（GPU） | torch 2.11.0+cu130（同梱）、transformers 5.26.0、accelerate 1.16.0、peft 0.22.0、trl 1.19.0、datasets 5.2.0、mlflow 3.18.0、evaluate 0.4.6、sacrebleu 2.6.0、rouge-score 0.1.2、bert-score 0.3.13、huggingface_hub 2.5.0、torchaudio 2.11.0（cu130、Ex7） |

- ライブラリは基本的に `%pip install --upgrade` で最新版を入れます
- openai は最新版が 3.x ですが、`databricks-openai` が `openai<3` を指定しているため 2.54.0 になります
- torch は AI v6 に入っている 2.11.0+cu130 をそのまま使います（CUDA のビルドを合わせるためと、授業中に数 GB のダウンロードが発生するのを避けるため）
- Ex7: Irodori-TTS が使う `descript-audiotools` は古い protobuf を指定しているため `--no-deps` で入れ、tensorboard に合わせて `protobuf>=6.33.6` に上げています。Irodori-TTS のコードは 2026-11-18 時点の main（`f01c08c`）に固定しています
- Ex8: SemIf は torch 2.10 を指定しているため `--no-deps` で入れ、コードだけを使います（コミット `23cf1f3` に固定）。CPU では llama.cpp と GGUF（Q4_K_M、約 3 GB）、GPU では BF16 で動かします

### 2025年版からの主な変更

- **共通**
  - ライブラリを 2026年12月時点の最新版にしました
  - 非推奨になった `get_open_ai_client()` を、`databricks_openai.DatabricksOpenAI` に置き換えました
  - モデルによって答えの返り方が違う点は、`get_text()` で吸収しています。2025年版のコードは、gpt-oss が選ばれると返り値の形が変わったためエラーになっていました
  - 説明文を、技術的な背景がない学生向けに書き直しました
- **Ex1**：推論モデルの `reasoning_effort` を比べる Step と、MLflow トレースを追加しました
- **Ex2**
  - `ai_query()` の `responseFormat` と、`ai_classify` / `ai_extract` / `ai_analyze_sentiment` を追加しました
  - ストリーミングのセルを、何度実行してもやり直せるように直しました
  - strict モードの制約についての注意書きを、実際に試した結果に合わせました（gemma-3-12b だけが `minimum` などを受け付けない）
- **Ex3**：エージェントループ（ハーネス）を追加しました。都市名が英語で渡されても動くように、モック関数を直しました
- **Ex4**：バッチ推論のパディングを左詰めに直しました
- **Ex5**：4bit 量子化をやめて BF16 にし、LoRA の対象を `all-linear` にしました。trl と transformers 5 の API の変更にも合わせています
- **Ex6**
  - BLEU / ROUGE を文字単位で計算するようにしました
  - 独自の LLM-as-a-Judge を、MLflow 3 のスコアラーに置き換えました
  - モデルの登録を、stage から Unity Catalog のエイリアス（`@champion`）に変えました
- **Ex7（新規）**：LLM × 音声合成。A10 で 6.5秒の音声を、通常モデル（40ステップ）は 1.14秒、蒸留モデル（4ステップ）は 0.28秒で生成しました
- **Ex8（新規）**：OpenJev（SemIf + Qwen3.5-4B）。1回の判断にかかる時間は、A10 で約 0.07秒、CPU（サーバーレス）で約 30秒でした

### Free Edition での制約と、その回避方法

| 症状 | 原因 | 対応 |
|---|---|---|
| Ex4〜7 で GPU を選べない | Free Edition の AI Runtime は、本人確認済みのアカウントだけが使える | LinkedIn で本人確認する。できない場合は講師のデモを見る |
| Ex6 で `mlflow.genai.evaluate` が失敗する | Free Edition の GPU 環境から、トレースの保存先に接続できない | スコアラーを直接呼び、結果を `log_metrics` / `log_table` で記録している。`mlflow.genai.evaluate` の書き方は、CPU 用の参考として末尾に載せている |
| Ex6 の Model Serving を作れない | Free Edition では GPU の Serving エンドポイントを作れない | コード例のみ載せている |
| JEV（`databricks-openjev-qwen35-4b` など）を使えない | Free Edition には提供されていない | Ex8 でオープン版（SemIf）を使う |
| 環境バージョン 5 以降で `dbutils.notebook.entry_point` を使えない | Py4J ゲートウェイが無効になった | `WorkspaceClient().current_user.me()` などを使う |

### 参考資料

- [Databricks Foundation Model APIs](https://docs.databricks.com/aws/ja/machine-learning/foundation-model-apis/) / [サポートされているモデル](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/supported-models)
- [Structured Outputs](https://docs.databricks.com/aws/ja/machine-learning/model-serving/structured-outputs) / [Function Calling](https://docs.databricks.com/aws/ja/machine-learning/model-serving/function-calling) / [AI 関数](https://docs.databricks.com/aws/ja/large-language-models/ai-functions)
- [AI Runtime（サーバーレス GPU）](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/) / [Free Edition の制限](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) / [サーバーレス環境バージョン](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/)
- [MLflow 3 GenAI の評価](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [System One モデルの使い方（Databricks）](https://docs.databricks.com/aws/en/machine-learning/model-serving/query-systemone-models) / [Running OpenJev from SQL on Databricks（ブログ）](https://www.databricks.com/blog/running-open-jev-sql-databricks)
- [Irodori-TTS を Databricks でサービングする例](https://github.com/hiouchiy/model-irodori-tts-on-databricks)
- [Attention Is All You Need（2017）](https://arxiv.org/abs/1706.03762) / [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)

---

## ライセンス

この教材のコードは MIT ライセンスです。詳しくは [LICENSE](LICENSE) を見てください。教材の中で使うモデルやデータには、それぞれのライセンスがあります（上の表を参照）。

## 謝辞

- Databricks 公式ドキュメントとサンプルコード
- Google Gemma 3 チームによるモデルとドキュメント
- Hugging Face Transformers / PEFT / TRL
- Databricks Dolly 15k 日本語訳（kunishou 氏）と gozarinne 版（bbz662bbz 氏）
- MLflow 開発チームとコミュニティ
- Irodori-TTS（Aratako 氏）
- SemIf / OpenJev（TheoLeeCJ 氏）と Qwen チーム
