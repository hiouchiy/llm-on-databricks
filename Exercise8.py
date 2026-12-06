# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 8（おまけ）: 文章を書かせない LLM — OpenJev で「判断」だけを確率で返す
# MAGIC
# MAGIC ## このノートブックでやること
# MAGIC これまでの Exercise では、LLM に文章を書かせてきました。でも、システムの中で LLM に頼みたいことの多くは、長い文章ではなく **判断** です。
# MAGIC
# MAGIC - この問い合わせは、料金の話か？（はい／いいえ）
# MAGIC - どの窓口に回すべきか？（経理／サポート／営業 のどれか）
# MAGIC - 急ぎの度合いは？（低／中／高）
# MAGIC
# MAGIC こうした判断を、文章を書かせずに **選択肢ごとの確率** として受け取る方法を試します。
# MAGIC
# MAGIC ## 前提知識
# MAGIC - **LLM は「次のトークンの確率」を出している**: 講義で見たとおり、LLM は「次に来るトークン（文字や単語のかけら）」ごとに、どれくらい来そうかを数値で出しています。ふだんはその確率に従って1つずつ選び、文章を作っています
# MAGIC - **このノートブックの考え方**: 選択肢に A、B、C… と記号を付けて LLM に見せ、「次のトークンが A になる確率」「B になる確率」…を **読み取るだけ** にします。文章は1文字も生成しません
# MAGIC - **JEV / System One**: このような「判断だけを確率で返す」使い方を、TypeSafe AI 社は System One と呼び、そのためのモデル Jev を提供しています（講義スライド参照）。Jev 本体は公開されていませんが、同じ考え方をオープンなモデルで再現する取り組みが「OpenJev」と呼ばれています
# MAGIC
# MAGIC ## 使うもの
# MAGIC | 名前 | 役割 | ライセンス |
# MAGIC |---|---|---|
# MAGIC | [SemIf（旧名 OpenJev）](https://github.com/TheoLeeCJ/SemIf-OpenJev) | 選択肢の確率を読み取るためのプログラム。[Databricks のブログ](https://www.databricks.com/blog/running-open-jev-sql-databricks)でも紹介されています | MIT |
# MAGIC | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 判断に使う LLM（Alibaba 製、約40億パラメータ）。日本語も扱えます | Apache 2.0 |
# MAGIC | [Qwen3.5-4B の GGUF 版](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF) | CPU で動かすために、重みを小さく圧縮（量子化）したもの | Apache 2.0 |
# MAGIC
# MAGIC SemIf は個人の研究プロジェクトで、Jev や TypeSafe AI 社とは関係ありません。どちらも研究・学習目的での利用に問題のないライセンスですが、実際のサービスで使う場合は、精度を自分のデータで確かめる必要があります。
# MAGIC
# MAGIC ## このノートブックの進め方
# MAGIC - **CPU でも GPU でも動きます**。Free Edition の人は、コンピュートで **サーバーレス** を選び、右側の「環境」パネルで **環境バージョン 6** を選んでください。GPU（AI Runtime、A10、ベース環境 AI v6）を使える人は、そちらのほうが速く動きます
# MAGIC - ノートブックが自動で CPU か GPU かを判断して、それぞれに合った方法でモデルを読み込みます
# MAGIC - セルは上から順に、1つずつ実行してください（セルを選んで Shift + Enter）
# MAGIC - 初回はライブラリのインストールとモデルのダウンロード（CPU 版は約 3 GB、GPU 版は約 9 GB）に数分かかります

# COMMAND ----------

# MAGIC %md
# MAGIC ## セットアップ: 必要なライブラリのインストール
# MAGIC
# MAGIC GPU があるかどうかで、入れるものを変えます。
# MAGIC - **GPU の場合**: PyTorch（深層学習のライブラリ）はすでに入っているので、Qwen3.5 に対応した新しい `transformers` を入れます
# MAGIC - **CPU の場合**: CPU で LLM を速く動かすためのライブラリ `llama-cpp-python` を入れます
# MAGIC
# MAGIC SemIf 本体は、特定のバージョンの PyTorch を指定していて、そのまま入れると環境に入っているものと衝突します。そこで `--no-deps`（関係するライブラリは入れない）を付けて、SemIf のプログラムだけを入れています。
# MAGIC
# MAGIC 途中で `ERROR: pip's dependency resolver ...` という赤い文字が出ることがありますが、上の `--no-deps` による想定どおりの表示なので、そのまま進めて大丈夫です。
# MAGIC
# MAGIC コードの読み方:
# MAGIC - `shutil.which("nvidia-smi")`: GPU の状態を表示する命令 `nvidia-smi` があるかを調べる。あれば GPU のあるコンピューターなので、`HAS_GPU` が `True`（はい）になる
# MAGIC - `def pip(*args):`: ライブラリを入れる命令 `pip install` を、短く書けるようにした関数。`*args` は、渡したものを何個でもまとめて受け取る書き方
# MAGIC - `if not HAS_GPU:`: GPU がない（CPU だけの）ときだけ、字下げした行を実行する
# MAGIC
# MAGIC インストールが終わると Python が再起動します。再起動後は、次のセルから続けてください。

# COMMAND ----------

# DBTITLE 1,ライブラリのインストール（CPU / GPU を自動で判断）
import shutil, subprocess, sys

HAS_GPU = shutil.which("nvidia-smi") is not None
SEMIF = "git+https://github.com/TheoLeeCJ/SemIf-OpenJev@23cf1f39fc9534fe81437200959b6dfc7106e45a"

def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

pip("--no-deps", SEMIF)
pip("--upgrade", "transformers", "huggingface_hub", "databricks-openai")
if not HAS_GPU:
    # CPU 向けにビルド済みのパッケージを優先して使う（なければソースからビルドするため時間がかかる）
    pip("llama-cpp-python", "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cpu")
print("GPU あり" if HAS_GPU else "GPU なし（CPU で実行します）")

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: モデルを読み込む
# MAGIC
# MAGIC ここでは Qwen3.5-4B を読み込みます。
# MAGIC - GPU の場合は、元の精度に近い **BF16**（16ビットの小数）のまま GPU に載せます
# MAGIC - CPU の場合は、重みを約4ビットに圧縮した **GGUF** という形式のファイルを使います。CPU とメモリだけで動かすための工夫です
# MAGIC
# MAGIC `REVISION` は、Hugging Face 上のモデルの「どの版を使うか」を固定するための番号です。後からモデルが更新されても、同じ結果を再現できます。
# MAGIC
# MAGIC コードの読み方:
# MAGIC - `if HAS_GPU:` の下が GPU のとき、`else:` の下が CPU のときに実行される部分です。Python が再起動して前の変数が消えたので、`HAS_GPU` はもう一度調べ直しています
# MAGIC - どちらの場合も、判断に使う部品を `backend` という同じ名前で読み込みます。そのため、この後のセルは CPU でも GPU でも同じコードで動きます
# MAGIC - 最後に、1回だけ試しに判断させています（ウォームアップ）。1回目の計算には準備の時間が含まれるので、この後の時間の測定に入らないようにするためです
# MAGIC
# MAGIC **見るところ**: 「準備ができました」と表示されること。CPU の場合はモデルのダウンロードを含めて数分かかります。

# COMMAND ----------

# DBTITLE 1,モデルの読み込み
import os, shutil, time
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"  # サーバーレス GPU では 1 になっているが、必要なライブラリがないため無効にする

HAS_GPU = shutil.which("nvidia-smi") is not None
MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # SemIf が動作確認に使った版

start = time.time()
if HAS_GPU:
    from semif_phase1.core import load_causal_model
    from semif_phase1 import direct as backend
    model, tokenizer, metadata = load_causal_model(MODEL_ID, REVISION, device="cuda", dtype="bfloat16")
else:
    from huggingface_hub import hf_hub_download
    from semif_phase1 import llamacpp_backend as backend
    gguf = hf_hub_download("bartowski/Qwen_Qwen3.5-4B-GGUF", "Qwen_Qwen3.5-4B-Q4_K_M.gguf")
    model, tokenizer, metadata = backend.load_model(MODEL_ID, REVISION, gguf, threads=os.cpu_count())

print(f"{'GPU' if HAS_GPU else 'CPU'} でモデルを読み込みました（{time.time() - start:.0f}秒）")

# 1回目の計算には準備の時間が含まれるので、測定の前に一度だけ空で動かしておく
_warmup = {"id": "warmup", "state": "テスト", "question": "これはテストですか？",
           "options": [{"id": "yes", "description": "はい"}, {"id": "no", "description": "いいえ"}]}
backend.score(model, tokenizer, _warmup, metadata)
print("準備ができました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: 判断を1つ頼んでみる
# MAGIC
# MAGIC SemIf には、判断してほしい内容を **辞書**（`{"名前": 値, ...}` の形で、名前と値の組をまとめたもの）にして渡します。辞書には次の4つを入れます。
# MAGIC
# MAGIC | 項目 | 意味 | 例 |
# MAGIC |---|---|---|
# MAGIC | `id` | この判断の名前（何でもよい） | `"route-1"` |
# MAGIC | `state` | 判断の材料になる情報（状況） | お客様からの問い合わせ文 |
# MAGIC | `question` | 何を判断してほしいか | 「どの窓口が対応すべきか？」 |
# MAGIC | `options` | 選択肢のリスト。1つの選択肢は、`id`（プログラムで使う名前）と `description`（LLM に見せる説明）の組 | 経理／サポート／営業 |
# MAGIC
# MAGIC まずは関数などを使わず、辞書を手で書いて `backend.score` に渡します。
# MAGIC
# MAGIC 1回の判断にかかる時間は、GPU（A10）なら 0.1 秒ほど、CPU なら 30 秒ほどです（2026年12月に Free Edition で測定）。CPU の場合は、セルの実行が終わるまで少し待ってください。
# MAGIC
# MAGIC **見るところ**: 結果として返ってきた辞書の、項目の名前の一覧。

# COMMAND ----------

# DBTITLE 1,判断を1つ頼む（辞書を手で書く）
inquiry = "先月分の請求書の金額が、契約したプランの料金より高くなっています。内訳を確認してもらえますか。"

row = {
    "id": "route-1",
    "state": inquiry,
    "question": "この問い合わせは、どの窓口が対応すべきですか？",
    "options": [
        {"id": "billing", "description": "料金・請求・支払いの窓口"},
        {"id": "support", "description": "製品の使い方や不具合の窓口"},
        {"id": "sales", "description": "新規契約やプラン変更の相談窓口"},
    ],
}
result = backend.score(model, tokenizer, row, metadata)
print("返ってきた項目:", list(result.keys()))

# COMMAND ----------

# MAGIC %md
# MAGIC 返ってきた `result` も辞書です。この中で、まず見るのは次の2つです。
# MAGIC
# MAGIC - `result["option_ids"]`: 選択肢の名前のリスト（`billing`、`support`、`sales`）
# MAGIC - `result["probabilities"]`: それぞれの選択肢の確率のリスト。同じ順番に並んでいて、合計は 1（100%）になる
# MAGIC
# MAGIC 次のセルでは、`zip` で2つのリストを先頭から1つずつ組にして、名前と確率を並べて表示します。`{p:.1%}` は「パーセントで、小数第1位まで表示する」という書き方です。
# MAGIC
# MAGIC **見るところ**: `billing` の確率が 100% 近くになっていること。

# COMMAND ----------

# DBTITLE 1,選択肢ごとの確率を見る
for key, p in zip(result["option_ids"], result["probabilities"]):
    print(f"{key:<10} {p:.1%}")
print(f"かかった時間: {result['total_seconds']:.2f}秒")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 何度も使うので、関数にまとめる
# MAGIC
# MAGIC この後は、問い合わせや選択肢を変えて何度も判断を頼みます。そのたびに辞書を書き、結果を表示するのは手間なので、`decide` という **関数** にまとめます。
# MAGIC 関数は、「材料（引数）を渡すと、決まった手順を実行して結果を返す」ひとまとまりの処理で、`def 関数名(引数):` で作ります。
# MAGIC
# MAGIC `decide` では、選択肢を `{"billing": "料金・請求・支払いの窓口", ...}` のような短い辞書で渡せるようにして、中で SemIf 用の形に組み立て直します。中で使っている書き方は次のとおりです。
# MAGIC
# MAGIC | 書き方 | 意味 |
# MAGIC |---|---|
# MAGIC | `[{"id": key, "description": desc} for key, desc in options.items()]` | 選択肢の辞書から組を1つずつ取り出し、SemIf 用の形のリストを作る（**内包表記**） |
# MAGIC | `dict(zip(名前のリスト, 確率のリスト))` | 2つのリストを組にして、`{"billing": 0.99, ...}` のような辞書にする |
# MAGIC | `max(probs, key=probs.get)` | 確率がいちばん大きい選択肢の名前を取り出す |
# MAGIC | `sorted(..., key=lambda kv: -kv[1])` | 確率の大きい順に並べ替える。`lambda` は、その場で使う小さな関数の書き方 |
# MAGIC | `"■" * round(p * 30)` | 確率に合わせた長さの棒を作る（100% なら 30 個） |
# MAGIC
# MAGIC **見るところ**: 関数で同じ問い合わせを判断して、上のセルと同じ確率になること。

# COMMAND ----------

# DBTITLE 1,判断用の関数を用意する
def decide(state, question, options, name="q"):
    """state（状況）について question（問い）を判断し、選択肢ごとの確率を表示して返す"""
    row = {
        "id": name,
        "state": state,
        "question": question,
        "options": [{"id": key, "description": desc} for key, desc in options.items()],
    }
    result = backend.score(model, tokenizer, row, metadata)
    probs = dict(zip(result["option_ids"], result["probabilities"]))  # {"billing": 0.99, ...} の形にする
    best = max(probs, key=probs.get)                                   # いちばん確率が高い選択肢
    print(f"問い: {question}")
    for key, p in sorted(probs.items(), key=lambda kv: -kv[1]):       # 確率の大きい順に表示する
        bar = "■" * round(p * 30)
        print(f"  {key:<14} {p:6.1%} {bar}")
    print(f"→ 一番確率が高いのは「{best}」（{result['total_seconds']:.2f}秒）\n")
    return {"best": best, "probs": probs, "result": result}

print("✅ 準備ができました")

# COMMAND ----------

# DBTITLE 1,関数で同じ問い合わせを判断する
r = decide(
    state=inquiry,
    question="この問い合わせは、どの窓口が対応すべきですか？",
    options={
        "billing": "料金・請求・支払いの窓口",
        "support": "製品の使い方や不具合の窓口",
        "sales": "新規契約やプラン変更の相談窓口",
    },
    name="route-1",
)

# COMMAND ----------

# MAGIC %md
# MAGIC 次は、どちらとも取れる問い合わせです。確率がどう分かれるかを見てください。

# COMMAND ----------

# DBTITLE 1,どちらとも取れる問い合わせ
r_mixed = decide(
    state="今のプランから上のプランに変えたいです。変えた場合、今月の請求額はどうなりますか。",
    question="この問い合わせは、どの窓口が対応すべきですか？",
    options={
        "billing": "料金・請求・支払いの窓口",
        "support": "製品の使い方や不具合の窓口",
        "sales": "新規契約やプラン変更の相談窓口",
    },
    name="route-2",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ここで見てほしいこと
# MAGIC - 結果は文章ではなく、**選択肢ごとの確率** で返っています
# MAGIC - はっきりした問い合わせでは1つの選択肢にほぼ 100% が集まり、どちらとも取れる問い合わせでは確率が分かれます
# MAGIC - 2026年12月に試したときは、2つ目の問い合わせで「sales」が GPU で約 75%、CPU で約 89% でした。CPU 版は重みを圧縮したモデルを使っているので、確率が少し違うことがあります
# MAGIC - Exercise 2 の Structured Output では、LLM が JSON の文字を1つずつ生成していました。ここでは何も生成していないので、JSON の形が崩れる心配もありません
# MAGIC - プログラムでは、たとえば「0.9 以上なら自動で振り分け、それより低ければ人が確認する」のように、確率を使って次の処理を決められます

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: 3種類の判断を試す
# MAGIC
# MAGIC System One では、判断を次の3つの型に分けて考えます。SemIf ではどれも「選択肢を並べて確率を読む」という同じ方法で表せます。
# MAGIC
# MAGIC | 型 | 内容 | 例 |
# MAGIC |---|---|---|
# MAGIC | はい／いいえ | 2択で判断する | 「料金に関する問い合わせか？」 |
# MAGIC | 選択 | 複数の中から1つ選ぶ | 「どの窓口か？」（Step 2 で試したもの） |
# MAGIC | 段階評価 | 順番のある段階から選ぶ | 「急ぎの度合いは？ 低・中・高」 |
# MAGIC
# MAGIC 段階評価のセルでは、確率から「緊急度の点数」も計算します。低・中・高に 1・2・3 点を付け、それぞれの点数に確率を掛けて足し合わせます（**期待値**）。
# MAGIC たとえば 低 10%・中 20%・高 70% なら、1×0.1 + 2×0.2 + 3×0.7 = 2.6 点です。
# MAGIC コードの `sum(points[k] * p for k, p in ...)` は、選択肢ごとに「点数 × 確率」を計算して、全部を足し合わせるという意味です。

# COMMAND ----------

# DBTITLE 1,はい／いいえ
r_yesno = decide(
    state=inquiry,
    question="この問い合わせは、料金や請求に関するものですか？",
    options={"yes": "はい、料金や請求に関するもの", "no": "いいえ、料金や請求とは関係がない"},
)

# COMMAND ----------

# DBTITLE 1,段階評価（確率から「点数」も計算する）
urgent = "本日中に支払わないとサービスが止まると通知が来ました。すぐに対応してください。"
r_score = decide(
    state=urgent,
    question="この問い合わせの緊急度はどのくらいですか？",
    options={"low": "低い（数日以内に対応すればよい）", "mid": "中くらい（今日か明日には対応したい）", "high": "高い（すぐに対応が必要）"},
)

# 段階に 1, 2, 3 の点数を付け、確率で重み付けした平均（期待値）を計算する
points = {"low": 1, "mid": 2, "high": 3}
expected = sum(points[k] * p for k, p in r_score["probs"].items())
print(f"緊急度の点数（1=低 〜 3=高）: {expected:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ここで見てほしいこと
# MAGIC - 段階評価では、確率を使って「2.8 点」のような **連続した点数** にもできます。「高」か「中」かの二択より、細かく比べられます
# MAGIC - 同じ問い合わせでも、`question` や選択肢の書き方を変えると確率が変わります。いろいろ書き換えて試してみてください

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: 仕組みを自分の手で確かめる
# MAGIC
# MAGIC SemIf が返した結果には、確率になる前の数値（`option_logits`）も入っています。
# MAGIC これは LLM が「次のトークン」の候補ごとに出したスコアのうち、選択肢の記号（A、B、C…）の部分だけを取り出したものです。
# MAGIC
# MAGIC このスコアを **softmax** という計算で確率に変えます。手順は次の3つです。
# MAGIC
# MAGIC 1. それぞれのスコアを、e（約 2.718）の累乗にする（`math.exp`）。どんなスコアも正の数になる
# MAGIC 2. 1 の数をすべて足す
# MAGIC 3. 1 の数を、それぞれ 2 の合計で割る。これで、合計が 1 の確率になる
# MAGIC
# MAGIC たとえばスコアが A=2、B=1、C=0 なら、e² ≒ 7.39、e¹ ≒ 2.72、e⁰ = 1 で、合計は 11.11 です。確率は A が 7.39 ÷ 11.11 ≒ 67%、B が 24%、C が 9% になります。スコアの差が大きいほど、確率の差も大きくなります。
# MAGIC
# MAGIC コードでは、累乗する前に、いちばん大きいスコアを全部から引いています。スコアが大きいと e の累乗が大きくなりすぎて計算できなくなるためです。全部から同じ数を引いても、割ったあとの確率は変わりません。
# MAGIC
# MAGIC **見るところ**: 「自分で計算した確率」と「SemIf の確率」の列が同じ値になること。

# COMMAND ----------

# DBTITLE 1,スコア（logit）から確率を計算する
import math

res = r["result"]
logits = res["option_logits"]
exps = [math.exp(x - max(logits)) for x in logits]  # 大きすぎる数にならないよう、最大値を引いてから累乗する
probs_by_hand = [e / sum(exps) for e in exps]

print(f"{'選択肢':<10}{'スコア':>8}{'自分で計算した確率':>14}{'SemIf の確率':>12}")
for oid, lg, mine, theirs in zip(res["option_ids"], logits, probs_by_hand, res["probabilities"]):
    print(f"{oid:<10}{lg:>8.2f}{mine:>14.1%}{theirs:>12.1%}")
print(f"\n入力トークン数: {res['input_tokens']}、生成したトークン数: 0")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ここで見てほしいこと
# MAGIC - 自分で計算した確率と、SemIf が返した確率が一致します。SemIf がやっているのは、本当にこれだけです
# MAGIC - LLM は1回だけ計算（順伝播）して、最後の位置のスコアを読むだけです。文章を書くときのように、何十回も繰り返して1文字ずつ作る必要がありません

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 文章を書かせる方法と比べる
# MAGIC
# MAGIC 同じ判断を、Exercise 1〜2 と同じように Foundation Model API の LLM に文章（JSON）で答えさせ、出力の違いを比べます。
# MAGIC
# MAGIC 時間も表示しますが、Foundation Model API は Databricks のサーバーにある高性能な GPU で動いているので、手元の CPU や A10 で動かしている SemIf とは条件が違います。
# MAGIC 参考までに、2026年12月の測定では、文章で答えさせる方法が約 0.3〜0.7 秒、SemIf が A10 で約 0.07 秒、CPU で約 30 秒でした。
# MAGIC 同じ計算機で比べると、文章を生成しない SemIf のほうが速くなります（SemIf の公開資料では、同じモデル・同じ GPU で約 5 倍速いと報告されています）。

# COMMAND ----------

# DBTITLE 1,文章で答えさせた場合
import json
from databricks_openai import DatabricksOpenAI

client = DatabricksOpenAI()
start = time.time()
response = client.chat.completions.create(
    model="databricks-llama-4-maverick",
    messages=[{"role": "user", "content":
        f"次の問い合わせを、billing（料金・請求）、support（使い方・不具合）、sales（契約・プラン変更）のどれかに分類し、"
        f'{{"label": "...", "confidence": 0から1の数}} の JSON だけを出力してください。\n\n問い合わせ: {inquiry}'}],
    response_format={"type": "json_object"},
    max_tokens=100,
    temperature=0,
)
elapsed = time.time() - start
print(f"回答: {response.choices[0].message.content}")
print(f"時間: {elapsed:.2f}秒、生成したトークン数: {response.usage.completion_tokens}")
print(f"\n（参考）SemIf: {r['result']['total_seconds']:.2f}秒、生成したトークン数: 0、確率: {r['probs']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ここで見てほしいこと
# MAGIC - 文章で答えさせると、15 トークンほどを1つずつ生成しています。SemIf は 0 トークンです
# MAGIC - 文章で答えさせた `confidence`（自信の度合い）は、LLM が「文字として書いた数字」です。実際に計算した確率ではありません
# MAGIC - SemIf の確率は、LLM の内部のスコアから計算したものです。ただし、この確率が「90% なら 10回中9回正しい」という意味になる保証はありません。実際に使う前に、正解が分かっているデータで確かめる（必要なら補正する）必要があります

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 8 のまとめ
# MAGIC
# MAGIC 1. **LLM には文章を書かせない使い方もある**
# MAGIC    - 選択肢に記号を付け、「次のトークン」がどの記号になるかの確率を読むだけで、判断を数値として受け取れる
# MAGIC 2. **確率で返ると、システムに組み込みやすい**
# MAGIC    - 形が崩れる心配がなく、しきい値を決めて「自動で処理するか、人が確認するか」を分けられる
# MAGIC 3. **小さなモデルでも動く**
# MAGIC    - 40億パラメータのモデルを、CPU だけでも動かせる。文章を生成しないので、同じ計算機で比べれば速い
# MAGIC 4. **確率をそのまま信じない**
# MAGIC    - 実際に使うときは、自分のデータで正しさを確かめる
# MAGIC
# MAGIC Databricks では、TypeSafe AI 社の Jev と、Qwen3.5 をもとにした OpenJev を、System One API や SQL の `ai_decide` 関数から使えます（Free Edition では未提供）。
# MAGIC
# MAGIC ## 📝 発展課題（オプション）
# MAGIC - 自分の身近な判断（例：「このメールは返信が必要か？」「このレビューは商品の品質についての不満か？」）を作って試す
# MAGIC - 選択肢の `description` の書き方を変えると、確率がどう変わるか調べる
# MAGIC - 正解付きの例を10個ほど作り、SemIf の判断がどれくらい当たるか数えてみる
