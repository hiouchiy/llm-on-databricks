# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 7（おまけ）: LLM × 音声合成 — Irodori-TTS で日本語を話させる
# MAGIC
# MAGIC ## このノートブックでやること
# MAGIC ここまでは文章を作る LLM を扱ってきました。このおまけでは、文章から声を作る AI を動かします。
# MAGIC 文章を読み上げる技術を **音声合成**、または **TTS**（Text-to-Speech、テキストを音声にする）と呼びます。
# MAGIC
# MAGIC 1. 日本語の文章を読み上げさせる
# MAGIC 2. 乱数を変えて、いろいろな声を聞き比べる
# MAGIC 3. 「落ち着いた男性の声で」のように、声の雰囲気を文章で指定する（**ボイスデザイン**）
# MAGIC 4. 生成の回数を 40回から 4回に減らした「蒸留モデル」と、速さと音を比べる
# MAGIC 5. LLM に原稿を書かせ、その原稿を TTS に読ませる（2つの AI をつなぐ）
# MAGIC
# MAGIC ## 前提知識
# MAGIC - **パラメータ数**: モデルの中の数値（重み）の個数。B は billion（10億）の略で、0.8B は約8億個です
# MAGIC - **拡散モデル（ノイズから作るモデル）**: 画像や音声を作る AI でよく使われる方式。最初はでたらめな雑音（ノイズ）から始めて、「少しだけ本物に近づける」処理を何十回も繰り返して完成させます。Irodori-TTS が使う **Rectified Flow** はこの仲間で、ノイズから完成形までをなるべくまっすぐな道筋で進むように学習したものです
# MAGIC - **蒸留**: 大きい（または遅い）モデルを先生役にして、その出力をまねるように軽いモデルを学習させること。講義で扱った DeepSeek R1 の蒸留モデルと同じ考え方です
# MAGIC - **シード**: 乱数の出発点になる数。同じシードなら同じ乱数が出るので、同じ結果を再現できます
# MAGIC
# MAGIC ## 使うモデル: Irodori-TTS
# MAGIC [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) は、日本語専用のオープンな TTS モデルです（開発者は Aratako さん）。ここでは MIT ライセンス（研究・商用を問わず使えるライセンス）の小さい版を使います。
# MAGIC
# MAGIC | モデル | パラメータ数 | 生成の回数 | 特徴 |
# MAGIC |---|---|---|---|
# MAGIC | [`Aratako/Irodori-TTS-v4.1-Small`](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) | 約 0.8B | 40回 | 基本のモデル。漢字の読みが正確 |
# MAGIC | [`Aratako/Irodori-TTS-v4.1-Small-MF`](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) | 約 0.8B | 4回 | 上のモデルを先生役にして蒸留した版（MeanFlow という方法） |
# MAGIC
# MAGIC ### LLM との関係
# MAGIC - 中心にあるのは **DiT（Diffusion Transformer）** です。LLM と同じ Transformer のブロックを積み重ねた構造で、読み上げる文章を Attention で参照しながら音声を作ります
# MAGIC - ただし LLM のように「次のトークンを1つずつ予測する」のではありません。ノイズから始めて少しずつ音声に近づける処理を数十回繰り返し、発話全体をまとめて作ります
# MAGIC - 作るのは音の波形そのものではなく、音声をぎゅっと圧縮した数値の列（**潜在表現**）です。最後に、音声を圧縮したり元に戻したりする部品（**音声コーデック**、ここでは DACVAE）が、聞ける音（48 kHz の波形）に戻します
# MAGIC
# MAGIC ### 使うときの注意
# MAGIC - 実在の人物の声をまねて、本人になりすますような使い方はしないでください
# MAGIC - Irodori-TTS は、生成した音声に、人の耳には聞こえない電子透かし（SilentCipher）を埋め込みます。AI が作った音声だと、あとから判別できるようにするための仕組みです

# COMMAND ----------

# MAGIC %md
# MAGIC ## ⚠️ このノートブックの進め方（GPU が必要です）
# MAGIC
# MAGIC ### コンピュートの選び方
# MAGIC 画面右上の「接続」から、次のように選んでください。
# MAGIC
# MAGIC 1. **接続先**: サーバーレス GPU（AI Runtime）
# MAGIC 2. **アクセラレータ**（使う GPU の種類）: **A10**
# MAGIC 3. **ベース環境**: 右側の「環境」パネルで **AI v6**
# MAGIC
# MAGIC Free Edition で GPU を使えるのは、LinkedIn で本人確認を済ませたアカウントだけです。
# MAGIC 本人確認をしていない人は、講義中は講師のデモを見てください。本人確認をすれば、あとで各自実行できます。
# MAGIC
# MAGIC ### 時間の目安
# MAGIC - 上から順にすべて実行して約4分です
# MAGIC - 最初の実行では、ライブラリのインストールとモデルのダウンロードに数分かかります
# MAGIC
# MAGIC ### うまく動かないとき
# MAGIC - 「GPU（AI Runtime）に接続してください」と出て止まる → 接続先が GPU になっていません。上の 1〜3 を見直してください
# MAGIC - `ModuleNotFoundError` が出る → インストールのセルを実行し忘れています。上から順に実行し直してください
# MAGIC - 音声のプレーヤーが表示されても音が出ない → パソコンの音量と、ブラウザのタブがミュートになっていないかを確認してください
# MAGIC
# MAGIC ## 準備: ライブラリのインストール
# MAGIC
# MAGIC AI v6 に最初から入っている PyTorch（深層学習のライブラリ。バージョン 2.11、CUDA 13.0 用）はそのまま使い、音声を扱うためのライブラリを追加します。
# MAGIC `torchaudio`（PyTorch で音声を扱う部品）は、PyTorch とバージョンをそろえないと動かないので、PyTorch の公式サイトにある CUDA 13.0 用のものを入れます。
# MAGIC インストールは数分かかります。終わると Python が自動で再起動します。

# COMMAND ----------

# DBTITLE 1,ライブラリのインストール
# MAGIC %pip install -q torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
# MAGIC %pip install -q --upgrade "transformers>=5.12.1,<6" peft safetensors "sentencepiece<0.2" soundfile numba huggingface_hub einops databricks-openai
# MAGIC %pip install -q --no-deps "git+https://github.com/facebookresearch/dacvae" "git+https://github.com/SesameAILabs/silentcipher.git@d46d7d0893a583d8968ab3a6626e2289faec9152" descript-audiotools==0.7.2 argbind==0.3.9
# MAGIC %pip install -q julius librosa pyloudnorm ffmpy flatten-dict importlib-resources markdown2 randomname rich pystoi torch-stoi pydub docstring-parser tensorboard scipy matplotlib "protobuf>=6.33.6"
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC 補足: インストールのセルが4行に分かれているのは、ライブラリどうしの相性の問題を避けるためです。
# MAGIC ライブラリは、動くのに必要な別のライブラリ（**依存ライブラリ**）も一緒に入れようとします。
# MAGIC `descript-audiotools` は古い `protobuf` を必要としますが、ノートブック自体は新しい `protobuf` がないと動きません。
# MAGIC そこで `--no-deps`（依存ライブラリを自動では入れない）を付けて入れ、必要なものは別の行で入れています。
# MAGIC
# MAGIC 次のセルでは、PyTorch などのバージョンと GPU の名前を表示します。**見るところ**: `GPU: NVIDIA A10G` と表示されること。

# COMMAND ----------

# DBTITLE 1,環境の確認
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"  # 高速ダウンロード機能の設定が最初から有効になっているが、必要な部品が入っていないため無効にする

import torch, torchaudio, transformers
print(f"torch {torch.__version__} / torchaudio {torchaudio.__version__} / transformers {transformers.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'なし'}")
assert torch.cuda.is_available(), "GPU（AI Runtime）に接続してください"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Irodori-TTS のプログラムを取得し、読み上げ用の関数を用意する
# MAGIC
# MAGIC **やること**
# MAGIC 1. Irodori-TTS を動かすためのプログラムを GitHub（プログラムを公開・共有するサイト）からダウンロードします。2026年11月18日の版（コミット）に固定しているので、作者が更新しても同じように動きます
# MAGIC 2. `say()` という関数を用意します。文章を渡すと音声を作り、その場で再生できるプレーヤーを表示します。モデル本体（重み）は、最初に使うときに Hugging Face から自動でダウンロードされます
# MAGIC
# MAGIC **見るところ**: 「✅ 準備ができました」と表示されること。

# COMMAND ----------

# DBTITLE 1,コードの取得
import subprocess, sys

UPSTREAM_REPO = "https://github.com/Aratako/Irodori-TTS.git"
UPSTREAM_SHA = "f01c08cd40c0afa62a862439a5de12f6dcf62054"  # 2026-11-18 時点の main（動作確認済み）
WORK_DIR = "/tmp/irodori/Irodori-TTS"

if not os.path.isdir(WORK_DIR):
    subprocess.run(["git", "clone", "-q", UPSTREAM_REPO, WORK_DIR], check=True)
subprocess.run(["git", "-C", WORK_DIR, "checkout", "-q", UPSTREAM_SHA], check=True)
sys.path.insert(0, WORK_DIR)
print("✅ Irodori-TTS のコードを取得しました")

# COMMAND ----------

# DBTITLE 1,読み上げ用の関数を用意する
import io, time
import soundfile as sf
from huggingface_hub import snapshot_download
from IPython.display import Audio, display
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

_runtimes = {}

def load_tts(repo_id: str) -> InferenceRuntime:
    """Hugging Face からモデルを取得して GPU に読み込む（2回目以降は読み込み済みのものを使う）"""
    if repo_id not in _runtimes:
        start = time.time()
        snap = snapshot_download(repo_id=repo_id, allow_patterns=["model.safetensors", "tokenizer/*"])
        _runtimes[repo_id] = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=os.path.join(snap, "model.safetensors"),
            model_device="cuda", model_precision="bf16",
            codec_device="cuda", codec_precision="bf16",
        ))
        print(f"{repo_id} を読み込みました（{time.time() - start:.0f}秒）")
    return _runtimes[repo_id]

def say(text: str, repo_id: str = "Aratako/Irodori-TTS-v4.1-Small", show: bool = True, **params) -> dict:
    """text を読み上げ、音声を再生できる形で表示する。params には seed、caption、num_steps などを渡せる"""
    runtime = load_tts(repo_id)
    params.setdefault("no_ref", True)  # 参照音声を使わない（声はシードと caption で決まる）
    start = time.perf_counter()
    result = runtime.synthesize(SamplingRequest(text=text, **params), log_fn=None)
    elapsed = time.perf_counter() - start
    audio = result.audio.detach().to("cpu", dtype=torch.float32).squeeze(0).numpy()
    buf = io.BytesIO()
    sf.write(buf, audio, result.sample_rate, format="WAV")
    seconds = len(audio) / result.sample_rate
    if show:
        print(f"音声 {seconds:.1f}秒 を {elapsed:.2f}秒 で生成（シード {result.used_seed}）")
        display(Audio(data=buf.getvalue()))
    return {"wav": buf.getvalue(), "audio_seconds": seconds, "synth_seconds": elapsed, "seed": result.used_seed}

print("✅ 準備ができました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: まずは読み上げてみる
# MAGIC
# MAGIC **やること**: 1つの文章を読み上げさせます。
# MAGIC 1回目は、モデルのダウンロードと GPU への読み込みに時間がかかります。
# MAGIC
# MAGIC **見るところ**: セルの下に表示されるプレーヤーの ▶ を押して聞いてください。
# MAGIC 「音声 ◯秒 を ◯秒 で生成」は、何秒ぶんの音声を、何秒かけて作ったかという意味です。

# COMMAND ----------

# DBTITLE 1,基本の読み上げ
_ = say("こんにちは。今日は大規模言語モデルの仕組みと、データブリックスでの使い方を学びます。", seed=42)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: シードを変えると声が変わる
# MAGIC
# MAGIC **やること**: 同じ文章を、シード（乱数の出発点）を 1、2、3 と変えて読み上げさせます。
# MAGIC
# MAGIC **仕組み**: このモデルはノイズから音声を作るので、最初のノイズ（乱数）が違うと、声も違ってきます。
# MAGIC お手本の声（参照音声）を渡していないので、どんな声になるかはシードで決まります。
# MAGIC Exercise 1 で、LLM の答えが Temperature（ばらつき）によって変わったのと似ています。
# MAGIC
# MAGIC **見るところ**: 3つの声を聞き比べてください。気に入った声があれば、そのシードを使えば同じ声を何度でも出せます。

# COMMAND ----------

# DBTITLE 1,シードを変えて聞き比べる
for seed in [1, 2, 3]:
    print(f"--- seed = {seed}")
    _ = say("この声は、乱数のシードによって決まります。", seed=seed)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: 声の雰囲気を文章で指定する（ボイスデザイン）
# MAGIC
# MAGIC **やること**: `caption`（説明文）に声の特徴を書いて、同じ文章を3通りの声で読み上げさせます。
# MAGIC Exercise 1 で、LLM のシステムプロンプトに「関西弁で」と書いて口調を変えたのと似た使い方です。
# MAGIC
# MAGIC **見るところ**: 説明文に書いた雰囲気（低い声・明るい声・アナウンサー風）に近い声になっているか。
# MAGIC 説明文を自分で書き換えて試してみてください。

# COMMAND ----------

# DBTITLE 1,caption で声を指定する
captions = [
    "落ち着いた低めの声の男性が、ゆっくり丁寧に話している。",
    "明るく元気な若い女性が、楽しそうに話している。",
    "ニュースを読み上げるアナウンサーのように、はっきりと話している。",
]
for caption in captions:
    print(f"--- caption: {caption}")
    _ = say("本日の講義では、大規模言語モデルについて学びます。", caption=caption, seed=0)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 蒸留モデルで速くする（40回 → 4回）
# MAGIC
# MAGIC **やること**: 同じ文章を、通常のモデルと蒸留モデルで読み上げさせ、生成にかかった時間と音を比べます。
# MAGIC
# MAGIC **仕組み**: 通常のモデルは、ノイズを少しずつ音声に近づける処理を **40回** 繰り返します。
# MAGIC `v4.1-Small-MF` は、通常のモデルを先生役にして、「40回ぶんの変化を、少ない回数でまとめて進める」ように学習した **蒸留モデル** で、**4回** で済みます。
# MAGIC 講義で扱った DeepSeek R1 の蒸留モデルと同じく、大きな（または遅い）モデルのふるまいを、軽いモデルに移す考え方です。
# MAGIC
# MAGIC 公平に比べるため、測る前に1回ずつ動かしておきます（GPU は最初の1回だけ準備の時間がかかるため）。
# MAGIC
# MAGIC **見るところ**: 「音声 ◯秒 を ◯秒 で生成」の、生成にかかった秒数を比べてください。

# COMMAND ----------

# DBTITLE 1,生成時間と音を比べる
text = "蒸留したモデルは、少ない計算で元のモデルに近い音声を作ることができます。"
models = {
    "通常（Rectified Flow, 40ステップ）": "Aratako/Irodori-TTS-v4.1-Small",
    "蒸留（MeanFlow, 4ステップ）": "Aratako/Irodori-TTS-v4.1-Small-MF",
}
for label, repo_id in models.items():
    load_tts(repo_id)
    say(text, repo_id=repo_id, seed=7, show=False)  # 1回目は GPU の準備が入るので、測定の前に1回動かしておく
    print(f"--- {label}")
    r = say(text, repo_id=repo_id, seed=7)
    print(f"    実時間比: 音声1秒あたり {r['synth_seconds'] / r['audio_seconds']:.3f}秒")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 観察ポイント
# MAGIC - A10 で試したところ、6.5秒の音声の生成が 1.14秒 → 0.28秒 と約4倍速くなりました
# MAGIC - 回数は10分の1なのに10倍速くならないのは、文章の読み込みや、潜在表現を音に戻す処理（コーデック）など、回数に関係なくかかる処理があるためです
# MAGIC - 音の自然さや、漢字の読みの正確さがどれくらい変わるか、聞き比べてみてください
# MAGIC - 「実時間比」は、音声1秒を作るのに何秒かかったかです。1 より小さければ、話す速さより速く作れている（リアルタイムより速い）という意味です

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: LLM に原稿を書かせて、TTS に読ませる
# MAGIC
# MAGIC **やること**
# MAGIC 1. Exercise 1 で使った Foundation Model API の LLM（`databricks-gpt-oss-120b`）に、30秒ほどのナレーション原稿を書かせます
# MAGIC 2. その原稿を、Irodori-TTS で読み上げます
# MAGIC
# MAGIC 文章を作る AI と、声を作る AI をつなげると、ナレーションや音声案内を自動で作れます。
# MAGIC 講義の冒頭で見た CM も、このように役割の違う AI を順番につないで作っています。
# MAGIC
# MAGIC Irodori-TTS は1回に約30秒までしか話せないので、原稿を「。」「！」「？」で文ごとに分けて読み上げ、最後に1つにつなげます。
# MAGIC
# MAGIC **見るところ**: LLM が書いた原稿（1つ目のセル）と、それを読み上げたナレーション（2つ目のセル）。`topic` を好きなテーマに変えて試してみてください。

# COMMAND ----------

# DBTITLE 1,LLM で原稿を作る
from databricks_openai import DatabricksOpenAI

llm = DatabricksOpenAI()
topic = "大規模言語モデルが次のトークンを予測して文章を作る仕組み"  # 好きなテーマに変えてみてください

response = llm.chat.completions.create(
    model="databricks-gpt-oss-120b",
    messages=[
        {"role": "system", "content": "あなたはラジオ番組の構成作家です。耳で聞いて分かる、短い文の日本語で原稿を書いてください。英字や記号、箇条書きは使わず、読み上げる文章だけを出力してください。"},
        {"role": "user", "content": f"「{topic}」を、大学1年生向けに30秒ほどで説明するナレーション原稿を書いてください。"},
    ],
    max_tokens=2000,
    reasoning_effort="low",
)
script = response.choices[0].message.content
print(script)

# COMMAND ----------

# DBTITLE 1,原稿を読み上げる
import re
import numpy as np

sentences = [s for s in re.split(r"(?<=[。！？])", script.replace("\n", "")) if s.strip()]
voice = dict(caption="落ち着いた声の女性が、ラジオ番組でわかりやすく解説している。", seed=0)

pieces, sample_rate = [], None
for s in sentences:
    r = say(s, repo_id="Aratako/Irodori-TTS-v4.1-Small", show=False, **voice)
    audio, sample_rate = sf.read(io.BytesIO(r["wav"]))
    pieces += [audio, np.zeros(int(sample_rate * 0.3))]  # 文と文の間に 0.3 秒の間を入れる

narration = np.concatenate(pieces)
buf = io.BytesIO()
sf.write(buf, narration, sample_rate, format="WAV")
print(f"{len(sentences)}文、{len(narration) / sample_rate:.1f}秒のナレーションを作りました")
display(Audio(data=buf.getvalue()))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 観察ポイント
# MAGIC - 文ごとに別々に作っても、同じ `caption` と `seed` を使うと、声がそろいやすくなります
# MAGIC - LLM の原稿に英字や記号が混ざると、TTS が読み方を間違えやすくなります。システムプロンプトで「英字や記号は使わず、読み上げる文章だけ」と頼んでいるのはそのためです。2つの AI をつなぐときは、受け取る側が扱いやすい形で渡すことが大切です
# MAGIC - 実際のサービスでは、作った音声ファイルを Unity Catalog のボリューム（ファイルの置き場）に保存したり、TTS を Model Serving で API として公開してアプリから呼び出したりします

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 7 のまとめ
# MAGIC
# MAGIC 1. **音声合成（TTS）も Transformer でできている**
# MAGIC    - Irodori-TTS は DiT（Diffusion Transformer）で、文章を Attention で参照しながら、音声の潜在表現を作る
# MAGIC    - LLM とは違い、次のトークンを1つずつではなく、ノイズから発話全体を少しずつ作り上げる
# MAGIC
# MAGIC 2. **乱数と指示で出力を変えられる**
# MAGIC    - シードで声が変わり、`caption` で声の雰囲気を文章で指定できる
# MAGIC
# MAGIC 3. **蒸留で速くできる**
# MAGIC    - 40ステップのモデルを先生にして、4ステップで動く軽いモデルを作れる
# MAGIC
# MAGIC 4. **モデルを組み合わせる**
# MAGIC    - LLM が原稿を書き、TTS が読み上げる。それぞれ得意なモデルをつなぐと、できることが広がる
# MAGIC
# MAGIC ## 📝 やってみたい人へ（発展）
# MAGIC - `topic` を変えて、自分の研究テーマやサークルの紹介ナレーションを作る
# MAGIC - `say()` に `num_steps=10` や `num_steps=20` を渡して、通常モデルの生成の回数を減らし、音の自然さと生成時間の関係を調べる
# MAGIC - Irodori-TTS を Databricks の Model Serving で API として公開し、アプリから呼び出す例: [model-irodori-tts-on-databricks](https://github.com/hiouchiy/model-irodori-tts-on-databricks)
