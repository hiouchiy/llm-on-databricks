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
# MAGIC 補足: インストールのセルの `%pip install` は、Python のライブラリを入れる命令です。4行は、それぞれ次のものを入れています。
# MAGIC
# MAGIC | 行 | 入れるもの |
# MAGIC |---|---|
# MAGIC | 1行目 | `torchaudio`（PyTorch で音声を扱う部品） |
# MAGIC | 2行目 | Hugging Face のライブラリ、音声ファイルを読み書きする `soundfile`、LLM を呼ぶ `databricks-openai` など |
# MAGIC | 3行目 | 音声コーデック（DACVAE）と、電子透かし（SilentCipher）など。`--no-deps` を付けて入れる |
# MAGIC | 4行目 | 3行目のライブラリが動くのに必要な部品 |
# MAGIC
# MAGIC 最後の `%restart_python` は、入れたライブラリを使えるように Python を再起動する命令です。
# MAGIC
# MAGIC 3行目と4行目を分けているのは、ライブラリどうしの相性の問題を避けるためです。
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
# MAGIC ## Step 1: Irodori-TTS のプログラムを取得する
# MAGIC
# MAGIC **やること**: Irodori-TTS を動かすためのプログラムを、GitHub（プログラムを公開・共有するサイト）からダウンロードします。
# MAGIC
# MAGIC - `git clone` は、GitHub にあるプログラム一式を手元にコピーするコマンドです。ここでは Python の `subprocess.run` を使って、ノートブックの中から実行しています
# MAGIC - `git checkout` で、2026年11月18日の版（コミット）に固定します。作者がプログラムを更新しても、この教材と同じように動きます
# MAGIC - `sys.path.insert` は、「このフォルダーにある Python のプログラムも `import` できるようにする」という設定です
# MAGIC
# MAGIC **見るところ**: 「✅ Irodori-TTS のコードを取得しました」と表示されること。

# COMMAND ----------

# DBTITLE 1,コードの取得
import subprocess, sys

UPSTREAM_REPO = "https://github.com/Aratako/Irodori-TTS.git"
UPSTREAM_SHA = "f01c08cd40c0afa62a862439a5de12f6dcf62054"  # 2026-11-18 時点の main（動作確認済み）
WORK_DIR = "/tmp/irodori/Irodori-TTS"

if not os.path.isdir(WORK_DIR):  # まだダウンロードしていなければ、ダウンロードする
    subprocess.run(["git", "clone", "-q", UPSTREAM_REPO, WORK_DIR], check=True)
subprocess.run(["git", "-C", WORK_DIR, "checkout", "-q", UPSTREAM_SHA], check=True)  # 決まった版に固定する
sys.path.insert(0, WORK_DIR)
print("✅ Irodori-TTS のコードを取得しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: まずは1つの文章を、手順どおりに音声にしてみる
# MAGIC
# MAGIC 音声を作るまでの流れを、3つのセルに分けて1つずつ見ていきます。
# MAGIC
# MAGIC | セル | やること |
# MAGIC |---|---|
# MAGIC | ① モデルを読み込む | Hugging Face からモデル本体（重み）をダウンロードし、GPU に載せる |
# MAGIC | ② 音声を作る | 読ませたい文章を渡して、音声のデータを作る |
# MAGIC | ③ 再生する | 音声のデータを WAV（音声ファイルの形式の1つ）に変換して、プレーヤーを表示する |
# MAGIC
# MAGIC ①は1回目だけ時間がかかります（ダウンロードと読み込みで1〜2分）。

# COMMAND ----------

# DBTITLE 1,① モデルを読み込む
import io, time
import soundfile as sf
from huggingface_hub import snapshot_download
from IPython.display import Audio, display
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

start = time.time()
# Hugging Face からモデルのファイルをダウンロードする（ダウンロードした場所が snap に入る）
snap = snapshot_download(repo_id="Aratako/Irodori-TTS-v4.1-Small", allow_patterns=["model.safetensors", "tokenizer/*"])

# ダウンロードしたモデルを GPU（cuda）に読み込む。bf16 は16ビットの小数で、精度をほとんど落とさずにメモリを節約できる
runtime = InferenceRuntime.from_key(RuntimeKey(
    checkpoint=os.path.join(snap, "model.safetensors"),
    model_device="cuda", model_precision="bf16",
    codec_device="cuda", codec_precision="bf16",
))
print(f"モデルを読み込みました（{time.time() - start:.0f}秒）")

# COMMAND ----------

# DBTITLE 1,② 音声を作る
request = SamplingRequest(
    text="こんにちは。今日は大規模言語モデルの仕組みと、データブリックスでの使い方を学びます。",  # 読ませたい文章
    seed=42,       # 乱数の出発点。同じ値なら同じ声になる（Step 4 で試す）
    no_ref=True,   # お手本の声（参照音声）は使わない
)
start = time.perf_counter()
result = runtime.synthesize(request, log_fn=None)
print(f"音声を作りました（{time.perf_counter() - start:.2f}秒）")
print("中身:", type(result.audio).__name__, "（数の並び）", "／ 1秒あたりの数:", result.sample_rate)

# COMMAND ----------

# MAGIC %md
# MAGIC `result.audio` は、音の波の高さを細かく記録した **数の並び** です。1秒あたり `sample_rate` 個（ここでは 48,000 個）の数で、音声を表しています。
# MAGIC このままでは聞けないので、次のセルで WAV の形に変換してプレーヤーに渡します。

# COMMAND ----------

# DBTITLE 1,③ 再生する
audio = result.audio.detach().to("cpu", dtype=torch.float32).squeeze(0).numpy()  # GPU 上の数の並びを、ふつうの数の並びに変換する
buf = io.BytesIO()                                    # メモリ上に、ファイルの代わりになる入れ物を用意する
sf.write(buf, audio, result.sample_rate, format="WAV")  # 入れ物に WAV 形式で書き込む
print(f"音声の長さ: {len(audio) / result.sample_rate:.1f}秒")
display(Audio(data=buf.getvalue()))                   # 再生できるプレーヤーを表示する

# COMMAND ----------

# MAGIC %md
# MAGIC **見るところ**: プレーヤーの ▶ を押して聞いてください。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: 何度も使うので、1つの関数にまとめる
# MAGIC
# MAGIC この後は、文章や声の設定を変えて何度も音声を作ります。そのたびに ①〜③ を書くのは大変なので、まとめて **関数** にします。
# MAGIC 関数は、「材料（引数）を渡すと、決まった手順を実行して結果を返す」ひとまとまりの処理です。`def 関数名(引数):` で作ります。
# MAGIC
# MAGIC ここで作る関数は2つです。
# MAGIC - `load_tts(repo_id)`: ①をまとめたもの。同じモデルを2回目に使うときは、読み込み済みのものを使い回す（辞書 `_runtimes` に覚えておく）
# MAGIC - `say(text, ...)`: ②と③をまとめたもの。文章を渡すと、音声を作ってプレーヤーを表示する
# MAGIC
# MAGIC `say` の引数のうち、`repo_id=...` のように `=` が付いているものは、省略したときに使われる値（既定値）があります。`**params` は、「`seed=1` や `caption="..."` のような追加の設定を、まとめて受け取る」という書き方です。
# MAGIC
# MAGIC `load_tts` の中の `if repo_id not in _runtimes:` は、「辞書にまだ入っていなければ」という意味です。入っていなければ読み込んで辞書に入れ、最後に辞書から取り出して返します。
# MAGIC
# MAGIC **見るところ**: 「✅ 準備ができました」と表示されたあと、`say` で Step 2 と同じ文章が読み上げられること。

# COMMAND ----------

# DBTITLE 1,読み上げ用の関数を用意する
_runtimes = {"Aratako/Irodori-TTS-v4.1-Small": runtime}  # 読み込み済みのモデルを覚えておく辞書（Step 2 で読み込んだものを入れておく）

def load_tts(repo_id):
    """モデルを読み込む（Step 2 の ①）。2回目以降は、読み込み済みのものを返す"""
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

def say(text, repo_id="Aratako/Irodori-TTS-v4.1-Small", show=True, **params):
    """文章を音声にして（Step 2 の ②）、プレーヤーを表示する（③）"""
    runtime = load_tts(repo_id)
    params.setdefault("no_ref", True)  # 指定がなければ、お手本の声は使わない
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
    # 後で使えるように、音声のデータと時間をまとめて返す
    return {"wav": buf.getvalue(), "audio_seconds": seconds, "synth_seconds": elapsed, "seed": result.used_seed}

print("✅ 準備ができました")

# COMMAND ----------

# DBTITLE 1,関数で読み上げる
_ = say("こんにちは。今日は大規模言語モデルの仕組みと、データブリックスでの使い方を学びます。", seed=42)

# COMMAND ----------

# MAGIC %md
# MAGIC 「音声 ◯秒 を ◯秒 で生成」は、何秒ぶんの音声を、何秒かけて作ったかという意味です。
# MAGIC `_ = say(...)` の `_` は、「返ってきた値は使わない」という意味で、よく使われる書き方です。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: シードを変えると声が変わる
# MAGIC
# MAGIC **やること**: 同じ文章を、シード（乱数の出発点）を 1、2、3 と変えて読み上げさせます。
# MAGIC
# MAGIC **仕組み**: このモデルはノイズから音声を作るので、最初のノイズ（乱数）が違うと、声も違ってきます。
# MAGIC お手本の声（参照音声）を渡していないので、どんな声になるかはシードで決まります。
# MAGIC Exercise 1 で、LLM の答えが Temperature（ばらつき）によって変わったのと似ています。
# MAGIC
# MAGIC `for seed in [1, 2, 3]:` は、「リストの値を1つずつ `seed` に入れて、字下げした行を繰り返す」という意味です（**for 文**）。ここでは `say` が3回実行されます。
# MAGIC
# MAGIC **見るところ**: 3つの声を聞き比べてください。気に入った声があれば、そのシードを使えば同じ声を何度でも出せます。

# COMMAND ----------

# DBTITLE 1,シードを変えて聞き比べる
for seed in [1, 2, 3]:
    print(f"--- seed = {seed}")
    _ = say("この声は、乱数のシードによって決まります。", seed=seed)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 声の雰囲気を文章で指定する（ボイスデザイン）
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
# MAGIC ## Step 6: 蒸留モデルで速くする（40回 → 4回）
# MAGIC
# MAGIC **やること**: 同じ文章を、通常のモデルと蒸留モデルで読み上げさせ、生成にかかった時間と音を比べます。
# MAGIC
# MAGIC **仕組み**: 通常のモデルは、ノイズを少しずつ音声に近づける処理を **40回** 繰り返します。
# MAGIC `v4.1-Small-MF` は、通常のモデルを先生役にして、「40回ぶんの変化を、少ない回数でまとめて進める」ように学習した **蒸留モデル** で、**4回** で済みます。
# MAGIC 講義で扱った DeepSeek R1 の蒸留モデルと同じく、大きな（または遅い）モデルのふるまいを、軽いモデルに移す考え方です。
# MAGIC
# MAGIC 公平に比べるため、測る前に1回ずつ動かしておきます（GPU は最初の1回だけ準備の時間がかかるため）。
# MAGIC
# MAGIC コードでは、2つのモデルを辞書 `models` に「表示名: モデルの名前」の組で入れています。`for label, repo_id in models.items():` と書くと、表示名と名前の組を1つずつ取り出して繰り返せます。蒸留モデルは、このセルで初めて読み込むので、1分ほどかかります。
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
# MAGIC ## Step 7: LLM に原稿を書かせて、TTS に読ませる
# MAGIC
# MAGIC **やること**
# MAGIC 1. Exercise 1 で使った Foundation Model API の LLM（`databricks-gpt-oss-120b`）に、30秒ほどのナレーション原稿を書かせます
# MAGIC 2. その原稿を、Irodori-TTS で読み上げます
# MAGIC
# MAGIC 文章を作る AI と、声を作る AI をつなげると、ナレーションや音声案内を自動で作れます。
# MAGIC 講義の冒頭で見た CM も、このように役割の違う AI を順番につないで作っています。
# MAGIC
# MAGIC まず LLM に原稿を書かせ、その後は「文ごとに分ける → 1文だけ試す → 全部を読んでつなげる」の順に、1つずつセルを進めます。
# MAGIC
# MAGIC LLM の呼び出し方は Exercise 1 と同じです。システムプロンプトで「英字や記号を使わない」と頼んでいる理由は、最後の観察ポイントで説明します。
# MAGIC
# MAGIC **見るところ**: LLM が書いた原稿が表示されること。`topic` を好きなテーマに変えて試してみてください。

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

# MAGIC %md
# MAGIC ### 原稿を文ごとに分ける
# MAGIC
# MAGIC Irodori-TTS は1回に約30秒までしか話せません。そこで原稿を「。」「！」「？」の後ろで区切り、1文ずつの **リスト**（`[ ]` で囲んだ、値を順番に並べたもの）にします。
# MAGIC
# MAGIC - `script.replace("\n", "")`: 原稿の改行を取り除く
# MAGIC - `re.split(r"(?<=[。！？])", ...)`: 「。」「！」「？」の直後で文章を区切る。`re` は、文字のパターンで文章を探したり区切ったりするための標準ライブラリ
# MAGIC - `[s for s in ... if s.strip()]`: 区切ったものを1つずつ `s` として取り出し、空白だけのものを除いて、新しいリストを作る（**内包表記**という書き方）
# MAGIC
# MAGIC **見るところ**: 1行に1文ずつ、番号付きで表示されること。

# COMMAND ----------

# DBTITLE 1,原稿を文ごとに分ける
import re

sentences = [s for s in re.split(r"(?<=[。！？])", script.replace("\n", "")) if s.strip()]
for i, s in enumerate(sentences, start=1):  # enumerate は、番号と中身を一緒に取り出す
    print(i, s)

# COMMAND ----------

# MAGIC %md
# MAGIC ### まず1文だけ読み上げて、声を確かめる
# MAGIC
# MAGIC 全部の文を同じ声で読ませるため、声の設定（`caption` と `seed`）を辞書 `voice` にまとめておきます。
# MAGIC `say(..., **voice)` と書くと、辞書の中身が `caption=...`, `seed=0` として `say` に渡されます。
# MAGIC
# MAGIC **見るところ**: 1文目が、ラジオの解説のような声で再生されること。声が気に入らなければ、`caption` や `seed` を変えてからもう一度実行してください。

# COMMAND ----------

# DBTITLE 1,1文目を読み上げる
voice = {"caption": "落ち着いた声の女性が、ラジオ番組でわかりやすく解説している。", "seed": 0}
_ = say(sentences[0], **voice)  # sentences[0] はリストの1つ目（番号は0から数える）

# COMMAND ----------

# MAGIC %md
# MAGIC ### 全部の文を読み上げて、1つにつなげる
# MAGIC
# MAGIC `for` で1文ずつ読み上げ、できた音声をリスト `pieces` に順番にためていきます。文と文の間には、0.3秒の無音を入れます。
# MAGIC
# MAGIC - `sf.read(io.BytesIO(r["wav"]))`: `say` が返した WAV のデータを、数の並びに戻す
# MAGIC - `np.zeros(...)`: 0 だけが並んだ数の並び。音の波の高さが 0 なので、無音になる。1秒あたり `sample_rate` 個なので、`sample_rate * 0.3` 個で 0.3 秒
# MAGIC - `np.concatenate(pieces)`: ためた数の並びを、1本につなげる。`np`（NumPy）は数の並びを扱うライブラリ
# MAGIC
# MAGIC 文の数によって、1〜2分かかります。
# MAGIC
# MAGIC **見るところ**: 「◯文、◯秒のナレーションを作りました」と表示され、原稿全体が1つのプレーヤーで再生できること。

# COMMAND ----------

# DBTITLE 1,全部の文を読み上げてつなげる
import numpy as np

pieces = []
for s in sentences:
    r = say(s, show=False, **voice)                  # show=False なので、1文ずつのプレーヤーは表示しない
    audio, sample_rate = sf.read(io.BytesIO(r["wav"]))
    pieces.append(audio)                             # 読み上げた音声
    pieces.append(np.zeros(int(sample_rate * 0.3)))  # 0.3 秒の無音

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
