# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 7（おまけ）: LLM × 音声合成 — Irodori-TTS で日本語を話させる
# MAGIC
# MAGIC ## 目的
# MAGIC - テキストから音声を作るモデル（TTS: Text-to-Speech）を GPU で動かす
# MAGIC - 「声の雰囲気」を文章で指定する（ボイスデザイン）
# MAGIC - 蒸留で生成ステップを 40 → 4 に減らしたモデルと速さ・音質を比べる
# MAGIC - LLM に原稿を書かせ、TTS に読ませる（LLM と音声モデルの組み合わせ）
# MAGIC
# MAGIC ## 実行環境
# MAGIC - **サーバーレス GPU（AI Runtime）**、アクセラレータ **A10**、ベース環境 **AI v6**
# MAGIC - Free Edition では、LinkedIn で本人確認したアカウントだけが GPU を使えます。本人確認していない人は、講師のデモを見るか、あとで各自実行してください
# MAGIC - 初回はライブラリのインストールとモデルのダウンロードで数分かかります
# MAGIC
# MAGIC ## Irodori-TTS について
# MAGIC [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) は日本語専用のオープンな TTS モデルです。ここでは MIT ライセンスの小さい版を使います。
# MAGIC
# MAGIC | モデル | パラメータ数 | 生成ステップ | 特徴 |
# MAGIC |---|---|---|---|
# MAGIC | [`Aratako/Irodori-TTS-v4.1-Small`](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) | 約 0.8B | 40 | 基本のモデル。漢字の読みが正確 |
# MAGIC | [`Aratako/Irodori-TTS-v4.1-Small-MF`](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) | 約 0.8B | 4 | 上のモデルを先生役にして蒸留した版（MeanFlow） |
# MAGIC
# MAGIC ### LLM との関係
# MAGIC - 中心にあるのは **DiT（Diffusion Transformer）** です。LLM と同じ Transformer ブロックを積み重ねた構造で、入力した文章（テキストエンコーダーの出力）を Attention で参照しながら音声を作ります
# MAGIC - ただし LLM のように「次のトークンを1つずつ予測する」のではありません。ノイズから始めて、少しずつ音声に近づける処理（Rectified Flow）を数十回繰り返して、発話全体を一度に作ります
# MAGIC - 作るのは波形そのものではなく、音声を圧縮した数値の列（潜在表現）です。最後に音声コーデック（DACVAE）が 48 kHz の波形に戻します
# MAGIC
# MAGIC ### 使うときの注意
# MAGIC - 実在の人物の声をまねて、本人になりすますような使い方はしないでください
# MAGIC - Irodori-TTS は、生成した音声に聞こえない電子透かし（SilentCipher）を埋め込みます。AI が作った音声だと後から判別できるようにするための仕組みです

# COMMAND ----------

# MAGIC %md
# MAGIC ## セットアップ: 必要なライブラリのインストール
# MAGIC
# MAGIC AI v6 に入っている PyTorch（2.11、CUDA 13.0）をそのまま使い、音声処理に必要なライブラリを追加します。
# MAGIC `torchaudio` は PyTorch とバージョンを揃える必要があるので、PyTorch 公式の CUDA 13.0 用のパッケージから入れます。

# COMMAND ----------

# DBTITLE 1,ライブラリのインストール
# MAGIC %pip install -q torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
# MAGIC %pip install -q --upgrade "transformers>=5.12.1,<6" peft safetensors "sentencepiece<0.2" soundfile numba huggingface_hub einops databricks-openai
# MAGIC %pip install -q --no-deps "git+https://github.com/facebookresearch/dacvae" "git+https://github.com/SesameAILabs/silentcipher.git@d46d7d0893a583d8968ab3a6626e2289faec9152" descript-audiotools==0.7.2 argbind==0.3.9
# MAGIC %pip install -q julius librosa pyloudnorm ffmpy flatten-dict importlib-resources markdown2 randomname rich pystoi torch-stoi pydub docstring-parser tensorboard scipy matplotlib "protobuf>=6.33.6"
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC `descript-audiotools` は古い `protobuf` を要求しますが、そのまま入れるとノートブックの動作に必要な新しい `protobuf` と衝突します。
# MAGIC そこで `--no-deps`（依存ライブラリを入れない）で入れ、必要なものは別の行で入れています。

# COMMAND ----------

# DBTITLE 1,環境の確認
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"  # サーバーレス GPU では 1 が設定されているが hf_transfer が入っていないため無効にする

import torch, torchaudio, transformers
print(f"torch {torch.__version__} / torchaudio {torchaudio.__version__} / transformers {transformers.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'なし'}")
assert torch.cuda.is_available(), "GPU（AI Runtime）に接続してください"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Irodori-TTS のコードを取得してモデルを読み込む
# MAGIC
# MAGIC 推論用のコードは GitHub から取得します。動作を確認したコミットに固定しているので、上流が更新されても同じ結果になります。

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
# MAGIC 1回目はモデルのダウンロードと読み込みに時間がかかります。セルの下に表示されるプレーヤーで再生してください。

# COMMAND ----------

# DBTITLE 1,基本の読み上げ
_ = say("こんにちは。今日は大規模言語モデルの仕組みと、データブリックスでの使い方を学びます。", seed=42)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: シードを変えると声が変わる
# MAGIC
# MAGIC 参照する音声を渡さない場合、どんな声になるかは乱数（シード）で決まります。
# MAGIC LLM の Temperature と同じように、同じ文章でも乱数によって出力が変わることを確かめます。

# COMMAND ----------

# DBTITLE 1,シードを変えて聞き比べる
for seed in [1, 2, 3]:
    print(f"--- seed = {seed}")
    _ = say("この声は、乱数のシードによって決まります。", seed=seed)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: 声の雰囲気を文章で指定する（ボイスデザイン）
# MAGIC
# MAGIC `caption` に声の特徴を書くと、それに近い声で読み上げます。LLM のシステムプロンプトで口調を指定したのと似た使い方です。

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
# MAGIC ## Step 5: 蒸留モデルで速くする（40ステップ → 4ステップ）
# MAGIC
# MAGIC 通常のモデルは、ノイズを少しずつ音声に近づける処理を **40回** 繰り返します。
# MAGIC `v4.1-Small-MF` は、通常のモデルを先生役にして「40回分の変化を少ない回数でまとめて進める」ように学習した **蒸留モデル** で、**4回** で済みます。
# MAGIC 講義で扱った DeepSeek R1 の蒸留モデルと同じく、大きな（または遅い）モデルの振る舞いを、軽いモデルに移す考え方です。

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
# MAGIC - ステップ数は10分の1なのに10倍にならないのは、文章の読み込みや、潜在表現を波形に戻す処理（コーデック）など、ステップ数に関係しない処理があるためです
# MAGIC - 音質や読みの正確さがどの程度変わるか、聞き比べてみてください
# MAGIC - 「実時間比」が 1 より小さければ、音声の長さより短い時間で作れている（リアルタイムより速い）という意味です

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: LLM に原稿を書かせて、TTS に読ませる
# MAGIC
# MAGIC Exercise 1 で使った Foundation Model API で原稿を作り、その原稿を Irodori-TTS で読み上げます。
# MAGIC 文章を作るモデルと、声を作るモデルを組み合わせると、ナレーションや音声案内を自動で作れます。
# MAGIC
# MAGIC Irodori-TTS は1回に約30秒まで話せるので、原稿は文ごとに分けて読み上げ、最後につなげます。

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
# MAGIC - 文ごとに生成しても、同じ `caption` と `seed` を使うと声がそろいやすくなります
# MAGIC - LLM の原稿に英字や記号が混ざると、読み方を間違えやすくなります。システムプロンプトで「読み上げる文章だけ」と指定しているのはそのためです
# MAGIC - 実務では、生成した音声ファイルを Unity Catalog のボリュームに保存したり、Model Serving のエンドポイントにして、アプリから呼び出したりします

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 7 のまとめ
# MAGIC
# MAGIC 1. **TTS も Transformer でできている**
# MAGIC    - Irodori-TTS は DiT（Diffusion Transformer）で、文章を Attention で参照しながら音声の潜在表現を作る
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
# MAGIC ## 📝 発展課題（オプション）
# MAGIC - `topic` を変えて、自分の研究テーマの紹介ナレーションを作る
# MAGIC - `num_steps` を 10、20 と変えて、通常モデルの音質と生成時間の関係を調べる
# MAGIC - Databricks 上で Irodori-TTS をサービングして、アプリから呼び出す: [model-irodori-tts-on-databricks](https://github.com/hiouchiy/model-irodori-tts-on-databricks)
