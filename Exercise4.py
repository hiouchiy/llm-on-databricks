# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 4: オープンモデルを自分の GPU で動かす（Gemma 3 270M）
# MAGIC
# MAGIC ## このノートブックでやること
# MAGIC Exercise 1〜3 では、Databricks が用意している LLM に、インターネット越しに質問を送って答えをもらいました（Foundation Model API）。
# MAGIC モデル本体は Databricks 側にあり、私たちは使うだけでした。
# MAGIC
# MAGIC このノートブックでは、公開されているモデルのファイルを自分の環境にダウンロードし、自分の GPU の上で動かします。
# MAGIC 「LLM は、ダウンロードして動かせる1つのプログラム（とデータ）なんだ」という感覚をつかむのが目的です。
# MAGIC
# MAGIC 1. モデルをダウンロードして GPU に読み込む
# MAGIC 2. まずは `pipeline` で、1行で答えさせる
# MAGIC 3. その中で何が起きているか（トークン化 → チャットテンプレート → 生成 → 文章に戻す）を1つずつ見る
# MAGIC 4. 3 の手順を関数にまとめる
# MAGIC 5. 会話の続きを話させる
# MAGIC 6. 質問応答・要約・感情の分類をさせてみる
# MAGIC 7. 速さとメモリの使用量を測る
# MAGIC 8. 複数の質問をまとめて処理する
# MAGIC
# MAGIC ## 前提知識
# MAGIC - **モデル**: LLM の本体のこと。中身は大量の数値（**重み**、または**パラメータ**）の集まりで、この数値で「次にどの言葉が来やすいか」を計算します
# MAGIC - **パラメータ数**: 重みの個数。多いほど賢くなりやすい一方、動かすのに大きなメモリと計算が必要になります。今日使う Gemma 3 270M は 2.7億個で、LLM の中ではとても小さい部類です（大きなモデルは数千億個あります）
# MAGIC - **Hugging Face**: 世界中の研究者や企業がモデルを公開している Web サイト。GitHub のモデル版のような場所です
# MAGIC - **GPU**: 画像処理用に作られた計算装置。同じ種類の計算を大量に同時に行うのが得意なので、LLM の計算にも使われます
# MAGIC - **トークン**: LLM が文章を扱うときの単位。単語や文字の一部くらいの大きさです
# MAGIC
# MAGIC ## 使うモデル: Gemma 3 270M
# MAGIC - Google が公開している Gemma 3 シリーズでいちばん小さいモデルです（ここでは同じ中身を `unsloth/gemma-3-270m-it` から取得します。ライセンスへの同意画面がなく、すぐにダウンロードできるためです）
# MAGIC - パラメータ数は 2.7億。BF16（数値を 16 ビットで表す形式）で約 540MB と、スマートフォンでも動く大きさです
# MAGIC - 名前の `it` は「指示に従うように追加で学習した版（instruction-tuned）」という意味で、チャットで使えます
# MAGIC - 小さいので、答えの正確さは Exercise 1〜3 で使った大きなモデルにはかないません。ここでは「小さなモデルでどこまでできるか」を見ます

# COMMAND ----------

# MAGIC %md
# MAGIC ## ⚠️ このノートブックの進め方（GPU が必要です）
# MAGIC
# MAGIC ### コンピュートの選び方
# MAGIC このノートブックは GPU で動かします。画面右上の「接続」から、次のように選んでください。
# MAGIC
# MAGIC 1. **接続先**: サーバーレス GPU（Databricks では「AI Runtime」と呼びます）
# MAGIC 2. **アクセラレータ**（使う GPU の種類）: **A10**
# MAGIC 3. **ベース環境**: 右側の「環境」パネルで **AI v6** を選ぶ。PyTorch など、AI でよく使うライブラリが最初から入っている環境です
# MAGIC
# MAGIC Free Edition で GPU を使えるのは、LinkedIn で本人確認を済ませたアカウントだけです。
# MAGIC 本人確認をしていない人は、講義中は講師の画面（デモ）を見てください。本人確認をすれば、あとで各自実行できます。
# MAGIC
# MAGIC ### 時間の目安
# MAGIC - 上から順にすべて実行して約4分です
# MAGIC - 最初の実行では、GPU の準備とモデルのダウンロードに1〜2分かかります。止まっているように見えても、しばらく待ってください
# MAGIC
# MAGIC ### うまく動かないとき
# MAGIC - 「GPUが利用できません」と表示される → 接続先が CPU のサーバーレスになっています。上の 1〜3 を見直してください
# MAGIC - `ModuleNotFoundError` が出る → 最初のインストールのセルを実行し忘れています。上から順に実行し直してください
# MAGIC - 途中でエラーになった → 一度「実行」メニューから「すべてのセルの出力をクリア」し、上から順に実行し直すと直ることがあります
# MAGIC
# MAGIC 動作を確認した環境（2026年12月）: AI v6（Python 3.12 / CUDA 13.0）＋ A10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備: ライブラリのインストールと GPU の確認
# MAGIC
# MAGIC **ライブラリ**とは、よく使う処理をまとめた部品のようなプログラムです。ここでは次のものを最新版にします。
# MAGIC - `transformers`: Hugging Face が作っている、LLM を読み込んで動かすためのライブラリ
# MAGIC - `accelerate`: モデルを GPU に効率よく載せるためのライブラリ
# MAGIC - `sentencepiece`: 文章をトークンに分けるときに使うライブラリ
# MAGIC - `huggingface_hub`: Hugging Face からファイルをダウンロードするためのライブラリ
# MAGIC
# MAGIC `%pip install` はライブラリを入れる命令です。入れたあとは `restartPython()` で Python を再起動し、新しいライブラリを読み込み直します。
# MAGIC 再起動すると、それまでに作った変数は消えます。このため、インストールのセルはいつも最初に実行します。
# MAGIC
# MAGIC 次の2つのセルでは、GPU が使えるか、ライブラリのどのバージョンが入ったかを表示します。
# MAGIC **見るところ**: 「✅ GPU利用可能」と、GPU の名前（`NVIDIA A10G`）が表示されていれば大丈夫です。
# MAGIC （CUDA は、NVIDIA の GPU をプログラムから使うための仕組みです）

# COMMAND ----------

# DBTITLE 1,必要なライブラリのインストール
# MAGIC %pip install --upgrade transformers accelerate sentencepiece huggingface_hub
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,GPU確認
import torch

print("【GPUデバイス情報】")
if torch.cuda.is_available():
    print(f"✅ GPU利用可能")
    print(f"GPU数: {torch.cuda.device_count()}")
    print(f"現在のGPU: {torch.cuda.current_device()}")
    print(f"GPU名: {torch.cuda.get_device_name(0)}")
    print(f"CUDA バージョン: {torch.version.cuda}")
    
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"総メモリ: {total_memory:.2f} GB")
else:
    print("⚠️ GPUが利用できません。CPUで実行されます。")

# COMMAND ----------

# DBTITLE 1,インストール確認
import transformers
import torch

print("【インストールされたバージョン】")
print(f"transformers: {transformers.__version__}")
print(f"torch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: モデルとトークナイザーを読み込む
# MAGIC
# MAGIC **やること**: Hugging Face からモデルをダウンロードし、GPU のメモリに載せます。
# MAGIC
# MAGIC 使うものは2つです。
# MAGIC - **トークナイザー**: 文章をトークンに分け、それぞれを番号（ID）に置き換える係。LLM は文字ではなく、この番号の並びを受け取ります。答えの番号の並びを文章に戻すのもトークナイザーの仕事です
# MAGIC - **モデル**: 番号の並びを受け取り、次に来るトークンを予測する本体
# MAGIC
# MAGIC `dtype=torch.bfloat16` は、重みを BF16（16 ビットの小数）で扱うという指定です。普通の 32 ビットより精度は少し下がりますが、メモリが半分で済み、計算も速くなります。
# MAGIC
# MAGIC **見るところ**: 「パラメータ数」が約 2.7億、「GPUメモリ使用量」が 1GB 未満であることを確認してください。A10 の GPU メモリは 24GB あるので、このモデルなら余裕があります。

# COMMAND ----------

# DBTITLE 1,モデルとトークナイザーのロード
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from transformers.utils import logging as hf_logging

# 生成のたびに出る max_length の注意書きなど、細かい警告を表示しない
hf_logging.set_verbosity_error()

import os

model_id = "unsloth/gemma-3-270m-it"  # Google の "google/gemma-3-270m-it" と同じ中身。ライセンス同意なしで取得できる

print(f"【モデルのダウンロード中】")
print(f"Model ID: {model_id}")
print("初回実行時は1-2分かかります...\n")

# トークナイザーのロード
tokenizer = AutoTokenizer.from_pretrained(model_id)

# モデルのロード
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

print(f"✅ モデルのロード完了")
print(f"デバイス: {device}")
print(f"データ型: {model.dtype}")
print(f"パラメータ数: {model.num_parameters():,}")

if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    print(f"GPUメモリ使用量: {allocated:.2f} GB")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: まずは1行で答えさせる（pipeline）
# MAGIC
# MAGIC **やること**: `pipeline`（パイプライン）という便利な道具を使って、質問に答えさせます。`pipeline` は、質問を LLM が読める形に変える・答えを作る・答えを文章に戻す、という作業をまとめてやってくれます。
# MAGIC
# MAGIC **なぜやるか**: まずは細かいことを気にせず、自分の GPU の上で LLM が動くことを確かめます。中で何が起きているかは、次の Step で1つずつ分解して見ます。
# MAGIC
# MAGIC 質問の渡し方は、Exercise 1 と同じ「メッセージのリスト」（`role` と `content` の組）です。
# MAGIC
# MAGIC **見るところ**: 答えが返ってくること。小さいモデルなので、内容が間違っていることもあります。

# COMMAND ----------

# DBTITLE 1,pipeline で答えさせる
from transformers import pipeline

# 「文章を作る（text-generation）」ための pipeline を、さきほど読み込んだモデルとトークナイザーで作る
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,   # 答えの長さの上限（トークン数）
    do_sample=True,       # 確率に従ってトークンを選ぶ（毎回少し違う答えになる）
    temperature=0.7,      # 答えのばらつき（Exercise 1 の Temperature と同じ）
)

messages = [
    {"role": "user", "content": "機械学習とは何ですか？簡潔に説明してください。"}
]

result = pipe(messages)

print("【ユーザー】")
print(messages[0]["content"])
print("\n【モデル】")
# pipeline は「質問＋答え」の会話全体を返すので、最後の発言（モデルの答え）だけを表示する
print(result[0]["generated_text"][-1]["content"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: pipeline の中で何が起きているかを、1つずつ見る
# MAGIC
# MAGIC `pipeline` は便利ですが、中で何が起きているかは見えません。ここでは同じ処理を4つに分けて、1つずつ実行します。
# MAGIC
# MAGIC 1. **トークン化**：文章をトークンに分け、番号（ID）に置き換える
# MAGIC 2. **チャットテンプレート**：「ここまでが人の発言、ここからがあなたの答え」という目印を付ける
# MAGIC 3. **生成**：次のトークンを1つずつ予測して、番号の並びを伸ばしていく
# MAGIC 4. **文章に戻す**：番号の並びを文章に戻す（デコード）
# MAGIC
# MAGIC 講義で見た「次のトークン予測」が、実際にこの順番で動いていることを確かめます。

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-1. トークン化：文章を番号の並びにする
# MAGIC
# MAGIC **見るところ**: 日本語の文章が、どんな単位（トークン）に分かれるか。それぞれのトークンに番号が付いていること。LLM が受け取るのは、この番号の並びです。

# COMMAND ----------

# DBTITLE 1,文章をトークンに分ける
text = "日本の首都は東京です。"

token_ids = tokenizer.encode(text, add_special_tokens=False)          # 文章 → 番号の並び
tokens = tokenizer.convert_ids_to_tokens(token_ids)                    # 番号 → トークンの文字

print(f"文章　　: {text}")
print(f"トークン: {tokens}")
print(f"番号　　: {token_ids}")
print(f"トークン数: {len(token_ids)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-2. チャットテンプレート：人の発言とモデルの答えを区切る目印を付ける
# MAGIC
# MAGIC LLM の中身は「文章の続きを予測する」仕組みなので、どこからが人の発言で、どこからが自分の答えなのかを、決まった目印で区切って教える必要があります。この目印の付け方を **チャットテンプレート** といい、モデルごとに違います。
# MAGIC `apply_chat_template` を使うと、モデルに合った目印を自動で付けてくれます（Exercise 1 の Foundation Model API では、これを Databricks 側がやってくれていました）。
# MAGIC
# MAGIC ここではまず `tokenize=False` を指定して、目印を付けた結果を **文字のまま** 表示します。
# MAGIC
# MAGIC **見るところ**: 質問の前後に `<start_of_turn>user` や `<start_of_turn>model` のような目印が付いていること。最後の `<start_of_turn>model` が「ここからあなたの答えを書いて」という合図です（`add_generation_prompt=True` で付きます）。

# COMMAND ----------

# DBTITLE 1,チャットテンプレートを当てはめた結果を見る
messages = [
    {"role": "user", "content": "日本の最も北にある都道府県は？"}
]

prompt_text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,   # 最後に「ここから答え」の目印を付ける
    tokenize=False,               # 番号にせず、文字のまま返す（中身を見るため）
)
print(prompt_text)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-3. 生成：次のトークンを1つずつ予測する
# MAGIC
# MAGIC 目印を付けた文章を番号の並びにして、`model.generate()` に渡します。`generate` は、次のトークンを予測して付け足すことを、`max_new_tokens` 回まで繰り返します。
# MAGIC
# MAGIC - `return_tensors="pt"`：結果を PyTorch（深層学習のライブラリ）で扱える形（テンソル＝数値の配列）で受け取る
# MAGIC - `.to(model.device)`：データをモデルと同じ GPU に移す
# MAGIC - `with torch.no_grad():`：`with` は「このブロックの中だけ、ある設定を有効にする」という Python の書き方です。ここでは「学習用の記録を取らない」設定にして、メモリと時間を節約しています
# MAGIC
# MAGIC **見るところ**: 入力のトークン数と、生成後のトークン数。生成後の番号の並びは、入力の続きとして伸びています。

# COMMAND ----------

# DBTITLE 1,答えのトークンを生成する
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,          # 今度は番号の並びにする
    return_dict=True,       # model.generate() にそのまま渡せる形（辞書）で受け取る
    return_tensors="pt",
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,                 # 辞書の中身（番号の並びなど）をまとめて渡す書き方
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,                # 確率の高い候補だけから選ぶ（変な言葉が出にくくなる）
        pad_token_id=tokenizer.eos_token_id,
    )

input_length = inputs["input_ids"].shape[-1]
print(f"入力のトークン数　: {input_length}")
print(f"生成後のトークン数: {outputs.shape[-1]}（このうち {outputs.shape[-1] - input_length} 個が新しく作られた）")
print(f"新しく作られた番号: {outputs[0][input_length:].tolist()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-4. 文章に戻す（デコード）
# MAGIC
# MAGIC モデルの出力には、入力した質問の番号も含まれています。そこで、入力の長さより後ろ（＝新しく作られた部分）だけを取り出し、`tokenizer.decode` で文章に戻します。`skip_special_tokens=True` は、目印のトークンを表示しないという指定です。
# MAGIC
# MAGIC **見るところ**: 番号の並びが、読める答えの文章に戻っていること。

# COMMAND ----------

# DBTITLE 1,番号の並びを文章に戻す
generated_ids = outputs[0][input_length:]               # 新しく作られた部分だけを取り出す
answer = tokenizer.decode(generated_ids, skip_special_tokens=True)

print("【ユーザー】")
print(messages[0]["content"])
print("\n【モデル】")
print(answer)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: 4つの手順を関数にまとめる
# MAGIC
# MAGIC **やること**: Step 3 の「テンプレート → 生成 → 文章に戻す」を、`chat_with_model` という **関数** にまとめます。関数とは、何度も使う処理に名前を付けて、1行で呼び出せるようにしたものです（`def 名前(引数):` で作ります。**引数** は、関数に渡す材料です）。
# MAGIC
# MAGIC この後の Step では、この関数を何度も使います。
# MAGIC
# MAGIC **見るところ**: 関数を1行呼ぶだけで、Step 3 と同じように答えが返ってくること。

# COMMAND ----------

# DBTITLE 1,関数にまとめる
def chat_with_model(messages: list, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
    """メッセージのリストを受け取り、モデルの答え（文章）を返す。中身は Step 3 の 3-2〜3-4 と同じ"""
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,   # temperature が 0 なら、いちばん確率の高いトークンを選ぶ
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)

# 試しに呼んでみる
print(chat_with_model([{"role": "user", "content": "日本の最も北にある都道府県は？"}], max_new_tokens=150))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 pipeline と、自分で書く方法の使い分け
# MAGIC - **pipeline**：手軽に試すとき。数行で動く
# MAGIC - **自分で書く（Step 3・4）**：目印の付け方や、生成の細かい設定を変えたいとき。何が起きているかも分かる
# MAGIC
# MAGIC ここから先は、Step 4 で作った `chat_with_model` 関数を使います。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 会話の続きを話させる（マルチターン会話）
# MAGIC
# MAGIC **やること**: 3回続けて質問します。2回目の「それでは、欠点は何ですか？」の「それ」が何を指すかは、1回目の会話を見ないと分かりません。
# MAGIC
# MAGIC **仕組み**: LLM 自体は、前の会話を覚えていません。毎回、それまでの会話をすべてメッセージのリストに入れて渡すことで、続きの会話ができるようにしています（Exercise 1 の Step 4 と同じ考え方です）。
# MAGIC
# MAGIC **見るところ**: ターン2・ターン3 の答えが、前の話題（決定木）を踏まえているか。

# COMMAND ----------

# DBTITLE 1,マルチターン会話の実装
def multi_turn_chat(conversation_history: list, user_message: str) -> tuple:
    """
    マルチターン会話
    
    Args:
        conversation_history: これまでの会話履歴
        user_message: 新しいユーザーメッセージ
    
    Returns:
        (モデルの応答, 更新された会話履歴)
    """
    # ユーザーメッセージを追加
    conversation_history.append({"role": "user", "content": user_message})
    
    # モデルの応答を生成
    response = chat_with_model(conversation_history, max_new_tokens=150)
    
    # アシスタントの応答を履歴に追加
    conversation_history.append({"role": "assistant", "content": response})
    
    return response, conversation_history

# 会話の開始
conversation = []

print("=" * 60)
print("マルチターン会話のデモ")
print("=" * 60)

# ターン1
print("\n【ターン1】")
user_msg_1 = "決定木アルゴリズムの利点を教えてください"
print(f"ユーザー: {user_msg_1}")
assistant_msg_1, conversation = multi_turn_chat(conversation, user_msg_1)
print(f"モデル: {assistant_msg_1}")

# ターン2（文脈を参照）
print("\n【ターン2】")
user_msg_2 = "それでは、欠点は何ですか？"
print(f"ユーザー: {user_msg_2}")
assistant_msg_2, conversation = multi_turn_chat(conversation, user_msg_2)
print(f"モデル: {assistant_msg_2}")

# ターン3
print("\n【ターン3】")
user_msg_3 = "その欠点を克服する方法はありますか？"
print(f"ユーザー: {user_msg_3}")
assistant_msg_3, conversation = multi_turn_chat(conversation, user_msg_3)
print(f"モデル: {assistant_msg_3}")

print("\n" + "=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 🔍 確かめること
# MAGIC
# MAGIC - ターン2 の「それ」を「決定木」のこととして答えているか
# MAGIC - ターン3 の「その欠点」が、ターン2 の答えを指しているか
# MAGIC - 会話が続いて見えるのは、毎回これまでの会話をすべて渡しているから。会話が長くなるほど入力のトークンが増え、処理が重くなります

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: いろいろな仕事をさせてみる
# MAGIC
# MAGIC **やること**: 同じモデルに、質問応答・要約・感情の分類・システムプロンプト（役割の指示）の4種類の仕事をさせます。
# MAGIC
# MAGIC **見るところ**: どの仕事は小さなモデルでもこなせて、どの仕事は苦手か。
# MAGIC 感情の分類のように答えが短い仕事は比較的うまくいき、正確な知識が必要な質問では間違いやすい傾向があります。
# MAGIC `temperature`（答えのばらつき具合）は、正確さが大事な仕事では小さく、自由に書かせたい仕事では大きくしています。

# COMMAND ----------

# DBTITLE 1,タスク1: 質問応答
print("=" * 60)
print("タスク1: 質問応答")
print("=" * 60 + "\n")

qa_messages = [
    {"role": "user", "content": "トランスフォーマーアーキテクチャの主要な3つの構成要素を教えてください。"}
]

qa_response = chat_with_model(qa_messages, max_new_tokens=200, temperature=0.5)

print("【質問】")
print(qa_messages[0]["content"])
print("\n【回答】")
print(qa_response)

# COMMAND ----------

# DBTITLE 1,タスク2: テキスト要約
print("=" * 60)
print("タスク2: テキスト要約")
print("=" * 60 + "\n")

long_text = """
大規模言語モデル（LLM）は、膨大なテキストデータで訓練された深層学習モデルです。
これらのモデルは、トランスフォーマーと呼ばれるニューラルネットワークアーキテクチャに基づいており、
Attentionメカニズムを使用して文脈を理解します。
GPT、BERT、LLaMA、Gemmaなどが代表的なLLMです。
近年では、数千億パラメータを持つモデルも登場し、
質問応答、文章生成、翻訳、コード生成など、幅広いタスクで人間レベルの性能を発揮しています。
"""

summary_messages = [
    {"role": "user", "content": f"以下のテキストを1-2文で要約してください。\n\n{long_text}"}
]

summary = chat_with_model(summary_messages, max_new_tokens=100, temperature=0.3)

print("【元のテキスト】")
print(long_text)
print("\n【要約】")
print(summary)

# COMMAND ----------

# DBTITLE 1,タスク3: 感情分類
print("=" * 60)
print("タスク3: 感情分析")
print("=" * 60 + "\n")

reviews = [
    "この製品は素晴らしい！期待以上の性能です。",
    "使いにくくて最悪でした。すぐに壊れました。",
    "まあまあです。特に良くも悪くもない。"
]

for i, review in enumerate(reviews, 1):
    messages = [
        {
            "role": "user",
            "content": f"以下のレビューの感情を「ポジティブ」「ネガティブ」「中立」のいずれかで分類してください。単語のみで回答してください。\n\nレビュー: {review}"
        }
    ]
    
    sentiment = chat_with_model(messages, max_new_tokens=10, temperature=0.1)
    
    print(f"レビュー{i}: {review}")
    print(f"感情: {sentiment}\n")

# COMMAND ----------

# DBTITLE 1,タスク4: システムプロンプトの使用
print("=" * 60)
print("タスク4: システムプロンプトによる振る舞い制御")
print("=" * 60 + "\n")

# システムプロンプト付きのメッセージ
messages_with_system = [
    {
        "role": "system",
        "content": "あなたは親切な先生です。専門用語を避け、初心者にもわかりやすく説明してください。"
    },
    {
        "role": "user",
        "content": "過学習について説明してください。"
    }
]

response_with_system = chat_with_model(messages_with_system, max_new_tokens=200, temperature=0.7)

print("【システムプロンプト付き】")
print(response_with_system)

print("\n" + "-"*60 + "\n")

# システムプロンプトなし
messages_without_system = [
    {
        "role": "user",
        "content": "過学習について説明してください。"
    }
]

response_without_system = chat_with_model(messages_without_system, max_new_tokens=200, temperature=0.7)

print("【システムプロンプトなし】")
print(response_without_system)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: 速さとメモリを測る
# MAGIC
# MAGIC **やること**: 同じ質問を5回答えさせて、1回あたりにかかる時間を測ります。また、GPU のメモリをどれくらい使っているかを表示します。
# MAGIC
# MAGIC **見るところ**
# MAGIC - 「推定スループット」: 1秒あたりに作れるトークンの数（最大 50 トークンで計算した目安）。大きいほど速い
# MAGIC - 「メモリ利用率」: GPU のメモリのうち、どれくらいを使っているか。小さなモデルなのでわずかしか使いません。モデルが大きくなると、ここが足りなくなって動かせなくなります

# COMMAND ----------

# DBTITLE 1,推論速度の測定
import time

def measure_inference_speed(messages: list, num_runs: int = 5) -> dict:
    """推論速度を測定"""
    times = []
    
    for _ in range(num_runs):
        start_time = time.time()
        _ = chat_with_model(messages, max_new_tokens=50, temperature=0.7)
        end_time = time.time()
        times.append(end_time - start_time)
    
    return {
        "平均時間": sum(times) / len(times),
        "最小時間": min(times),
        "最大時間": max(times)
    }

test_messages = [
    {"role": "user", "content": "人工知能の未来について教えてください。"}
]

print("【推論速度測定】")
print("5回の実行で測定中...\n")
stats = measure_inference_speed(test_messages, num_runs=5)

for key, value in stats.items():
    print(f"{key}: {value:.4f}秒")

avg_tokens_per_sec = 50 / stats["平均時間"]
print(f"\n推定スループット: {avg_tokens_per_sec:.2f} tokens/秒")

# COMMAND ----------

# DBTITLE 1,メモリ使用量の確認
if torch.cuda.is_available():
    print("【GPUメモリ使用量】")
    
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    max_allocated = torch.cuda.max_memory_allocated(0) / 1024**3
    
    print(f"現在の割り当て: {allocated:.2f} GB")
    print(f"予約済み: {reserved:.2f} GB")
    print(f"最大割り当て: {max_allocated:.2f} GB")
    
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    utilization = (allocated / total_memory) * 100
    print(f"メモリ利用率: {utilization:.2f}%")
else:
    print("⚠️ CPUモードで実行中")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: 複数の質問をまとめて処理する（バッチ推論）
# MAGIC
# MAGIC **やること**: 3つの質問を1回の処理でまとめて答えさせます。これを**バッチ推論**と呼びます。
# MAGIC GPU は同じ計算を同時にたくさん行うのが得意なので、1つずつ処理するより全体の時間が短くなります。
# MAGIC
# MAGIC **注意点（パディング）**: まとめて処理するには、長さの違う質問をそろえる必要があります。短い質問の空いたところを埋める詰め物を**パディング**と呼びます。
# MAGIC LLM は最後のトークンの続きを生成するので、パディングは質問の**左側（前）**に入れます。右側に入れると、詰め物の後ろに続きを書こうとして、正しく生成できません。
# MAGIC
# MAGIC **見るところ**: 3つの質問それぞれに、ちゃんと答えが返っていること。「1プロンプトあたり」の時間を、Step 7 の1回あたりの時間と比べてみてください。

# COMMAND ----------

# DBTITLE 1,バッチ推論の実装
def batch_chat(messages_list: list, max_new_tokens: int = 100) -> list:
    """
    複数の会話をバッチ処理
    
    Args:
        messages_list: メッセージリストのリスト
        max_new_tokens: 生成する最大トークン数
    
    Returns:
        応答のリスト
    """
    # 生成モデル（デコーダのみ）のバッチ推論では、パディングを左側に入れる
    # （右側に入れると、パディングの後ろに続きを生成してしまう）
    tokenizer.padding_side = "left"

    # 各メッセージをテンプレート適用
    batch_inputs = []
    for messages in messages_list:
        formatted = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False  # まず文字列として取得
        )
        batch_inputs.append(formatted)
    
    # バッチトークン化（テンプレートに<bos>が含まれるので、二重に付けない）
    inputs = tokenizer(
        batch_inputs,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False
    ).to(model.device)
    
    # バッチ生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 各出力から入力部分を除いてデコード（左パディングなので入力長は全行で同じ）
    responses = []
    input_length = inputs["input_ids"].shape[1]
    for output in outputs:
        generated_ids = output[input_length:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)
        responses.append(response)
    
    return responses

# バッチテスト
batch_messages = [
    [{"role": "user", "content": "機械学習を一言で表現してください。"}],
    [{"role": "user", "content": "Pythonの特徴を1つ挙げてください。"}],
    [{"role": "user", "content": "データサイエンスに必要なスキルは？"}],
]

print("【バッチ推論】")
print(f"バッチサイズ: {len(batch_messages)}\n")

start_time = time.time()
batch_responses = batch_chat(batch_messages, max_new_tokens=80)
batch_time = time.time() - start_time

for i, (messages, response) in enumerate(zip(batch_messages, batch_responses), 1):
    print(f"【プロンプト{i}】 {messages[0]['content']}")
    print(f"【応答】 {response}")
    print("-" * 60)

print(f"\nバッチ処理時間: {batch_time:.4f}秒")
print(f"1プロンプトあたり: {batch_time/len(batch_messages):.4f}秒")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 4 のまとめ
# MAGIC
# MAGIC 1. **LLM はダウンロードして自分で動かせる**
# MAGIC    - Hugging Face から重みとトークナイザーを取得し、GPU に載せて動かした
# MAGIC
# MAGIC 2. **チャットテンプレートで会話の形にする**
# MAGIC    - `apply_chat_template` が、モデルに合った区切りの目印を付けてくれる
# MAGIC    - 書き方は2通り: 細かく制御できる `apply_chat_template` ＋ `model.generate()` と、手軽な `pipeline`
# MAGIC
# MAGIC 3. **会話の続きは、履歴を毎回渡して実現している**
# MAGIC    - LLM 自体は前の会話を覚えていない
# MAGIC
# MAGIC 4. **速さとメモリを意識する**
# MAGIC    - モデルの大きさで、必要なメモリと速さが決まる
# MAGIC    - まとめて処理（バッチ推論）すると効率がよい。そのときパディングは左側に入れる

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 Foundation Model API と、自分でモデルを動かす方法の比べ方
# MAGIC
# MAGIC | 項目 | 自分で動かす（今回の Gemma 3 270M） | Foundation Model API（Exercise 1〜3） |
# MAGIC |------|------------------------|----------------------|
# MAGIC | **始めやすさ** | モデルの準備やテンプレートの扱いが必要 | 名前を指定して呼ぶだけ |
# MAGIC | **お金のかかり方** | GPU を使った時間に応じて払う | 使ったトークンの量に応じて払う |
# MAGIC | **応答の速さ（レイテンシー）** | 通信がないぶん速い | 通信の時間がかかる |
# MAGIC | **モデルの大きさ** | GPU に載る大きさまで（今回は 2.7億） | 数百億〜数千億のモデルも使える |
# MAGIC | **自分好みに変える** | 追加で学習（ファインチューニング）できる | 基本はプロンプトの工夫だけ |
# MAGIC | **運用の手間** | 自分で管理する | Databricks が管理する |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💡 どちらを使うか
# MAGIC
# MAGIC ### 自分でモデルを動かすのが向いている場合
# MAGIC - すぐに答えが欲しい（通信の待ち時間を減らしたい）
# MAGIC - 大量の処理を休まず続ける（GPU を借りっぱなしにしたほうが安くなることがある）
# MAGIC - 自分のデータで追加の学習（ファインチューニング）をしたい（次の Exercise 5）
# MAGIC - スマートフォンや工場の機械など、インターネットにつながらない場所で動かしたい
# MAGIC - データを外部のサービスに一切送りたくない
# MAGIC
# MAGIC ### Foundation Model API が向いている場合
# MAGIC - できるだけ賢いモデルを使いたい（自分の GPU には載らない大きさのモデル）
# MAGIC - まず試してみたい、早く作りたい
# MAGIC - たまにしか使わない
# MAGIC - GPU やモデルの管理をしたくない

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎓 次の Exercise へ
# MAGIC
# MAGIC Exercise 4 では、公開されているモデルをダウンロードし、自分の GPU で会話させました。
# MAGIC 小さなモデルでも、短い答えで済む仕事はこなせる一方、知識の正確さには限界があることも分かりました。
# MAGIC
# MAGIC 次の Exercise 5 では、このモデルに追加で学習させて（ファインチューニング）、話し方を「ござる」口調に変えてみます。
