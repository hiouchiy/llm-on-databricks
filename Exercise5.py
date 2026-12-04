# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 5: LLM に追加で学習させて、話し方を変える（LoRA ファインチューニング）
# MAGIC
# MAGIC ## このノートブックでやること
# MAGIC Exercise 4 で動かした小さなモデル（Gemma 3 270M）に、「ござる」口調で答える例をたくさん見せて追加で学習させます。
# MAGIC 学習の前と後で同じ質問をして、話し方が変わることを確かめます。
# MAGIC
# MAGIC 1. 学習に使うデータ（質問と答えの例）を用意する
# MAGIC 2. モデルを読み込み、学習前の答えを見ておく
# MAGIC 3. LoRA という方法で学習する（A10 で約3分）
# MAGIC 4. 学習後の答えを見て、学習前と比べる
# MAGIC 5. 学習した結果をファイルに保存し、読み込み直して使う
# MAGIC
# MAGIC ## 前提知識
# MAGIC - **学習**: モデルの重み（中の数値）を少しずつ調整して、お手本どおりの出力を出しやすくすること。講義で扱った「事前学習」「SFT」も学習の一種です
# MAGIC - **ファインチューニング**: すでに学習済みのモデルに、目的に合ったデータで追加の学習をすること。一から作るよりずっと少ないデータと計算で済みます
# MAGIC - **SFT（Supervised Fine-Tuning、教師ありファインチューニング）**: 「この質問にはこう答える」というお手本の組を見せて学習させる方法。今回はこれを行います
# MAGIC - **LoRA**: モデルの重みそのものは変えずに、小さな追加部品（**アダプター**）だけを学習する方法。学習する数値の量が全体の約1.4%で済むので、速く、少ないメモリで学習できます
# MAGIC - **データセット**: 学習や評価に使うデータの集まり
# MAGIC
# MAGIC ## 使うもの
# MAGIC - **ベースモデル**（学習の出発点にするモデル）: `unsloth/gemma-3-270m-it`（Exercise 4 と同じ）
# MAGIC - **データセット**: `bbz662bbz/databricks-dolly-15k-ja-gozarinnemon`
# MAGIC   - Databricks が公開した質問と答えのデータ「Dolly 15k」を日本語に訳し、答えを「我、りんえもんは思う。〜でござる。知らんけど。」という口調に書き換えたもの
# MAGIC - **ライブラリ**: Transformers（モデルを動かす）、PEFT（LoRA を使う）、TRL（SFT の学習をまとめて行う）。どれも Hugging Face が作っています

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
# MAGIC - 上から順にすべて実行して約5〜6分です。そのうち学習（Step 7）が約3分です
# MAGIC - 最初の実行では、GPU の準備とモデル・データのダウンロードに1〜2分かかります
# MAGIC - 学習するデータの量は、授業時間に収まるよう 3,000件に絞っています（全件では A10 で約10分）
# MAGIC
# MAGIC ### うまく動かないとき
# MAGIC - 「GPUが利用できません」と出て止まる → 接続先が GPU になっていません。上の 1〜3 を見直してください
# MAGIC - `CUDA out of memory`（GPU のメモリ不足）と出る → Step 6 の下の「メモリ不足になったら」を見てください
# MAGIC - 途中のセルだけ実行し直すとエラーになることがあります。そのときは上から順に実行し直してください
# MAGIC
# MAGIC 動作を確認した環境（2026年12月）: AI v6（Python 3.12 / CUDA 13.0）＋ A10
# MAGIC
# MAGIC Exercise 6 では、このノートブックで保存した学習結果を使います。

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備: ライブラリのインストールと GPU の確認
# MAGIC
# MAGIC 学習に使うライブラリを最新版にして、Python を再起動します（再起動すると、それまでの変数は消えます）。
# MAGIC Exercise 4 で使ったものに加えて、`datasets`（データセットを扱う）、`peft`（LoRA）、`trl`（SFT の学習）、`mlflow`（学習の記録）を入れます。
# MAGIC
# MAGIC **見るところ**: 「✅ GPU利用可能」と GPU の名前が表示されること。

# COMMAND ----------

# DBTITLE 1,必要なライブラリのインストール
# MAGIC %pip install --upgrade transformers datasets accelerate peft trl sentencepiece huggingface_hub mlflow
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,GPU確認
import torch

print("【GPU環境確認】")
if torch.cuda.is_available():
    print(f"✅ GPU利用可能")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"総メモリ: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"CUDA バージョン: {torch.version.cuda}")
else:
    print("❌ GPUが利用できません")
    print("このNotebookを実行するにはGPU環境が必要です")
    raise RuntimeError("GPU not available")

# COMMAND ----------

# DBTITLE 1,インストール確認
import transformers
import datasets
import peft
import trl
import torch

print("【インストールされたバージョン】")
print(f"transformers: {transformers.__version__}")
print(f"datasets: {datasets.__version__}")
print(f"peft: {peft.__version__}")
print(f"trl: {trl.__version__}")
print(f"torch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: 学習に使うデータを読み込む
# MAGIC
# MAGIC **やること**: Hugging Face から、ござる口調の質問と答えのデータセットをダウンロードし、中身をいくつか表示します。
# MAGIC
# MAGIC 1件のデータは次の項目でできています。
# MAGIC - `instruction`（指示）: 質問や依頼の文
# MAGIC - `input`（入力）: 質問に答えるための参考の文章。ない場合もあります
# MAGIC - `output`（出力）: お手本の答え。これがござる口調になっています
# MAGIC
# MAGIC **見るところ**: 「サンプル数」（約1.5万件）と、表示された例の「出力」が「我、りんえもんは思う。」で始まり「知らんけど。」で終わっていること。

# COMMAND ----------

# DBTITLE 1,データセットのロード
from datasets import load_dataset

dataset_name = "bbz662bbz/databricks-dolly-15k-ja-gozarinnemon"

print(f"【データセットのロード】")
print(f"Dataset: {dataset_name}\n")

# データセットをロード
dataset = load_dataset(dataset_name, split="train")

print(f"✅ データセットロード完了")
print(f"サンプル数: {len(dataset):,}")
print(f"\n【データセットの構造】")
print(dataset)

# COMMAND ----------

# DBTITLE 1,データセットのサンプル確認
import random

# ランダムに3つのサンプルを表示
print("【データセットのサンプル】\n")

for i in range(3):
    idx = random.randint(0, len(dataset) - 1)
    sample = dataset[idx]
    
    print(f"サンプル {i+1}:")
    print(f"カテゴリー: {sample.get('category', 'N/A')}")
    print(f"指示: {sample['instruction']}")
    
    if sample.get('input'):
        print(f"入力: {sample['input']}")
    
    print(f"出力: {sample['output']}")
    print("-" * 80 + "\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: データをチャットの形に直し、学習用とテスト用に分ける
# MAGIC
# MAGIC **やること**
# MAGIC 1. 各データを、Exercise 1 と同じ「メッセージのリスト」の形（ユーザーの発言とアシスタントの答え）に直します。チャットで使うモデルなので、学習のときも同じ形で見せます
# MAGIC 2. データを学習用（80%）とテスト用（20%）に分けます
# MAGIC
# MAGIC **なぜ分けるか**: 学習に使ったデータでテストすると、答えを丸暗記しているだけでも良い点が出てしまいます。
# MAGIC 学習に使っていないデータで確かめることで、初めて見る質問にも同じ口調で答えられるかが分かります。
# MAGIC
# MAGIC `seed=42` は、ランダムに分けるときの乱数を固定する指定です。何度実行しても同じ分け方になり、Exercise 6 とも同じテスト用データを使えます。

# COMMAND ----------

# DBTITLE 1,チャット形式への変換関数
def format_to_chat(example):
    """
    Dolly形式のデータをチャット形式に変換
    
    Dolly形式:
    - instruction: 指示
    - input: コンテキスト（オプション）
    - output: 期待される出力
    
    チャット形式:
    - messages: [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]
    """
    # ユーザーメッセージの構築
    if example.get('input') and example['input'].strip():
        # inputがある場合は、instruction + input
        user_content = f"{example['instruction']}\n\n{example['input']}"
    else:
        # inputがない場合は、instructionのみ
        user_content = example['instruction']
    
    # チャット形式に変換
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": example['output']}
    ]
    
    return {"messages": messages}

# データセット全体を変換
print("【データセットをチャット形式に変換中】")
dataset = dataset.map(
    format_to_chat,
    remove_columns=dataset.column_names
)

print("✅ 変換完了\n")
print("【変換後のサンプル】")
print(dataset[0]['messages'])

# COMMAND ----------

# DBTITLE 1,Train/Testスプリット
# 80%を訓練用、20%をテスト用に分割（Exercise 6 と同じ seed を使う）
dataset = dataset.train_test_split(test_size=0.2, seed=42)

# 授業時間内に終わるよう、既定では一部だけを使う
# 全件（約1.2万件）で学習する場合は None にする（A10 で 1エポック約10分が目安）
TRAIN_SAMPLES = 3000
EVAL_SAMPLES = 200

if TRAIN_SAMPLES:
    dataset['train'] = dataset['train'].shuffle(seed=42).select(range(TRAIN_SAMPLES))
if EVAL_SAMPLES:
    dataset['test'] = dataset['test'].select(range(EVAL_SAMPLES))

print("【データセット分割】")
print(f"訓練サンプル数: {len(dataset['train']):,}")
print(f"テストサンプル数: {len(dataset['test']):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: 学習の出発点にするモデルを読み込む
# MAGIC
# MAGIC **やること**: Exercise 4 と同じ Gemma 3 270M を、BF16（16ビットの小数）で GPU に読み込みます。
# MAGIC
# MAGIC `pad_token` の設定は、長さの違う文章をそろえるための詰め物（パディング）に使う記号を決めています。学習では複数のデータをまとめて処理するので必要になります。
# MAGIC
# MAGIC **見るところ**: 「パラメータ数」が約 2.7億で、「GPUメモリ使用量」が 1GB 未満であること。

# COMMAND ----------

# DBTITLE 1,モデルとトークナイザーのロード
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from transformers.utils import logging as hf_logging

# 生成のたびに出る max_length の注意書きなど、細かい警告を表示しない
hf_logging.set_verbosity_error()

model_id = "unsloth/gemma-3-270m-it"

print(f"【モデルのロード】")
print(f"Model ID: {model_id}\n")

# トークナイザーのロード
tokenizer = AutoTokenizer.from_pretrained(model_id)

# パディングトークンの設定（LoRAトレーニングに必要）
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# モデルのロード（BF16）
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="cuda",
)

print(f"✅ モデルロード完了")
print(f"パラメータ数: {model.num_parameters():,}")

# メモリ使用量確認
allocated = torch.cuda.memory_allocated(0) / 1024**3
print(f"GPUメモリ使用量: {allocated:.2f} GB")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 参考: 量子化（QLoRA）を使わない理由
# MAGIC
# MAGIC **量子化**とは、重みの数値を少ないビット数（たとえば 4 ビット）で表して、モデルを小さくする方法です。精度は少し下がりますが、必要なメモリが大きく減ります。
# MAGIC
# MAGIC - 270M のモデルは BF16 のままでも約 540MB で、A10（GPU メモリ 24GB）に余裕で載ります。なので今回は量子化しません
# MAGIC - 70億（7B）以上のモデルを小さな GPU で学習するときは、4 ビットに量子化したモデルに LoRA を組み合わせる **QLoRA** という方法がよく使われます
# MAGIC - QLoRA には `bitsandbytes` というライブラリが必要です（AI v6 には入っていないので、使うときは `%pip install bitsandbytes` で追加します）

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: LoRA の設定を決める
# MAGIC
# MAGIC **やること**: LoRA で追加する小さな部品（アダプター）の大きさや、どこに付けるかを決めます。
# MAGIC
# MAGIC LoRA のイメージ: モデルの中には、入力に重みを掛け合わせる計算をする層（**線形層**）がたくさんあります。
# MAGIC LoRA は、元の重みは固定したまま、それぞれの線形層に「小さな補正用の重み」を足し、その補正の部分だけを学習します。
# MAGIC 元のモデルを壊さずに、少ない計算で振る舞いを変えられるのが利点です。
# MAGIC
# MAGIC **見るところ**: 表示された設定の値。意味は下の表にまとめています。

# COMMAND ----------

# DBTITLE 1,LoRA設定の定義
from peft import LoraConfig, TaskType

# LoRA設定
lora_config = LoraConfig(
    r=16,                         # ランク: 補正用の重みの大きさ
    lora_alpha=32,                # 補正をどれくらい強く効かせるか（r の2倍がよく使われる）
    target_modules="all-linear",  # すべての線形層に補正を付ける
    lora_dropout=0.05,            # 過学習を防ぐため、学習中に一部の値を無視する割合
    bias="none",                  # バイアス（足し算の項）は学習しない
    task_type=TaskType.CAUSAL_LM  # 「次のトークンを予測する」タイプのモデル
)

print("【LoRA設定】")
print(f"ランク (r): {lora_config.r}")
print(f"Alpha: {lora_config.lora_alpha}")
print(f"対象モジュール: {lora_config.target_modules}")
print(f"ドロップアウト: {lora_config.lora_dropout}")
print(f"タスクタイプ: {lora_config.task_type}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 LoRA の設定の意味
# MAGIC
# MAGIC | 設定 | 意味 | よく使う値 |
# MAGIC |----------|------|--------|
# MAGIC | **r**（ランク） | 補正用の重みの大きさ。大きいほど細かく変えられるが、学習する量も増える | 8〜32 |
# MAGIC | **lora_alpha** | 補正をどれくらい強く効かせるかの係数 | `r` の2倍がよく使われる |
# MAGIC | **target_modules** | 補正を付ける層。`"all-linear"` はすべての線形層（講義で扱った Attention の部分と、その後ろの全結合の部分）に付ける | `"all-linear"` にすると、少ない学習でも効果が出やすい |
# MAGIC | **lora_dropout** | 学習中にランダムに一部の値を無視して、お手本の丸暗記（**過学習**）を防ぐ割合 | 0.05〜0.1 |
# MAGIC
# MAGIC **学習する数値の量の違い**
# MAGIC - すべての重みを学習する場合: 約 2.7億個（100%）
# MAGIC - LoRA（r=16、all-linear）の場合: 約 380万個（約1.4%）。Step 7 の最初に表示される `trainable params` がこの数です

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 学習する前の答えを見ておく
# MAGIC
# MAGIC **やること**: 学習の前に、3つの質問に答えさせておきます。Step 8 で学習後の答えと比べるためです。
# MAGIC
# MAGIC **見るところ**: 普通の口調で答えていること（ござる口調ではないこと）。

# COMMAND ----------

# DBTITLE 1,ファインチューニング前のテスト
def test_model(model, tokenizer, test_prompts):
    """モデルをテストする関数"""
    print("【ファインチューニング前の性能】\n")
    model.eval()
    
    for i, prompt in enumerate(test_prompts, 1):
        messages = [{"role": "user", "content": prompt}]
        
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        print(f"質問 {i}: {prompt}")
        print(f"回答: {response}")
        print("-" * 80 + "\n")

# COMMAND ----------

# テストプロンプト
test_prompts = [
    "機械学習とは何ですか？",
    "日本の首都はどこですか？",
    "Pythonの特徴を教えてください。"
]

test_model(model, tokenizer, test_prompts)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: 学習の進め方を決める
# MAGIC
# MAGIC **やること**: 学習を何回繰り返すか、一度に何件ずつ見せるか、どれくらいの幅で重みを変えるか、などを決めます。
# MAGIC
# MAGIC 主な設定の意味
# MAGIC - **エポック数**（`num_train_epochs`）: 学習用データ全体を何周するか。今回は1周
# MAGIC - **バッチサイズ**（`per_device_train_batch_size`）: 一度にまとめて見せるデータの件数。今回は8件
# MAGIC - **ステップ**: 重みを1回更新すること。3,000件を8件ずつ見せるので、1周で約375ステップになります
# MAGIC - **学習率**（`learning_rate`）: 1回の更新で重みをどれくらい動かすか。大きすぎると学習が不安定になり、小さすぎるとなかなか進みません
# MAGIC - **ウォームアップ**（`warmup_steps`）: 最初の約1割のステップは学習率を小さく始め、少しずつ上げていく工夫。いきなり大きく動かして学習が乱れるのを防ぎます
# MAGIC - **`report_to="mlflow"`**: 学習の経過を MLflow（実験の記録を残す仕組み）に記録する指定。Step 7.5 で使います
# MAGIC
# MAGIC **見るところ**: 表示された設定の値。

# COMMAND ----------

# DBTITLE 1,トレーニング引数の設定
from trl import SFTConfig

# 出力ディレクトリの設定（途中のチェックポイント置き場）
output_dir = "/tmp/gemma-3-270m-finetuned"

# 学習の最初の約10%のステップで学習率を徐々に上げる（ウォームアップ）
import math
NUM_EPOCHS = 1
BATCH_SIZE = 8
total_steps = math.ceil(len(dataset['train']) / BATCH_SIZE) * NUM_EPOCHS
warmup_steps = int(total_steps * 0.1)

# SFTConfig は TrainingArguments を拡張したもの。SFT 固有の設定も一緒に書ける
training_args = SFTConfig(
    output_dir=output_dir,
    num_train_epochs=NUM_EPOCHS,             # エポック数: 学習用データを何周するか
    per_device_train_batch_size=BATCH_SIZE,  # バッチサイズ: 一度にまとめて見せる件数
    gradient_accumulation_steps=1,           # 何回分ためてから重みを更新するか
    learning_rate=2e-4,                      # 学習率: 1回の更新で重みを動かす幅（0.0002）
    lr_scheduler_type="cosine",              # 学習率を、なめらかなカーブで少しずつ下げていく
    warmup_steps=warmup_steps,               # 最初のこのステップ数は、学習率を小さく始めて上げていく
    logging_steps=20,                        # 20ステップごとに loss を表示する
    save_strategy="no",                      # 途中保存はしない（最後にアダプターだけ保存）
    eval_strategy="epoch",                   # 1周ごとにテスト用データで loss を測る
    bf16=True,                               # BF16（16ビットの小数）で計算する
    max_length=512,                          # 1件のデータの最大トークン数（これより長い部分は切る）
    packing=False,                           # 複数のデータを1つにつなげて詰め込むことはしない
    report_to="mlflow",                      # 学習の経過を MLflow に記録する
)

print("【トレーニング設定】")
print(f"エポック数: {training_args.num_train_epochs}")
print(f"バッチサイズ: {training_args.per_device_train_batch_size}")
print(f"勾配累積ステップ: {training_args.gradient_accumulation_steps}")
print(f"実効バッチサイズ: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"学習率: {training_args.learning_rate}")
print(f"出力ディレクトリ: {output_dir}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 設定を変えたいとき
# MAGIC
# MAGIC **メモリ不足になったら**（`CUDA out of memory` と表示されたら）
# MAGIC 1. `BATCH_SIZE` を 4 に減らす（一度に見せる件数を減らすと、必要なメモリが減る）
# MAGIC 2. `gradient_accumulation_steps` を 2 に増やす（2回分をためてから重みを更新するので、8件ずつ見せたのと同じ効果になる）
# MAGIC 3. `gradient_checkpointing=True` を追加する（計算は遅くなるが、メモリが減る）
# MAGIC
# MAGIC **もっとしっかり学習させたいとき**
# MAGIC 1. Step 2 の `TRAIN_SAMPLES` を増やす（`None` にすると全件）
# MAGIC 2. `NUM_EPOCHS` を 2 に増やす
# MAGIC
# MAGIC どちらも学習時間が長くなります。授業中は既定のままで実行してください。
# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: 学習する
# MAGIC
# MAGIC **やること**: TRL の `SFTTrainer` に、モデル・学習の設定・データ・LoRA の設定を渡して、学習を始めます。
# MAGIC `SFTTrainer` は、データをトークンに変換し、まとめてモデルに見せ、重み（LoRA の部分）を更新する、という一連の作業を自動で行ってくれます。
# MAGIC
# MAGIC **見るところ**
# MAGIC - 最初に表示される `trainable params`（学習する数値の数）が、全体の約1.4%であること
# MAGIC - 学習中に表示される `loss` の値。次のセルで説明します
# MAGIC
# MAGIC A10 で約3分かかります。セルの左側の表示が実行中のあいだは、待ってください。

# COMMAND ----------

# DBTITLE 1,SFTTrainerの作成と実行
from trl import SFTTrainer

# SFTTrainerの作成（peft_config を渡すと LoRA 付きのモデルに自動で変換される）
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['test'],
    processing_class=tokenizer,
    peft_config=lora_config,
)

print("✅ SFTTrainer作成完了")
trainer.model.print_trainable_parameters()
print("\n【トレーニング開始】")
print("既定の設定（3,000件・1エポック）なら数分で終わります...\n")

# トレーニング実行
trainer.train()

print("\n✅ トレーニング完了！")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 📊 学習中に表示される数値の読み方
# MAGIC
# MAGIC - **loss**（損失）: モデルの出力が、お手本の答えとどれくらい違うかを表す数値。小さいほどお手本に近い
# MAGIC - **learning_rate**: その時点の学習率。ウォームアップで上がったあと、少しずつ下がっていきます
# MAGIC - **epoch**: 学習用データを何周目まで見たか
# MAGIC
# MAGIC うまく学習が進んでいれば、`loss` は最初に大きく下がり、そのあとゆっくり下がっていきます。
# MAGIC 最後に表示される `eval_loss` は、テスト用データ（学習に使っていないデータ）での loss です。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7.5: 学習の記録を MLflow で確かめる
# MAGIC
# MAGIC **MLflow** は、機械学習の実験の記録を残すための仕組みです。Databricks に組み込まれています。
# MAGIC 1回の学習（または評価）の記録を **run**、run をまとめる入れ物を **実験（エクスペリメント）** と呼びます。
# MAGIC 学習の設定や loss の変化が自動で記録されるので、あとから「どの設定のときが良かったか」を比べられます。
# MAGIC
# MAGIC **やること**: いま行った学習の run の ID を表示します。
# MAGIC
# MAGIC **見るところ**: 左のメニューの「エクスペリメント」を開き、表示された run を選ぶと、`loss` が下がっていくグラフを見られます。

# COMMAND ----------

import mlflow

last_run = mlflow.last_active_run()
if last_run is not None:
    print("✅ MLflow ログ完了")
    print(f"Run ID   : {last_run.info.run_id}")
    print(f"Run Name : {last_run.info.run_name}")
    print(f"Experiment ID : {last_run.info.experiment_id}")
else:
    print("⚠️ MLflow のアクティブな run が見つかりませんでした。")
    print("- `SFTConfig(report_to='mlflow')` が設定されているか")
    print("- ランタイムを再起動した場合は Step 6〜7 を再実行したか")
    print("を確認してください。")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: 学習した後の答えを見る
# MAGIC
# MAGIC **やること**: Step 5 と同じ3つの質問に、学習後のモデル（元のモデル＋LoRA のアダプター）で答えさせます。
# MAGIC
# MAGIC **見るところ**: Step 5 の答えと比べて、話し方が変わっているか。

# COMMAND ----------

# DBTITLE 1,ファインチューニング後のテスト
print("【ファインチューニング後の性能】\n")

# 学習後のモデル（ベースモデル + LoRA）を使う
model = trainer.model
model.eval()

for i, prompt in enumerate(test_prompts, 1):
    messages = [{"role": "user", "content": prompt}]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    print(f"質問 {i}: {prompt}")
    print(f"回答: {response}")
    print("-" * 80 + "\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 🎯 期待される結果
# MAGIC
# MAGIC - 答えが「我、りんえもんは思う。」で始まり、「〜でござる」と続き、最後が「知らんけど。」で終わる（データセットの口調になる）
# MAGIC - 答えの中身の正しさは、あまり変わりません。今回の学習で教えたのは話し方で、新しい知識ではないからです（270M という小さなモデルの限界でもあります）
# MAGIC - 生成のたびに少しずつ違う答えになるので、口調が出ない回があることもあります
# MAGIC
# MAGIC 次のセルでは、テスト用データ（学習に使っていないデータ）の質問で、お手本の答えとモデルの答えを並べて表示します。

# COMMAND ----------

# DBTITLE 1,データセット由来のプロンプトでテスト
# データセットからランダムにサンプルを選択してテスト
import random

print("【データセット由来のプロンプトでテスト】\n")

for _ in range(3):
    idx = random.randint(0, len(dataset['test']) - 1)
    sample = dataset['test'][idx]['messages']
    
    user_prompt = sample[0]['content']
    expected_output = sample[1]['content']
    
    messages = [{"role": "user", "content": user_prompt}]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    print(f"質問: {user_prompt[:100]}...")
    print(f"\n期待される回答: {expected_output[:150]}...")
    print(f"\nモデルの回答: {response}")
    print("=" * 80 + "\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9: 学習した結果を保存する
# MAGIC
# MAGIC **やること**: 学習した LoRA のアダプター（補正用の重み）だけをファイルに保存します。
# MAGIC 元のモデルは変えていないので、保存する必要はありません。使うときは、元のモデルとアダプターを組み合わせて読み込みます。
# MAGIC
# MAGIC 保存先は、このノートブックと同じフォルダの `gemma-3-270m-lora-adapters` です。Exercise 6 はここからアダプターを読み込みます。
# MAGIC
# MAGIC **見るところ**: 保存されたファイルの一覧と大きさ。いちばん大きい `adapter_model.safetensors` でも約15MBです。

# COMMAND ----------

# DBTITLE 1,ファインチューニング済みモデルの保存
# LoRA のアダプターだけを保存する（元のモデルは変えていないので保存しない）
# 相対パスなので、このノートブックと同じフォルダに保存される（Exercise 6 で使う）
adapter_save_dir = "gemma-3-270m-lora-adapters"

trainer.model.save_pretrained(adapter_save_dir)
tokenizer.save_pretrained(adapter_save_dir)

print(f"✅ LoRAアダプターを保存しました")
print(f"保存先: {adapter_save_dir}")
print(f"\n保存されたファイル:")

import os
for file in os.listdir(adapter_save_dir):
    file_path = os.path.join(adapter_save_dir, file)
    if os.path.isfile(file_path):
        size = os.path.getsize(file_path) / 1024**2
        print(f"  {file}: {size:.2f} MB")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 アダプターだけを保存する利点
# MAGIC
# MAGIC - **元のモデル（2.7億パラメータ）**: 約 540MB
# MAGIC - **LoRA のアダプターだけ**: 約 15MB（元のモデルの約3%）
# MAGIC
# MAGIC 1つの元のモデルに対して、「ござる口調用」「敬語用」のように用途ごとのアダプターを作り、小さなファイルのまま配ったり切り替えたりできます。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 10: 保存した結果を読み込んで使う
# MAGIC
# MAGIC **やること**: Step 9 で保存したアダプターを読み込み直し、質問に答えさせます。
# MAGIC `AutoPeftModelForCausalLM` は、アダプターのファイルに書かれた情報をもとに、元のモデルを自動でダウンロードしてアダプターと組み合わせてくれます。
# MAGIC
# MAGIC **見るところ**: 読み込み直したモデルでも、ござる口調で答えること。

# COMMAND ----------

# DBTITLE 1,保存したLoRAモデルのロード
from peft import AutoPeftModelForCausalLM

# 新しいセッションでモデルをロードする場合
print("【保存したLoRAモデルのロード】")

# LoRAアダプターを含むモデルをロード
inference_model = AutoPeftModelForCausalLM.from_pretrained(
    adapter_save_dir,
    device_map="cuda",
    dtype=torch.bfloat16,
)

inference_tokenizer = AutoTokenizer.from_pretrained(adapter_save_dir)

print("✅ モデルロード完了")

# テスト
test_message = [{"role": "user", "content": "Pythonの特徴を教えてください。"}]

inputs = inference_tokenizer.apply_chat_template(
    test_message,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(inference_model.device)

with torch.no_grad():
    outputs = inference_model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        pad_token_id=inference_tokenizer.eos_token_id
    )

generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
response = inference_tokenizer.decode(generated_ids, skip_special_tokens=True)

print(f"\n【ロードしたモデルでのテスト】")
print(f"質問: {test_message[0]['content']}")
print(f"回答: {response}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 5 のまとめ
# MAGIC
# MAGIC 1. **ファインチューニングで、モデルの振る舞いを変えられる**
# MAGIC    - お手本の質問と答えを見せる SFT で、話し方をござる口調に変えた
# MAGIC    - 変わったのは主に話し方で、知識が増えたわけではない
# MAGIC
# MAGIC 2. **LoRA なら少ない計算で学習できる**
# MAGIC    - 元の重みは固定したまま、小さなアダプター（全体の約1.4%）だけを学習した
# MAGIC    - 小さなモデルなら量子化しなくてよい。大きなモデルを小さな GPU で学習するときは QLoRA を使う
# MAGIC
# MAGIC 3. **データは「学習用」と「テスト用」に分ける**
# MAGIC    - 学習に使っていないデータで確かめて、丸暗記していないかを見る
# MAGIC
# MAGIC 4. **学習の結果は小さなファイルで残せる**
# MAGIC    - アダプターだけを保存すれば約15MB。読み込むときは元のモデルと組み合わせる
# MAGIC    - 学習の経過は MLflow に記録される

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 学習の前と後の比較
# MAGIC
# MAGIC | 項目 | 学習前 | 学習後 |
# MAGIC |------|-----|-----|
# MAGIC | **話し方** | 普通の日本語 | 「ござる」口調 |
# MAGIC | **答えの中身の正しさ** | 小さなモデルなりの水準 | ほぼ変わらない |
# MAGIC | **パラメータ数** | 約 2.7億 | 約 2.7億 ＋ 約 380万（LoRA） |
# MAGIC | **ファイルの大きさ** | 約 540MB | 約 540MB ＋ 約 15MB（アダプター） |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💡 やってみたい人へ（発展）
# MAGIC
# MAGIC 1. **自分でデータを作る**
# MAGIC    - 好きなキャラクターの口調や、研究室の FAQ など、自分で作った質問と答えで学習させてみる（数百件あれば口調は変わり始めます）
# MAGIC
# MAGIC 2. **設定を変えて比べる**（こうした学習の設定を**ハイパーパラメータ**と呼びます）
# MAGIC    - LoRA の `r`、学習率、エポック数を変えて、口調の出方や loss の下がり方がどう変わるかを見る
# MAGIC    - MLflow の実験の画面で、run どうしを並べて比べられます
# MAGIC
# MAGIC 3. **きちんと評価する**
# MAGIC    - 次の Exercise 6 で、学習の前と後を数値で比べます
# MAGIC
# MAGIC 4. **アプリから使えるようにする**
# MAGIC    - Databricks の Model Serving（モデルを Web の API として公開する仕組み）に載せると、ほかのプログラムから呼び出せます（Free Edition では GPU の Model Serving は使えません）

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎓 次の Exercise へ
# MAGIC
# MAGIC Exercise 5 では、LoRA を使って小さなモデルに追加で学習させ、話し方を変えました。
# MAGIC 次の Exercise 6 では、学習の前と後のモデルを、いくつかの指標と LLM による採点で比べ、本当に良くなったのかを数字で確かめます。
