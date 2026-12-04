# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 6: 学習の効果を数字で確かめる（MLflow による評価）
# MAGIC
# MAGIC ## このノートブックでやること
# MAGIC Exercise 5 では、学習の前と後で答えを見比べ、「ござる口調になった」と目で確かめました。
# MAGIC ただ、目で見るだけでは、たまたま良い答えが出ただけなのか、本当に良くなったのかが分かりません。
# MAGIC このノートブックでは、同じ10問に学習前と学習後のモデルで答えさせ、いくつかの方法で点数を付けて比べます。
# MAGIC
# MAGIC 1. 評価に使う問題（学習に使っていない10問）を用意する
# MAGIC 2. 学習前と学習後のモデルで、それぞれ答えを作る
# MAGIC 3. お手本の答えとの「文字の重なり」で点数を付ける（BLEU / ROUGE / BERTScore）
# MAGIC 4. 別の大きな LLM に採点させる（LLM ジャッジ）
# MAGIC 5. 基準を満たしたモデルを登録し、名札（エイリアス）を付ける
# MAGIC
# MAGIC ## 前提知識
# MAGIC - **評価**: モデルの出来を、決めた方法で点数にすること。点数の付け方を**評価指標**と呼びます
# MAGIC - **お手本の答え（正解データ）**: データセットに入っている、人が用意した答え。今回はござる口調の答えです
# MAGIC - **MLflow**: 機械学習の実験の記録を残す仕組み（Exercise 5 でも使いました）。1回の評価の記録を **run**、run をまとめる入れ物を**実験（エクスペリメント）**と呼びます。設定・点数・答えの一覧・グラフを run に残しておけば、あとから比べられます
# MAGIC - **Unity Catalog**: Databricks で、テーブルやモデルなどをまとめて管理する仕組み。誰が使ってよいかの権限もここで管理します
# MAGIC - **モデルの登録**: できあがったモデルを Unity Catalog に保存し、バージョン番号を付けて管理すること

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
# MAGIC - 上から順にすべて実行して約9分です。いちばん時間がかかるのは、LLM に採点させる Step 4（約60回の呼び出し）と、モデルを登録する Step 5 です
# MAGIC - 最初の実行では、ライブラリのインストールとモデルのダウンロードに数分かかります
# MAGIC
# MAGIC ### 学習後のモデルについて
# MAGIC - Exercise 5 を同じフォルダで実行していれば、そこで保存したアダプター（`gemma-3-270m-lora-adapters`）を使います
# MAGIC - 実行していない場合は、リポジトリに入っているアダプター（`gemma-3-270m-finetuned`）を使います。Exercise 5 を飛ばしても、このノートブックは動きます
# MAGIC
# MAGIC ### うまく動かないとき
# MAGIC - 「CUDA available: False」と表示される → 接続先が GPU になっていません。上の 1〜3 を見直してください
# MAGIC - Step 4 で時間切れや接続のエラーが出る → 採点に使う LLM の呼び出しが混み合っていることがあります。少し待ってから、そのセルだけ実行し直してください
# MAGIC
# MAGIC 動作を確認した環境（2026年12月）: AI v6（Python 3.12 / CUDA 13.0）＋ A10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備: ライブラリのインストールと MLflow の設定
# MAGIC
# MAGIC 評価に使うライブラリを入れて、Python を再起動します。
# MAGIC - `mlflow[databricks]`: MLflow 本体と、Databricks と連携するための部品
# MAGIC - `evaluate`、`sacrebleu`、`rouge-score`、`bert-score`: 評価指標を計算するライブラリ
# MAGIC - `fugashi`、`unidic-lite`: 日本語の文章を単語に分けるためのライブラリ（BERTScore で使う日本語のモデルが必要とする）
# MAGIC
# MAGIC 次のセルでは、記録を残す実験の場所と、モデルを登録する場所を決めます。
# MAGIC - 実験は、あなたのユーザーのフォルダの `llm-finetuning-evaluation` に作ります
# MAGIC - モデルは Unity Catalog の `workspace.default.gemma3_270m_gozaru` に登録します。Unity Catalog の名前は「カタログ.スキーマ.名前」の3段で、Free Edition では `workspace.default` を誰でも使えます
# MAGIC - 採点役の LLM には、Foundation Model API の `databricks-gpt-oss-120b` を使います
# MAGIC
# MAGIC **見るところ**: 「実験名」と「CUDA available: True」が表示されること。

# COMMAND ----------

# DBTITLE 1,必要なライブラリのインストール
# MAGIC %pip install --upgrade "mlflow[databricks]" transformers accelerate peft datasets evaluate sacrebleu rouge-score bert-score fugashi unidic-lite
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,MLflowと環境の設定
import mlflow
import torch
import transformers
from databricks.sdk import WorkspaceClient

# ログイン中のユーザー名を取得
username = WorkspaceClient().current_user.me().user_name

# MLflow実験の設定
experiment_name = f"/Users/{username}/llm-finetuning-evaluation"
mlflow.set_experiment(experiment_name)

# モデルの登録先（Unity Catalog の「カタログ.スキーマ.モデル名」の3段の名前）
# Free Edition では workspace.default を誰でも使える
mlflow.set_registry_uri("databricks-uc")
UC_MODEL_NAME = "workspace.default.gemma3_270m_gozaru"

# 採点役（LLM ジャッジ）に使うモデル（Foundation Model API のエンドポイント名）
JUDGE_MODEL = "databricks:/databricks-gpt-oss-120b"

print(f"【MLflow実験設定】")
print(f"実験名: {experiment_name}")
print(f"実験ID: {mlflow.get_experiment_by_name(experiment_name).experiment_id}")
print(f"\n【環境情報】")
print(f"transformers: {transformers.__version__}")
print(f"mlflow: {mlflow.__version__}")
print(f"torch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: 評価に使う問題を用意する
# MAGIC
# MAGIC **やること**: Exercise 5 と同じデータセットを、同じ乱数（`seed=42`）で学習用とテスト用に分け、テスト用の中から10問を選びます。
# MAGIC
# MAGIC **なぜテスト用から選ぶか**: 学習に使った問題で評価すると、お手本を丸暗記しているだけでも良い点が出てしまうからです。学習に使っていない問題で確かめます。
# MAGIC
# MAGIC どのデータで評価したかを MLflow に残しておくため、この10問を「MLflow のデータセット」としても登録します。
# MAGIC
# MAGIC **見るところ**: 表に、`prompt`（質問）と `ground_truth`（お手本の答え）が10行並ぶこと。

# COMMAND ----------

# DBTITLE 1,データセットのロードとMLflow Datasetsへの登録
from datasets import load_dataset
import pandas as pd

DATASET_NAME = "bbz662bbz/databricks-dolly-15k-ja-gozarinnemon"

# Exercise 5 と同じ seed で分割し、学習に使っていないテストデータから評価用を選ぶ
dataset = load_dataset(DATASET_NAME, split="train")
dataset = dataset.train_test_split(test_size=0.2, seed=42)

# 評価に使う件数（増やすほど評価は安定するが、時間とトークンがかかる）
NUM_EVAL = 10
# Exercise 5 で学習時の評価に使った先頭200件は避ける
eval_dataset = dataset['test'].shuffle(seed=42).select(range(NUM_EVAL))

eval_data = []
for sample in eval_dataset:
    prompt = sample['instruction']
    if sample.get('input') and sample['input'].strip():
        prompt = f"{prompt}\n\n{sample['input']}"
    eval_data.append({'prompt': prompt, 'ground_truth': sample['output']})

eval_df = pd.DataFrame(eval_data)

# MLflow のデータセットとして登録しておくと、どのデータで評価したかを run に残せる
dataset_source = mlflow.data.from_pandas(
    eval_df,
    source=DATASET_NAME,
    name="evaluation_dataset"
)

print(f"✅ 評価データセット準備完了: {len(eval_df)}サンプル")
display(eval_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: 学習前と学習後のモデルで答えを作る
# MAGIC
# MAGIC **やること**: 学習前のモデル（ベースモデル）と、学習後のモデル（ベースモデル＋LoRA のアダプター）を読み込み、10問それぞれに答えさせます。
# MAGIC `torch.manual_seed(42)` で乱数を固定しているので、何度実行してもほぼ同じ答えになります。
# MAGIC
# MAGIC **見るところ**: 表の `base`（学習前）と `finetuned`（学習後）の列を見比べ、`ground_truth`（お手本）の口調に近いのはどちらかを確かめてください。

# COMMAND ----------

# DBTITLE 1,モデルのロード
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hf_logging

# 生成のたびに出る max_length の注意書きなど、細かい警告を表示しない
hf_logging.set_verbosity_error()
from peft import AutoPeftModelForCausalLM

base_model_id = "unsloth/gemma-3-270m-it"

# Exercise 5 の出力があればそれを使い、なければリポジトリ同梱のアダプターを使う
if os.path.exists("gemma-3-270m-lora-adapters"):
    finetuned_model_path = os.path.abspath("gemma-3-270m-lora-adapters")
else:
    finetuned_model_path = os.path.abspath("gemma-3-270m-finetuned")

print("【ベースモデルのロード】")
base_tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    dtype=torch.bfloat16,
    device_map="cuda"
)

print("【ファインチューニング済みモデルのロード】")
print(f"アダプター: {finetuned_model_path}")
finetuned_tokenizer = AutoTokenizer.from_pretrained(finetuned_model_path)
finetuned_model = AutoPeftModelForCausalLM.from_pretrained(
    finetuned_model_path,
    dtype=torch.bfloat16,
    device_map="cuda"
)
print("✅ 2つのモデルのロード完了")

# COMMAND ----------

# DBTITLE 1,回答の生成
import time

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.7

def generate_response(model, tokenizer, prompt: str) -> str:
    """モデルで応答を生成"""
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
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)

def generate_all(model, tokenizer, prompts):
    predictions, times = [], []
    for prompt in prompts:
        start = time.time()
        predictions.append(generate_response(model, tokenizer, prompt))
        times.append(time.time() - start)
    return predictions, times

torch.manual_seed(42)
base_predictions, base_times = generate_all(base_model, base_tokenizer, eval_df['prompt'])
finetuned_predictions, finetuned_times = generate_all(finetuned_model, finetuned_tokenizer, eval_df['prompt'])

compare_df = pd.DataFrame({
    'prompt': eval_df['prompt'],
    'ground_truth': eval_df['ground_truth'],
    'base': base_predictions,
    'finetuned': finetuned_predictions,
})
display(compare_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: お手本との重なりで点数を付ける（BLEU / ROUGE / BERTScore）
# MAGIC
# MAGIC **やること**: モデルの答えがお手本の答えにどれくらい似ているかを、昔からある3つの指標で点数にし、MLflow に記録します。
# MAGIC
# MAGIC | 指標 | 何を見るか | 点数の範囲 |
# MAGIC |---|---|---|
# MAGIC | **BLEU** | お手本と同じ文字の並び（1文字、2文字続き、3文字続き…）がどれくらい出てくるか。もとは機械翻訳の評価に使われてきた指標 | 0〜100 |
# MAGIC | **ROUGE** | お手本の文字のうち、どれくらいがモデルの答えにも含まれているか。もとは要約の評価に使われてきた指標。ROUGE-L は、順番を保ったまま一致する最も長い部分を見る | 0〜1 |
# MAGIC | **BERTScore** | 文字が同じかではなく、意味が近いかを、別の言語モデル（日本語の BERT）で測る | 0〜1（実際には 0.6〜0.9 くらいに集まりやすい） |
# MAGIC
# MAGIC 日本語は英語と違って単語のあいだに空白がないため、BLEU と ROUGE は**1文字ずつ**に区切って計算しています。空白で区切ると、文全体が1つの単語扱いになり、点数がほとんど 0 になってしまうからです。
# MAGIC
# MAGIC あわせて、「ござる」系の言葉が入っている答えの割合（ござる率）も数えています。
# MAGIC
# MAGIC **見るところ**: 学習後（finetuned）のほうが、どの指標も高くなっているか。値はどれも「高いほどお手本に近い」という意味です。

# COMMAND ----------

# DBTITLE 1,評価指標の計算とMLflowへの記録
import evaluate
from bert_score import score as bert_score

bleu_metric = evaluate.load("sacrebleu")
rouge_metric = evaluate.load("rouge")

GOZARU_WORDS = ['ござる', 'ござい', 'ござった', 'ござろう']

def gozaru_rate(predictions):
    """ござる口調を使った回答の割合（%）"""
    return sum(any(w in p for w in GOZARU_WORDS) for p in predictions) / len(predictions) * 100

def evaluate_with_metrics(predictions, times, references, model_name, run_name):
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_input(dataset_source, context="evaluation")
        mlflow.log_params({
            "model_name": model_name,
            "eval_samples": len(references),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
        })

        # BLEU（文字単位）
        bleu = bleu_metric.compute(
            predictions=predictions,
            references=[[r] for r in references],
            tokenize="char"
        )['score']

        # ROUGE（文字単位で区切る）
        rouge = rouge_metric.compute(
            predictions=predictions,
            references=references,
            tokenizer=lambda s: list(s.replace(" ", ""))
        )

        # BERTScore（日本語BERTで意味の近さを測る）
        _, _, F1 = bert_score(
            predictions,
            references,
            model_type="tohoku-nlp/bert-base-japanese-v3",
            num_layers=12,
            verbose=False
        )

        metrics = {
            "bleu": bleu,
            "rouge1": rouge['rouge1'],
            "rougeL": rouge['rougeL'],
            "bertscore_f1": F1.mean().item(),
            "gozaru_rate": gozaru_rate(predictions),
            "avg_prediction_length": sum(len(p) for p in predictions) / len(predictions),
            "avg_inference_time_sec": sum(times) / len(times),
        }
        mlflow.log_metrics(metrics)

        # 回答の一覧を表として記録（MLflow UI の Artifacts で見られる）
        mlflow.log_table(
            pd.DataFrame({'prompt': eval_df['prompt'], 'ground_truth': references, 'prediction': predictions}),
            "predictions.json"
        )

        print(f"✅ {model_name}: BLEU={bleu:.2f}, ROUGE-L={rouge['rougeL']:.4f}, "
              f"BERTScore F1={metrics['bertscore_f1']:.4f}, ござる率={metrics['gozaru_rate']:.0f}%")
        return {"run_id": run.info.run_id, "metrics": metrics}

base_results = evaluate_with_metrics(
    base_predictions, base_times, eval_df['ground_truth'].tolist(), base_model_id, "base-model"
)
finetuned_results = evaluate_with_metrics(
    finetuned_predictions, finetuned_times, eval_df['ground_truth'].tolist(), f"{base_model_id} + LoRA", "finetuned-model-lora"
)

# COMMAND ----------

# DBTITLE 1,指標の比較
import matplotlib.pyplot as plt

metric_labels = {"bleu": "BLEU", "rougeL": "ROUGE-L", "bertscore_f1": "BERTScore F1", "gozaru_rate": "ござる率 (%)"}

comparison_df = pd.DataFrame({
    "指標": list(metric_labels.values()),
    "ベースモデル": [base_results['metrics'][k] for k in metric_labels],
    "ファインチューニング済み": [finetuned_results['metrics'][k] for k in metric_labels],
})
display(comparison_df)

# 指標ごとにスケールが違うので、指標ごとに並べて描く
# （グラフの文字は日本語フォントがなくても表示できるよう英語にしている）
chart_titles = {"bleu": "BLEU", "rougeL": "ROUGE-L", "bertscore_f1": "BERTScore F1", "gozaru_rate": "Gozaru rate (%)"}
fig, axes = plt.subplots(1, len(chart_titles), figsize=(14, 3.5))
for ax, (key, label) in zip(axes, chart_titles.items()):
    ax.bar(["base", "finetuned"], [base_results['metrics'][key], finetuned_results['metrics'][key]], color=["#9e9e9e", "#ff3621"])
    ax.set_title(label)
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 図を finetuned の run に保存
with mlflow.start_run(run_id=finetuned_results['run_id']):
    mlflow.log_figure(fig, "charts/comparison.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 文字の重なりで測る指標の限界
# MAGIC
# MAGIC - BLEU や ROUGE は「お手本と同じ文字がどれだけ出たか」を数えるだけです。言い回しが違えば、内容が正しくても点数が低くなります
# MAGIC - 「質問にちゃんと答えているか」「ござる口調か」のような観点は、文字の重なりでは測れません
# MAGIC - そこで次の Step では、別の LLM に人の代わりに採点してもらいます。この方法を **LLM ジャッジ（LLM-as-a-Judge）** と呼びます

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: LLM に採点させる（LLM ジャッジ）
# MAGIC
# MAGIC **やること**: 学習前と学習後の答えを、大きな LLM（`databricks-gpt-oss-120b`）に採点させます。
# MAGIC
# MAGIC MLflow 3 には、採点の観点ごとの**スコアラー**（採点係）が用意されています。
# MAGIC 「お手本と内容が合っているか」のような定番の観点はそのまま使え、独自の観点は、採点の基準を普通の文章で書くだけで作れます。
# MAGIC LLM を使わずに、Python のルールで判定するスコアラーも自分で書けます。
# MAGIC
# MAGIC | スコアラー | 何を見るか | 種類 |
# MAGIC |---|---|---|
# MAGIC | `Correctness` | お手本の答えと内容が合っているか | 用意されている LLM ジャッジ |
# MAGIC | `RelevanceToQuery` | 質問に対して的外れでないか | 用意されている LLM ジャッジ |
# MAGIC | `Guidelines`（`gozaru_style`） | 文章で書いた基準（ここでは「ござる口調か」）を満たすか | 基準を自分で書く LLM ジャッジ |
# MAGIC | `uses_gozaru` | 「ござる」という文字が入っているか | Python のルールで判定する自作のスコアラー |
# MAGIC
# MAGIC **基準の書き方の注意**: `Guidelines` の基準は具体的に書きます。たとえば「文末がござる」とだけ書くと、ジャッジは「最後の文がござるで終わっているか」と厳密に読みます。
# MAGIC このデータセットの答えは必ず「知らんけど。」で終わるので、正しく学習できていても不合格になってしまいます。人に採点を頼むときと同じで、誤解されない書き方が大切です。
# MAGIC
# MAGIC **補足（このノートブックでの書き方）**: MLflow では本来、`mlflow.genai.evaluate(data=..., scorers=scorers)` を1回呼ぶだけで採点でき、結果は1件ずつ画面で確認できます（採点の記録を「トレース」として保存するため）。
# MAGIC ただし 2026年12月時点の Free Edition では、GPU の環境からトレースの保存先に接続できず、この関数がエラーになります。
# MAGIC そこでこのノートブックでは、スコアラーを1件ずつ直接呼び、結果を表と点数として MLflow に記録しています。採点の中身は同じです。
# MAGIC CPU のサーバーレスでは `mlflow.genai.evaluate` が動くので、いちばん下の「参考」に書き方を載せています。

# COMMAND ----------

# DBTITLE 1,スコアラーの定義
from mlflow.genai.scorers import Correctness, RelevanceToQuery, Guidelines, scorer

@scorer
def uses_gozaru(outputs) -> bool:
    """回答に「ござる」系の語尾が含まれているか（LLM を使わない判定）"""
    return any(w in outputs for w in GOZARU_WORDS)

scorers = [
    Correctness(model=JUDGE_MODEL),
    RelevanceToQuery(model=JUDGE_MODEL),
    Guidelines(
        name="gozaru_style",
        guidelines="回答の本文に「〜でござる」という「ござる」口調の文が1つ以上含まれていること。回答が「我、りんえもんは思う。」で始まり「知らんけど。」で終わるのはこの口調の一部なので、問題にしない。",
        model=JUDGE_MODEL,
    ),
    uses_gozaru,
]

def to_genai_eval_data(predictions):
    """評価データを MLflow の形（inputs / outputs / expectations）に変換"""
    return [
        {
            "inputs": {"question": row['prompt']},
            "outputs": pred,
            "expectations": {"expected_response": row['ground_truth']},
        }
        for (_, row), pred in zip(eval_df.iterrows(), predictions)
    ]

def to_score(value):
    """採点結果（yes/no や True/False）を 1/0 に変換"""
    if isinstance(value, bool):
        return int(value)
    return 1 if str(value).lower() in ("yes", "true") else 0

import inspect

def call_scorer(sc, record):
    """スコアラーが受け取る引数（inputs / outputs / expectations）だけを渡して呼ぶ"""
    params = inspect.signature(sc.__call__).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return sc(**record)
    return sc(**{k: v for k, v in record.items() if k in params})

def run_judges(predictions):
    """各回答をすべてのスコアラーで採点し、1件1行の表にする"""
    rows = []
    for record in to_genai_eval_data(predictions):
        row = {"question": record["inputs"]["question"][:80], "output": record["outputs"][:200]}
        for sc in scorers:
            feedback = call_scorer(sc, record)
            # 組み込みのジャッジは Feedback（value と rationale）を、自作スコアラーは bool を返す
            value = getattr(feedback, "value", feedback)
            row[sc.name] = to_score(value)
            if getattr(feedback, "rationale", None):
                row[f"{sc.name}_理由"] = feedback.rationale
        rows.append(row)
    return pd.DataFrame(rows)

# COMMAND ----------

# DBTITLE 1,LLM ジャッジによる評価の実行
# ジャッジの呼び出しがトレースとして保存されないようにする（上の補足を参照）
mlflow.tracing.disable()

judge_results, judge_tables = {}, {}
for name, preds, run_id in [("base", base_predictions, base_results['run_id']),
                            ("finetuned", finetuned_predictions, finetuned_results['run_id'])]:
    table = run_judges(preds)
    means = {f"{sc.name}/mean": table[sc.name].mean() for sc in scorers}
    # Step 3 と同じ run に、ジャッジの結果も記録する
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({k.replace("/", "_"): v for k, v in means.items()})
        mlflow.log_table(table, "llm_judge_results.json")
    judge_results[name], judge_tables[name] = means, table
    print(f"✅ {name} の評価完了")

judge_df = pd.DataFrame(judge_results)
display(judge_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 🔍 結果の見方
# MAGIC
# MAGIC - 表の各行の `/mean` は「合格と判定された割合」です（0〜1。たとえば 0.6 なら10問中6問が合格）
# MAGIC - 学習後（finetuned）で `gozaru_style` と `uses_gozaru` が上がっていれば、口調の学習はうまくいっています（試したときは 0 → 0.6 でした）
# MAGIC - 一方で `correctness`（内容の正しさ）はほとんど変わりません。2.7億パラメータの小さなモデルはもともと知識が少なく、今回の学習で変えたのは主に話し方だからです
# MAGIC - 次のセルで、1件ごとの採点結果と、ジャッジが書いた**理由**を確認できます。点数だけでなく理由を読むと、ジャッジの判断が妥当かどうかも確かめられます（同じ表は、MLflow の run の「アーティファクト」にある `llm_judge_results.json` にも保存されています）

# COMMAND ----------

# DBTITLE 1,1件ごとの採点結果と理由
display(judge_tables["finetuned"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: モデルを登録し、基準を満たしたら名札を付ける
# MAGIC
# MAGIC **やること**: 学習後のモデルを Unity Catalog に登録します。登録するたびに、バージョン番号（1、2、3…）が自動で付きます。
# MAGIC そのうえで、Step 4 の結果が基準を満たしていれば、そのバージョンに `champion`（いちばん良いもの）という**エイリアス**を付けます。
# MAGIC
# MAGIC **エイリアス**は、バージョンに付ける名札です。使う側は「バージョン 3」ではなく「`@champion`」と指定してモデルを読み込みます。
# MAGIC もっと良いモデルができたら、名札を新しいバージョンに付け替えるだけで、使う側のプログラムを変えずに中身を入れ替えられます。
# MAGIC （以前の MLflow にあった「Staging / Production」というステージの仕組みは、いまは使いません）
# MAGIC
# MAGIC 登録の前に、LoRA のアダプターを元のモデルに足し込んで、1つのモデルにまとめています（`merge_and_unload`）。こうすると、読み込むときに LoRA 用のライブラリが要らなくなります。
# MAGIC
# MAGIC **見るところ**: 「バージョン ◯ を登録しました」と、エイリアスを付けたかどうかの表示。左のメニューの「カタログ」から `workspace` → `default` を開くと、登録したモデルを確認できます。

# COMMAND ----------

# DBTITLE 1,ファインチューニング済みモデルの登録
from mlflow import MlflowClient

client = MlflowClient()

# LoRA の重みをベースモデルに統合し、1つのモデルとして登録する
# （統合すると、読み込むときに peft が要らず、普通の transformers のモデルとして扱える）
merged_model = finetuned_model.merge_and_unload()

with mlflow.start_run(run_id=finetuned_results['run_id']):
    model_info = mlflow.transformers.log_model(
        transformers_model={"model": merged_model, "tokenizer": finetuned_tokenizer},
        name="model",
        task="text-generation",
        registered_model_name=UC_MODEL_NAME,
    )

latest_version = model_info.registered_model_version
print(f"✅ {UC_MODEL_NAME} のバージョン {latest_version} を登録しました")

# COMMAND ----------

# DBTITLE 1,基準を満たしたら champion エイリアスを付ける
# 基準: LLM ジャッジによるござる口調の合格率がベースモデルより高く、50% 以上
ft_style = judge_results["finetuned"].get("gozaru_style/mean", 0)
base_style = judge_results["base"].get("gozaru_style/mean", 0)

print("【性能基準】")
print(f"  ござる口調の合格率: base={base_style:.0%} → finetuned={ft_style:.0%}（基準: ベースより高く 50% 以上）")

if ft_style > base_style and ft_style >= 0.5:
    client.set_registered_model_alias(UC_MODEL_NAME, "champion", latest_version)
    print(f"✅ バージョン {latest_version} に champion エイリアスを付けました")
    print(f"   読み込むときは models:/{UC_MODEL_NAME}@champion と指定できます")
else:
    print("⚠️ 基準を満たしていないため、エイリアスは付けません")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: 参考: モデルを API として公開する（Model Serving、コードの紹介のみ）
# MAGIC
# MAGIC **Model Serving** は、登録したモデルを Web の API（ほかのプログラムからインターネット越しに呼び出せる窓口）として公開する仕組みです。
# MAGIC Exercise 1〜3 で使った Foundation Model API も、この仕組みで動いています。
# MAGIC
# MAGIC Free Edition では GPU を使う Model Serving を作れないため、ここではコードを表示するだけにします（実行しても公開はされません）。
# MAGIC 有償のワークスペースでは、このコードで Unity Catalog のモデルを API として公開できます。

# COMMAND ----------

# DBTITLE 1,Model Serving Endpointの作成（コード例・実行しない）
deployment_code = f"""
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ServedEntityInput, EndpointCoreConfigInput

w = WorkspaceClient()

w.serving_endpoints.create(
    name="gemma3-270m-gozaru",
    config=EndpointCoreConfigInput(
        served_entities=[
            ServedEntityInput(
                entity_name="{UC_MODEL_NAME}",
                entity_version="{latest_version}",
                workload_type="GPU_SMALL",
                workload_size="Small",
                scale_to_zero_enabled=True,
            )
        ]
    ),
)
"""
print(deployment_code)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: 評価結果をレポートにまとめる
# MAGIC
# MAGIC **やること**: ここまでの点数を1つの文章（Markdown 形式のレポート）にまとめて表示し、MLflow の run に保存します。
# MAGIC
# MAGIC **見るところ**: 学習前と学習後の点数の比較。MLflow の実験の画面で run を開くと、`reports/evaluation_report.md` としても読めます。

# COMMAND ----------

# DBTITLE 1,評価レポートの作成とMLflowへの保存
from datetime import datetime

b, f = base_results['metrics'], finetuned_results['metrics']
report = f"""# ファインチューニングモデル 評価レポート

- 作成日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- MLflow実験: {experiment_name}
- ベースモデル: {base_model_id}
- ファインチューニング: LoRA（アダプター: {os.path.basename(finetuned_model_path)}）
- 評価データ: {DATASET_NAME}（{len(eval_df)}件）
- ジャッジモデル: {JUDGE_MODEL}

## 従来の指標

| 指標 | ベース | ファインチューニング済み |
|---|---|---|
| BLEU（文字単位） | {b['bleu']:.2f} | {f['bleu']:.2f} |
| ROUGE-L（文字単位） | {b['rougeL']:.4f} | {f['rougeL']:.4f} |
| BERTScore F1 | {b['bertscore_f1']:.4f} | {f['bertscore_f1']:.4f} |
| ござる率 | {b['gozaru_rate']:.0f}% | {f['gozaru_rate']:.0f}% |

## LLM ジャッジ（合格率）

{judge_df.to_string()}

## 登録したモデル

- {UC_MODEL_NAME} バージョン {latest_version}
"""
print(report)

with mlflow.start_run(run_id=finetuned_results['run_id']):
    mlflow.log_text(report, "reports/evaluation_report.md")

print("✅ 評価レポートをMLflowに保存しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 6 のまとめ
# MAGIC
# MAGIC ### LLM の評価の考え方
# MAGIC 1. **文字の重なりで測る指標**（BLEU、ROUGE、BERTScore）は手軽だが、言い回しの違いや口調は測りにくい
# MAGIC 2. **LLM ジャッジ**を使うと、正しさ・質問との関連・自分で決めた基準を、理由付きで採点できる。ただし基準の書き方しだいで結果が変わる
# MAGIC 3. **ルールで判定できる観点**（「ござる」が入っているか など）は、LLM を使わない自作のスコアラーで判定する
# MAGIC 4. 今回の学習では、話し方は変わったが、内容の正しさは変わらなかった。数字で確かめると、何が変わって何が変わらなかったかがはっきりする
# MAGIC
# MAGIC ### MLflow と Unity Catalog による管理
# MAGIC 5. **実験の記録**: 設定・点数・答えの一覧・グラフを run に残し、あとから比べられる
# MAGIC 6. **モデルの登録**: Unity Catalog にバージョン付きで登録し、エイリアス（`@champion`）で「いま使うもの」を指す

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💡 やってみたい人へ（発展）
# MAGIC
# MAGIC 1. **問題の数を増やす**: `NUM_EVAL` を 10 から 30 などに増やす。10問だと、1問の当たり外れで割合が 0.1 も動くので、数を増やすと結果が安定します（そのぶん時間がかかります）
# MAGIC 2. **採点役を変える**: `JUDGE_MODEL` を別のモデル（例: `databricks:/databricks-llama-4-maverick`）にして、採点がどう変わるか比べる
# MAGIC 3. **基準を書き換える**: `Guidelines` の文章を変えて、別の観点（丁寧さ、簡潔さなど）で採点する
# MAGIC 4. **学習をやり直して比べる**: Exercise 5 の設定（`TRAIN_SAMPLES`、エポック数、LoRA の `r`）を変えて学習し直し、このノートブックで評価して、MLflow の画面で run を並べて比べる

# COMMAND ----------

# MAGIC %md
# MAGIC ## 参考: CPU のサーバーレスで `mlflow.genai.evaluate` を使う
# MAGIC
# MAGIC CPU のサーバーレス（環境バージョン 6）では、次のように1回呼ぶだけで採点でき、結果はエクスペリメントの画面の「評価」タブに1件ずつ表示されます。
# MAGIC 答え（`outputs`）を GPU のノートブックで作って保存しておけば、採点だけを CPU のノートブックで行うこともできます。
# MAGIC このセルはコードの紹介で、このノートブック（GPU）では実行しません。
# MAGIC
# MAGIC ```python
# MAGIC result = mlflow.genai.evaluate(
# MAGIC     data=to_genai_eval_data(finetuned_predictions),
# MAGIC     scorers=scorers,
# MAGIC )
# MAGIC print(result.metrics)
# MAGIC ```

