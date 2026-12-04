# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 6: MLflowを使ったモデル評価と実験管理
# MAGIC
# MAGIC ## 目的
# MAGIC - MLflowを使った実験トラッキングとモデル管理を学ぶ
# MAGIC - 従来の自動評価指標（BLEU、ROUGE、BERTScore）を計算して記録する
# MAGIC - MLflow 3 の `mlflow.genai.evaluate` と LLM ジャッジで、回答の正しさや口調を評価する
# MAGIC - Unity Catalog にモデルを登録し、エイリアスでバージョンを管理する
# MAGIC
# MAGIC ## Databricks + MLflowの利点
# MAGIC - 実験の自動トラッキング
# MAGIC - 評価結果をトレースとして1件ずつ確認できる
# MAGIC - Unity Catalog によるモデルのバージョン管理と権限管理
# MAGIC - 本番デプロイへのシームレスな移行

# COMMAND ----------

# MAGIC %md
# MAGIC ## ⚠️ 実行環境（GPU 必須）
# MAGIC
# MAGIC このノートブックは GPU で実行します。右上の接続先から次のように選んでください。
# MAGIC
# MAGIC 1. **接続先**: サーバーレス GPU（AI Runtime）
# MAGIC 2. **アクセラレータ**: A10
# MAGIC 3. **ベース環境**: AI v6（右側の「環境」パネルで選択）
# MAGIC
# MAGIC Free Edition で GPU を使えるのは、LinkedIn で本人確認を済ませたアカウントだけです。
# MAGIC 本人確認をしていない場合は講師のデモを見てください。本人確認をした後で各自実行してもかまいません。
# MAGIC
# MAGIC 動作確認済みの環境（2026年12月）: AI v6（Python 3.12 / CUDA 13.0）+ A10
# MAGIC
# MAGIC **ファインチューニング済みモデルについて**: Exercise 5 を実行していれば、そこで保存したアダプター（`gemma-3-270m-lora-adapters`）を使います。
# MAGIC 実行していない場合は、リポジトリに同梱しているアダプター（`gemma-3-270m-finetuned`）を使います。

# COMMAND ----------

# MAGIC %md
# MAGIC ## セットアップ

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

# モデルの登録先（Unity Catalog の カタログ.スキーマ.モデル名）
# Free Edition では workspace.default を誰でも使える
mlflow.set_registry_uri("databricks-uc")
UC_MODEL_NAME = "workspace.default.gemma3_270m_gozaru"

# LLM ジャッジに使うモデル（Foundation Model API のエンドポイント）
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
# MAGIC ## Step 1: 評価データの準備とMLflowへの登録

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

# MLflow Datasetsとして登録（どのデータで評価したかを run に残せる）
dataset_source = mlflow.data.from_pandas(
    eval_df,
    source=DATASET_NAME,
    name="evaluation_dataset"
)

print(f"✅ 評価データセット準備完了: {len(eval_df)}サンプル")
display(eval_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: ベースモデルとファインチューニング済みモデルで回答を生成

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
# MAGIC ## Step 3: 従来の自動評価指標（BLEU / ROUGE / BERTScore）
# MAGIC
# MAGIC 正解の文章と、どれだけ文字や意味が重なっているかを数値にする指標です。
# MAGIC 日本語は単語の区切りに空白がないため、BLEU と ROUGE は **文字単位** で計算します。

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
# MAGIC ### 💡 従来の指標の限界
# MAGIC
# MAGIC - BLEU や ROUGE は「正解と同じ文字がどれだけ出たか」を数えるだけなので、言い回しが違うと正しい回答でも点数が低くなります
# MAGIC - 「ござる口調か」「質問に答えているか」のような観点は、文字の重なりでは測れません
# MAGIC - そこで、LLM に採点させる **LLM ジャッジ（LLM-as-a-Judge）** を使います

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: MLflow 3 の LLM ジャッジで評価する
# MAGIC
# MAGIC MLflow 3 には、LLM に採点させる **スコアラー**（採点役）が用意されています。正解との一致、質問との関連性などの定番の観点は組み込みのものを使い、独自の観点は自然文で基準を書くだけで作れます。
# MAGIC
# MAGIC | スコアラー | 何を見るか | 種類 |
# MAGIC |---|---|---|
# MAGIC | `Correctness` | 正解（expected_response）と内容が合っているか | 組み込みの LLM ジャッジ |
# MAGIC | `RelevanceToQuery` | 質問に対して的外れでないか | 組み込みの LLM ジャッジ |
# MAGIC | `Guidelines` | 自然文で書いた基準（ここでは「ござる口調か」）を満たすか | 基準を自分で書く LLM ジャッジ |
# MAGIC
# MAGIC `Guidelines` の基準は、なるべく具体的に書きます。たとえば「文末がござる」とだけ書くと、ジャッジは「最後の文がござるで終わっているか」と厳密に読みます。このデータセットの回答は必ず「知らんけど。」で終わるので、正しく学習できていても不合格になってしまいます。
# MAGIC | `uses_gozaru` | 「ござる」という文字列が入っているか | Python で書く自作スコアラー |
# MAGIC
# MAGIC 採点には Foundation Model API のモデル（`JUDGE_MODEL`）を使います。
# MAGIC
# MAGIC **補足（GPU 環境での注意）**: 本来は `mlflow.genai.evaluate(data=..., scorers=scorers)` を1行呼ぶだけで、採点結果がトレースとして保存され、エクスペリメントの「評価」タブで1件ずつ見られます。
# MAGIC ただし 2026年12月時点の Free Edition では、GPU（AI Runtime）からトレースを保存できず、この関数がエラーになります。
# MAGIC そこでこのノートブックでは、スコアラーを1件ずつ直接呼び、結果を表と指標として MLflow に記録します。採点の中身は同じです。
# MAGIC CPU のサーバーレスでは `mlflow.genai.evaluate` が動くので、末尾の「参考」に CPU 用のコードを載せています。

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
# MAGIC - 各指標の `/mean` は「合格（yes）と判定された割合」です（0〜1）
# MAGIC - 次のセルで、1件ごとの採点結果と、ジャッジが付けた**理由**を確認できます（MLflow の run の Artifacts にある `llm_judge_results.json` にも同じものが保存されています）
# MAGIC - ファインチューニングで `gozaru_style` と `uses_gozaru` が上がっていれば、口調の学習はうまくいっています
# MAGIC - 一方で `correctness` はあまり上がりません。270M のモデルは知識が少なく、LoRA で変えられるのは主に「話し方」だからです

# COMMAND ----------

# DBTITLE 1,1件ごとの採点結果と理由
display(judge_tables["finetuned"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Unity Catalog へのモデル登録とエイリアス
# MAGIC
# MAGIC MLflow 3 では、モデルを Unity Catalog に登録し、**エイリアス**（`champion` などの名札）でバージョンを指します。
# MAGIC 以前の「Staging / Production」というステージは使いません。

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
# MAGIC ## Step 6: Databricks Model Servingへのデプロイ（コード例）
# MAGIC
# MAGIC Free Edition では GPU のサービングエンドポイントを作れないため、ここではコードの紹介だけにします。
# MAGIC 有償のワークスペースでは、次のコードで Unity Catalog のモデルを API として公開できます。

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
# MAGIC ## Step 7: 評価結果のまとめ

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
# MAGIC ## 🎯 Exercise 6のまとめ
# MAGIC
# MAGIC ### MLflowによる実験管理
# MAGIC 1. **トラッキング**: パラメータ、指標、回答の一覧、図を run に記録
# MAGIC 2. **MLflow Datasets**: どのデータで評価したかを run に残す
# MAGIC 3. **Unity Catalog への登録**: バージョンとエイリアス（`@champion`）で管理
# MAGIC
# MAGIC ### LLM評価の考え方
# MAGIC 4. **従来の指標**（BLEU、ROUGE、BERTScore）は手軽だが、言い回しの違いや口調は測れない
# MAGIC 5. **LLM ジャッジ**（`mlflow.genai.evaluate`）を使うと、正しさ・関連性・自分で決めた基準を、理由付きで採点できる
# MAGIC 6. **自作スコアラー**（`@scorer`）で、ルールで判定できる観点も一緒に記録できる

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💡 次のステップ
# MAGIC
# MAGIC 1. **評価データを増やす**: `NUM_EVAL` を増やして結果のばらつきを抑える
# MAGIC 2. **ジャッジを変える**: `JUDGE_MODEL` を別のモデル（例: `databricks:/databricks-qwen35-122b-a10b`）にして、採点がどう変わるか比べる
# MAGIC 3. **基準を書き換える**: `Guidelines` の文章を変えて、別の観点（丁寧さ、簡潔さなど）で評価する
# MAGIC 4. **継続的な改善**: Exercise 5 の設定（`TRAIN_SAMPLES`、エポック数、LoRA ランク）を変えて再学習し、run を並べて比べる

# COMMAND ----------

# MAGIC %md
# MAGIC ## 参考: CPU のサーバーレスで `mlflow.genai.evaluate` を使う
# MAGIC
# MAGIC CPU のサーバーレス（環境バージョン 6）では、次のように1回呼ぶだけで採点でき、結果はエクスペリメントの「評価」タブに1件ずつ表示されます。
# MAGIC 回答（`outputs`）を GPU のノートブックで作って保存しておけば、採点だけを CPU のノートブックで行うこともできます。
# MAGIC
# MAGIC ```python
# MAGIC result = mlflow.genai.evaluate(
# MAGIC     data=to_genai_eval_data(finetuned_predictions),
# MAGIC     scorers=scorers,
# MAGIC )
# MAGIC print(result.metrics)
# MAGIC ```

