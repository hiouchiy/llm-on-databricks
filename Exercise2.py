# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 2: Structured Outputsによるデータ抽出
# MAGIC
# MAGIC ## 目的
# MAGIC - LLMの出力を、あらかじめ決めた形（JSONスキーマ）に従わせる方法を学ぶ
# MAGIC - 自由記述のレビューを、集計できる表データに変換する
# MAGIC - SQL の AI 関数（`ai_query` など）で、テーブル全体をまとめて処理する
# MAGIC
# MAGIC ## 実行環境
# MAGIC - サーバーレス（CPU）。右側の「環境」パネルで **環境バージョン 6** を選んでください
# MAGIC - Databricks Free Edition で実行できます
# MAGIC
# MAGIC ## 注意事項
# MAGIC `strict: True` のとき、次のような値の範囲の制約を受け付けるかどうかはモデルによって違います。
# MAGIC - 数値の `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`
# MAGIC - 配列の `minItems`, `maxItems`
# MAGIC - 文字列の `minLength`, `maxLength`
# MAGIC
# MAGIC 2026年12月に試したところ、gpt-oss・Llama 4 Maverick・Qwen3-Next ではエラーにならず、`databricks-gemma-3-12b` ではエラー（`Invalid JSON schema`）になりました。
# MAGIC このノートブックはモデルをランダムに選ぶので、どのモデルでも動くように、これらの制約は **description** に書いて LLM に自然言語で指示します。

# COMMAND ----------

# MAGIC %md
# MAGIC ## セットアップ

# COMMAND ----------

# DBTITLE 1,必要なライブラリのインストール
# MAGIC %pip install --upgrade databricks-openai pydantic
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,モデルの選択
import random

MODELS = [
    "databricks-gpt-oss-120b",
    "databricks-gpt-oss-20b",
    "databricks-qwen3-next-80b-a3b-instruct",
    "databricks-llama-4-maverick",
    "databricks-gemma-3-12b",
]
MODEL_NAME = random.choice(MODELS)
# MODEL_NAME = "databricks-gpt-oss-20b"  # 固定したい場合

print(MODEL_NAME + " が選択されました。")

# COMMAND ----------

# DBTITLE 1,クライアントの初期化
from databricks_openai import DatabricksOpenAI
from pydantic import BaseModel, Field
from typing import Literal, List
import json

client = DatabricksOpenAI()

def get_text(response):
    """回答本文だけを取り出す（推論モデルが返すリスト形式にも対応）"""
    content = response.choices[0].message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""

print("✅ クライアントの初期化が完了しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: シンプルな構造化出力

# COMMAND ----------

# DBTITLE 1,Pydanticモデルの定義（制約なし版）
class SimpleReview(BaseModel):
    """シンプルなレビュー構造"""
    product_name: str = Field(description="製品名")
    rating: int = Field(description="評価スコア（1から5の整数値、5が最高評価）")
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="全体的な感情"
    )

# スキーマの確認
print("【定義したJSONスキーマ】")
print(json.dumps(SimpleReview.model_json_schema(), indent=2, ensure_ascii=False))

# COMMAND ----------

# DBTITLE 1,レビューテキストの準備
sample_review_1 = """
このBluetoothイヤホン、最高です！
音質も良いし、バッテリーも1日持ちます。
通勤時間が快適になりました。5つ星です！
"""

print("【入力レビューテキスト】")
print(sample_review_1)

# COMMAND ----------

# DBTITLE 1,Structured Outputsで情報抽出
response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": """あなたは顧客レビューから情報を抽出する専門家です。以下のルールに従ってください：
- ratingは必ず1から5の整数値で、1が最低、5が最高です
- レビュー内容に基づいて正確に判定してください"""
        },
        {
            "role": "user",
            "content": f"以下のレビューから情報を抽出してください:\n\n{sample_review_1}"
        }
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "simple_review",
            "schema": SimpleReview.model_json_schema(),
            "strict": True
        }
    },
    temperature=0.0,
    reasoning_effort="low"  # 推論モデル（gpt-oss）の思考量。非推論モデルでは無視される
)

# 結果の取得とパース
extracted_data = json.loads(get_text(response))

print("\n【抽出された構造化データ】")
print(json.dumps(extracted_data, indent=2, ensure_ascii=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: 複雑な構造化出力

# COMMAND ----------

# DBTITLE 1,詳細なレビュー構造の定義（制約なし版）
class ProductFeature(BaseModel):
    """製品の個別機能の評価"""
    feature_name: str = Field(description="機能名（例：音質、バッテリー、デザイン）")
    mentioned: bool = Field(description="この機能がレビューで言及されているか")
    rating: int = Field(description="この機能の評価（1-5の整数、5が最高）")
    comment: str = Field(description="この機能に関するコメントの簡潔な要約")

class DetailedReview(BaseModel):
    """詳細なレビュー分析"""
    product_name: str = Field(description="製品名")
    overall_rating: int = Field(description="総合評価（1-5の整数、5が最高）")
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="全体的な感情"
    )
    features: List[ProductFeature] = Field(
        description="言及された製品機能のリスト"
    )
    key_issues: List[str] = Field(
        description="主要な問題点や不満のリスト（なければ空リスト）"
    )
    key_praises: List[str] = Field(
        description="主要な長所や称賛のリスト"
    )
    would_recommend: bool = Field(
        description="購入を推奨するか"
    )
    urgency_level: Literal["low", "medium", "high"] = Field(
        description="カスタマーサポートの対応優先度（low=満足/medium=改善希望/high=返品希望や使用不可）"
    )

print("【詳細なJSONスキーマを定義しました】")

# COMMAND ----------

# DBTITLE 1,複数のレビューサンプル
sample_reviews = [
    {
        "id": "R001",
        "text": """
        ワイヤレスマウスを購入しましたが、接続が頻繁に切れて使い物になりません。
        デザインは良いのですが、肝心の機能が全くダメです。
        電池の持ちも悪く、2週間で3回も交換しました。
        すぐに返品したいです。星1つです。
        """
    },
    {
        "id": "R002",
        "text": """
        このノートパソコン、素晴らしいです！
        画面が綺麗で目が疲れにくく、長時間の作業も快適です。
        バッテリーは1回の充電で10時間持ちます。
        少し重いのが難点ですが、性能を考えれば許容範囲です。
        プログラミングにもビデオ編集にも最適。5つ星です！
        """
    },
    {
        "id": "R003",
        "text": """
        Bluetoothスピーカーを買いました。
        音質は価格の割には普通です。可もなく不可もなく。
        防水機能は便利ですが、音量が少し小さいかな。
        まあ、この値段なら妥当だと思います。
        """
    }
]

print(f"【{len(sample_reviews)}件のレビューサンプルを準備しました】")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: バッチ処理で複数レビューを分析

# COMMAND ----------

# DBTITLE 1,レビュー分析関数の実装
def analyze_review(review_text: str, review_id: str) -> dict:
    """
    レビューテキストを構造化データに変換する
    
    Args:
        review_text: レビューの生テキスト
        review_id: レビューID
    
    Returns:
        構造化されたレビューデータ
    """
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": """あなたはEコマースプラットフォームのレビュー分析専門家です。
顧客レビューから詳細な情報を抽出し、以下の観点で分析してください：
- 製品の各機能に対する評価（ratingは1-5の整数、5が最高）
- 具体的な問題点と長所
- カスタマーサポートの対応優先度（緊急度）

評価スコアのルール：
- overall_ratingとfeature ratingは必ず1から5の整数値
- 1=非常に悪い、2=悪い、3=普通、4=良い、5=非常に良い

緊急度の判断基準：
- high: 返品希望、製品が使えない、安全上の問題
- medium: 改善してほしい点がある、期待と異なる
- low: 満足している、軽微な不満のみ"""
            },
            {
                "role": "user",
                "content": f"以下のレビューを分析してください:\n\n{review_text}"
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "detailed_review_analysis",
                "schema": DetailedReview.model_json_schema(),
                "strict": True
            }
        },
        temperature=0.0,
        reasoning_effort="low"  # 推論モデル（gpt-oss）の思考量。非推論モデルでは無視される
    )
    
    # JSONとしてパース
    result = json.loads(get_text(response))
    
    result["review_id"] = review_id  # IDを追加
    
    return result

print("✅ レビュー分析関数を定義しました")

# COMMAND ----------

# DBTITLE 1,全レビューを処理
analyzed_reviews = []

for review in sample_reviews:
    print(f"\n{'='*60}")
    print(f"処理中: レビューID {review['id']}")
    print(f"{'='*60}")
    
    result = analyze_review(review['text'], review['id'])
    analyzed_reviews.append(result)
    
    # 結果の表示
    print(f"\n製品名: {result['product_name']}")
    print(f"総合評価: {result['overall_rating']}/5 ({'⭐' * result['overall_rating']})")
    print(f"感情: {result['sentiment']}")
    print(f"推奨度: {'はい' if result['would_recommend'] else 'いいえ'}")
    print(f"緊急度: {result['urgency_level'].upper()}")
    
    print(f"\n【長所】")
    for praise in result['key_praises']:
        print(f"  ✓ {praise}")
    
    print(f"\n【問題点】")
    if result['key_issues']:
        for issue in result['key_issues']:
            print(f"  ✗ {issue}")
    else:
        print("  （なし）")
    
    print(f"\n【機能評価】")
    for feature in result['features']:
        status = "✓" if feature['mentioned'] else "−"
        print(f"  {status} {feature['feature_name']}: {feature['rating']}/5")
        print(f"     → {feature['comment']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: DataFrameに変換してビジネス分析

# COMMAND ----------

# DBTITLE 1,DataFrameへの変換
import pandas as pd

# メインデータの抽出
df_reviews = pd.DataFrame([
    {
        "review_id": r["review_id"],
        "product_name": r["product_name"],
        "overall_rating": r["overall_rating"],
        "sentiment": r["sentiment"],
        "would_recommend": r["would_recommend"],
        "urgency_level": r["urgency_level"],
        "num_issues": len(r["key_issues"]),
        "num_praises": len(r["key_praises"]),
        "num_features": len(r["features"])
    }
    for r in analyzed_reviews
])

print("【レビューデータフレーム】")
display(df_reviews)

# COMMAND ----------

# DBTITLE 1,集計分析
print("【ビジネス分析サマリー】\n")

print("1. 平均評価スコア")
print(f"   {df_reviews['overall_rating'].mean():.2f} / 5.0")

print("\n2. 感情分布")
sentiment_dist = df_reviews['sentiment'].value_counts()
for sentiment, count in sentiment_dist.items():
    print(f"   {sentiment}: {count}件 ({count/len(df_reviews)*100:.1f}%)")

print("\n3. 推奨率")
recommend_rate = df_reviews['would_recommend'].sum() / len(df_reviews) * 100
print(f"   {recommend_rate:.1f}%")

print("\n4. 緊急対応が必要なレビュー")
urgent_reviews = df_reviews[df_reviews['urgency_level'] == 'high']
print(f"   {len(urgent_reviews)}件 / {len(df_reviews)}件")
if len(urgent_reviews) > 0:
    print(f"   対象レビューID: {', '.join(urgent_reviews['review_id'].tolist())}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: バリデーション関数の実装

# COMMAND ----------

# DBTITLE 1,カスタムバリデーション
def validate_extracted_data(json_data: dict) -> tuple[bool, str]:
    """
    抽出されたデータをバリデーションする
    
    Returns:
        (is_valid, error_message)
    """
    try:
        # 評価スコアの範囲チェック
        if not (1 <= json_data['overall_rating'] <= 5):
            return False, f"overall_ratingが範囲外: {json_data['overall_rating']}"
        
        # 機能評価の範囲チェック
        for feature in json_data['features']:
            if not (1 <= feature['rating'] <= 5):
                return False, f"feature ratingが範囲外: {feature['rating']}"
        
        # ビジネスルールの検証
        if json_data['overall_rating'] <= 2 and json_data['sentiment'] == 'positive':
            return False, "評価が低いのに感情がpositiveです"
        
        if json_data['overall_rating'] >= 4 and json_data['sentiment'] == 'negative':
            return False, "評価が高いのに感情がnegativeです"
        
        if not json_data['would_recommend'] and json_data['overall_rating'] >= 4:
            return False, "高評価なのに推奨しない矛盾があります"
        
        return True, "OK"
    
    except Exception as e:
        return False, f"バリデーションエラー: {str(e)}"

# 全レビューを検証
print("【データ品質チェック】\n")
for review in analyzed_reviews:
    is_valid, message = validate_extracted_data(review)
    status = "✅" if is_valid else "❌"
    print(f"{status} レビューID {review['review_id']}: {message}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: SQL の AI 関数でテーブルをまとめて処理する
# MAGIC
# MAGIC ここまでは Python から1件ずつ LLM を呼びました。実務では、テーブルに入った大量のデータを一度に処理することが多くあります。
# MAGIC Databricks では SQL の **AI 関数** を使うと、テーブルの各行に LLM を適用できます。
# MAGIC
# MAGIC | 関数 | 用途 |
# MAGIC |---|---|
# MAGIC | `ai_query()` | 任意のモデルとプロンプトで処理する。`responseFormat` で出力の形も指定できる |
# MAGIC | `ai_classify()` | 指定したラベルのどれかに分類する |
# MAGIC | `ai_extract()` | 指定した項目を抜き出す |
# MAGIC | `ai_analyze_sentiment()` | 感情（positive / negative / neutral / mixed）を判定する |
# MAGIC
# MAGIC `ai_classify` などのタスク別の関数は、モデルやプロンプトを書かずに使えます。

# COMMAND ----------

# DBTITLE 1,保存先のカタログとスキーマを作成
CATALOG = "handson"
SCHEMA = "llm_lecture"
TABLE = "batch_reviews"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
table_name = f"{CATALOG}.{SCHEMA}.{TABLE}"

# COMMAND ----------

# DBTITLE 1,サンプルデータの準備（Delta テーブルとして保存）
import pandas as pd

batch_reviews = [
    {"review_id": "B001", "product": "ノートPC", "review_text": "画面が綺麗で作業がはかどります。少し重いですが満足です。"},
    {"review_id": "B002", "product": "マウス", "review_text": "接続が安定しません。すぐに返品したいです。"},
    {"review_id": "B003", "product": "キーボード", "review_text": "打鍵感が最高。タイピングが楽しくなりました。"},
    {"review_id": "B004", "product": "モニター", "review_text": "色が鮮やかで目が疲れにくい。値段も手頃。"},
    {"review_id": "B005", "product": "Webカメラ", "review_text": "画質は普通。マイクの音質が悪いのが残念。"},
    {"review_id": "B006", "product": "スピーカー", "review_text": "音質は価格相応。デザインはおしゃれです。"},
    {"review_id": "B007", "product": "ヘッドセット", "review_text": "長時間つけても痛くない。音質も良好です。"},
    {"review_id": "B008", "product": "外付けSSD", "review_text": "転送速度が速い！容量も十分で大満足。"},
]

df_batch = spark.createDataFrame(pd.DataFrame(batch_reviews))
df_batch.write.mode("overwrite").saveAsTable(table_name)

print(f"✅ {len(batch_reviews)}件のレビューを {table_name} に保存しました")
display(spark.table(table_name))

# COMMAND ----------

# DBTITLE 1,タスク別の AI 関数（モデル指定なし）
display(spark.sql(f"""
SELECT
  review_id,
  review_text,
  ai_analyze_sentiment(review_text)                                   AS sentiment,
  ai_classify(review_text, ARRAY('品質', '価格', '使い心地', '故障・不具合')) AS topic,
  ai_extract(review_text, ARRAY('良い点', '悪い点'))                    AS points
FROM {table_name}
"""))

# COMMAND ----------

# DBTITLE 1,ai_query() で Structured Output（responseFormat）
# responseFormat に出力の型を書くと、Python の response_format と同じように形が固定される
result_df = spark.sql(f"""
SELECT
  review_id,
  review_text,
  ai_query(
    '{MODEL_NAME}',
    CONCAT('次のレビューを分析してください。ratingは1〜5の整数です。\\n\\nレビュー: ', review_text),
    responseFormat => 'STRUCT<result: STRUCT<rating: INT, sentiment: STRING, main_issue: STRING>>'
  ) AS analysis
FROM {table_name}
""")
display(result_df)

# COMMAND ----------

# DBTITLE 1,JSON を列に展開して保存
from pyspark.sql.functions import from_json, col

analysis_schema = "rating INT, sentiment STRING, main_issue STRING"
parsed_df = (
    result_df
    .withColumn("a", from_json(col("analysis"), analysis_schema))
    .select("review_id", "review_text", "a.rating", "a.sentiment", "a.main_issue")
)
parsed_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{table_name}_analyzed")
display(spark.table(f"{table_name}_analyzed"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ai_query() のポイント
# MAGIC
# MAGIC - SQL だけで書けるので、データアナリストも使いやすい
# MAGIC - Spark が並列に処理するので、行数が増えても書き方は変わらない
# MAGIC - `responseFormat` で出力の形を指定でき、結果をそのまま列に展開できる
# MAGIC - 結果をテーブルに保存すれば、ダッシュボードや Genie からそのまま分析できる

# COMMAND ----------

# MAGIC %md
# MAGIC ### 参考: 新しく届いたデータだけを処理する（ストリーミング）
# MAGIC
# MAGIC レビューが毎日追加される場合は、Structured Streaming を使うと、まだ処理していない行だけに `ai_query()` を適用できます。
# MAGIC 下のセルは書き方の例です。`trigger(availableNow=True)` を指定しているので、たまっている分を処理したら止まります。

# COMMAND ----------

# DBTITLE 1,ストリーミング処理の例
from pyspark.sql.functions import expr

stream_df = (
    spark.readStream.table(table_name)
    .withColumn(
        "sentiment",
        expr(f"ai_query('{MODEL_NAME}', CONCAT('感情を positive / negative / neutral のどれか1語で答えてください: ', review_text))"),
    )
)

# 何度実行してもやり直せるように、前回の出力テーブルとチェックポイントを消してから始める
# （上のセルで元テーブルを上書きしているため、古いチェックポイントのままだとエラーになる）
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.checkpoints")
checkpoint = f"/Volumes/{CATALOG}/{SCHEMA}/checkpoints/reviews_sentiment"
dbutils.fs.rm(checkpoint, True)
spark.sql(f"DROP TABLE IF EXISTS {table_name}_stream_sentiment")

query = (
    stream_df.writeStream
    .option("checkpointLocation", checkpoint)
    .trigger(availableNow=True)
    .toTable(f"{table_name}_stream_sentiment")
)
query.awaitTermination()
display(spark.table(f"{table_name}_stream_sentiment"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 処理方法の使い分け
# MAGIC
# MAGIC | 方法 | 向いているケース | メリット | 注意点 |
# MAGIC |------|----------|---------|----------|
# MAGIC | **Python から1件ずつ（Step 1〜5）** | 試行錯誤、アプリへの組み込み | 柔軟。細かい制御ができる | 大量データでは遅い |
# MAGIC | **タスク別の AI 関数** | 感情分析・分類・抽出などの定番処理 | モデルもプロンプトも書かなくてよい | 細かい指示はできない |
# MAGIC | **ai_query() + responseFormat** | 独自の項目を抽出したい大量データ | SQL で完結し、出力の形も固定できる | プロンプトの設計は自分で行う |
# MAGIC | **Structured Streaming** | 毎日データが増えるテーブル | 新しい行だけを処理できる | チェックポイントの管理が必要 |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎓 まとめ
# MAGIC
# MAGIC Exercise 2では以下を学びました：
# MAGIC
# MAGIC ### メインコンテンツ
# MAGIC - Pydanticによる構造化スキーマ定義
# MAGIC - Structured Outputsでの情報抽出
# MAGIC - ビジネス分析のためのDataFrame変換
# MAGIC
# MAGIC ### SQL の AI 関数
# MAGIC - `ai_classify()` / `ai_extract()` / `ai_analyze_sentiment()` で定番の処理をまとめて実行
# MAGIC - `ai_query()` の `responseFormat` で、テーブル全体を構造化データに変換
# MAGIC - Structured Streaming で、新しく届いた行だけを処理
# MAGIC
# MAGIC 1件ずつ試して形を決め、決まったら SQL の AI 関数でテーブル全体に広げる、という進め方が実務でもよく使われます。

# COMMAND ----------


