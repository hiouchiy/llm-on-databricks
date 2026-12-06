# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 2: Structured Output で、文章から情報を取り出す
# MAGIC
# MAGIC ## このノートブックで学ぶこと
# MAGIC - LLM の回答を、自由な文章ではなく、あらかじめ決めた形（JSON）で受け取る方法（Structured Output）
# MAGIC   - 「プロンプトで頼むだけ」→「JSON スキーマを手で書く」→「Pydantic で書く」の順に、何が困って何が解決するのかを確かめます
# MAGIC - 商品レビューのような自由な文章から、評価の点数や良い点・悪い点を取り出し、集計できる表にする方法
# MAGIC - SQL の **AI 関数** を使って、テーブルに入った大量のデータをまとめて LLM で処理する方法
# MAGIC
# MAGIC ## なぜ Structured Output が必要なのか
# MAGIC LLM はふつう、人が読むための文章で答えます。ところが、その答えをプログラムで使おうとすると困ることがあります。たとえば点数を知りたいときに、「5点です」「星5つ」「満点です」と毎回書き方が違うと、プログラムは点数を取り出せません。
# MAGIC
# MAGIC そこで、「`rating` という項目に 1〜5 の整数を入れる」のように回答の形を先に決めておき、LLM にその形で答えさせます。これが **Structured Output**（構造化出力）です。決まった形で返ってくるので、そのまま表に並べたり、集計したりできます。
# MAGIC
# MAGIC ## はじめに押さえておく言葉
# MAGIC - **JSON**: データを「項目名: 値」の組み合わせで書き表す書式です。例: `{"product_name": "イヤホン", "rating": 5}`。多くのプログラムやサービスがデータのやり取りに使っています
# MAGIC - **JSON スキーマ**: JSON にどんな項目があり、それぞれにどんな種類の値（文字、整数、はい／いいえ など）が入るかを定めた「型紙」です
# MAGIC - **Pydantic**: Python で、この型紙を分かりやすく書くためのライブラリです。型紙を書くと、JSON スキーマに自動で変換できます（Step 3 で使います）
# MAGIC - **テーブル**: 行と列でできた表の形のデータです。Excel のシートのようなものだと考えてください
# MAGIC - **SQL**: テーブルのデータを取り出したり集計したりするための言語です
# MAGIC
# MAGIC ## ノートブックの進め方
# MAGIC - コードのセルをクリックして **Shift + Enter** で実行します。**必ず上から順番に実行してください**
# MAGIC - 実行環境は Exercise 1 と同じです。画面右上の「接続」で **サーバーレス** を選び、右側の「環境」パネルで **環境バージョン 6** を選びます。Databricks Free Edition でそのまま実行できます
# MAGIC - 所要時間は、ライブラリのインストールを含めて 5分ほどです
# MAGIC - エラーが出たら、まず上のセルから順に実行し直してください。`json.loads` のところで失敗する場合は、LLM が決めた形で答えなかった可能性があります。もう一度実行するか、「モデルの選択」のセルで別のモデルを選んでください
# MAGIC
# MAGIC ## 補足: 型紙で使える制約について
# MAGIC JSON スキーマでは、「1 以上 5 以下」（`minimum` / `maximum`）、「項目は 3 個まで」（`maxItems`）、「10 文字まで」（`maxLength`）のような制約も書けます。ただし、`strict: True`（型紙を厳密に守らせる設定）でこうした制約を受け付けるかどうかは、モデルによって違います。
# MAGIC
# MAGIC 2026年12月に試したところ、gpt-oss・Llama 4 Maverick・Qwen3-Next ではエラーにならず、`databricks-gemma-3-12b` ではエラー（`Invalid JSON schema`）になりました。このノートブックはモデルをランダムに選ぶので、どのモデルでも動くように、制約は型紙ではなく、各項目の説明（`description`）に文章で書いて LLM に伝えています。

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備: ライブラリのインストール、モデルの選択、クライアントの用意
# MAGIC
# MAGIC 次の3つのセルで、これから使う道具をそろえます（Exercise 1 とほぼ同じです）。
# MAGIC - **ライブラリのインストール**: LLM を呼び出す `databricks-openai` と、型紙を書く `pydantic` を入れて、Python を再起動します。1〜2分かかります
# MAGIC - **モデルの選択**: 使うモデルをランダムに1つ選び、`MODEL_NAME` に入れます
# MAGIC - **クライアントの初期化**: LLM を呼び出す窓口（`client`）と、回答の文章だけを取り出す関数 `get_text` を用意します

# COMMAND ----------

# DBTITLE 1,必要なライブラリのインストール
# MAGIC %pip install --upgrade databricks-openai pydantic
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,モデルの選択
import random

# 使うモデルの候補（エンドポイント名の一覧）
MODELS = [
    "databricks-gpt-oss-120b",
    "databricks-gpt-oss-20b",
    "databricks-qwen3-next-80b-a3b-instruct",
    "databricks-llama-4-maverick",
    "databricks-gemma-3-12b",
]
MODEL_NAME = random.choice(MODELS)  # 候補の中からランダムに1つ選ぶ
# MODEL_NAME = "databricks-gpt-oss-20b"  # 特定のモデルを使いたい場合は、先頭の「# 」を消して書き換える

print(MODEL_NAME + " が選択されました。")

# COMMAND ----------

# DBTITLE 1,クライアントの初期化
from databricks_openai import DatabricksOpenAI
from pydantic import BaseModel, Field
from typing import Literal, List
import json

client = DatabricksOpenAI()  # LLM を呼び出す窓口。ノートブックではログイン情報が自動で使われる

def get_text(response):
    """LLM から返ってきたデータから、回答の文章だけを取り出す（推論モデルが「考えた内容」と「回答」を分けて返す形にも対応）"""
    content = response.choices[0].message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""

print("✅ クライアントの初期化が完了しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: まずは、プロンプトで「JSON で答えて」と頼んでみる
# MAGIC
# MAGIC **この Step でやること**: いちばん素朴なやり方として、プロンプト（LLM への指示の文章）の中で「JSON で答えて」と頼みます。同じ頼み方を3つのモデルに送り、返ってきた文章をそのまま見比べます。
# MAGIC
# MAGIC **なぜやるか**: 「文章で頼むだけで十分では？」と思うかもしれません。実際に試して、プログラムで使うには何が困るのかを確かめます。
# MAGIC
# MAGIC **見るところ**:
# MAGIC - 返ってきた文章の前後に、説明文や ` ```json ` のような記号が付いていないか
# MAGIC - 項目の名前（`製品名` か `product_name` か など）や、評価の書き方（`5` か `"5"` か `"星5つ"` か）がモデルによって違わないか
# MAGIC - `json.loads`（JSON の文字列を Python のデータに変換する関数）が成功したか、失敗したか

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

# DBTITLE 1,プロンプトで JSON を頼むだけ（3つのモデルで比べる）
prompt_only = f"""次のレビューから、製品名・評価（1〜5）・感情を取り出して、JSON で答えてください。

レビュー:
{sample_review_1}"""

for model in ["databricks-gemma-3-12b", "databricks-llama-4-maverick", "databricks-gpt-oss-20b"]:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt_only}],
        max_tokens=1000,
        reasoning_effort="low",
    )
    text = get_text(response)
    print(f"===== {model} =====")
    print(text)
    try:
        data = json.loads(text)          # そのまま Python のデータに変換できるか試す
        print(f"→ json.loads 成功。項目名: {list(data.keys()) if isinstance(data, dict) else data}")
    except json.JSONDecodeError as e:
        print(f"→ json.loads 失敗（{e.msg}）。このままではプログラムで使えない")
    print()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 プロンプトで頼むだけの課題
# MAGIC - **形が保証されない**: 前後に説明文が付いたり、` ```json ` で囲まれたりして、`json.loads` が失敗することがある
# MAGIC - **項目名や値の書き方がそろわない**: モデルや実行のたびに、`製品名` / `product_name`、`5` / `"5"` / `"星5つ"` のように変わる。プログラムは「どの名前で、どんな値が来るか」が決まっていないと使えない
# MAGIC - プロンプトに書き方の見本を細かく書けば改善はするが、**必ず守られる保証はない**
# MAGIC
# MAGIC 2026年12月に試したときは、3つのモデルとも答えを ` ```json ` で囲んで返したため、`json.loads` はすべて失敗しました。項目名も `製品名` / `product_name`、`sentiment` / `emotion` とそろわず、1件なのに一覧（`[ ]`）で返すモデルもありました。
# MAGIC
# MAGIC そこで次の Step では、「この形で答えなさい」という型紙を、プロンプトとは別に LLM に渡します。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: JSON スキーマ（型紙）を手で書いて渡す
# MAGIC
# MAGIC **この Step でやること**: 答えの形を **JSON スキーマ** という書式で書き、`response_format` という引数で LLM に渡します。`"strict": True` を付けると、LLM はこの型紙を必ず守って答えます。
# MAGIC
# MAGIC JSON スキーマの読み方:
# MAGIC - `"type": "object"`: 答えは「項目名: 値」の組の集まり（JSON のオブジェクト）
# MAGIC - `"properties"`: 項目ごとの決まり。`product_name` は文字（`string`）、`rating` は整数（`integer`）、`sentiment` は3つの言葉のどれか（`enum`）
# MAGIC - `"required"`: 必ず入れる項目
# MAGIC - `"additionalProperties": False`: 型紙にない項目は入れない
# MAGIC
# MAGIC **見るところ**: どのモデルが選ばれても、同じ3つの項目名・同じ種類の値で返ってくること。`json.loads` もそのまま成功します。

# COMMAND ----------

# DBTITLE 1,JSON スキーマを手で書いて Structured Output
review_schema = {
    "type": "object",
    "properties": {
        "product_name": {"type": "string", "description": "製品名"},
        "rating": {"type": "integer", "description": "評価スコア（1から5の整数値、5が最高評価）"},
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"], "description": "全体的な感情"},
    },
    "required": ["product_name", "rating", "sentiment"],
    "additionalProperties": False,
}

response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {"role": "system", "content": "あなたは顧客レビューから情報を抽出する専門家です。ratingは必ず1から5の整数値で、1が最低、5が最高です。"},
        {"role": "user", "content": f"以下のレビューから情報を抽出してください:\n\n{sample_review_1}"},
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "simple_review", "schema": review_schema, "strict": True},
    },
    temperature=0.0,
    reasoning_effort="low",  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
)

extracted_data = json.loads(get_text(response))  # 型紙どおりなので、そのまま変換できる
print(f"【{MODEL_NAME} の答え】")
print(json.dumps(extracted_data, indent=2, ensure_ascii=False))
print("\n評価:", extracted_data["rating"], "（種類:", type(extracted_data["rating"]).__name__, "）")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 手書きの JSON スキーマの課題
# MAGIC 形は必ずそろうようになりました。ただ、手で書くやり方には、まだ次の課題があります。
# MAGIC - **長くて間違えやすい**: 3項目でもこれだけ書く必要がある。項目が増えたり、一覧や入れ子になったりすると、すぐに数十行になり、カッコやカンマの書き間違いも起きやすい
# MAGIC - **受け取ったあとの点検は自分で書く**: 返ってくるのは「ただの辞書」。たとえば評価が 1〜5 の範囲に入っているか、といった点検は別にコードを書く必要がある
# MAGIC - **型紙とプログラムが二重管理になる**: 型紙（JSON スキーマ）と、それを使うプログラムの両方に、同じ項目名を書くことになる
# MAGIC
# MAGIC これらをまとめて解決するのが、次の Step で使う **Pydantic** です。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Pydantic で型紙を書く
# MAGIC
# MAGIC **この Step でやること**: Pydantic という Python のライブラリで、Step 2 と同じ型紙を書きます。
# MAGIC
# MAGIC ```python
# MAGIC class SimpleReview(BaseModel):
# MAGIC     product_name: str            # 文字
# MAGIC     rating: int                  # 整数
# MAGIC     sentiment: Literal["positive", "negative", "neutral"]   # この3つのどれか
# MAGIC ```
# MAGIC
# MAGIC `class 名前(BaseModel):` は、「この形のデータ」という型紙を作るための Python の書き方です（**クラス**と呼びます）。`BaseModel` を土台にすると、Pydantic が次のことを自動でやってくれます。
# MAGIC 1. 型紙から **JSON スキーマを自動で作る**（`model_json_schema()`）。Step 2 で手書きしたものと同じものができる
# MAGIC 2. LLM の答えを **点検して受け取る**（`model_validate_json()`）。型が違えばエラーで教えてくれる
# MAGIC 3. 受け取ったデータを `review.rating` のように、**項目名で扱える**
# MAGIC
# MAGIC **見るところ**: 自動で作られた JSON スキーマが Step 2 の手書きのものと同じ内容になっていること。受け取った結果を `review.product_name` のように取り出せること。

# COMMAND ----------

# DBTITLE 1,Pydantic で型紙を書く（JSON スキーマは自動で作られる）
class SimpleReview(BaseModel):
    """1件のレビューから取り出す、簡単な項目の型紙"""
    product_name: str = Field(description="製品名")
    rating: int = Field(description="評価スコア（1から5の整数値、5が最高評価）")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="全体的な感情")

print("【Pydantic が自動で作った JSON スキーマ】")
print(json.dumps(SimpleReview.model_json_schema(), indent=2, ensure_ascii=False))

# COMMAND ----------

# DBTITLE 1,Pydantic の型紙で Structured Output（受け取りと点検も Pydantic で）
response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {"role": "system", "content": "あなたは顧客レビューから情報を抽出する専門家です。ratingは必ず1から5の整数値で、1が最低、5が最高です。"},
        {"role": "user", "content": f"以下のレビューから情報を抽出してください:\n\n{sample_review_1}"},
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "simple_review", "schema": SimpleReview.model_json_schema(), "strict": True},
    },
    temperature=0.0,
    reasoning_effort="low",
)

review = SimpleReview.model_validate_json(get_text(response))  # 型紙どおりか点検しながら受け取る
print("製品名:", review.product_name)
print("評価  :", review.rating)
print("感情  :", review.sentiment)

# COMMAND ----------

# DBTITLE 1,型紙に合わないデータは、Pydantic がエラーで止めてくれる
from pydantic import ValidationError

bad_answer = '{"product_name": "イヤホン", "rating": "五", "sentiment": "とても良い"}'  # 評価が数字でなく、感情も3つのどれでもない
try:
    SimpleReview.model_validate_json(bad_answer)
except ValidationError as e:
    print("型紙に合わないデータが見つかりました:")
    for err in e.errors():
        print(f"  - 項目 {err['loc'][0]}: {err['msg']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 3つのやり方のまとめ
# MAGIC | やり方 | 形がそろうか | 書く量 | 受け取ったあとの点検 |
# MAGIC |---|---|---|---|
# MAGIC | Step 1: プロンプトで頼むだけ | そろわないことがある | 少ない | 自分で書く |
# MAGIC | Step 2: JSON スキーマを手で書く | 必ずそろう | 多い（間違えやすい） | 自分で書く |
# MAGIC | Step 3: Pydantic で書く | 必ずそろう | 少ない | Pydantic がやってくれる |
# MAGIC
# MAGIC 実際のアプリケーションでは、Step 3 のやり方がよく使われます。この後の Step でも Pydantic を使います。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: 詳しい型紙を作る
# MAGIC
# MAGIC **この Step でやること**: Step 3 より項目の多い型紙を作り、3件のレビューを用意します。新しく増える項目は次のとおりです。
# MAGIC - `features`: 音質・バッテリーなど、機能ごとの評価の一覧。1つ1つがさらに「機能名・言及されたか・評価・コメント」を持つ、入れ子の形です
# MAGIC - `key_issues` / `key_praises`: 問題点と長所の一覧
# MAGIC - `would_recommend`: 人に勧めるか（はい／いいえ）
# MAGIC - `urgency_level`: サポート窓口がどのくらい急いで対応すべきか（low / medium / high）
# MAGIC
# MAGIC **なぜやるか**: 実際の業務では、1つの文章から多くの項目をまとめて取り出したいことがよくあります。項目の中に一覧や入れ子があっても、型紙どおりに取り出せることを確かめます。
# MAGIC
# MAGIC **見るところ**: このセルでは型紙を作るだけなので、LLM はまだ呼び出しません。「詳細なJSONスキーマを定義しました」と表示されれば準備完了です。

# COMMAND ----------

# DBTITLE 1,詳細なレビュー構造の定義（制約なし版）
class ProductFeature(BaseModel):
    """製品の機能1つ分の評価（音質、バッテリーなど）"""
    feature_name: str = Field(description="機能名（例：音質、バッテリー、デザイン）")
    mentioned: bool = Field(description="この機能がレビューで言及されているか")
    rating: int = Field(description="この機能の評価（1-5の整数、5が最高）")
    comment: str = Field(description="この機能に関するコメントの簡潔な要約")

class DetailedReview(BaseModel):
    """1件のレビューから取り出す、詳しい項目の型紙"""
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
# MAGIC ## Step 5: 3件のレビューを順番に分析する
# MAGIC
# MAGIC **この Step でやること**: 1件のレビューを分析する関数 `analyze_review` を作り、3件のレビューに順番に使います。システムプロンプトには、評価の付け方（1〜5 の意味）や緊急度の判断の基準を書いています。
# MAGIC
# MAGIC **なぜやるか**: 型紙だけでなく、判断の基準を文章で伝えると、LLM の答えが人の感覚に近くなり、レビューどうしで基準がそろいます。
# MAGIC
# MAGIC **見るところ**: レビューごとに、製品名、総合評価、感情、推奨するか、緊急度、長所、問題点、機能ごとの評価が表示されます。返品したいと書かれたマウスのレビュー（R001）の緊急度が `HIGH` になっているかを確かめてください。

# COMMAND ----------

# DBTITLE 1,レビュー分析関数の実装
def analyze_review(review_text: str, review_id: str) -> dict:
    """
    1件のレビューの文章を、詳しい型紙（DetailedReview）どおりのデータに変換する
    
    引数（関数に渡す値）:
        review_text: レビューの文章
        review_id: レビューを区別するための番号
    
    戻り値（関数が返す値）:
        型紙どおりに取り出した項目（Python の辞書）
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
        reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
    )
    
    # 返ってきた JSON の文字列を、Python で扱えるデータ（辞書）に変換する
    result = json.loads(get_text(response))
    
    result["review_id"] = review_id  # どのレビューの結果か分かるように番号を付け足す
    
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
    
    # 取り出した項目を見やすく表示する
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
# MAGIC ## Step 6: 結果を表にして集計する
# MAGIC
# MAGIC **この Step でやること**: 3件の分析結果を、**DataFrame**（Python で表を扱うための形。pandas というライブラリを使います）に並べ、平均評価、感情の内訳、勧める人の割合、急いで対応すべきレビューの数を計算します。
# MAGIC
# MAGIC **なぜやるか**: Structured Output で決まった形にそろえたからこそ、そのまま表にして計算できます。自由な文章のままでは、この集計はできません。
# MAGIC
# MAGIC **見るところ**: 1つめのセルの表で、1行が1件のレビューになっていること。2つめのセルの集計結果。

# COMMAND ----------

# DBTITLE 1,DataFrameへの変換
import pandas as pd

# 各レビューの結果から、表に並べたい項目だけを取り出して DataFrame（表）にする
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
# MAGIC ## Step 7: 取り出した結果を点検する
# MAGIC
# MAGIC **この Step でやること**: 取り出した結果に、おかしなところがないかを点検する関数を作って使います。このような点検を **バリデーション** と呼びます。点検する内容は次のとおりです。
# MAGIC - 評価が 1〜5 の範囲に入っているか
# MAGIC - 評価と感情が食い違っていないか（例: 評価が 1 なのに感情が `positive`）
# MAGIC - 評価が高いのに「勧めない」になっていないか
# MAGIC
# MAGIC **なぜやるか**: 型紙を使うと形はそろいますが、中身が正しいことまでは保証されません。LLM はまちがえることがあるので、実際の業務では、このような点検をプログラムで加えるのがふつうです。
# MAGIC
# MAGIC **見るところ**: レビューごとに ✅（問題なし）か ❌（理由つき）が表示されます。

# COMMAND ----------

# DBTITLE 1,カスタムバリデーション
def validate_extracted_data(json_data: dict) -> tuple[bool, str]:
    """
    取り出した結果に、おかしなところがないかを点検する
    
    戻り値:
        (問題がなければ True, 結果の説明の文字列)
    """
    try:
        # 評価スコアの範囲チェック
        if not (1 <= json_data['overall_rating'] <= 5):
            return False, f"overall_ratingが範囲外: {json_data['overall_rating']}"
        
        # 機能評価の範囲チェック
        for feature in json_data['features']:
            if not (1 <= feature['rating'] <= 5):
                return False, f"feature ratingが範囲外: {feature['rating']}"
        
        # 項目どうしの食い違いがないかを確かめる
        if json_data['overall_rating'] <= 2 and json_data['sentiment'] == 'positive':
            return False, "評価が低いのに感情がpositiveです"
        
        if json_data['overall_rating'] >= 4 and json_data['sentiment'] == 'negative':
            return False, "評価が高いのに感情がnegativeです"
        
        if not json_data['would_recommend'] and json_data['overall_rating'] >= 4:
            return False, "高評価なのに推奨しない矛盾があります"
        
        return True, "OK"
    
    except Exception as e:
        return False, f"バリデーションエラー: {str(e)}"

# すべてのレビューの結果を点検する
print("【データ品質チェック】\n")
for review in analyzed_reviews:
    is_valid, message = validate_extracted_data(review)
    status = "✅" if is_valid else "❌"
    print(f"{status} レビューID {review['review_id']}: {message}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: SQL の AI 関数で、テーブルのデータをまとめて処理する
# MAGIC
# MAGIC ここまでは、Python から1件ずつ LLM を呼び出しました。実際の業務では、何千件、何万件ものデータがテーブルに入っていて、それをまとめて処理したいことがよくあります。
# MAGIC
# MAGIC Databricks では、SQL の中で使える **AI 関数** を使うと、テーブルの1行1行に LLM を使った処理をかけられます。データの量が多くても、Databricks が自動で手分けして（並列に）処理します。
# MAGIC
# MAGIC | 関数 | できること |
# MAGIC |---|---|
# MAGIC | `ai_query()` | 好きなモデルとプロンプトで処理する。`responseFormat` で回答の形（型紙）も指定できる |
# MAGIC | `ai_classify()` | 指定した分類（ラベル）のどれに当たるかを判定する |
# MAGIC | `ai_extract()` | 指定した項目を文章から抜き出す |
# MAGIC | `ai_analyze_sentiment()` | 感情（positive / negative / neutral / mixed）を判定する |
# MAGIC
# MAGIC `ai_classify` などの用途の決まった関数は、モデルやプロンプトを自分で書かなくても使えます。
# MAGIC
# MAGIC **この Step でやること**:
# MAGIC 1. データを保存する場所を作ります。Databricks では、テーブルを「カタログ」（いちばん大きな入れ物）→「スキーマ」（その中の区切り）→「テーブル」の3段階の場所に保存します。ここでの「スキーマ」は保存場所の区切りのことで、Step 3 の JSON スキーマ（型紙）とは別のものです
# MAGIC 2. 8件のレビューをテーブルに保存します
# MAGIC 3. 用途の決まった AI 関数で、感情・話題・良い点と悪い点を一度に判定します
# MAGIC 4. `ai_query()` と `responseFormat` で、型紙どおりの JSON を作り、列に分けて新しいテーブルに保存します
# MAGIC
# MAGIC **見るところ**: それぞれのセルの下に表が表示されます。最後のセルでは、JSON が `rating` / `sentiment` / `main_issue` の3つの列に分かれていることを確かめてください。

# COMMAND ----------

# DBTITLE 1,保存先のカタログとスキーマを作成
CATALOG = "handson"
SCHEMA = "llm_lecture"
TABLE = "batch_reviews"

# spark.sql は、Python から SQL を実行するための書き方。IF NOT EXISTS は「まだなければ作る」という意味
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

# Spark（大量のデータを手分けして処理する仕組み）の表に変換し、テーブルとして保存する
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
# responseFormat に回答の型紙を書くと、Step 2〜5 の response_format と同じように、回答の形が決まる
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

# JSON の中身を、rating（整数）・sentiment（文字）・main_issue（文字）の3つの列に分ける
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
# MAGIC - SQL だけで書けるので、Python を書かない人（データの分析を担当する人など）も使えます
# MAGIC - 処理は Databricks が自動で手分けするので、行数が増えても書き方は変わりません
# MAGIC - `responseFormat` で回答の形を決めておけば、結果をそのまま列に分けられます
# MAGIC - 結果をテーブルに保存しておけば、グラフを作ったり、ほかの分析に使ったりできます

# COMMAND ----------

# MAGIC %md
# MAGIC ### 参考: 新しく届いたデータだけを処理する（ストリーミング）
# MAGIC
# MAGIC レビューが毎日増えていく場合、毎回すべての行を処理し直すのは無駄です。**ストリーミング**（Structured Streaming）を使うと、まだ処理していない新しい行だけに `ai_query()` をかけられます。どこまで処理したかは **チェックポイント** という記録に残し、次はその続きから処理します。チェックポイントは **ボリューム**（Databricks の中のファイル置き場）に保存します。
# MAGIC
# MAGIC 下のセルは書き方の例です。`trigger(availableNow=True)` を指定しているので、今たまっている分を処理したら止まります。何度実行してもやり直せるように、最初に前回のチェックポイントと結果のテーブルを消しています。
# MAGIC
# MAGIC **見るところ**: 8件それぞれに `sentiment`（感情）の列が付いた表が表示されます。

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

# 何度実行してもやり直せるように、前回の結果のテーブルとチェックポイント（どこまで処理したかの記録）を消してから始める
# （上のセルで元のテーブルを作り直しているため、古いチェックポイントのままだとエラーになる）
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
# MAGIC ## 📊 処理のしかたの使い分け
# MAGIC
# MAGIC | 方法 | 向いている場面 | よいところ | 気をつけること |
# MAGIC |------|----------|---------|----------|
# MAGIC | **Python から1件ずつ（Step 1〜7）** | 試しながら作るとき、アプリに組み込むとき | 細かい調整がしやすい | 件数が多いと時間がかかる |
# MAGIC | **用途の決まった AI 関数** | 感情の判定・分類・抽出などのよくある処理 | モデルもプロンプトも書かなくてよい | 細かい指示はできない |
# MAGIC | **ai_query() + responseFormat** | 自分で決めた項目を大量のデータから取り出したいとき | SQL だけで書け、回答の形も決められる | プロンプトは自分で考える |
# MAGIC | **ストリーミング** | 毎日データが増えるテーブル | 新しい行だけを処理できる | チェックポイントの管理が必要 |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎓 Exercise 2 のまとめ
# MAGIC
# MAGIC 1. **Structured Output**: 回答の形（JSON スキーマ）を先に決めて渡すと、LLM はその形で答えます。Pydantic を使うと型紙を分かりやすく書けます
# MAGIC 2. **表にして集計**: 形がそろっているので、結果をそのまま表に並べて計算できます
# MAGIC 3. **点検（バリデーション）**: 形がそろっても中身が正しいとは限らないので、プログラムで点検を加えます
# MAGIC 4. **SQL の AI 関数**: `ai_classify()` / `ai_extract()` / `ai_analyze_sentiment()` で、よくある処理をテーブル全体にまとめてかけられます。`ai_query()` の `responseFormat` を使えば、自分で決めた項目も取り出せます
# MAGIC 5. **ストリーミング**: 新しく届いた行だけを処理できます
# MAGIC
# MAGIC まず Python で1件ずつ試して型紙とプロンプトを決め、決まったら SQL の AI 関数でテーブル全体に広げる、という進め方は実際の業務でもよく使われます。

# COMMAND ----------


