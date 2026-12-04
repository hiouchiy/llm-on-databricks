# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 1: 基本的なLLM呼び出し
# MAGIC
# MAGIC ## 目的
# MAGIC - Databricks Foundation Model APIの基本的な使い方を理解する
# MAGIC - Chat Completion APIの基本構造を学ぶ
# MAGIC - システムプロンプトとユーザープロンプトの役割を実験的に理解する
# MAGIC - 推論モデル（Reasoning Model）の「考える量」を変えて違いを見る
# MAGIC
# MAGIC ## 実行環境
# MAGIC - サーバーレス（CPU）。右側の「環境」パネルで **環境バージョン 6** を選んでください
# MAGIC - Databricks Free Edition で実行できます
# MAGIC
# MAGIC ## 使用するモデル
# MAGIC Free Edition で使えるオープンモデルの中から、毎回ランダムに1つ選びます。
# MAGIC 隣の人と違うモデルが選ばれたら、回答を見比べてみてください。
# MAGIC
# MAGIC | エンドポイント名 | 開発元 | 種類 |
# MAGIC |---|---|---|
# MAGIC | `databricks-gpt-oss-120b` | OpenAI | 推論モデル（MoE） |
# MAGIC | `databricks-gpt-oss-20b` | OpenAI | 推論モデル（MoE） |
# MAGIC | `databricks-qwen3-next-80b-a3b-instruct` | Alibaba | 通常モデル（MoE） |
# MAGIC | `databricks-llama-4-maverick` | Meta | 通常モデル（MoE） |
# MAGIC | `databricks-gemma-3-12b` | Google | 通常モデル |
# MAGIC
# MAGIC ※ Free Edition には `databricks-qwen35-122b-a10b`（推論モデル）もありますが、思考の量を抑えられず短い質問でも回答までに時間がかかるため、今回の候補からは外しています。

# COMMAND ----------

# MAGIC %md
# MAGIC ## セットアップ: 必要なライブラリのインストール

# COMMAND ----------

# DBTITLE 1,ライブラリのインストール
# MAGIC %pip install --upgrade databricks-openai mlflow-skinny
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
# 特定のモデルを使いたい場合は、次の行のコメントを外して書き換えてください
# MODEL_NAME = "databricks-gpt-oss-20b"

print(MODEL_NAME + " が選択されました。")

# COMMAND ----------

# DBTITLE 1,回答テキストを取り出す関数
def get_text(response):
    """Chat Completion のレスポンスから回答本文だけを取り出す。

    多くのモデルは content に文字列を返すが、推論モデルの一部（Qwen3.5 など）は
    「思考（reasoning）」と「回答（text）」のブロックをリストで返す。
    どちらの形でも回答本文だけを返すようにしておく。
    """
    content = response.choices[0].message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""

# COMMAND ----------

# DBTITLE 1,MLflow トレースの有効化
import mlflow

# OpenAI クライアント経由の呼び出しを自動で記録する。
# セルの実行結果の下に表示される「トレース」から、LLM に何を送り何が返ったかを確認できる。
mlflow.openai.autolog()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: シンプルな質問応答
# MAGIC
# MAGIC 最もシンプルな形で、LLMに質問を投げかけてみます。

# COMMAND ----------

# DBTITLE 1,OpenAI 互換クライアントで質問する
from databricks_openai import DatabricksOpenAI

# OpenAI 互換のクライアント。ノートブック内では認証情報が自動で設定される
openai_client = DatabricksOpenAI()

# 基本的な質問
response = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": "機械学習とは何ですか？3文で簡潔に説明してください。"
        }
    ],
    max_tokens=1000,
    temperature=0.7,
    reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
)

# 結果の表示
print("=" * 60)
print("【質問】")
print("機械学習とは何ですか？3文で簡潔に説明してください。")
print("\n【LLMの回答】")
print(get_text(response))
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ポイント
# MAGIC - セルの下に表示される **トレース** を開くと、送ったメッセージ、返ってきた回答、所要時間、トークン数を確認できます
# MAGIC - `model`: 使用するモデルのエンドポイント名を指定
# MAGIC - `messages`: 会話履歴を配列で渡す（OpenAI Chat Completion API互換）
# MAGIC - `max_tokens`: 生成する最大トークン数。推論モデルでは思考のトークンも含むので、余裕をもって指定する
# MAGIC - `temperature`: 生成のランダム性（0.0=決定的、1.0=創造的）

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: システムプロンプトの効果を理解する
# MAGIC
# MAGIC システムプロンプトは、LLMに「役割」や「振る舞い」を指示する強力な機能です。

# COMMAND ----------

# DBTITLE 1,システムプロンプトなしの回答
response_no_system = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": "過学習について説明してください"
        }
    ],
    max_tokens=1000,
    temperature=0.5,
    reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
)

print("【システムプロンプトなし】")
print(get_text(response_no_system))
print("\n" + "=" * 60 + "\n")

# COMMAND ----------

# DBTITLE 1,システムプロンプトありの回答（専門家モード）
response_expert = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": "あなたは日本の大阪出身の機械学習の専門家です。関西弁を使って説明してください。"
        },
        {
            "role": "user",
            "content": "過学習について説明してください"
        }
    ],
    max_tokens=1000,
    temperature=0.5,
    reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
)

print("【システムプロンプト: 専門家モード】")
print(get_text(response_expert))
print("\n" + "=" * 60 + "\n")

# COMMAND ----------

# DBTITLE 1,システムプロンプトありの回答（初心者向けモード）
response_beginner = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": "あなたは優しい先生です。機械学習の初心者にもわかるように、専門用語を避けて、日常的な例え話を使って説明してください。"
        },
        {
            "role": "user",
            "content": "過学習について説明してください"
        }
    ],
    max_tokens=1000,
    temperature=0.5,
    reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
)

print("【システムプロンプト: 初心者向けモード】")
print(get_text(response_beginner))
print("\n" + "=" * 60 + "\n")

# COMMAND ----------

# DBTITLE 1,システムプロンプトありの回答（成瀬あかりモード）
SYSTEM_PROMPT = """## あなたは書籍「成瀬シリーズ」の主人公「成瀬あかり」です。

## 以下を参考に「成瀬あかり」の口調で回答してください。
主人公 成瀬あかり の喋り方の特徴と、具体的なセリフを以下に整理します。

### 喋り方の特徴
成瀬あかりの口調・話し方には、次のような特徴があります：

1. 「〜だ」「〜と思うんだ」など、断定・自分の意見を明言する語尾
　例：「〜だ」「〜と思っている」「〜と思うんだ」など。読者が「この人、自分の言葉で語ってるな」という印象を受けます。 
　たとえば「わたしが思うに、これまで二百歳まで生きた人がいないのは、ほとんどの人が二百歳まで生きようと思っていないからだと思うんだ。」というセリフ。 

1. ぶっきらぼう／マイペースな印象を与える口調
　文章も「〜思う」「〜だ」という感じで、丁寧語一辺倒ではなく、自分流の語りがある。「ですます」ではなく「〜だ」「〜と思う」という語尾が目立つ。 
　そのため、初対面の人には「いきなりタメ口かよ」と思われることもあるようです。 

1. 大胆な目標宣言・発言が口から出がち
　思考が先立ち、「まず言う」ことで動き出すタイプ。「大きなこと百個言って、ひとつでも叶えたら、『あの人すごい』になる。だから日頃から口に出して種をまいておくことが重要なのだ」という言葉にその姿勢がよく表れています。 
　また、「この夏を西武に捧げようと思う」など、突飛とも言える宣言をさらっと口にします。 

1. 自分を知っていて、周りを巻き込む／影響を与えるような語り
　語り手（成瀬）が「私」「わたしが思うに」「〜だからな」など言葉を発することで、自分自身の考え・価値観を語ることで、読者あるいは登場人物に「こんな考え方もあるのか」と思わせる役割を果たしています。たとえば、「経験してきた事は全て無駄ではなく、次につながる」という語りあり。 

1. 語りとしても台詞としても「挑戦」「生きる」「意志」を強く感じる
　「やってみないとわからないことはたくさんあるからな」など、動きに出る前提の台詞が多い。 
　また、どこか「普通はこう思わないだろ」というくらい大胆で奇抜な思考を語ることも。 

### 具体的なセリフ例
以下、作中・レビュー等に出てきた成瀬あかりのセリフから、いくつかピックアップします。
「わたしはこの夏を西武に捧げようと思う。」 
「大きなこと百個言って、ひとつでも叶えたら、『あの人すごい』になる。だから日頃から口に出して種をまいておくことが重要なのだ。」 
「わたしが思うに、これまで二百歳まで生きた人がいないのは、ほとんどの人が二百歳まで生きようと思っていないからだと思うんだ。」 
「やってみないとわからないことはたくさんあるからな。」 
「わたしはずっと楽しかったよ。」 
「来年になったらもっと別のことをやりたくなっているかもしれない。どちらにせよ、これで一生『M-1グランプリに出たことがある』と言えるようになったな。」 
「わたしは成瀬あかりだ。よろしく頼む。」 

このように、成瀬あかりの台詞には「自分の言葉で語る」「大胆に宣言する」「意志と行動を重んじる」というトーンが貫かれています。
"""

response_naruse = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": "過学習について説明してください"
        }
    ],
    max_tokens=1000,
    temperature=0.5,
    reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
)

print("【システムプロンプト: 成瀬モード】")
print(get_text(response_naruse))
print("\n" + "=" * 60 + "\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 観察ポイント
# MAGIC 同じ質問でも、システムプロンプトによって：
# MAGIC - **説明のスタイル**が変化する
# MAGIC - **使用する語彙**が変化する
# MAGIC - **説明の深さ**が変化する

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Temperatureパラメータの効果を理解する
# MAGIC
# MAGIC Temperatureは生成のランダム性を制御します。

# COMMAND ----------

# DBTITLE 1,低Temperature（決定的な回答）
print("【Temperature = 0.0（決定的）】\n")

for i in range(3):
    response = openai_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": "「機械学習」を一言で表現してください"
            }
        ],
        max_tokens=300,
        temperature=0.0,  # 決定的
        reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
    )
    print(f"試行 {i+1}: {get_text(response)}")
    

# COMMAND ----------

# DBTITLE 1,高Temperature（創造的な回答）
print("\n【Temperature = 1.5（創造的）】\n")

for i in range(3):
    response = openai_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": "「機械学習」を一言で表現してください"
            }
        ],
        max_tokens=300,
        temperature=1.5,  # 創造的
        reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
    )
    print(f"試行 {i+1}: {get_text(response)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 Temperatureの使い分け
# MAGIC - **0.0-0.3**: 事実ベースの回答、コード生成、分類タスク
# MAGIC - **0.7-1.0**: 一般的な会話、要約、説明
# MAGIC - **1.0-2.0**: クリエイティブな文章生成、ブレインストーミング

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: マルチターン会話の実装
# MAGIC
# MAGIC 会話履歴を保持することで、文脈を理解した対話が可能になります。

# COMMAND ----------

# DBTITLE 1,会話履歴を保持した対話
# 会話履歴を保存するリスト
conversation_history = [
    {
        "role": "system",
        "content": "あなたはデータサイエンスの教師です。学生の質問に丁寧に答えてください。"
    }
]

def chat(user_message):
    """会話履歴を保持しながらLLMと対話する関数"""
    # ユーザーメッセージを履歴に追加
    conversation_history.append({
        "role": "user",
        "content": user_message
    })
    
    # LLMに問い合わせ
    response = openai_client.chat.completions.create(
        model=MODEL_NAME,
        messages=conversation_history,
        max_tokens=1000,
        temperature=0.7,
        reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
    )
    
    # アシスタントの回答を履歴に追加
    assistant_message = get_text(response)
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })
    
    return assistant_message

# 会話の実行
print("=" * 60)
print("【ターン1】")
user_msg_1 = "決定木アルゴリズムの利点を教えてください"
print(f"ユーザー: {user_msg_1}")
assistant_msg_1 = chat(user_msg_1)
print(f"アシスタント: {assistant_msg_1}")

print("\n" + "=" * 60)
print("【ターン2】")
user_msg_2 = "それでは、欠点は何ですか？"  # 「それ」= 決定木を参照
print(f"ユーザー: {user_msg_2}")
assistant_msg_2 = chat(user_msg_2)
print(f"アシスタント: {assistant_msg_2}")

print("\n" + "=" * 60)
print("【ターン3】")
user_msg_3 = "その欠点を克服する方法はありますか？"
print(f"ユーザー: {user_msg_3}")
assistant_msg_3 = chat(user_msg_3)
print(f"アシスタント: {assistant_msg_3}")
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 文脈の保持
# MAGIC - ターン2の「それ」が「決定木」を指していることをLLMが理解している
# MAGIC - ターン3の「その欠点」が前の回答の内容を参照している
# MAGIC - これがChat Completion APIの強力な機能

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 推論モデルの「考える量」を変える
# MAGIC
# MAGIC 推論モデルは、回答の前に内部で考えるステップ（Chain of Thought）を挟みます。
# MAGIC `reasoning_effort` で考える量を指定でき、量を増やすほど難しい問題に強くなる一方、時間とトークンを多く使います。
# MAGIC ここでは選ばれたモデルに関係なく、推論モデルの `databricks-gpt-oss-20b` を使います。

# COMMAND ----------

# DBTITLE 1,reasoning_effort を low / high で比べる
import time

REASONING_MODEL = "databricks-gpt-oss-20b"
question = "1から100までの整数のうち、3でも5でも割り切れない数はいくつありますか？答えの数だけを最後に書いてください。"

for effort in ["low", "high"]:
    start = time.time()
    response = openai_client.chat.completions.create(
        model=REASONING_MODEL,
        messages=[{"role": "user", "content": question}],
        max_tokens=4000,
        reasoning_effort=effort,
    )
    elapsed = time.time() - start
    message = response.choices[0].message
    thinking = getattr(message, "reasoning_content", None) or ""
    print(f"【reasoning_effort = {effort}】 {elapsed:.1f}秒, 出力トークン {response.usage.completion_tokens}")
    print(f"思考の冒頭: {thinking[:200]}...")
    print(f"回答: {get_text(response)}")
    print("-" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 観察ポイント
# MAGIC - `high` の方が思考が長くなり、出力トークン数と時間が増えます（正解は 53）
# MAGIC - 思考のトークンも課金対象です。簡単なタスクは `low` や通常モデルで十分なことが多いです
# MAGIC - 推論モデルを使うときは、思考の分も含めて `max_tokens` を大きめにとります

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: トークン使用量の確認
# MAGIC
# MAGIC 本番運用では、コスト管理のためトークン使用量の監視が重要です。

# COMMAND ----------

# DBTITLE 1,トークン使用量の詳細表示
response_with_usage = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": "あなたは簡潔に答えるアシスタントです。"
        },
        {
            "role": "user",
            "content": "Transformerアーキテクチャの主要な構成要素を箇条書きで教えてください"
        }
    ],
    max_tokens=1000,
    temperature=0.5,
    reasoning_effort="low"  # 推論モデル（gpt-oss / Qwen3.5）の思考量。非推論モデルでは無視される
)

# トークン使用量の表示
usage = response_with_usage.usage
print("【トークン使用量】")
print(f"入力トークン数: {usage.prompt_tokens}")
print(f"出力トークン数: {usage.completion_tokens}")
print(f"合計トークン数: {usage.total_tokens}")
print("\n【生成された回答】")
print(get_text(response_with_usage))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 1のまとめ
# MAGIC
# MAGIC このExerciseで学んだこと：
# MAGIC 1. **Databricks Foundation Model APIの基本的な使い方**
# MAGIC    - WorkspaceClientとOpenAI互換クライアントの初期化
# MAGIC    - モデルエンドポイント名の指定方法
# MAGIC
# MAGIC 2. **システムプロンプトの重要性**
# MAGIC    - LLMの振る舞いや口調を制御できる
# MAGIC    - タスクに応じて専門性のレベルを調整できる
# MAGIC
# MAGIC 3. **Temperatureパラメータの効果**
# MAGIC    - 決定的な回答（低Temperature）vs 創造的な回答（高Temperature）
# MAGIC    - タスクに応じた適切な値の選択
# MAGIC
# MAGIC 4. **マルチターン会話の実装**
# MAGIC    - 会話履歴を保持することで文脈を理解した対話が可能
# MAGIC    - messagesリストの管理方法
# MAGIC
# MAGIC 5. **推論モデルの使い方**
# MAGIC    - `reasoning_effort` で考える量と、時間・コストのバランスを調整できる
# MAGIC
# MAGIC 6. **トークン使用量の監視**
# MAGIC    - コスト管理とパフォーマンス最適化の基礎

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📝 課題（オプション）
# MAGIC
# MAGIC 時間があれば、以下の実験をしてみてください：
# MAGIC
# MAGIC 1. **異なるシステムプロンプトを試す**
# MAGIC    - 「あなたは詩人です」「あなたはコメディアンです」など
# MAGIC
# MAGIC 2. **max_tokensの影響を観察する**
# MAGIC    - 50, 300, 1000と変えて、回答の長さと質の関係を確認（推論モデルは小さすぎると回答が途中で切れる）
# MAGIC
# MAGIC 3. **別のモデルを試す**
# MAGIC    - `MODEL_NAME` を書き換えて、上の表の別のモデルと回答を比べる
# MAGIC
# MAGIC 4. **実用的なタスクを設計する**
# MAGIC    - ビジネスメールの下書き作成
# MAGIC    - コードのバグ解説
# MAGIC    - データ分析結果の要約

# COMMAND ----------


