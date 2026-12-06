# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 3: Function Calling で、LLM に道具を使わせる
# MAGIC
# MAGIC ## このノートブックで学ぶこと
# MAGIC - LLM に「道具（ツール）」の使い方を教え、必要なときに使わせる仕組み（Function Calling）
# MAGIC - ツールの説明の書き方と、LLM がツールを選ぶ様子
# MAGIC - ツールの結果を LLM に返して、最終的な回答を作らせる流れ
# MAGIC - ツールを何度でも続けて使えるようにする「エージェントループ」の作り方
# MAGIC
# MAGIC ## なぜ Function Calling が必要なのか
# MAGIC LLM は、学習した内容をもとに文章を作ることはできますが、それだけでは「今日の天気」や「倉庫の在庫数」のように、外のシステムにある最新の情報は分かりません。また、文章を返すだけで、システムを操作することもできません。
# MAGIC
# MAGIC そこで、天気を調べる、在庫を確認する、といった **ツール**（プログラムで作った機能）を用意し、その使い方を LLM に説明しておきます。LLM は質問を読んで「このツールをこの値で使ってほしい」と依頼を返し、プログラムがそのツールを実際に動かします。これが **Function Calling**（関数の呼び出し）です。LLM が外の世界とつながるための基本の仕組みで、AI エージェントもこの仕組みの上に作られています。
# MAGIC
# MAGIC ## はじめに押さえておく言葉
# MAGIC - **関数**: 決まった処理をひとまとめにして名前を付けたものです。ここでは、天気を調べる `get_current_weather` などの関数を作り、それをツールとして LLM に渡します
# MAGIC - **引数**: 関数に渡す値です。たとえば天気の関数には、都市名を引数として渡します
# MAGIC - **JSON**: データを「項目名: 値」の組み合わせで書き表す書式です。ツールの説明や、LLM からの依頼はこの書式でやり取りします
# MAGIC - **モック**: 本物の代わりに使う、作り物の部品です。このノートブックの天気や在庫の関数は、実際のサービスにはつながず、決まった値を返すモックです
# MAGIC
# MAGIC ## ノートブックの進め方
# MAGIC - コードのセルをクリックして **Shift + Enter** で実行します。**必ず上から順番に実行してください**
# MAGIC - 実行環境は Exercise 1・2 と同じです。画面右上の「接続」で **サーバーレス** を選び、右側の「環境」パネルで **環境バージョン 6** を選びます。Databricks Free Edition でそのまま実行できます
# MAGIC - 所要時間は、ライブラリのインストールを含めて 5分ほどです
# MAGIC - LLM がツールを使うかどうか、どの順に使うかは、実行するたびに少し変わることがあります。説明と違う動きをしたら、その違いも観察してみてください
# MAGIC
# MAGIC ## ビジネスでの使われ方
# MAGIC 問い合わせに答えるチャットボットやアシスタントは、LLM と次のような外のシステムをつないで作られています。
# MAGIC - **天気の情報**: 旅行や配送の相談に使う
# MAGIC - **在庫の確認**: 商品が倉庫にあるかを答える
# MAGIC - **データベースの検索**: 注文の履歴やお客様の情報を調べる

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備: ライブラリのインストール、モデルの選択、クライアントの用意
# MAGIC
# MAGIC 次の3つのセルで、これから使う道具をそろえます（Exercise 1 とほぼ同じです）。
# MAGIC - **ライブラリのインストール**: LLM を呼び出す `databricks-openai` と、やり取りを記録する `mlflow-skinny` を入れて、Python を再起動します。1〜2分かかります
# MAGIC - **モデルの選択**: 使うモデルをランダムに1つ選びます。ここでは、ツールの結果を受け取って会話を続けられるモデルだけを候補にしています。`databricks-gemma-3-12b` は、ツールを使う依頼までは返せますが、ツールの結果を受け取って答える2往復目に対応していないため、候補から外しています
# MAGIC - **クライアントの初期化**: LLM を呼び出す窓口（`client`）と、回答の文章だけを取り出す関数 `get_text` を用意し、やり取りを「トレース」として記録する設定をします

# COMMAND ----------

# DBTITLE 1,必要なライブラリのインストール
# MAGIC %pip install --upgrade databricks-openai mlflow-skinny
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,モデルの選択
import random

# ツールの結果を受け取って会話を続けられる（multi-turn tool calls に対応した）モデルだけを候補にする。
# databricks-gemma-3-12b はツールを使う依頼までは返せるが、結果を受け取って答える2往復目に対応していないため外している
MODELS = [
    "databricks-gpt-oss-120b",
    "databricks-gpt-oss-20b",
    "databricks-qwen3-next-80b-a3b-instruct",
    "databricks-llama-4-maverick",
]
MODEL_NAME = random.choice(MODELS)  # 候補の中からランダムに1つ選ぶ
# MODEL_NAME = "databricks-gpt-oss-20b"  # 特定のモデルを使いたい場合は、先頭の「# 」を消して書き換える

print(MODEL_NAME + " が選択されました。")

# COMMAND ----------

# DBTITLE 1,クライアントの初期化
from databricks_openai import DatabricksOpenAI
import json

client = DatabricksOpenAI()  # LLM を呼び出す窓口。ノートブックではログイン情報が自動で使われる

def get_text(response_or_message):
    """LLM から返ってきたデータから、回答の文章だけを取り出す（推論モデルが「考えた内容」と「回答」を分けて返す形にも対応）"""
    message = getattr(response_or_message, "choices", None)
    message = message[0].message if message else response_or_message
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""

# LLM の呼び出しを MLflow で自動的に記録する。各セルの下の「トレース」から、ツールを使った流れを確認できる
import mlflow
mlflow.openai.autolog()

print("✅ クライアントの初期化が完了しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: ツールなしで聞いた場合と、ツールを渡した場合を比べる
# MAGIC
# MAGIC **この Step でやること**:
# MAGIC 1. まずはツールを渡さずに、「東京の天気を教えてください」と聞きます
# MAGIC 2. 「指定した都市の天気を調べる」ツールの説明を書きます。説明には、ツールの名前、何をするツールか、どんな引数（都市名、温度の単位）を受け取るかを書きます
# MAGIC 3. 同じ質問を、ツールの説明と一緒に LLM に送ります
# MAGIC
# MAGIC **なぜやるか**: LLM は、学習した内容から文章を作るだけなので、今日の天気は知りません。ツールを渡すと何が変わるのかを確かめます。なお、ツールを渡しても、LLM がツールを自分で動かすわけではありません。質問を読んで「このツールを、この引数で使ってほしい」という依頼を返すだけです。その依頼の中身を見ます。
# MAGIC
# MAGIC **見るところ**:
# MAGIC - 1 では、「今の天気は分からない」と断るか、それらしい天気を作って答えてしまうか
# MAGIC - 3 では、「LLMがツールを呼び出しました」と表示され、ツール名に `get_current_weather`、引数に `東京` が入っているか。ここではまだツールは実際に動いていません

# COMMAND ----------

# DBTITLE 1,ツールなしで聞く
response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[{"role": "user", "content": "東京の天気を教えてください"}],
)
print("【ツールなしの回答】")
print(get_text(response))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ツールなしで困ること
# MAGIC - LLM は、外のシステムにある今の情報を見られません。そのため「分からない」と断るか、もっともらしい作り話で答えてしまいます。事実と違う内容をそれらしく答えてしまうことを **ハルシネーション** と呼びます
# MAGIC - 今の天気を正しく答えるには、天気を調べる仕組みが必要です
# MAGIC
# MAGIC そこで次のセルで、天気を調べるツールの説明を書き、LLM に渡します。

# COMMAND ----------

# DBTITLE 1,ツール定義: 天気情報取得API
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "指定された都市の現在の天気情報を取得します。気温、天候、湿度などの情報が得られます。",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "都市名を日本語で（例: 東京, 大阪, ニューヨーク）"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度の単位"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

print("【定義したツール】")
print(json.dumps(tools, indent=2, ensure_ascii=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ツールの説明に書くもの
# MAGIC `tools` は、ツールの説明（辞書）を入れたリストです。ツールを増やすときは、このリストに辞書を足していきます。
# MAGIC - `name`: ツールの名前です。あとで、この名前を見てどの関数を動かすかを決めます
# MAGIC - `description`: 何をするツールかの説明です。LLM は、この説明を読んでツールを使うかどうかを判断するので、いちばん大事な部分です
# MAGIC - `parameters`: ツールが受け取る引数の一覧と、それぞれの種類（文字、数 など）です。JSON スキーマ（JSON の型紙）の書き方で書きます
# MAGIC - `required`: 必ず渡してほしい引数の一覧です

# COMMAND ----------

# DBTITLE 1,LLMにツール呼び出しを依頼
user_query = "東京の天気を教えてください"

response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": user_query
        }
    ],
    tools=tools,
    tool_choice="auto"  # LLMが自動的にツールを呼ぶかどうか判断
)

# レスポンスの確認
message = response.choices[0].message

print("【ユーザーの質問】")
print(user_query)
print("\n【LLMの応答】")
print(f"Finish Reason: {response.choices[0].finish_reason}")

if message.tool_calls:
    print("\n✅ LLMがツールを呼び出しました！")
    for tool_call in message.tool_calls:
        print(f"\nツール名: {tool_call.function.name}")
        print(f"引数: {tool_call.function.arguments}")
else:
    print("\n⚠️ ツールは呼び出されませんでした")
    print(f"通常の応答: {get_text(message)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 🔍 観察ポイント
# MAGIC - 「東京の天気」という日本語の質問から、LLM が `get_current_weather` を使うべきだと判断しています
# MAGIC - 引数の `location` に「東京」が入っています。質問の文章から、必要な値を取り出しているということです
# MAGIC - `unit`（温度の単位）は質問に書かれていないので、省かれるか、モデルが決めた値が入ります

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: ツールの中身（関数）を作る
# MAGIC
# MAGIC **この Step でやること**: Step 1 で説明を書いたツールの中身を、Python の関数として作ります。本物の天気サービスにはつながず、都市ごとに決まった天気を返すモック（作り物）です。
# MAGIC
# MAGIC **なぜやるか**: LLM はツールを使う依頼を返すだけなので、実際に動かすプログラムは人が用意する必要があります。ここで作る関数が、その「実際に動かす部分」です。
# MAGIC
# MAGIC **見るところ**: テストとして東京の天気を調べた結果（気温・天候・湿度）が表示されます。
# MAGIC
# MAGIC **コードの読み方**:
# MAGIC - `def get_current_weather(location: str, unit: str = "celsius") -> dict:` の `: str` は「文字を受け取る」、`-> dict` は「辞書を返す」という目印です。書かなくても動きますが、読む人に分かりやすくなります
# MAGIC - `unit: str = "celsius"` のように `=` で値を書いておくと、その引数を省いたときに使われる値（初期値）になります
# MAGIC - `weather_data` は、都市名から天気を引くための辞書です。`weather_data["東京"]` と書くと、東京の天気が取り出せます

# COMMAND ----------

# DBTITLE 1,モック天気APIの実装
# LLM が英語の都市名（Tokyo など）で依頼してきた場合にも、日本語の名前に直して扱えるようにする
CITY_ALIASES = {"tokyo": "東京", "osaka": "大阪", "new york": "ニューヨーク", "london": "ロンドン",
                "sydney": "シドニー", "sapporo": "札幌", "nagoya": "名古屋"}

def normalize_city(name: str) -> str:
    return CITY_ALIASES.get(name.strip().lower(), name)

def get_current_weather(location: str, unit: str = "celsius") -> dict:
    """
    指定した都市の天気を返す関数（モック: 決まった値を返す作り物）
    実際のサービスでは、ここで天気情報のサービス（OpenWeatherMap など）の API を呼び出す
    """
    location = normalize_city(location)
    # モックデータ
    weather_data = {
        "東京": {"temperature": 15, "condition": "曇り", "humidity": 65},
        "大阪": {"temperature": 17, "condition": "晴れ", "humidity": 55},
        "ニューヨーク": {"temperature": 8, "condition": "雨", "humidity": 75},
        "ロンドン": {"temperature": 10, "condition": "曇り", "humidity": 80},
        "シドニー": {"temperature": 22, "condition": "快晴", "humidity": 50},
    }
    
    # 都市名の正規化（部分一致）
    matched_city = None
    for city in weather_data.keys():
        if city in location or location in city:
            matched_city = city
            break
    
    if matched_city:
        data = weather_data[matched_city]
        temp = data["temperature"]
        
        # 華氏変換
        if unit == "fahrenheit":
            temp = temp * 9/5 + 32
        
        return {
            "location": matched_city,
            "temperature": temp,
            "unit": unit,
            "condition": data["condition"],
            "humidity": data["humidity"]
        }
    else:
        return {
            "error": f"都市'{location}'の天気情報は見つかりませんでした"
        }

# テスト
test_result = get_current_weather("東京", "celsius")
print("【テスト実行】")
print(json.dumps(test_result, indent=2, ensure_ascii=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: ツールの結果を LLM に返して、回答を作らせる
# MAGIC
# MAGIC **この Step でやること**: Function Calling の流れを、1つずつセルに分けて手で動かします。
# MAGIC 1. 質問とツールの説明を LLM に送り、ツールを使う依頼を受け取る（3-1）
# MAGIC 2. 依頼の引数で、Step 2 の関数を実際に動かす（3-2）
# MAGIC 3. LLM の依頼と、ツールの結果を、会話の履歴に足す（3-3）
# MAGIC 4. 履歴をもう一度 LLM に送り、最終的な回答を受け取る（3-4）
# MAGIC
# MAGIC 最後に、この4つの手順を1つの関数にまとめ、別の質問でも試します（3-5）。
# MAGIC
# MAGIC **なぜやるか**: ツールを動かしただけでは、結果はただのデータです。それを LLM に返すことで、質問に合った自然な文章の回答になります。
# MAGIC
# MAGIC **見るところ**: 3-4 の最終回答に、ツールが返した気温や天気が使われているか。

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-1: ツールを使う依頼を受け取る
# MAGIC
# MAGIC Exercise 1 の Step 4 と同じように、会話の履歴を `messages` というリストにためていきます。最初は利用者の質問だけです。
# MAGIC
# MAGIC LLM の依頼は、返事の `tool_calls` に入っています。依頼は複数来ることもあるのでリストになっており、ここでは1つ目を `tool_calls[0]` で取り出します。リストの順番は 0 から数えます。

# COMMAND ----------

# DBTITLE 1,3-1: ツールを使う依頼を受け取る
user_query = "東京の天気を教えてください"
messages = [{"role": "user", "content": user_query}]   # 会話の履歴。最初は質問だけ

first_response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=messages,
    tools=tools,
    tool_choice="auto",
)
assistant_message = first_response.choices[0].message   # LLM からの返事

if assistant_message.tool_calls:
    tool_call = assistant_message.tool_calls[0]          # 1つ目の依頼を取り出す
    print("ツール名  :", tool_call.function.name)
    print("引数      :", tool_call.function.arguments)
    print("引数の種類:", type(tool_call.function.arguments).__name__)
    print("依頼の番号:", tool_call.id)
else:
    print("ツールを使う依頼が返ってきませんでした。もう一度このセルを実行してください")

# COMMAND ----------

# MAGIC %md
# MAGIC 「引数の種類」が `str`（文字）になっていることに注目してください。見た目は辞書のようですが、JSON の書式で書かれた、ただの文字です。モデルによっては、`東京` が `東京` のような記号の並びで表示されます。これは JSON で日本語を表す別の書き方で、3-2 で辞書に変換すると「東京」に戻ります。「依頼の番号」は、あとで結果を返すときに、どの依頼への結果なのかを示すのに使います。
# MAGIC
# MAGIC ### 3-2: 依頼の引数で、ツールを実際に動かす
# MAGIC
# MAGIC 引数は文字のままでは、`location` の値だけを取り出せません。そこで `json.loads` で Python の辞書に変換します。辞書になれば、`args["location"]` のように項目名で値を取り出せます。
# MAGIC
# MAGIC `args.get("unit", "celsius")` は、`unit` があればその値を、なければ `"celsius"` を取り出す書き方です。LLM は `unit` を省くことがあるので、こうしておきます。
# MAGIC
# MAGIC 関数を呼ぶときは、`location=...` のように引数の名前を付けて値を渡しています（Exercise 1 の Step 1 で見たキーワード引数です）。

# COMMAND ----------

# DBTITLE 1,3-2: ツールを実際に動かす
args = json.loads(tool_call.function.arguments)   # JSON の文字 → Python の辞書
print("変換後の種類 :", type(args).__name__)
print("location の値:", args["location"])

tool_result = get_current_weather(
    location=args["location"],
    unit=args.get("unit", "celsius"),
)
print("\n【ツールの実行結果】")
print(json.dumps(tool_result, indent=2, ensure_ascii=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-3: LLM の依頼と、ツールの結果を、会話の履歴に足す
# MAGIC
# MAGIC LLM に結果を返すときは、次の2つを順番に履歴へ足します。
# MAGIC 1. LLM の依頼そのもの（`assistant` の発言）
# MAGIC 2. ツールの結果。`role` を `tool` にして、`tool_call_id` に 3-1 の「依頼の番号」を入れます。`content` には文字しか入れられないので、`json.dumps` で辞書を JSON の文字に戻します（`json.loads` の逆の変換です）
# MAGIC
# MAGIC `ensure_ascii=False` は、日本語をそのまま読める形で書くための指定です。

# COMMAND ----------

# DBTITLE 1,3-3: 依頼と結果を履歴に足す
messages.append(assistant_message)   # 1. LLM の依頼
messages.append({                    # 2. ツールの結果
    "role": "tool",
    "tool_call_id": tool_call.id,
    "content": json.dumps(tool_result, ensure_ascii=False),
})

print("【いまの会話の履歴】")
print("1. user     :", messages[0]["content"])
print("2. assistant:", tool_call.function.name, "を使ってほしい、という依頼")
print("3. tool     :", messages[2]["content"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-4: 履歴をもう一度送り、最終的な回答を受け取る
# MAGIC
# MAGIC LLM は履歴を読み、「天気を調べてほしいと頼み、その結果がこう返ってきた」という流れを踏まえて答えます。

# COMMAND ----------

# DBTITLE 1,3-4: 最終的な回答を受け取る
second_response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=messages,
)
print("【最終回答】")
print(get_text(second_response))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3-5: 4つの手順を関数にまとめる
# MAGIC
# MAGIC 質問を変えるたびに 3-1〜3-4 を書き直すのは大変です。そこで、質問を受け取って最終回答を返す関数 `run_conversation` にまとめます。中身は 3-1〜3-4 と同じで、次の2点だけを足しています。
# MAGIC - 依頼が複数来ても扱えるように、`for tool_call in assistant_message.tool_calls:` で依頼を1つずつ処理する
# MAGIC - ツールを使う依頼が来なかったとき（`else:` の部分）は、最初の返事をそのまま回答にする
# MAGIC
# MAGIC **見るところ**: 「東京」と「ニューヨーク（華氏）」はツールを使って答え、「機械学習とは何ですか？」は天気と関係がないので、ツールを使わずにそのまま答えるはずです。

# COMMAND ----------

# DBTITLE 1,3-5: Function Calling の流れを関数にまとめる
def run_conversation(user_query: str) -> str:
    """質問を受け取り、必要ならツールを動かして、最終的な回答を返す（3-1〜3-4 をまとめたもの）"""
    print("=" * 60)
    print(f"【ユーザーの質問】{user_query}")

    # 3-1: ツールを使う依頼を受け取る
    messages = [{"role": "user", "content": user_query}]
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )
    assistant_message = response.choices[0].message

    if assistant_message.tool_calls:
        messages.append(assistant_message)   # 3-3 の 1: LLM の依頼を履歴に足す

        for tool_call in assistant_message.tool_calls:
            # 3-2: 引数を辞書に変換して、ツールを動かす
            args = json.loads(tool_call.function.arguments)
            tool_result = get_current_weather(
                location=args["location"],
                unit=args.get("unit", "celsius"),
            )
            print(f"【ツール】{tool_call.function.name}({json.dumps(args, ensure_ascii=False)})")
            print(f"  → {json.dumps(tool_result, ensure_ascii=False)}")

            # 3-3 の 2: ツールの結果を履歴に足す
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(tool_result, ensure_ascii=False),
            })

        # 3-4: 履歴をもう一度送り、最終回答を受け取る
        second_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
        )
        final_answer = get_text(second_response)
    else:
        print("（ツールは使われませんでした）")
        final_answer = get_text(assistant_message)

    print(f"【最終回答】\n{final_answer}\n")
    return final_answer

# テスト実行
answer1 = run_conversation("東京の天気を教えてください")

# COMMAND ----------

# DBTITLE 1,別の質問でテスト
answer2 = run_conversation("ニューヨークは今何度ですか？華氏で教えてください")

# COMMAND ----------

# DBTITLE 1,ツールが不要な質問でテスト
answer3 = run_conversation("機械学習とは何ですか？")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 流れのまとめ
# MAGIC 1. **利用者 → LLM**: 質問を、ツールの説明と一緒に送る
# MAGIC 2. **LLM → プログラム**: 「このツールを、この引数で使ってほしい」という依頼を JSON で返す
# MAGIC 3. **プログラム**: 依頼どおりに関数を動かす
# MAGIC 4. **プログラム → LLM**: 関数の結果を `role: tool` のメッセージとして返す
# MAGIC 5. **LLM → 利用者**: 結果をもとに、文章で回答する
# MAGIC
# MAGIC LLM が考えて依頼し、プログラムが実際に動かす、という役割分担が、**AI エージェント**（自分で考えて作業を進める AI）の基本の動きです。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: ツールを3つに増やして、LLM に選ばせる
# MAGIC
# MAGIC **この Step でやること**: 天気に加えて、「商品の在庫を確認する」「送料を計算する」ツールを用意し、3つのツールをまとめて LLM に渡します。そのうえで、在庫や送料についての質問を3つ送ります。
# MAGIC
# MAGIC **なぜやるか**: 実際のアプリでは、たくさんのツールの中から、質問に合うものを LLM が選びます。ツールの説明（`description`）をもとに、正しく選べるかを確かめます。
# MAGIC
# MAGIC **見るところ**: 質問ごとに「ツール: ○○」と表示される名前が、質問の内容に合っているか（在庫の質問なら `check_inventory`、送料の質問なら `calculate_shipping_cost`）。
# MAGIC
# MAGIC **コードの読み方**: 会話の関数 `run_multi_tool_conversation` は、Step 3 の `run_conversation` とほぼ同じです。違いは、3つのツールのどれが依頼されたかを、`if` / `elif`（「そうでなく、もし〜なら」）で見分けて、対応する関数を動かすところです。
# MAGIC
# MAGIC `get_current_weather(**function_args)` の `**` は、辞書の中身を「名前=値」の引数に広げて渡す書き方です。たとえば `function_args` が `{"location": "東京", "unit": "celsius"}` なら、`get_current_weather(location="東京", unit="celsius")` と書いたのと同じになります。ツールごとに引数の名前や数が違っても、同じ書き方で渡せます。

# COMMAND ----------

# DBTITLE 1,複数ツールの定義
multi_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "指定された都市の現在の天気情報を取得します",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "都市名を日本語で（例: 東京, 大阪）"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度の単位"
                    }
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": "指定された商品の在庫状況を確認します。商品名またはSKUコードで検索できます。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "商品名またはSKUコード"
                    },
                    "warehouse": {
                        "type": "string",
                        "enum": ["tokyo", "osaka", "nagoya"],
                        "description": "倉庫の場所（省略可）"
                    }
                },
                "required": ["product_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_shipping_cost",
            "description": "配送料金を計算します。発送元、配送先、重量から料金を算出します。",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_location": {
                        "type": "string",
                        "description": "発送元の都市名を日本語で（例: 東京）"
                    },
                    "to_location": {
                        "type": "string",
                        "description": "配送先の都市名を日本語で（例: 大阪）"
                    },
                    "weight_kg": {
                        "type": "number",
                        "description": "荷物の重量（キログラム）"
                    }
                },
                "required": ["from_location", "to_location", "weight_kg"]
            }
        }
    }
]

print(f"✅ {len(multi_tools)}個のツールを定義しました")

# COMMAND ----------

# DBTITLE 1,追加ツールの実装
def check_inventory(product_name: str, warehouse: str = None) -> dict:
    """在庫確認（モック実装）"""
    inventory_data = {
        "ノートパソコン": {"tokyo": 15, "osaka": 8, "nagoya": 3},
        "ワイヤレスマウス": {"tokyo": 50, "osaka": 30, "nagoya": 20},
        "Bluetoothイヤホン": {"tokyo": 25, "osaka": 35, "nagoya": 10},
        "モニター": {"tokyo": 10, "osaka": 5, "nagoya": 2}
    }
    
    # 部分一致検索
    matched_product = None
    for product in inventory_data.keys():
        if product in product_name or product_name in product:
            matched_product = product
            break
    
    if matched_product:
        if warehouse:
            stock = inventory_data[matched_product].get(warehouse, 0)
            return {
                "product": matched_product,
                "warehouse": warehouse,
                "stock": stock,
                "status": "在庫あり" if stock > 0 else "在庫なし"
            }
        else:
            return {
                "product": matched_product,
                "inventory_by_warehouse": inventory_data[matched_product],
                "total_stock": sum(inventory_data[matched_product].values())
            }
    else:
        return {"error": f"商品'{product_name}'が見つかりません"}

def calculate_shipping_cost(from_location: str, to_location: str, weight_kg: float) -> dict:
    """配送料金計算（モック実装）"""
    from_location, to_location = normalize_city(from_location), normalize_city(to_location)
    # 基本料金
    base_rate = 500
    
    # 距離係数（簡易計算）
    distance_multiplier = 1.0
    if "東京" in from_location or "東京" in to_location:
        if "大阪" in from_location or "大阪" in to_location:
            distance_multiplier = 1.5
        elif "札幌" in from_location or "札幌" in to_location:
            distance_multiplier = 2.0
    
    # 重量による追加料金
    weight_charge = weight_kg * 100
    
    # 合計
    total_cost = int(base_rate * distance_multiplier + weight_charge)
    
    return {
        "from": from_location,
        "to": to_location,
        "weight_kg": weight_kg,
        "shipping_cost_jpy": total_cost,
        "estimated_days": 2 if distance_multiplier < 2 else 3
    }

print("✅ 追加ツール関数を実装しました")

# COMMAND ----------

# DBTITLE 1,マルチツール対応の会話関数
def run_multi_tool_conversation(user_query: str) -> str:
    """複数ツールに対応した会話実行"""
    messages = [{"role": "user", "content": user_query}]
    
    print(f"{'='*60}")
    print(f"【ユーザーの質問】\n{user_query}")
    print(f"{'='*60}\n")
    
    # LLMに問い合わせ
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=multi_tools,
        tool_choice="auto"
    )
    
    response_message = response.choices[0].message
    messages.append(response_message)
    
    # ツール呼び出しの処理
    if response_message.tool_calls:
        print("✅ LLMがツールの呼び出しを要求しました\n")
        
        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            print(f"【ツール: {function_name}】")
            print(f"引数: {json.dumps(function_args, ensure_ascii=False)}")
            
            # 適切な関数を実行
            if function_name == "get_current_weather":
                function_response = get_current_weather(**function_args)
            elif function_name == "check_inventory":
                function_response = check_inventory(**function_args)
            elif function_name == "calculate_shipping_cost":
                function_response = calculate_shipping_cost(**function_args)
            else:
                function_response = {"error": "Unknown function"}
            
            print(f"実行結果: {json.dumps(function_response, indent=2, ensure_ascii=False)}\n")
            
            # 結果を会話履歴に追加
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": json.dumps(function_response, ensure_ascii=False)
            })
        
        # 最終回答生成
        second_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages
        )
        final_answer = get_text(second_response)
    else:
        final_answer = get_text(response_message)
    
    print(f"{'='*60}")
    print(f"【最終回答】")
    print(final_answer)
    print(f"{'='*60}\n")
    
    return final_answer

# COMMAND ----------

# DBTITLE 1,様々な質問でテスト
# テスト1: 在庫確認
run_multi_tool_conversation("ノートパソコンの在庫を教えてください")

# COMMAND ----------

# テスト2: 配送料金計算
run_multi_tool_conversation("東京から大阪まで5kgの荷物を送るといくらですか？")

# COMMAND ----------

# テスト3: 複合的な質問
run_multi_tool_conversation("大阪倉庫のワイヤレスマウスの在庫はありますか？")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 🎯 LLM がツールを選ぶしくみ
# MAGIC - 質問の内容と、各ツールの `description` を照らし合わせて、合うツールを選んでいます
# MAGIC - ツールが増えても正しく選べるのは、それぞれの説明がはっきり書かれているからです
# MAGIC
# MAGIC **よい説明の書き方**:
# MAGIC - そのツールが「何をするか」だけでなく、「どんなときに使うか」も書く
# MAGIC - 受け取る引数の例を書く（例: 「都市名を日本語で（例: 東京）」）
# MAGIC - ほかのツールとの違いが分かるように書く

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: ツールを使うかどうかを、こちらで指定する（tool_choice）
# MAGIC
# MAGIC **この Step でやること**: 「こんにちは、何か手伝えることはありますか？」というツールが要らない質問を、`tool_choice` の設定を3通りに変えて送ります。
# MAGIC - `auto`: ツールを使うかどうかを LLM に任せる（ふつうはこれ）
# MAGIC - `required`: 必ずどれかのツールを使わせる
# MAGIC - `none`: ツールを使わせない
# MAGIC
# MAGIC **なぜやるか**: アプリによっては、必ずツールを使わせたい場面や、逆に使わせたくない場面があります。
# MAGIC
# MAGIC **見るところ**: `auto` と `none` ではツールを使わずにあいさつを返し、`required` ではツールが要らない質問でも、何かのツールを使おうとします。

# COMMAND ----------

# DBTITLE 1,tool_choiceの動作比較
test_query = "こんにちは、何か手伝えることはありますか？"

print("【テスト質問】")
print(test_query)
print("\n" + "="*60 + "\n")

# 1. auto（デフォルト）: LLMが自動判断
print("1️⃣ tool_choice='auto'")
response_auto = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[{"role": "user", "content": test_query}],
    tools=multi_tools,
    tool_choice="auto"
)
print(f"Finish Reason: {response_auto.choices[0].finish_reason}")
if response_auto.choices[0].message.tool_calls:
    print("→ ツールを呼び出しました")
else:
    print("→ ツールを呼び出しませんでした")
    print(f"応答: {get_text(response_auto)}")

print("\n" + "="*60 + "\n")

# 2. required: 必ずツールを呼び出す
print("2️⃣ tool_choice='required'")
response_required = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[{"role": "user", "content": test_query}],
    tools=multi_tools,
    tool_choice="required"
)
print(f"Finish Reason: {response_required.choices[0].finish_reason}")
if response_required.choices[0].message.tool_calls:
    print("→ ツールを呼び出しました")
    for tc in response_required.choices[0].message.tool_calls:
        print(f"   {tc.function.name}")
else:
    print("→ ツールを呼び出しませんでした")

print("\n" + "="*60 + "\n")

# 3. none: ツールを呼び出さない
print("3️⃣ tool_choice='none'")
response_none = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[{"role": "user", "content": test_query}],
    tools=multi_tools,
    tool_choice="none"
)
print(f"Finish Reason: {response_none.choices[0].finish_reason}")
if response_none.choices[0].message.tool_calls:
    print("→ ツールを呼び出しました")
else:
    print("→ ツールを呼び出しませんでした")
    print(f"応答: {get_text(response_none)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 tool_choice の使い分け
# MAGIC - **`auto`**: ふつうのチャットボット。使うかどうかは LLM の判断に任せる
# MAGIC - **`required`**: 必ず何かの操作をさせたいとき（たとえば、文章から必ず情報を取り出して登録させる処理）
# MAGIC - **`none`**: 一時的にツールを使わせず、会話だけさせたいとき
# MAGIC - **特定のツールを指定**: 決まった手順の中で、決まったツールだけを使わせたいとき

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: エージェントループ — ツールを何度でも続けて使えるようにする
# MAGIC
# MAGIC Step 3 と Step 4 の関数は、「ツールを1回使ったら、そこで回答して終わり」でした。実際の AI エージェントは、ツールの結果を見て **次に何をするかを LLM が決め、必要なら別のツールを続けて使います**。
# MAGIC
# MAGIC **この Step でやること**: LLM がツールを使わなくなるまで、「LLM を呼ぶ → ツールを動かす → 結果を返す」をくり返す関数 `run_agent` を作ります。くり返しには Python の `for` を使い、多くても `max_steps` 回（ここでは 5 回）で止めるようにします。そのうえで、「天気を調べて、その結果によって確認する商品を変える」のように、2つのツールを順番に使わないと答えられない質問を送ります。
# MAGIC
# MAGIC このくり返しのように、LLM の外側で、ツールを動かす・会話の履歴を管理する・回数の上限を決める、といった役目を受け持つプログラムを **ハーネス** と呼びます。
# MAGIC
# MAGIC **見るところ**: 「ステップ1」「ステップ2」と、ツールを使った順番が表示されます。1つめのツールの結果（天気や在庫の数）を見てから、2つめのツールを選んでいるかを確かめてください。
# MAGIC
# MAGIC **コードの読み方**:
# MAGIC - `TOOL_FUNCTIONS` は、ツールの名前から関数を引くための辞書です。`TOOL_FUNCTIONS["check_inventory"]` は `check_inventory` という関数そのものなので、後ろに `(**args)` を付けると、その関数を動かせます。Step 4 の `if` / `elif` の並びを、この1行で置き換えています
# MAGIC - `for step in range(1, max_steps + 1):` は、`step` に 1, 2, …, 5 を順に入れてくり返します
# MAGIC - くり返しの途中でも、`return` に来たところで関数は終わります。LLM がツールを使わずに答えたら、そこでくり返しを抜けて回答を返します
# MAGIC - `max_steps: int = 5` は、省いたときに 5 になる引数です（Step 2 の `unit` と同じ書き方です）

# COMMAND ----------

# DBTITLE 1,エージェントループの実装
TOOL_FUNCTIONS = {
    "get_current_weather": get_current_weather,
    "check_inventory": check_inventory,
    "calculate_shipping_cost": calculate_shipping_cost,
}

def run_agent(user_query: str, max_steps: int = 5) -> str:
    """LLM がツールを使わなくなるまで、「LLM を呼ぶ → ツールを動かす → 結果を返す」をくり返す（多くても max_steps 回）"""
    messages = [
        {"role": "system", "content": "あなたは通販サイトのアシスタントです。必要に応じてツールを何度でも使い、日本語で簡潔に答えてください。"},
        {"role": "user", "content": user_query},
    ]
    print(f"【ユーザーの質問】{user_query}\n")

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=multi_tools,
        )
        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:          # ツールを使う依頼がなければ、それが最終的な回答
            print(f"【最終回答（{step}回目のLLM呼び出し）】\n{get_text(message)}")
            return get_text(message)

        for tool_call in message.tool_calls:  # 依頼されたツールを動かし、結果を会話に加える
            args = json.loads(tool_call.function.arguments)
            result = TOOL_FUNCTIONS[tool_call.function.name](**args)
            print(f"ステップ{step}: {tool_call.function.name}({json.dumps(args, ensure_ascii=False)})")
            print(f"  → {json.dumps(result, ensure_ascii=False)}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return "ステップ数の上限に達しました"

# COMMAND ----------

# DBTITLE 1,複数のツールを順番に使う質問
run_agent("大阪の天気を調べて、雨ならBluetoothイヤホンの大阪倉庫の在庫を、晴れならモニターの大阪倉庫の在庫を確認してください。")

# COMMAND ----------

# DBTITLE 1,結果を使って次の計算をする質問
run_agent("東京倉庫にノートパソコンは何台ありますか？在庫があれば、2kgのノートパソコンを東京から大阪へ送る送料も教えてください。")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 観察ポイント
# MAGIC - 1つめのツールの結果（天気や在庫の数）を見てから、LLM が2つめのツールを選んでいます
# MAGIC - どのツールをどの順番で使うかは、プログラムには書いていません。LLM が判断しています
# MAGIC - モデルによっては、1つめのツールの結果だけで答えてしまうこともあります。小さいモデルほど手順を省きやすい傾向があるので、モデルを変えて比べてみてください
# MAGIC - `max_steps` は、LLM が同じツールを使い続けて止まらなくなるのを防ぐための安全装置です
# MAGIC - セルの下の **トレース** を開くと、LLM の呼び出しとツールの実行が、どの順番で行われたかを確かめられます
# MAGIC
# MAGIC 実際の開発では、このくり返しを自分で書く代わりに、LangGraph や OpenAI Agents SDK といった、エージェントを作るためのライブラリを使うことがよくあります。また、ツールを **MCP（Model Context Protocol）** という共通の決まりに沿って公開しておくと、どのエージェントからも同じ方法で使えるようになります。AI エージェントについては、次回の講義で詳しく扱います。

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 3 のまとめ
# MAGIC
# MAGIC 1. **Function Calling の仕組み**
# MAGIC    - LLM はツールを自分で動かさない。「このツールを、この引数で使ってほしい」という依頼を JSON で返すだけ
# MAGIC    - ツールを実際に動かし、結果を `role: tool` のメッセージで LLM に返すのは、プログラムの役目
# MAGIC
# MAGIC 2. **ツールの説明の書き方**
# MAGIC    - `description` に、何をするか・どんなときに使うかを具体的に書く
# MAGIC    - 引数の種類と、必ず必要な引数（`required`）を決める
# MAGIC
# MAGIC 3. **ツールを使った会話の流れ**
# MAGIC    - 利用者 → LLM → ツールを動かす → LLM → 利用者
# MAGIC
# MAGIC 4. **tool_choice**
# MAGIC    - `auto` / `required` / `none` で、ツールを使うかどうかをこちらで指定できる
# MAGIC
# MAGIC 5. **エージェントループ（ハーネス）**
# MAGIC    - ツールを使わなくなるまで「LLM を呼ぶ → ツールを動かす」をくり返すと、複数のツールを順番に使える
# MAGIC    - 回数の上限などの安全装置は、ハーネスの側で持つ
# MAGIC
# MAGIC 6. **使われている場面**
# MAGIC    - 問い合わせ対応のチャットボット（在庫の確認、送料の計算）
# MAGIC    - 個人向けのアシスタント（天気、予定の管理）
# MAGIC    - 社内のヘルプデスク（文書の検索、システムの操作）

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🚀 この先に進むなら
# MAGIC
# MAGIC - **MCP（Model Context Protocol）**: エージェントとツールをつなぐための共通の決まりです。Databricks では、Unity Catalog（データや AI の部品をまとめて管理する仕組み）の関数や、データに質問できる Genie を、MCP の形で公開できます
# MAGIC - **Unity Catalog の関数をツールにする**: SQL や Python で書いた関数を Unity Catalog に登録すると、誰が使ってよいかを管理したうえで、エージェントから使えます
# MAGIC - **Human-in-the-Loop（人の確認を挟む）**: 送金やメールの送信など、取り消しにくい操作は、実行する前に人が確認する手順を入れます
# MAGIC - **RAG（検索してから答える）**: 社内の文書を検索するツールを渡し、検索結果をもとに答えさせます。Databricks では AI Search（ベクトル検索）を使います

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📝 時間があれば試してみよう
# MAGIC
# MAGIC 1. **新しいツールを追加する**
# MAGIC    - `send_email(to, subject, body)`: メールを送る（モックでよい）
# MAGIC    - `create_calendar_event(title, date, time)`: 予定を登録する
# MAGIC    - `search_documents(query)`: 社内の文書を検索する
# MAGIC
# MAGIC 2. **ツールが失敗したときの扱い**
# MAGIC    - ツールがエラーを返したら、そのエラーの内容を LLM に返して、言い直しやほかの方法を考えさせる
# MAGIC
# MAGIC 3. **run_agent にツールを足す**
# MAGIC    - 注文を作る `create_order` を足して、「在庫を確認して、あれば注文して」という依頼を1回でやらせる
# MAGIC
# MAGIC 4. **本物のサービスとつなぐ**
# MAGIC    - 天気の関数を、OpenWeatherMap などの本物の API を呼ぶように書き換える
# MAGIC    - Databricks SQL でテーブルを検索する関数をツールにする
