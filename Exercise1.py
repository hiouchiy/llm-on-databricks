# Databricks notebook source
# MAGIC %md
# MAGIC # Exercise 1: LLM を呼び出してみる
# MAGIC
# MAGIC ## このノートブックで学ぶこと
# MAGIC - プログラムから LLM（大規模言語モデル）に質問を送り、回答を受け取る方法
# MAGIC - 「システムプロンプト」で、LLM の口調や役割を変える方法
# MAGIC - 「Temperature」で、回答のばらつきを調整する方法
# MAGIC - 会話の流れ（履歴）を LLM に伝えて、続けて質問する方法
# MAGIC - 推論モデルの「考える量」を変えると、何が変わるか
# MAGIC
# MAGIC ## はじめに押さえておく言葉
# MAGIC プログラミングの経験がなくても進められるように書いています。次の言葉だけ、先に意味を確認しておいてください。
# MAGIC - **LLM（大規模言語モデル）**: 大量の文章を学習して、文章の続きを作れるようになった AI です。ChatGPT などの中身にあたります
# MAGIC - **プロンプト**: LLM に渡す指示や質問の文章です
# MAGIC - **API**: プログラムから、別のサービスの機能を呼び出すための窓口です。ここでは「LLM に質問を送り、回答を受け取る窓口」のことです
# MAGIC - **Python**: このノートブックで使うプログラミング言語です。コードが読めなくても、`#` で始まる行（コメント）とこの説明を読めば、何をしているかは追えます
# MAGIC
# MAGIC ## ノートブックの使い方
# MAGIC - ノートブックは「セル」と呼ばれる枠が縦に並んだものです。説明の文章が書かれたセル（いま読んでいるもの）と、プログラム（コード）が書かれたセルがあります
# MAGIC - コードのセルをクリックして **Shift + Enter** を押すと、そのセルが実行され、結果がセルのすぐ下に表示されます
# MAGIC - **必ず上から順番に実行してください。** 後のセルは、前のセルで用意したもの（変数や関数）を使います。途中から実行すると `NameError`（名前が見つからないというエラー）になります
# MAGIC - 実行中のセルには進み具合の表示が出ます。終わるまで待ってから次のセルを実行します
# MAGIC - 画面上部の「すべてを実行」で、全部のセルを上から順にまとめて実行することもできます
# MAGIC
# MAGIC ## 実行環境の準備
# MAGIC 1. 画面右上の「接続」をクリックし、**サーバーレス** を選びます。サーバーレスとは、自分でコンピューターを用意しなくても、Databricks が裏側で計算用のコンピューターを貸してくれる仕組みです
# MAGIC 2. 画面の右端にある「環境」のアイコンをクリックしてパネルを開き、**環境バージョン** で **6** を選んで「適用」を押します。環境バージョンは、あらかじめ入っている Python やライブラリの版の組み合わせです
# MAGIC 3. Databricks Free Edition でそのまま実行できます。所要時間は、ライブラリのインストールを含めて 5分ほどです
# MAGIC
# MAGIC ## うまく動かないとき
# MAGIC - まずは Databricks の AI アシスタント **Genie Code** に聞きます。エラーが出たセルの下の「Diagnose Error」を押すと、原因と直し方を提案してくれます
# MAGIC - `ModuleNotFoundError` が出た: 最初の「ライブラリのインストール」のセルを実行したか確認し、もう一度上から順に実行します
# MAGIC - 回答が空になる、途中で切れる: 推論モデルが考えるだけで回答の長さの上限（`max_tokens`）に達した可能性があります。そのセルの `max_tokens` の数字を大きくして実行し直します
# MAGIC - しばらく待っても終わらない: モデルが混んでいると時間がかかることがあります。数分待つか、「モデルの選択」のセルで別のモデルに変えて実行し直します
# MAGIC
# MAGIC ## 使うモデル
# MAGIC Databricks の **Foundation Model API**（Databricks が用意している LLM を、API で呼び出せるサービス）から、Free Edition で使えるオープンモデル（中身が公開されているモデル）を、実行のたびにランダムに1つ選びます。隣の人と違うモデルが選ばれたら、回答を見比べてみてください。
# MAGIC
# MAGIC 表の「エンドポイント名」は、API でモデルを指定するときに使う名前です。
# MAGIC
# MAGIC | エンドポイント名 | 開発元 | 種類 |
# MAGIC |---|---|---|
# MAGIC | `databricks-gpt-oss-120b` | OpenAI | 推論モデル（MoE） |
# MAGIC | `databricks-gpt-oss-20b` | OpenAI | 推論モデル（MoE） |
# MAGIC | `databricks-qwen3-next-80b-a3b-instruct` | Alibaba | 通常モデル（MoE） |
# MAGIC | `databricks-llama-4-maverick` | Meta | 通常モデル（MoE） |
# MAGIC | `databricks-gemma-3-12b` | Google | 通常モデル |
# MAGIC
# MAGIC - **推論モデル**: 回答する前に、頭の中で順を追って考える過程を挟むモデルです。難しい問題に強い一方で、回答までに時間がかかります
# MAGIC - **MoE（Mixture of Experts）**: モデルの中に「専門家」の役割を持つ部分がたくさんあり、質問ごとにその一部だけを使う作りです。大きなモデルでも速く動かせます
# MAGIC - エンドポイント名の `120b` や `20b` は、モデルの大きさ（パラメータ数。120b は 1,200億）を表しています
# MAGIC
# MAGIC ※ Free Edition には `databricks-qwen35-122b-a10b`（推論モデル）もありますが、考える量を抑えられず、短い質問でも回答までに時間がかかるため、今回の候補からは外しています。

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備 1: 必要なライブラリをインストールする
# MAGIC
# MAGIC **ライブラリ**とは、よく使う機能をまとめて、ほかの人も使えるように配布しているプログラムの部品です。ここでは次の2つを入れます。
# MAGIC - `databricks-openai`: Databricks の LLM を、OpenAI 社が決めた書き方で呼び出すためのライブラリです。この書き方は多くの LLM サービスで共通して使われているので、一度覚えるとほかのサービスでもほぼ同じように書けます
# MAGIC - `mlflow-skinny`: LLM とのやり取りを記録して、あとから見返せるようにするライブラリです
# MAGIC
# MAGIC `%pip install` でインストールし、`%restart_python` で Python を再起動して、入れたライブラリを使える状態にします。実行には1〜2分かかります。赤い文字で警告が出ることがありますが、最後まで進めば問題ありません。

# COMMAND ----------

# DBTITLE 1,ライブラリのインストール
# MAGIC %pip install --upgrade databricks-openai mlflow-skinny
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## 準備 2: 使うモデルを選び、回答を取り出す関数を用意する
# MAGIC
# MAGIC 次の2つのセルで、これから使う道具をそろえます。
# MAGIC - **モデルの選択**: 表のモデルからランダムに1つ選び、`MODEL_NAME` という名前で覚えておきます。`MODEL_NAME = ...` のように、`=` で名前を付けて値を覚えておいたものを **変数** と呼びます。選ばれたモデル名が表示されます
# MAGIC - **回答テキストを取り出す関数**: LLM から返ってくるデータには、回答の文章のほかに、使ったトークン数などの情報も入っています。その中から回答の文章だけを取り出す `get_text` という関数を作ります。**関数**とは、決まった処理をひとまとめにして名前を付けたもので、名前を書くだけで何度でも同じ処理を使えます。推論モデルの一部は「考えた内容」と「回答」を分けて返すので、どちらの形でも回答だけを取り出せるようにしています
# MAGIC
# MAGIC 関数は、次の形で作ります。`def` の行の下にある、行の頭を字下げした部分が、関数の中身です。`return` の後ろに書いた値が、関数の結果として返ってきます。
# MAGIC ```python
# MAGIC def 関数の名前(引数):
# MAGIC     処理
# MAGIC     return 結果
# MAGIC ```
# MAGIC **引数**は、関数に渡す値です。たとえば `get_text(response)` と書くと、`response` を渡して `get_text` の処理を動かし、回答の文章を受け取れます。`get_text` の中身のコードは、読み飛ばしてかまいません。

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
# 特定のモデルを使いたい場合は、次の行の先頭の「# 」を消して、モデル名を書き換えてください
# MODEL_NAME = "databricks-gpt-oss-20b"

print(MODEL_NAME + " が選択されました。")

# COMMAND ----------

# DBTITLE 1,回答テキストを取り出す関数
def get_text(response):
    """LLM から返ってきたデータ（response）から、回答の文章だけを取り出す。

    多くのモデルは回答を1つの文字列で返すが、推論モデルの一部（Qwen3.5 など）は
    「考えた内容（reasoning）」と「回答（text）」を分けたリストで返す。
    どちらの形で返ってきても、回答の文章だけを取り出せるようにしておく。
    """
    content = response.choices[0].message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")
    return content or ""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: LLM に質問してみる
# MAGIC
# MAGIC **この Step でやること**: LLM に質問を1つ送り、返ってきた回答を表示します。
# MAGIC
# MAGIC **なぜやるか**: これから先の Step は、すべてこの「質問を送って、回答を受け取る」形を少しずつ変えたものです。まずは基本の形を見ておきます。
# MAGIC
# MAGIC **見るところ**: 「【LLMの回答】」の下に、回答の文章が表示されます。

# COMMAND ----------

# DBTITLE 1,OpenAI 互換クライアントで質問する
from databricks_openai import DatabricksOpenAI

# LLM を呼び出すための窓口（クライアント）を用意する。
# ノートブックの中では、ログイン情報が自動で使われるので、パスワードなどを書く必要はない
openai_client = DatabricksOpenAI()

# LLM に質問を送り、回答を受け取る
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
    reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
)

# 質問と回答を表示する（"=" * 60 は「=」を60個並べた区切り線）
print("=" * 60)
print("【質問】")
print("機械学習とは何ですか？3文で簡潔に説明してください。")
print("\n【LLMの回答】")
print(get_text(response))
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 ポイント: 質問を送るときに指定しているもの
# MAGIC `openai_client.chat.completions.create(...)` が、LLM に質問を送る命令です。カッコの中に、`model=MODEL_NAME` のように `名前=値` の形で、送る内容を並べています。このように名前を付けて渡す引数を **キーワード引数** と呼びます。
# MAGIC - `model`: 使うモデルのエンドポイント名です
# MAGIC - `messages`: LLM に送るメッセージの一覧です。`[ ]` で囲んだものは **リスト** といい、複数の値を順番に並べて入れておけます。`{ }` で囲んだものは **辞書** といい、`"role": "user"` のように「項目名: 値」の組を入れておけます。ここでは、1つのメッセージを1つの辞書で書き、それをリストに入れています。辞書の `role` は誰の発言か、`content` はその内容です。`user` は利用者、つまりあなたの発言という意味です
# MAGIC - `max_tokens`: 回答の長さの上限です。**トークン**は、LLM が文章を扱うときの最小単位で、日本語ではモデルによって違いますが、おおよそ1〜2文字が1トークンになります。推論モデルでは、考えている途中の文章もこの上限に含まれるので、余裕をもって大きめに指定します
# MAGIC - `temperature`: 回答のばらつき具合です。0 に近いほど毎回同じような回答になり、大きいほど毎回違う回答になります（Step 3 で試します）
# MAGIC - `reasoning_effort`: 推論モデルがどのくらい考えるかです（Step 5 で試します）

# COMMAND ----------

# MAGIC %md
# MAGIC ### やり取りを記録する（MLflow トレース）
# MAGIC
# MAGIC **やること**: MLflow というツールで、LLM とのやり取りを自動で記録する設定をします。そのあと、Step 1 と同じ質問をもう一度送ります。
# MAGIC
# MAGIC **なぜやるか**: 画面に表示したのは回答の文章だけですが、実際には、送ったメッセージ、かかった時間、使ったトークン数なども一緒にやり取りされています。記録しておくと、あとからそれを確かめられます。この設定は一度すれば、この先の Step でも記録が自動で残ります。
# MAGIC
# MAGIC **見るところ**: セルの結果の下に出る「トレース」の欄を開き、送ったメッセージ、返ってきた回答、かかった時間、使ったトークン数が記録されていること。

# COMMAND ----------

# DBTITLE 1,MLflow トレースの有効化
import mlflow

# MLflow は、AI の開発で実験や結果を記録するためのツール。
# 次の1行で、LLM の呼び出しを自動で記録する（記録したものを「トレース」と呼ぶ）
mlflow.openai.autolog()

# Step 1 と同じ質問を、もう一度送る（今度は記録が残る）。
# messages は、Step 1 のように複数の行に分けても、このように1行で書いても同じ意味になる
response = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[{"role": "user", "content": "機械学習とは何ですか？3文で簡潔に説明してください。"}],
    max_tokens=1000,
    temperature=0.7,
    reasoning_effort="low",
)
print(get_text(response))
print("\n↓ このセルの結果の下にある「トレース」を開いてみてください")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: システムプロンプトで、LLM の役割と口調を変える
# MAGIC
# MAGIC **システムプロンプト**とは、質問とは別に、「どんな立場で、どんな話し方で答えるか」を LLM に前もって伝える指示です。`messages` の中に、`role` を `system` にしたメッセージとして書きます。
# MAGIC
# MAGIC **この Step でやること**: 同じ質問「過学習について説明してください」を、次の4通りで送ります。
# MAGIC 1. システムプロンプトなし
# MAGIC 2. 大阪出身の専門家として、関西弁で答える
# MAGIC 3. やさしい先生として、たとえ話で答える
# MAGIC 4. 小説の登場人物（成瀬あかり）の口調で答える
# MAGIC
# MAGIC **見るところ**: 4つの回答で、口調、使う言葉、説明の詳しさがどう変わるかを見比べます。
# MAGIC
# MAGIC （**過学習**とは、AI が練習用のデータに合わせすぎて、新しいデータではかえって当たらなくなることです。回答の中身を読むときの参考にしてください）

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
    reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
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
    reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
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
    reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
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
    reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
)

print("【システムプロンプト: 成瀬モード】")
print(get_text(response_naruse))
print("\n" + "=" * 60 + "\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 観察ポイント
# MAGIC 同じ質問でも、システムプロンプトによって次の点が変わります。
# MAGIC - 話し方（です・ます調、関西弁、登場人物の口調）
# MAGIC - 使う言葉（専門用語を使うか、たとえ話を使うか）
# MAGIC - 説明の詳しさ
# MAGIC
# MAGIC LLM を使ったアプリの多くは、利用者からは見えないところでシステムプロンプトを書いて、AI の振る舞いを決めています。4つめの例のように、口調の特徴やセリフの例を具体的に書くほど、その通りに話しやすくなります。

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Temperature で、回答のばらつきを変える
# MAGIC
# MAGIC LLM は、次に来る言葉を、確率に従って1つずつ選びながら文章を作っています。**Temperature** は、その選び方のばらつきを決める数値です。
# MAGIC - 小さい（0 に近い）: いちばん確率の高い言葉が選ばれやすくなり、毎回ほぼ同じ回答になります
# MAGIC - 大きい: 確率の低い言葉も選ばれやすくなり、毎回違う、意外な回答になります
# MAGIC
# MAGIC **この Step でやること**: 「『機械学習』を一言で表現してください」という同じ質問を、Temperature 0.0 と 1.5 で3回ずつ送ります。
# MAGIC
# MAGIC **見るところ**: 0.0 の3回は回答がそろっているか、1.5 の3回はばらばらになるか。モデルによっては、0.0 でも少し違う回答になることがあります。
# MAGIC
# MAGIC **コードの読み方**: 同じ質問を3回送るために、`for` という書き方を使います。
# MAGIC ```python
# MAGIC for i in range(3):
# MAGIC     （字下げした行）
# MAGIC ```
# MAGIC `range(3)` は 0, 1, 2 の3つの数を順に作ります。`for` は、その数を1つずつ `i` に入れながら、字下げした行を3回くり返します。
# MAGIC
# MAGIC また、`f"試行 {i+1}: ..."` のように、文字の前に `f` を付けると、`{ }` の中に書いた変数や計算の結果を、文字の中に埋め込めます（**f-string** と呼びます）。`i` は 0 から始まるので、`i+1` として「試行 1」から表示しています。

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
        temperature=0.0,  # 0.0 = ばらつきが最も小さい
        reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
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
        temperature=1.5,  # 1.5 = ばらつきが大きい
        reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
    )
    print(f"試行 {i+1}: {get_text(response)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 💡 Temperature の使い分けの目安
# MAGIC - **0.0〜0.3**: 事実を答える、分類する、プログラムのコードを書くなど、回答がぶれてほしくない作業
# MAGIC - **0.7〜1.0**: ふつうの会話、要約、説明
# MAGIC - **1.0 以上**: アイデア出しや物語づくりなど、意外性がほしい作業

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: 会話の流れを伝えて、続けて質問する（マルチターン会話）
# MAGIC
# MAGIC **マルチターン会話**とは、何往復も続けてやり取りする会話のことです。
# MAGIC
# MAGIC **この Step でやること**:
# MAGIC 1. 前の話を指す「それでは、欠点は何ですか？」という質問を、いきなり送ってみます（4-1）
# MAGIC 2. 1回目の質問と回答を **会話の履歴** としてためておき、そのあとで「それ」を使って質問します（4-2）
# MAGIC 3. 履歴をためながら質問する手順を `chat` という関数にまとめ、3回続けて質問します（4-3）
# MAGIC
# MAGIC **なぜやるか**: LLM 自体は、前のやり取りを覚えていません。どうすれば話の流れを踏まえて答えてもらえるのかを、順に確かめます。
# MAGIC
# MAGIC **見るところ**: 4-1 では「それ」が何を指すのか分からず、聞き返したり、見当違いの答えになったりすること。4-2・4-3 では「それ」「その欠点」が前の話を指していると分かったうえで答えていること。
# MAGIC
# MAGIC （**決定木**とは、「はい／いいえ」で答えられる質問を枝分かれさせていき、答えを出す機械学習の手法の1つです）

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4-1: 前の話を指す質問を、いきなり送る

# COMMAND ----------

# DBTITLE 1,4-1: 履歴なしで「それ」を使って質問する
# まだ何の話もしていないのに、「それ」を使って質問する
response = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {"role": "system", "content": "あなたはデータサイエンスの教師です。学生の質問に丁寧に答えてください。"},
        {"role": "user", "content": "それでは、欠点は何ですか？"},
    ],
    max_tokens=1000,
    temperature=0.7,
    reasoning_effort="low",
)
print("ユーザー: それでは、欠点は何ですか？")
print(f"アシスタント: {get_text(response)}")

# COMMAND ----------

# MAGIC %md
# MAGIC LLM は、前に何を話したかを知らないので、「何の欠点か」が分かりません。話の流れを踏まえて答えてもらうには、それまでの会話をすべて `messages` に入れて、毎回送り直します。
# MAGIC
# MAGIC ### 4-2: 会話の履歴をためて、続けて質問する
# MAGIC
# MAGIC 会話の履歴は、`messages` に渡すのと同じリストです。ここでは `conversation_history` という名前にします。リストの最後に値を1つ足すには、`conversation_history.append(足すもの)` と書きます。
# MAGIC
# MAGIC 1回の質問ごとに、次の3つを行います。
# MAGIC 1. 質問を、`user` の発言として履歴に足す
# MAGIC 2. 履歴をまるごと LLM に送る
# MAGIC 3. 返ってきた回答を、`assistant`（AI 側）の発言として履歴に足す

# COMMAND ----------

# DBTITLE 1,4-2: 1回目の質問（履歴をためる）
# 会話の履歴を入れておくリスト。最初はシステムプロンプトだけ
conversation_history = [
    {"role": "system", "content": "あなたはデータサイエンスの教師です。学生の質問に丁寧に答えてください。"}
]

# 1. 質問を履歴に足す
conversation_history.append({"role": "user", "content": "決定木アルゴリズムの利点を教えてください"})

# 2. 履歴をまるごと送る
response = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=conversation_history,
    max_tokens=1000,
    temperature=0.7,
    reasoning_effort="low",
)
answer = get_text(response)

# 3. 回答を履歴に足す
conversation_history.append({"role": "assistant", "content": answer})

print("ユーザー: 決定木アルゴリズムの利点を教えてください")
print(f"アシスタント: {answer}")

# COMMAND ----------

# DBTITLE 1,4-2: 2回目の質問（「それ」を使う）
# 1〜3 を、もう一度行う。履歴には、1回目の質問と回答が入っている
conversation_history.append({"role": "user", "content": "それでは、欠点は何ですか？"})

response = openai_client.chat.completions.create(
    model=MODEL_NAME,
    messages=conversation_history,
    max_tokens=1000,
    temperature=0.7,
    reasoning_effort="low",
)
answer = get_text(response)

conversation_history.append({"role": "assistant", "content": answer})

print("ユーザー: それでは、欠点は何ですか？")
print(f"アシスタント: {answer}")

# いま履歴に入っている発言を、順番に表示する。
# message["role"] は、辞書 message から「role」の値を取り出す書き方
print("\n【いまの履歴に入っている発言の順番】")
for message in conversation_history:
    print(message["role"])

# COMMAND ----------

# MAGIC %md
# MAGIC 履歴が `system → user → assistant → user → assistant` の順に伸びていきます。2回目に送ったのは、2回目の質問だけではなく、この履歴のすべてです。
# MAGIC
# MAGIC ### 4-3: 同じ手順を関数にまとめる
# MAGIC
# MAGIC 4-2 では、「質問を履歴に足す → 履歴を送る → 回答を履歴に足す」を、2回とも同じように書きました。何度も使う手順は、関数にまとめると、`chat("質問")` の1行で呼べるようになります。
# MAGIC
# MAGIC 次のセルでは、履歴を最初から作り直し、`chat` を使って3回続けて質問します。

# COMMAND ----------

# DBTITLE 1,4-3: 会話履歴を保持した対話
# 会話履歴を、最初から作り直す
conversation_history = [
    {
        "role": "system",
        "content": "あなたはデータサイエンスの教師です。学生の質問に丁寧に答えてください。"
    }
]

def chat(user_message):
    """これまでの会話（履歴）に質問を追加して LLM に送り、回答も履歴に追加して返す関数（4-2 の 1〜3 と同じ手順）"""
    # 1. 利用者の質問を履歴に追加する
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    # 2. これまでの履歴をすべて LLM に送る
    response = openai_client.chat.completions.create(
        model=MODEL_NAME,
        messages=conversation_history,
        max_tokens=1000,
        temperature=0.7,
        reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
    )

    # 3. LLM の回答を、assistant（AI 側）の発言として履歴に追加する
    assistant_message = get_text(response)
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    return assistant_message

# 3回続けて質問する
print("=" * 60)
print("【ターン1】")
user_msg_1 = "決定木アルゴリズムの利点を教えてください"
print(f"ユーザー: {user_msg_1}")
assistant_msg_1 = chat(user_msg_1)
print(f"アシスタント: {assistant_msg_1}")

print("\n" + "=" * 60)
print("【ターン2】")
user_msg_2 = "それでは、欠点は何ですか？"  # 「それ」は1回目の話題（決定木）を指している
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
# MAGIC ### 💡 観察ポイント
# MAGIC - 4-1 のように履歴を送らないと、「それ」が何を指すのか LLM には分かりません
# MAGIC - 2回目の「それ」を「決定木」のことだと受け取って、欠点を答えています
# MAGIC - 3回目の「その欠点」も、2回目の回答の内容を受けて答えています
# MAGIC - これは LLM が覚えているからではなく、毎回これまでの会話を全部送っているからです。そのため、会話が長くなるほど送る量が増え、時間と料金も増えていきます

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: 推論モデルの「考える量」を変える
# MAGIC
# MAGIC **推論モデル**は、回答を出す前に、頭の中で順を追って考える過程を挟みます。このように考える過程を書き出しながら答えを導くやり方を、Chain of Thought（思考の連鎖）と呼びます。`reasoning_effort` で、考える量を `low`（少なめ）や `high`（多め）に指定できます。考える量を増やすと難しい問題に強くなりますが、時間がかかり、使うトークンも増えます。
# MAGIC
# MAGIC **この Step でやること**: 同じ算数の問題を、`low` と `high` で解かせて比べます。最初に選ばれたモデルに関係なく、ここでは推論モデルの `databricks-gpt-oss-20b` を使います。
# MAGIC
# MAGIC **見るところ**: かかった秒数、出力トークン数、「思考の冒頭」に表示される考えている途中の文章、そして回答が正しいか（正解は 53）。考えている途中の文章は、英語になることがあります。
# MAGIC
# MAGIC **コードの読み方**:
# MAGIC - `for effort in ["low", "high"]:` は、リストの中身を1つずつ `effort` に入れて、2回くり返します（Step 3 の `for` と同じ形です）
# MAGIC - `time.time()` は、いまの時刻を秒で表した数です。送る前と後の差を取って、かかった秒数を測っています
# MAGIC - `{elapsed:.1f}` は、数を小数点以下1けたで表示する書き方です。`thinking[:200]` は、文字の先頭から200文字だけを取り出します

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
# MAGIC - `high` のほうが考える文章が長くなり、出力トークン数と時間が増えます
# MAGIC - 考えている途中の文章も、料金の計算に含まれます。簡単な質問なら、`low` や推論モデルでないモデルで十分なことが多いです
# MAGIC - 推論モデルを使うときは、考える分も含めて `max_tokens` を大きめにします（このセルでは 4000 にしています）

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: 使ったトークンの数を確かめる
# MAGIC
# MAGIC LLM の API の多くは、送ったトークンの数（入力）と、返ってきたトークンの数（出力）に応じて料金がかかります。実際のサービスで LLM を使うときは、トークン数を確認して料金を見積もります。
# MAGIC
# MAGIC **この Step でやること**: 質問を1つ送り、入力・出力・合計のトークン数を表示します。
# MAGIC
# MAGIC **見るところ**: 入力トークン数（システムプロンプトと質問の長さ）と、出力トークン数（回答の長さ）。推論モデルが選ばれている場合は、出力トークン数に考えた分も含まれるので、回答の長さのわりに大きな数字になります。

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
    reasoning_effort="low"  # 推論モデルが考える量（low = 少なめ）。推論モデルでないモデルでは無視される
)

# usage に、使ったトークンの数が入っている
usage = response_with_usage.usage
print("【トークン使用量】")
print(f"入力トークン数: {usage.prompt_tokens}")
print(f"出力トークン数: {usage.completion_tokens}")
print(f"合計トークン数: {usage.total_tokens}")
print("\n【生成された回答】")
print(get_text(response_with_usage))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Exercise 1 のまとめ
# MAGIC
# MAGIC 1. **LLM を API で呼び出す**: `DatabricksOpenAI` で窓口を用意し、`model`（モデル名）と `messages`（メッセージの一覧）を渡すと、回答が返ってきます
# MAGIC 2. **システムプロンプト**: 口調や役割を、前もって LLM に指示できます
# MAGIC 3. **Temperature**: 回答のばらつきを調整できます。回答がぶれてほしくない作業では小さくします
# MAGIC 4. **マルチターン会話**: LLM は会話を覚えていないので、これまでの履歴を毎回送り直します
# MAGIC 5. **推論モデル**: `reasoning_effort` で考える量を調整できます。考えるほど時間とトークンが増えます
# MAGIC 6. **トークン数**: 料金や速さに直結するので、確認する習慣をつけておくと役に立ちます

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📝 時間があれば試してみよう
# MAGIC
# MAGIC 1. **システムプロンプトを変える**: Step 2 のセルで、`"role": "system"` の `content` を「あなたは詩人です」「あなたは小学校の先生です」などに書き換えて実行します
# MAGIC 2. **`max_tokens` を変える**: 50、300、1000 と変えて、回答の長さを比べます。推論モデルの場合、小さすぎると回答が途中で切れたり、空になったりします
# MAGIC 3. **別のモデルを試す**: 「モデルの選択」のセルで、`# MODEL_NAME = ...` の行の先頭の `# ` を消し、上の表の別のモデル名に書き換えます。そのあと、そのセルから下を順に実行し直します
# MAGIC 4. **身近な作業に使ってみる**: メールの下書き、レポートの要約、プログラムのエラーメッセージの意味を聞く、など

# COMMAND ----------


