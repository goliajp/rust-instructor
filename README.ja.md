# instructors

[![crates.io](https://img.shields.io/crates/v/instructors?style=flat-square&logo=rust)](https://crates.io/crates/instructors)
[![docs.rs](https://img.shields.io/docsrs/instructors?style=flat-square&logo=docs.rs)](https://docs.rs/instructors)
[![CI](https://img.shields.io/github/actions/workflow/status/goliajp/rust-instructor/ci.yml?branch=develop&style=flat-square&logo=github&label=ci)](https://github.com/goliajp/rust-instructor/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/instructors?style=flat-square)](#ライセンス)

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

> **1.x からのアップグレード**：型の `JsonSchema` を `Schema` に替え、`Error` の `match` に `_ =>` の腕を足し、`usage.total_tokens` をメソッド呼び出し `usage.total_tokens()` にしてください。このほか、スキーマのフィールドは宣言順に並ぶようになり、HTTP の再試行はデフォルトで有効になり、再質問ではモデルに前回の回答を見せるようになりました。変更点の一覧と書き換え前後のコードは [CHANGELOG](CHANGELOG.md#upgrading-from-1x) にあります。

LLM から型付きの構造化出力を受け取る Rust のライブラリです。型に `Deserialize` と `Schema` を付けて `extract` を呼ぶと、その型の値が返ります。型の JSON スキーマを各プロバイダーが強制できる形で送り、壊れた JSON は修復し、パースや独自の検証に失敗したときはモデルの回答とエラーを送り返してもう一度尋ねます。設計は Python の [instructor](https://github.com/567-labs/instructor) にならっています。

このクレート自身はサードパーティーのランタイム依存を持ちません。スキーマの derive、JSON パーサー、修復、ストリーミング用のパーサーはクレートの中で実装していて、利用者の型が関わるのは serde だけです。HTTP クライアントはトレイトで、デフォルトの実装は rustls を使う reqwest です。`default-features = false` にすると、リクエストの組み立てとレスポンスの解析だけを行い、I/O もしなければ非同期ランタイムも要りません。`wasm32-unknown-unknown` 向けにもビルドできます。

OpenAI のレスポンスボディを 1.2 KB の `Invoice` にパースする時間は 3.0 µs で、`serde_json` では 4.1 µs です。ループバック HTTP での `extract` の呼び出し 1 回は約 51 µs で、同じプロセスで `reqwest` の POST とパースだけを行う場合と同じです。rstructor 0.6.0 は 76 µs、rig-core 0.47.1 は 80 µs でした。測定条件と全データは[性能](#性能)にあります。

## クイックスタート

```toml
[dependencies]
instructors = "2"
```

```rust
use instructors::prelude::*;

#[derive(Debug, Deserialize, Schema)]
struct Contact {
    /// Full name as written in the text.
    name: String,
    email: Option<String>,
}

let client = Client::openai("sk-...");
let contact: Contact = client
    .extract("Contact John Doe at john@example.com")
    .await?
    .value;
```

ドキュメントコメントはスキーマの `description` になります。フィールドは宣言順のまま送られます。OpenAI はスキーマに並んだ順にフィールドを生成するので、`answer` より前に置いた `reasoning` が先に書かれます。

## スキーマ

`#[derive(Schema)]` は型に付いた serde の属性を読むので、スキーマは `Deserialize` が実際に受け付ける JSON を表します。対応している属性は `rename`、`rename_all`、`default`、`skip`、`flatten`、`tag`、`content`、`untagged`、`transparent`、`deny_unknown_fields` です。derive から見えない形で JSON を変える属性（`deserialize_with`、`with`、`try_from`、`from`）はコンパイルエラーにします。`#[schema(like = SomeType)]` で JSON の形を指定すれば使えます。

```rust
#[derive(Deserialize, Schema)]
#[serde(rename_all = "camelCase")]
struct Event {
    #[schema(description = "ISO 8601", format = "date-time")]
    starts_at: String,
    #[schema(min = 1, max = 5)]
    priority: u8,
    #[serde(default)]
    tags: Vec<String>,
}
```

derive は `syn` 3 の上に作っていて、有効にしている feature は `serde_derive` とまったく同じです。そのため、すでに `Deserialize` を derive しているプロジェクトで、このために追加でコンパイルされるクレートはありません。`schemars::JsonSchema` しか実装していない型は、`schemars` feature を有効にして `client.extract_schemars::<T>(..)` で使えます。

## 対応プロバイダー

| コンストラクター | プロトコル | デフォルトのスキーマの送り方 |
|---|---|---|
| `Client::openai(key)` | OpenAI Chat Completions | `response_format` で strict な `json_schema` |
| `Client::openai(key).with_api(OpenAiApi::Responses)` | OpenAI Responses | `text.format` で strict な `json_schema` |
| `Client::openai_compatible(key, url)` | Chat Completions | strict な `json_schema`。DeepSeek、Qwen、GLM のホストでは JSON モード |
| `Client::deepseek(key)` | DeepSeek Chat Completions | JSON モード（`response_format: json_object`）|
| `Client::qwen(key)` | Qwen（Model Studio の OpenAI 互換モード、シンガポール）| JSON モード |
| `Client::anthropic(key)` | Anthropic Messages | `output_config.format`（構造化出力）|
| `Client::anthropic_compatible(key, url)` | 同上 | ツール 1 つを `tool_choice` で強制 |
| `Client::gemini(key)`、`gemini_compatible(key, url)` | Gemini `generateContent` | `generationConfig.responseFormat.text` に JSON Schema |

スキーマの送り方は `with_output_mode` で変えられます。

| `OutputMode` | 送るもの |
|---|---|
| `Schema` | プロバイダー固有の構造化出力（上の表）|
| `Tool` | スキーマを入力とするツール。モデルが許す場合は呼び出しを強制。Gemini と Responses API では使えない |
| `JsonObject` | JSON モード（`response_format: json_object`）とシステムプロンプト内のスキーマ。JSON モードのない Anthropic では `Prompt` と同じ |
| `Prompt` | フォーマット指定なし。スキーマをシステムプロンプトに書き、回答のテキストから JSON を取り出す |

`openai_compatible` はベース URL のホスト名を見ます。`api.openai.com` には `max_completion_tokens` を送り、DeepSeek（`deepseek.com`）、Qwen（`aliyuncs.com`）、Kimi（`moonshot.cn`、`moonshot.ai`、`kimi.ai`、`kimi.com`）、GLM（`bigmodel.cn`、`z.ai`）にはそれぞれの[思考パラメーター](#思考の深さ)を送ります。DeepSeek、Qwen、GLM のデフォルトは `JsonObject` です。これらのドキュメントには JSON モードの説明があり、strict なスキーマの説明はないためです。それ以外のホストは一般的な OpenAI 互換サーバーとして扱い、`Schema` を使います。

自分自身を含む型（木構造や連結リスト）は `$defs` と `$ref` を使って送ります。Anthropic の構造化出力は再帰を表現できないので、そうした型では Anthropic へのリクエストにツールを使います。Gemini は再帰参照を数段までしか展開せず、構造化出力のガイドでは、再帰を必須のプロパティや `minItems` が 0 より大きい配列に通さないよう求めています。そこで Gemini に送るスキーマでは、再帰型の配列やマップを持つ必須フィールド（`children: Vec<Node>` など）を任意にし、回答にそのフィールドがなければ空の配列やマップとして読みます。型そのものが再帰型である必須フィールド（`Option` でない `Box<Node>`）はそのまま送るので、Gemini では拒否されたり、途中で打ち切られたりすることがあります。

OpenAI の strict なスキーマと Anthropic の構造化出力は JSON Schema の一部しか受け付けません。そこで一部の型は別の形で送り、回答はその形のまま直接型に読み込みます。マップ（`HashMap`、`BTreeMap`）は `{"key": .., "value": ..}` オブジェクトの配列に、タプルは `"0"`、`"1"`、… をキーとするオブジェクトにします。JSON がオブジェクトでない型（enum、`Vec`、数値など）は `{"value": ..}` で包みます。プロバイダーが受け付けない制約（どちらでも `uniqueItems`、OpenAI では `minLength` と `maxLength`、Anthropic では値の範囲と `maxItems`）はスキーマから外し、回答を受け取ってから確認します。制約に反する回答は、ほかの不正な回答と同じように聞き直します。`on_item`、`on_snapshot` と最終的な値は常に元の型の形です。`on_partial` には包みを外したルートを渡しますが、その中のマップとタプルは送ったときの形のままです。

任意の値を持つ型（スキーマが `true` になるフィールド。`Shape::Any` を返す手書きの `Schema` や、`schemars` feature 経由の `serde_json::Value` など）には strict なスキーマがありません。その場合、OpenAI には普通のスキーマを `strict: false` で送り、Anthropic にはツールを使い、回答はこのクレートがスキーマに照らして確認します。Gemini には、そのフィールドを空のスキーマオブジェクトとして送ります。ツールの `input_schema` と OpenAI の普通のスキーマもオブジェクトでなければならないので、オブジェクトでないルートはそこでも `{"value": ..}` で包みます。Gemini は `minLength`、`maxLength`、`uniqueItems` を無視するので、これらをスキーマから外し、回答を同じように確認します。

構造化出力のない Anthropic のモデル（Claude 3、Claude Opus 4 と 4.1、Claude Sonnet 4）にはツールを使います。それ以外のモデルには、このクレートより新しいものも含めて `output_config.format` を送ります。Claude Opus 5.5、Sonnet 5.5、Fable 5.1 と 5.2、Mythos 5.1 と 5.2 はツールの強制を拒否します。これらのモデルと、思考がオンのときは、`tool_choice: auto` でツールを提示し、システムプロンプトで呼び出しを頼みます。DeepSeek と Qwen は思考モードでツールの強制を拒否し、現行モデルはデフォルトで思考モードなので、reasoning が `Off` でない限り `Tool` モードでも同じようにします。Qwen の OpenAI 互換モードは PDF を受け付けないので、`Part::document` を渡すと送信前に `Error::Unsupported` を返します。

モデルを指定しなかったときのデフォルト：

| プロバイダー | デフォルト |
|---|---|
| OpenAI と OpenAI 互換 | `gpt-5.6-terra` |
| DeepSeek（`deepseek.com` のホスト）| `deepseek-flash` |
| Qwen（`aliyuncs.com` のホスト）| `qwen3.7-plus` |
| Anthropic | `claude-sonnet-5` |
| Gemini | `gemini-3.6-flash` |

モデルはおよそ半年ごとに世代が替わり、廃止された ID は使えなくなるので、デフォルトはマイナーリリースで更新します。アップグレードしても同じモデルを使い続けたい場合は `.with_model("...")` を設定してください。

## 思考の深さ

モデルにどれだけ考えさせるかは 1 つの設定で指定します。クライアント全体にも、リクエストごとにも設定できます。

```rust
use instructors::{Effort, Reasoning};

let client = Client::gemini("AIza...").with_reasoning(Reasoning::Effort(Effort::Low));

let r = client
    .extract::<Invoice>(text)
    .reasoning(Reasoning::Budget(2048))
    .await?;
```

設定しなければ何も送りません。各プロバイダーには次のパラメーターを送ります。

| プロバイダー | `Effort(e)` | `Budget(n)` | `Off` |
|---|---|---|---|
| OpenAI、汎用の OpenAI 互換 | `reasoning_effort: e` | 送信せずにエラーを返す | `reasoning_effort: "none"` |
| Anthropic | `thinking: {type: "adaptive"}` と `output_config.effort: e` | `thinking: {type: "enabled", budget_tokens: n}` | `thinking: {type: "disabled"}` |
| Gemini | `thinkingConfig.thinkingLevel` | `thinkingConfig.thinkingBudget: n` | `thinkingConfig.thinkingBudget: 0` |
| DeepSeek、Kimi、GLM | `thinking: {type: "enabled"}` と `reasoning_effort`（`low`、`high`、`max` の 3 段階）| 送信せずにエラーを返す | `thinking: {type: "disabled"}` |
| Qwen | `enable_thinking: true` | `enable_thinking: true`、`thinking_budget: n` | `enable_thinking: false` |

`Effort` は `Minimal`、`Low`、`Medium`、`High`、`XHigh`、`Max` の 6 段階です。Anthropic には `minimal` がないので `low` を、Gemini には `MAX` がないので `XHIGH` を送ります。DeepSeek、Kimi、GLM は 3 段階なので、`Minimal` と `Low` は `low`、`Medium` と `High` は `high`、`XHigh` と `Max` は `max` になります。

どのモデルがどの値を受け付けるかの一覧は持っていません。モデルが受け付けない値を送ると、プロバイダーのエラーメッセージがそのまま `Error::Api` で返ります。2026 年 11 月時点の各社ドキュメントによると、たとえば Claude Opus 5.5 は `thinking: disabled` と `budget_tokens` を、Claude Sonnet 5.5 は `thinking: disabled` を拒否し、Gemini 4 系は思考をオフにできません。

Anthropic では強制ツール呼び出しと思考を同時に使えません。そのため `Effort` か `Budget` を設定したときは、ツールを使う経路（`anthropic_compatible` のデフォルトである `OutputMode::Tool` や再帰型）で `tool_choice: auto` を送ります。`Off` のときは、モデルが許せばツールを強制します。

思考に使われたトークンは出力として課金されます。3 つのプロトコルとも、`usage.output_tokens` と費用の見積もりに含めています。

## ストリーミング

`on_partial` には、ストリームの差分を受け取るたびに、その時点までにパースできた JSON が渡されます。

```rust
let article: Article = client
    .extract("...")
    .on_partial(|v| {
        if let Some(title) = v.get("title").and_then(|t| t.as_str()) {
            println!("title so far: {title}");
        }
    })
    .await?
    .value;
```

渡される値は、インクリメンタルパーサーの中身を借用で見せるビューです。パーサーは各バイトを一度しか読まないので、ストリーム全体の処理量は長さに比例します。閉じていない文字列には受信済みの文字が入っていて、値が閉じたかどうかは `is_complete()` でわかります。`v.parse::<Snapshot>()` はその時点の値を自分の型（たいていはフィールドがすべて `Option` の型）にデシリアライズし、`to_json()` は JSON テキストを返します。パーサー自体も [`instructors::partial::PartialParser`](https://docs.rs/instructors/latest/instructors/partial/) として公開しています。

型付きのビューがほしいときは、型に `#[schema(partial)]` を付けて `on_snapshot` を使います。derive は `ArticlePartial` も生成します。元の構造体と同じフィールドを持ち、すべてのフィールドが `Option` になった構造体で、フィールドの型にも `#[schema(partial)]` が付いていれば、そのフィールドにはその型の partial 構造体が入ります。差分を受け取るたびに、クロージャーにこれが渡されます。

```rust
#[derive(Deserialize, Schema)]
#[schema(partial)]
struct Article {
    title: String,
    tags: Vec<String>,
    author: Author, // Author has #[schema(partial)] too
}

let article: Article = client
    .extract("...")
    .on_snapshot(|a: ArticlePartial| {
        if let Some(title) = &a.title {
            println!("title so far: {title}");
        }
    })
    .await?
    .value;
```

文字列には受信済みの文字、配列には受信済みの要素、マップには受信済みのエントリが入ります。数値、`bool`、enum、タプル、集合は完成してから現れるので、`1234` を受信している途中でフィールドが `12` になることはありません。partial の形を持たない型のフィールドには `#[schema(whole)]` を付けると、完成した時点で現れます。生成する構造体の名前は `#[schema(partial = "Draft")]` で指定できます。ライフタイム引数を持つ型には `#[schema(partial)]` を付けられません。strict なプロバイダーでも、スナップショットの中のマップとタプルは送ったときの形ではなく元の型の形です。`extract_many` では、スナップショットはその時点までに受け取った要素のリストです。`PartialParser` の値に対しては `PartialValue::snapshot::<T>()` で同じビューが得られます。

`extract_many` では、`on_item` でリストの各要素を完成した時点で受け取れます。

```rust
let all: Vec<Entity> = client
    .extract_many("...")
    .on_item(|e: Entity| println!("found {}", e.name))
    .await?
    .value;
```

`on_delta` には生のテキスト差分が渡されます。どれか 1 つでも設定するとリクエストはストリーミングになりますが、最終結果はこれまでどおり回答全体からパースし、どのプロバイダーでもトークン数と費用が入ります。

## 対処できるエラー

| 状況 | 返るもの |
|---|---|
| HTTP の再試行を使い切っても 2xx 以外のステータスが返った、またはストリームの途中でエラーが届いた | `Error::Api { status, message, retry_after, .. }` |
| 接続に失敗した | `Error::Transport { source, .. }` |
| どの回答もパースできなかった、または検証に通らなかった | `Error::Parse { attempts, raw, .. }` または `Error::Validation { .. }` |
| モデルが回答を拒否した（OpenAI の `refusal`、Anthropic の `stop_reason: refusal`、Gemini の安全性による停止）| `Error::Refusal { text, .. }`。再試行しない |
| 回答が出力トークンの上限で途切れ、パースできなかった | `Error::Truncated { reason, raw, .. }`。再試行しない。`.accept_truncated()` を呼んだ場合は別 |
| プロバイダーに対応するパラメーターがない設定（OpenAI への `Reasoning::Budget` など）| `Error::Unsupported`。何も送らない |
| 抽出全体がタイムアウトを超えた | `Error::Timeout { after, .. }` |
| すべてのプロバイダーが失敗した | `Error::Fallback`。`chain()` は最後に試したプロバイダーから順に各エラーを返し、`source()` でもたどれるので anyhow や eyre がそのまま表示できる |

リクエストを 1 回でも送っていれば、エラーにはその抽出にかかった量が入っています（`err.usage()`）。

`.accept_truncated()` は、何もでっち上げずに済む範囲で、途切れた回答を値にします。閉じていない文字列とコンテナを閉じ、書きかけのキーや数値は捨てます。それでもデシリアライズできる必要があるので、足りないフィールドが `Option` か `#[serde(default)]` のときに成功します。`extract_many` では途切れる前に完成していた要素を返します。結果の `truncated` は `true` になります。

## 検証と再試行

```rust
let user: User = client
    .extract("...")
    .validate(|u: &User| {
        if u.age > 150 { Err("age must be <= 150".into()) } else { Ok(()) }
    })
    .await?
    .value;
```

型に `Validate` を実装して `.validated()` を呼ぶ方法もあります。パースや検証に失敗すると、次のリクエストではモデルの回答とエラーを会話に追加してもう一度尋ねます。回答を受け取る回数の上限は `max_attempts`（デフォルト 3）です。1 回分を使う前に、壊れた JSON（前後の markdown のコードブロックや説明文、末尾のカンマ、シングルクォート、引用符のないキー、コメント、Python の `True` / `None`）を修復します。

## リスト、バッチ、会話履歴、画像、文書

```rust
// a list: the schema root is {"items": [...]}, the result is Vec<Entity>
let entities: Vec<Entity> = client.extract_many("Tim Cook met Sundar Pichai").await?.value;

// many prompts, at most 5 requests in flight; results keep the input order
let results = client.extract_batch::<Review>(prompts).concurrency(5).await;

// conversation history before the prompt
let r = client
    .extract::<Summary>("summarize the above")
    .messages([Message::user("..."), Message::assistant("...")])
    .await?;

// images and PDFs, by URL or base64
let r = client
    .extract::<Invoice>("extract the invoice")
    .part(Part::document("application/pdf", pdf_base64))
    .await?;
```

## 再試行、フォールバック、タイムアウト

```rust
use std::time::Duration;

let client = Client::openai("sk-...")
    .with_fallback(Client::anthropic("sk-ant-..."))
    .with_retry(RetryPolicy::new().max_retries(5))
    .with_timeout(Duration::from_secs(120)); // the whole extraction
```

HTTP の再試行はデフォルトで有効です。408、409、429、500、502、503、504、529 と接続エラーで最大 3 回再試行し、待ち時間は 500 ms から倍々に増やして最大 30 s、ランダムな揺らぎを加えます。プロバイダーが `retry-after-ms` か `Retry-After` ヘッダーを返したときはその値だけ待ちます。`Retry-After` は秒数のほか HTTP の日付でもよく、日付はレスポンスの `Date` ヘッダーからの差で数えます。OpenAI と Anthropic が返す `x-should-retry: true` / `false` ヘッダーがあれば、ステータスより優先します。`RetryPolicy::none()` で無効にできます。フォールバックはメインのプロバイダーが失敗した後に試し、フォールバック側のクライアントのモデル、出力モード、トランスポートを使います。

## ランタイムなしで、または自前の HTTP クライアントで使う

`.await` は `Transport` を通してリクエストを送ります。デフォルトは tokio 上の reqwest で、ほかの HTTP クライアントは `with_transport` でつなげます。

```rust
impl Transport for MyHttp {
    fn send(&self, req: HttpRequest) -> BoxFuture<'_, Result<HttpResponse, TransportError>> { ... }
    fn sleep(&self, d: Duration) -> BoxFuture<'static, ()> { ... }
}
let client = Client::openai("sk-...").with_transport(MyHttp::new());
```

`torajs` feature には、より小さい実装が含まれています（実験的、Unix のみ）。`TorajsTransport` は tokio のソケット上で HTTP/1.1 を扱い、TLS 1.3 と 1.2 に対応し、システムの信頼済みルート証明書を使います。接続は維持して再利用し、ストリーミングのレスポンスは届いた分から渡します。`default-features = false, features = ["derive", "torajs"]` でビルドすると依存ツリーは 20 クレートで、`reqwest` を使う場合は 85 クレートです（x86_64 Linux）。プロキシ、HTTP/2、Windows には対応しておらず、TLS の実装も rustls より新しいため、デフォルトは reqwest のままです。

```rust
use instructors::transport::TorajsTransport;

let client = Client::openai("sk-...").with_transport(TorajsTransport::new());
```

非同期を使わない方法もあります。`exchange()` は 1 回の抽出を状態機械として返し、何を送り、どれだけ待つかを教えてくれます。

```rust
let mut ex = client.extract::<Contact>("...").exchange();
let result = loop {
    match ex.next() {
        Step::Send(req) => {
            let (status, headers, body) = my_http(&req)?; // req.url, req.headers, req.body
            ex.receive(status, &headers, &body);
        }
        Step::Wait(d) => std::thread::sleep(d),
        Step::Done(r) => break r,
    }
};
```

`default-features = false, features = ["derive"]` では I/O を行うコードは一切ビルドに入らず、`wasm32-unknown-unknown` 向けにもコンパイルできます。

## 設定

クライアントにデフォルトを設定し、リクエストごとに上書きできます。

```rust
let client = Client::openai("sk-...")
    .with_model("gpt-5.6-luna")
    .with_system("Extract data precisely.")
    .with_temperature(0.0)
    .with_max_tokens(4096)
    .with_max_attempts(4);

let r: Contact = client
    .extract("...")
    .model("gpt-5.6-terra")
    .context("extra context appended to the prompt")
    .on_request(|req| println!("{} {} bytes", req.url, req.body.len()))
    .on_response(|usage| println!("{} tokens", usage.total_tokens()))
    .await?
    .value;
```

| 設定 | OpenAI 系 | Anthropic | Gemini |
|---|---|---|---|
| 最大出力トークン数 | OpenAI には `max_completion_tokens`、Responses API には `max_output_tokens`、互換 API には `max_tokens`。設定しなければ送らない | `max_tokens`。未設定なら 16384 | `maxOutputTokens`。未設定なら 16384 |
| temperature | 設定したときだけ送る | 送らない。現行の Claude はデフォルト以外の値を拒否する | 設定したときだけ送る |

## 費用

```rust
let r = client.extract::<Contact>("...").await?;
println!("入力 {}、出力 {}、{:?} USD", r.usage.input_tokens, r.usage.output_tokens, r.usage.cost);
```

費用は [tiktoken](https://crates.io/crates/tiktoken) の価格表で計算します（`cost-tracking` feature、デフォルトで有効。語彙データはリンクしません）。リクエストごとに計算して再試行分を合算し、価格表にないモデルでは `None` になります。モデル ID は tiktoken が解決するので、プロバイダーごとの表記（ハイフン区切り、日付の接尾辞、Bedrock や Vertex の接頭辞）でも価格が出ます。

```toml
instructors = { version = "2", default-features = false, features = ["derive", "reqwest"] } # 費用計算なし
```

## 性能

2026 年 11 月 26 日に Apple M4 Pro の Mac mini（14 コア）で、ベンチマーク用の排他ロックを取って測定しました。release ビルド、LTO 有効、codegen-units は 1、rustc 1.100.0、serde 1.0.229、serde_json 1.0.154、reqwest 0.13.5 です。15 秒ごとに記録した 1 分間の平均負荷は、実行中 1.5〜3.1 でした。どの行も数秒おいて 2 回測り、表には各回の中央値を載せています（エンドツーエンドの行は 5 ラウンド、ほかは 7 または 9 ラウンド）。データは `Invoice` で、入れ子の住所 2 つ、列挙型 1 つ、任意フィールドを含む明細 8 行、日中の文字とエスケープされた引用符を含み、JSON で 1,247 バイトです。リクエストはすべてループバックの HTTP サーバーに送り、実際の API は呼びません。JSON と修復の値は `cargo bench --bench json --features fuzzing` で測ったもので、ほかの行の測定プログラムはこのリポジトリにはありません。

**`extract` の呼び出し 1 回の全体時間**（OpenAI 形式、接続を保った HTTP/1.1 で順番に呼び出し、5 × 5,000 回）。基準は、同じバージョンの `reqwest` で作成済みのボディを送り、レスポンスを `serde_json` でパースしたものです。

| クライアント | 1 回あたり、1 回目 / 2 回目 |
|---|---:|
| 基準 | 50.5 / 51.9 µs |
| instructors 2.0 | 51.2 / 51.4 µs |
| instructors 1.5.1 | 53.3 / 53.1 µs |
| rstructor 0.6.0 | 76.4 / 76.2 µs |
| rig-core 0.47.1（`output_schema` のあと `serde_json::from_str`）| 79.5 / 79.7 µs |

基準そのものが 1 回目と 2 回目で 1.4 µs 違うので、2.0 と基準のどちらが速いかはこの測定では判断できません。2.0 は 1.5.1 より 2.0 µs と 1.7 µs 速い結果でした。Anthropic のツール形式の回答では、2.0 が 50.3 / 51.6 µs、1.5.1 が 51.4 / 50.9 µs で、差はありません。回答を 311 個のイベントで受け取り、そのたびに途中の値を取り出す場合は、2.0 が 97.2 / 97.1 µs、1.5.1 が 98.8 / 98.0 µs です。実際のモデル呼び出しは数百ミリ秒以上かかるので、これらの時間が効くのは大量のバッチやプロキシでの CPU コストです。

ネットワークを除くと、OpenAI での抽出 1 回のリクエスト作成と回答のパースは合計 3.6 µs で、うちリクエスト作成が 0.38 / 0.36 µs です。ストリーミング用のパーサーは、回答全体（4 バイトずつ 308 回、そのたびに途中の値を参照）で 5.79 / 5.63 µs、1.5.1 では 5.66 / 5.66 µs でした。パーサーのソースは両バージョンで同じです。別々のプロセスで交互に 4 回ずつ測ると 2.0 が 5.57〜5.73 µs、1.5.1 が 5.65〜5.88 µs で、x86_64 Linux では 2 つのプログラムが実行する命令数が 0.001 % 以内で一致しました（`perf stat`）。1 回の測定で見える差は測定ごとのばらつきで、コードの違いではありません。

**変換が必要な strict な回答。** マップを持つ型（スキーマのベンチマークの `Complex` 型、要素 3 つ）は、OpenAI にはキーと値の組の配列として送ります。2.1 からは、スキーマに沿って読むデシリアライザーで回答をその形のまま直接型に読み込みます。2.0 では回答をいったん元の型の JSON テキストに書き直してからパースしていました。2026-11-27 に同じマシンで、両バージョンを 1 つのベンチマークロックの中でビルドして実行し、交互に 2 回測りました。測定中の 1 分間の平均負荷は 1.6 から 1.7 でした。この回答の処理（リクエスト作成を除いたやり取り全体）は 1.45 / 1.52 µs で、2.0 では 2.61 / 2.70 µs でした。同じ型を JSON モードで送り、回答を直接パースした場合は 1.27 / 1.31 µs です。つまりこの回答は JSON モードの回答より 14 から 16% 多くかかり、2.0 では 104 から 107% 多くかかっていました。残りの差を型の部分ごとに測ると、スキーマの参照が約 10 ns、オブジェクトをフィールドごとに読んで `u32` の範囲を確認するのが約 30 ns、3 つのキーと値の組を読むのに、同じテキストを構造体の配列に読む場合より約 45 ns 多くかかります。また送る形の回答は 54 バイト長く（321 対 267）、レスポンスの外側の包みもその分を読みます。このコストは必要な型にだけかかります。マップ、タプル、オブジェクトでないルート、外した制約のどれもない型は直接パースします。

**このクレートの JSON 処理と serde_json の比較**、1 回目 / 2 回目：

| 処理 | serde_json | instructors 2.0 |
|---|---:|---:|
| 回答の内容 → `Invoice` | 1,591 / 1,558 ns | 1,337 / 1,359 ns |
| OpenAI のレスポンスボディ → `Invoice`、外側は借用 | 4,093 / 4,080 ns | 2,969 / 2,961 ns |
| Anthropic のツール形式の回答 → `Invoice` | 3,057 / 3,058 ns | 2,520 / 2,491 ns |
| ストリームのチャンク 1 つ、外側だけ | 228 / 229 ns | 185 / 187 ns |
| 4,167 バイトのリクエストを再利用バッファに書き込む | 1,358 / 1,326 ns | 804 / 805 ns |

**修復**、入力から修復後のテキストまで、1 回目 / 2 回目：

| 入力 | jsonrepair 0.1.0 | instructors 2.0 |
|---|---:|---:|
| 正しい JSON | 2.63 / 2.64 µs | 0.84 / 0.85 µs |
| 余分な末尾カンマ | 7.86 / 7.75 µs | 2.92 / 2.94 µs |
| 単一引用符 | 6.22 / 6.17 µs | 3.20 / 3.18 µs |
| markdown のコードブロック | 2.66 / 2.64 µs | 0.87 / 0.86 µs |
| 長さの 2/3 で打ち切り | 6.65 / 6.77 µs | 1.97 / 1.96 µs |

最初の 4 つの入力は、どちらのライブラリでも修復後に `Invoice` へデシリアライズできます。打ち切られた入力は必須フィールドが欠けるためできません。欠けるフィールドがすべて任意なら `accept_truncated` を使えます。

**ビルドに含まれるクレート数**（`cargo tree -e normal`、重複を除き、このクレートを含む、x86_64 Linux）：デフォルトで 89（1.5.1 は 111）、`default-features = false, features = ["derive"]` では 9 で、うち 7 は serde とその derive が使うものです。1.5.1 でデフォルト機能を外した場合は 108 でした。

## ライセンス

[MIT](LICENSE-MIT) と [Apache-2.0](LICENSE-APACHE) のどちらかを選んで利用できます。
