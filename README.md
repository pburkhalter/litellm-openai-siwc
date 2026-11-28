# litellm-openai-siwc

> **Unofficial.** Not affiliated with, endorsed by or supported by OpenAI or LiteLLM (BerriAI). "ChatGPT" and
> "OpenAI" are trademarks of OpenAI. Use it under OpenAI's terms for your own account (see [Terms](#terms)).

A [LiteLLM](https://github.com/BerriAI/litellm) custom provider that sends requests to OpenAI's Responses API with
the access token of **Sign in with ChatGPT**, so they count against your ChatGPT plan instead of an API key. It
follows OpenAI's documented flow for open-source and locally hosted apps,
[token sharing for open-source apps](https://developers.openai.com/siwc/token-sharing-open-source). An optional
standalone mode serves the same translation as a small OpenAI-compatible HTTP server without LiteLLM.

- Python 3.11+, **standard library only** at runtime. Only the provider module imports LiteLLM, and it runs inside
  LiteLLM's own process.
- Provider name `openai_siwc`, models `openai_siwc/<alias>`. Aliases set the model slug, the default reasoning
  effort and optionally OpenAI's hosted web search with a location.
- Login CLI with PKCE, OpenAI's dynamic client registration and ID-token validation (pure Python RS256, no
  `openssl` or `cryptography` needed).
- Credential file (0600) with a background refresher, a cross-process lock and a "sign-in lost" notice by webhook
  or Pushover.
- Optional short tool descriptions and embedding-based tool selection for large MCP tool sets.

## What it is not

- It does **not** call ChatGPT's web backend (`chatgpt.com/backend-api`). OpenAI says for this flow
  *"do not point it at ChatGPT's `backend-api` endpoints"*
  ([Models and inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)).
  LiteLLM's built-in `chatgpt/` provider calls that backend, and this package does not use it.
- It is no way around plan limits or terms, and it is not for offering your plan to other people as a service.
- It does not give access to your ChatGPT conversations, memory or API resources. OpenAI writes that plan usage
  *"does not grant access to their ChatGPT conversations or other account context"*.

## How it works

```
client ──▶ LiteLLM proxy ──▶ openai_siwc provider ──▶ POST https://api.openai.com/v1/responses
            (chat, responses,   (chat -> Responses,       Authorization: Bearer <ChatGPT access token>
             MCP tool loop)      store false, stream true)  └─ usage counts against the ChatGPT plan
                                      │
                    credentials.json (0600) ◀── refresher ──▶ https://auth.openai.com/api/accounts/oauth/token
```

**Sign-in** ([Registration and sign-in](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)).
The login CLI opens `https://auth.openai.com/api/accounts/authorize` in your browser with PKCE (S256), a fresh
`state` and `nonce`, the scopes `openid profile email offline_access resource.invoke chatgpt.tokens.use.direct`,
`resource=https://api.openai.com/v1`, a stable opaque **host ID** (`ext_agent_host_id`, `urn:uuid:…`) and a
loopback callback on `http://127.0.0.1:1455/auth/callback`. The first sign-in registers a new client with
`client_id=dynamic_agent_client`, and the callback returns the issued client ID (`oaiapp_…`), which is stored and
reused for later sign-ins. The CLI checks `state`, exchanges the code, validates the ID token (signature against
OpenAI's JWKS, issuer, audience, expiry, nonce) and checks that `chatgpt.tokens.use.direct` was granted, since a
valid ID token alone does not authorize plan usage.

**Inference** ([Models and inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference),
[Preview limitations](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)).
Every request goes to `POST https://api.openai.com/v1/responses` with `store: false` and `stream: true`, and the
whole history goes in `input`. Callers that do not stream get the stream assembled. The translation:

- chat `system`/`developer` messages become `instructions`, and Responses `system` items become `developer` items
  (explicit system items are rejected);
- user text, images (`input_image`) and files (`input_file`); assistant tool calls and tool results become
  `function_call` / `function_call_output` items;
- the caller's function tools go into one namespace, `caller_tools`, because the route takes function tools only
  in namespaces;
- `tool_choice`, `parallel_tool_calls`, `reasoning_effort` and `response_format` (as `text.format`) are kept.
  Parameters the route rejects are left out: `max_tokens`/`max_output_tokens`, `temperature`, `top_p`, `user`,
  `metadata`, `truncation`, `previous_response_id`, `stop`, `n`, `seed` and the like;
- caller tools the route does not support (file search, code interpreter, image generation, hosted MCP,
  `tool_search`) are dropped. OpenAI's hosted `web_search` is passed on, and per alias it can be added.

The route's events come back as chat chunks (text deltas, function calls, finish reason, usage with cached and
reasoning tokens). In standalone mode `/v1/responses` passes the events on unchanged. Errors keep the route's
status: `subscription_sharing_usage_limit_exceeded` is 429, `…_usage_unavailable` and `…_user_unavailable` are
503, `…_unsupported_capability` is 400 (with `error.param` in the message), `…_user_not_eligible` and
`…_route_not_supported` are 403, `…_invalid_user` is 401. A missing or lost sign-in is 503 `login_needed`
([Errors and recovery](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery)).

**Tokens** ([Token reference](https://developers.openai.com/siwc/token-sharing-open-source/token-reference)).
Access tokens are valid for one hour and refresh tokens for 30 days, and every refresh returns a replacement refresh
token. The refresher renews the access token 5 minutes before it expires, also when there are no requests, so an
idle gateway never lets the refresh token run out. Every refresh replaces access token, expiry, scopes and refresh
token together and writes the file atomically with mode 0600. After a 401 from the route it refreshes once and
retries once. A refresh error that makes the token unusable (`invalid_grant`, `refresh_token_expired`,
`refresh_token_reused`, …) marks the sign-in as lost: requests get 503, one notice is sent (at most every 6 hours),
and a new credential file is picked up without a restart. Network errors are retried with backoff and never discard
the credentials.

## Install

Pick one. LiteLLM itself is not a dependency: use the official LiteLLM image or your existing LiteLLM install.

**Into the official LiteLLM image, without pip** (what [`examples/docker-compose.yaml`](examples/docker-compose.yaml)
does): download the sdist of a release, check it against `SHA256SUMS`, unpack it, mount
`src/litellm_openai_siwc` into the container and put its parent directory on `PYTHONPATH`.

```sh
v=0.1.0
curl -sSLO https://github.com/pburkhalter/litellm-openai-siwc/releases/download/v$v/litellm_openai_siwc-$v.tar.gz
curl -sSLO https://github.com/pburkhalter/litellm-openai-siwc/releases/download/v$v/SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf litellm_openai_siwc-$v.tar.gz      # -> litellm_openai_siwc-$v/src/litellm_openai_siwc
```

Mount it somewhere other than the directory of LiteLLM's `config.yaml`: LiteLLM first looks for
`litellm_openai_siwc/provider.py` next to its config file and would load it as a loose module outside the package.

**With pip** into the environment that runs LiteLLM, from the release wheel (check `SHA256SUMS` first) or from a
git tag:

```sh
pip install https://github.com/pburkhalter/litellm-openai-siwc/releases/download/v0.1.0/litellm_openai_siwc-0.1.0-py3-none-any.whl
pip install "git+https://github.com/pburkhalter/litellm-openai-siwc@v0.1.0"
```

pip also installs the commands `litellm-openai-siwc-login` and `litellm-openai-siwc-server` (the same as
`python -m litellm_openai_siwc.login` and `.server`). There are no PyPI releases.

## Sign in

Run the login CLI on a machine with a browser. Only the package is needed, not LiteLLM:

```sh
PYTHONPATH=litellm_openai_siwc-0.1.0/src python3 -m litellm_openai_siwc.login --out ./credentials.json
```

The browser opens at auth.openai.com. Sign in with your ChatGPT account and allow ChatGPT plan usage. The CLI
prints only non-secret facts: account e-mail, issued client ID, host ID, scopes and the model slugs of your account
(`GET /v1/models`, models with `visibility == "list"`). Use those slugs in your aliases.

**For a server** ([Self-hosted VMs](https://developers.openai.com/siwc/token-sharing-open-source/self-hosted-vms)):
the `127.0.0.1` callback reaches the computer running the browser, not the server. So sign in on your laptop **with
the server's host ID**, then copy the file to the server over a secure channel:

```sh
python3 -m litellm_openai_siwc.login --out ./credentials.json --host-id urn:uuid:<the server's host ID>
scp ./credentials.json server:/srv/litellm/data/credentials.json && rm ./credentials.json
```

The first sign-in without `--host-id` creates a new host ID and prints it. Keep it as `host_id` in the server's
config JSON (the login CLI reads it from there with `--config`), so later sign-ins keep the same host. One host ID
per machine that uses the credentials. From then on the server refreshes the file itself; its directory must be
writable, because the file is replaced atomically.

Other commands: `--status` shows the file without secrets, and `--logout` revokes the refresh token at OpenAI's
revocation endpoint and removes the tokens, keeping the client and host ID for the next sign-in. Signing in again
with the same file reuses the client ID and sends your e-mail as `login_hint`. A different account needs
`--replace-account` or another file.

## Configure LiteLLM

`config.yaml` ([full example](examples/litellm-config.yaml)):

```yaml
litellm_settings:
  drop_params: true
  custom_provider_map:
    - provider: openai_siwc
      custom_handler: litellm_openai_siwc.provider.handler

router_settings:
  num_retries: 0          # do not retry a usage-limit 429 against the plan; use fallbacks instead

model_list:
  - model_name: chatgpt-fast
    litellm_params:
      model: openai_siwc/fast            # an alias from the JSON config
      max_retries: 0
  - model_name: chatgpt-any
    litellm_params:
      model: openai_siwc/gpt-6.2-sol     # not an alias: passed on as the model slug
```

The provider reads its own JSON config, set with `OPENAI_SIWC_CONFIG` ([example](examples/openai-siwc.json)). It
holds no secrets. `api_base` and `api_key` of the LiteLLM entry are ignored.

```json
{
  "credentials": "/data/credentials.json",
  "host_id": "urn:uuid:…",
  "models": {
    "fast": {"model": "gpt-6.2-sol", "reasoning_effort": "low"},
    "web": {"model": "gpt-6.2-sol", "reasoning_effort": "low",
            "web_search": {"user_location": {"type": "approximate", "country": "US", "timezone": "America/New_York"}}}
  },
  "notify": {"webhook_url": "https://hooks.example.org/siwc"}
}
```

Start LiteLLM with **`--num_workers 1`** (see [One refresher](#one-refresher)).

### Configuration reference

| Key | Default | Meaning |
|---|---|---|
| `credentials` | `~/.config/litellm-openai-siwc/credentials.json` | credential file, relative to the config file |
| `refresh` | `true` | this process refreshes the sign-in (background thread) |
| `models.<alias>` | | a model slug (string), `null` (alias answers 503 until set), or an object: |
| `  .model` | | the account's model slug |
| `  .reasoning_effort` | | default effort, used when the caller sends none (`none`, `low`, `medium`, `high`, … as the model accepts) |
| `  .web_search` | | `true` or an object such as `{"user_location": {...}}`: OpenAI's hosted web search, sent next to the caller's tools |
| `  .tool_texts` | | JSON file with short tool descriptions ([format](examples/tool_texts.json)), relative to the config file |
| `  .tool_select` | | `{"mode": "all"\|"semantic"\|"search"\|"hybrid", "top_k": 5, "defer_web_search": false, "exclude_with_web_search": []}`; needs `embedding` |
| `embedding` | | `{"url": "<OpenAI-compatible /v1/embeddings>", "model": "…", "timeout_s": 10}` |
| `notify` | | `{"webhook_url": "…", "every_s": 21600, "message": "… {reason} …", "title": "…"}` |
| `host_id`, `client_id` | | used by the login CLI only |
| `server` | | `{"host": "127.0.0.1", "port": 4100}` for the standalone server |
| `api_base`, `auth_base`, `timeout_s` | OpenAI's, 300 | for tests only; https is required except for loopback addresses |

| Environment | Meaning |
|---|---|
| `OPENAI_SIWC_CONFIG` | path of the JSON config (optional; without it, defaults plus environment) |
| `OPENAI_SIWC_CREDENTIALS` | credential file (overrides `credentials`) |
| `OPENAI_SIWC_REFRESH` | `0` makes this process read-only (overrides `refresh`) |
| `OPENAI_SIWC_WEBHOOK_URL`, `OPENAI_SIWC_WEBHOOK_TOKEN` | notice webhook; the token is sent as `Authorization: Bearer` |
| `OPENAI_SIWC_PUSHOVER_TOKEN`, `OPENAI_SIWC_PUSHOVER_USER` | Pushover notice (both needed) |
| `OPENAI_SIWC_EMBEDDING_API_KEY` | bearer key for the embedding endpoint |
| `OPENAI_SIWC_SERVER_API_KEY` | API key the standalone server requires |
| `OPENAI_SIWC_HOST`, `OPENAI_SIWC_PORT`, `OPENAI_SIWC_TIMEOUT_S`, `OPENAI_SIWC_API_BASE`, `OPENAI_SIWC_AUTH_BASE` | overrides of the keys above |
| `OPENAI_SIWC_ALLOW_INSECURE_URLS` | `1` allows plain http for `api_base`/`auth_base` beyond loopback (tests) |
| `OPENAI_SIWC_LOG_LEVEL` | `INFO` (default), `WARNING`, `DEBUG` |

The webhook gets a JSON object `{"event": "login_lost", "reason": "...", "message": "...", "time": "...", ...}`
and never a token or e-mail address.

When `OPENAI_SIWC_CONFIG` or `OPENAI_SIWC_CREDENTIALS` is set, the provider starts when LiteLLM loads it, so the
refresher runs from the start. Otherwise it starts at the first request.

### Tool texts and tool selection

Tool descriptions of MCP servers are written for every client and can be long. `tool_texts` replaces them per
alias with short ones, sets parameter descriptions and drops optional parameters. With `tool_select` and an
embedding endpoint, the model gets only some of the caller's function tools, ranked by cosine similarity between
the newest user message (with the turn before it when that message is shorter than four words, such as "Yes.") and
each tool's text:

- `all`: every function tool. Together with `defer_web_search: true` the hosted web search is offered only when it
  ranks within `top_k`. Offering web search costs input tokens in every round even without a search.
- `semantic`: the `top_k` closest tools, plus tools already called in the conversation.
- `search` and `hybrid` (experimental): a `find_tools` function that the provider answers itself over up to two
  extra rounds; the caller sees only the last round, and nothing streams before it.
- `exclude_with_web_search`: tools that are never offered in a request that also offers web search. Use it for
  tools that write or act, so text from a web page cannot reach them in the same request.

If the embedding endpoint fails, every tool is sent (logged as `select_failed=`).

## One refresher

The refresh token rotates. Two processes that refresh the same record race for it, and the loser's sign-in ends
(`refresh_token_reused`). OpenAI asks to *"serialize refreshes for the same session so two processes do not race a
rotating token"* ([Accounts and sessions](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions)).

- Run **one** refreshing process per credential file: LiteLLM with `--num_workers 1`, because each worker is a
  process with its own refresher. Every other process that reads the same file gets `OPENAI_SIWC_REFRESH=0`; it uses
  the token while it is valid and re-reads the file after a 401.
- As a safety net, every refresh takes an exclusive `flock` on `.<file>.lock` next to the credential file and
  re-reads the file first. When another process has refreshed already, its token is used. This works on local file
  systems and in containers that share a bind mount on one host, but not reliably on network file systems.
- Never copy one credential file to two machines that both refresh. Sign in once per machine, with that machine's
  host ID.

## Standalone server

Without LiteLLM, the same translation as an OpenAI-compatible server:

```sh
OPENAI_SIWC_CONFIG=./openai-siwc.json python3 -m litellm_openai_siwc.server --port 4100
```

`GET /health` returns the sign-in state without secrets. `GET /v1/models` lists the aliases and the account's
models. `POST /v1/chat/completions` and `POST /v1/responses` work with and without streaming; on `/v1/responses`
the route's events are passed on unchanged, and the empty `output` of `response.completed` is filled from the
streamed items. The server listens on 127.0.0.1 by default. **Anyone who reaches the port uses your plan**: set
`OPENAI_SIWC_SERVER_API_KEY` before binding it anywhere else.

## Limits

Through LiteLLM (measured with 1.108.11 and 1.111.0, most of it checked by the integration test):

- LiteLLM's `CustomLLM` knows chat completions only. `/v1/responses`, including every round of LiteLLM's MCP tool
  loop, reaches the provider through LiteLLM's Responses → chat bridge, so Responses-only features are lost on the
  way:
  - hosted web search still runs inside the route, but its `web_search_call` events and URL citations do not
    reach the client (the answer text may still contain Markdown links). The provider logs `searches=`;
  - a client's `reasoning` / `reasoning_effort` is dropped by LiteLLM unless the model entry has
    `allowed_openai_params: ["reasoning_effort"]`; without it the alias's default applies. A `response_format`
    (`text.format` on `/v1/responses`) passes without it;
  - an error of the route on a **streaming** `/v1/responses` request arrives as a `response.failed` event in an
    HTTP 200 stream, not as an HTTP status. Non-streaming chat requests get the status (429 for the usage limit).
- Function calls reach LiteLLM whole, once the route has finished each one (no argument deltas).
- LiteLLM's router retries failed calls by default. Set `num_retries: 0` in `router_settings`: after a usage-limit
  error OpenAI asks to *"Pause new plan-based requests"* and not to *"infer a reset time"*.
- A request whose caller goes away stops at the next upstream event, not immediately.
- The provider name must not be one of LiteLLM's built-in names: a built-in name wins over a custom one, and
  `chatgpt` is LiteLLM's provider for ChatGPT's backend.

Limits of the route itself ([Preview limitations](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)):
no `previous_response_id` or stored responses, no `max_output_tokens`/`temperature`/`top_p`, no audio input, no
file search, code interpreter, image generation, hosted MCP or `tool_search`. Web search *"remains subject to model
and account or workspace policy"*.

## Terms

This is not legal advice; read the terms that apply to you.

- OpenAI's quickstart: *"Eligible ChatGPT Plus and Pro users can use their ChatGPT plan for AI requests in
  participating apps"* and *"ChatGPT plan usage is available to all open-source partners and selected private
  clients"* ([Quickstart](https://developers.openai.com/siwc/quickstart)). The token-sharing docs are written for
  open-source and locally hosted apps; OpenAI points paid or remotely hosted apps to an interest form instead.
- OpenAI's Terms of Use (version for the EEA, Switzerland and the UK, updated January 16, 2026): *"You may not
  share your account credentials or make your account available to anyone else"*, and you *"are responsible for all
  activities that occur under your account"* ([Terms of Use](https://openai.com/policies/terms-of-use/)). A gateway
  that answers for other people on your plan may conflict with this. Check the version of the terms for your region.
- Requests count against your ChatGPT plan's usage limits, which you can check in ChatGPT under Settings → Usage.
  Users manage app access in ChatGPT settings and can disconnect the app there.

## Security

- The credential file holds bearer tokens. It is written with mode 0600 and replaced atomically. Keep it out of
  images, backups you share, and version control (`.gitignore` covers `credentials*.json`).
- Tokens are never logged or printed: not by the provider, the server, the refresher or the CLI. Logs carry the
  client ID, host ID, token lifetimes and request metadata (model, duration, tool and token counts), never prompts.
- `api_base` and `auth_base` must be https (loopback excepted), because the access token is sent there.
- The config file holds no secrets. Webhook, Pushover, embedding and server keys come from the environment only.
- If the credentials leak, disconnect the app in ChatGPT settings (or run `--logout`) and sign in again.
- Report vulnerabilities as described in [SECURITY.md](SECURITY.md).

## Compatibility

| LiteLLM | Image (official, by digest) | Integration test |
|---|---|---|
| 1.108.11 | `ghcr.io/berriai/litellm@sha256:95253c31752cc3efc6c60f7e1a0ec064ede73ba48c19cc466a8af71e7fec48a7` | required, passes |
| 1.111.0 | `ghcr.io/berriai/litellm@sha256:ce00096d012719d58c52cecfa373f7c6256dd1b0ff08f6fa607e10e9628f1f46` | allowed to fail, passes |

Python 3.11, 3.12 and 3.13 run the unit tests in CI. The integration test runs the official image unchanged with
the package mounted, the proxy, and a stub of `api.openai.com` and `auth.openai.com` on loopback, inside a
container without network. It covers `/v1/chat/completions` with and without streaming and tools, `/v1/responses`
with streaming and function tools through the bridge, the usage-limit error, the refresh before the first request
and that no token reaches the log. CI never installs LiteLLM from PyPI.

## Development

```sh
python3 -m unittest discover -s tests -t .                 # unit tests, standard library only
ruff check .                                               # lint (version in ci/requirements-lint.txt)
tests/integration/run.sh ghcr.io/berriai/litellm@sha256:…  # integration test in the official image (Docker)
python3 ci/build.py dist                                   # sdist and wheel (needs flit_core)
```

## License

MIT, see [LICENSE](LICENSE).
