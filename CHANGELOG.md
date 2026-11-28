# Changelog

All notable changes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-28

First release.

### Added

- LiteLLM custom provider `openai_siwc` (`litellm_openai_siwc.provider.handler`): chat completions with and
  without streaming, function tools, and `/v1/responses` (also LiteLLM's MCP tool loop) through LiteLLM's
  Responses → chat bridge. Text streams as deltas, function calls arrive whole, usage includes cached and
  reasoning tokens. Upstream calls run in a thread per request; a caller that goes away stops the request.
- Aliases in a JSON config (`OPENAI_SIWC_CONFIG`): model slug, default reasoning effort, OpenAI's hosted web
  search with a configurable location, short tool texts and embedding-based tool selection (`all`, `semantic`,
  experimental `search`/`hybrid`, `defer_web_search`, `exclude_with_web_search`).
- Login CLI (`python -m litellm_openai_siwc.login`): PKCE sign-in with OpenAI's dynamic client registration,
  host IDs for servers, ID-token validation in pure Python, plan-scope check, account check before replacing a
  file, `--status` and `--logout` (refresh token revocation).
- Credential store: atomic 0600 writes, background refresher 5 minutes before expiry, one refresh at a time per
  process plus a `flock` across processes, read-only mode, recovery from a new file without restart, "sign-in lost"
  notices by webhook (JSON) or Pushover.
- Standalone OpenAI-compatible server (`python -m litellm_openai_siwc.server`) with `/health`, `/v1/models`,
  `/v1/chat/completions` and `/v1/responses`, optional API key.
- Unit tests (standard library only) and an integration test that runs the official LiteLLM image (1.108.11
  required, 1.111.0 allowed to fail) with the provider against a stub of the route and the token endpoint.

[0.1.0]: https://github.com/pburkhalter/litellm-openai-siwc/releases/tag/v0.1.0
