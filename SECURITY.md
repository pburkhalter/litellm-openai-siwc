# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/pburkhalter/litellm-openai-siwc/security/advisories/new)
of this repository, not in a public issue. Include the version, what you observed and how to reproduce it. You
should get an answer within a week.

Do not include real tokens, credential files or account details in a report. If a token leaked, disconnect the app
in ChatGPT settings and sign in again; that is faster than waiting for a fix.

## Supported versions

Only the latest release gets fixes.

## Scope

In scope: this package (the login CLI, the credential handling and refresher, the LiteLLM provider, the
standalone server, the translation) and its CI and release workflows.

Out of scope: LiteLLM itself, OpenAI's services and their terms, and deployments that expose the standalone server
or a LiteLLM proxy without authentication.

## What the package does to protect credentials

- The credential file is written atomically with mode 0600; refreshes are serialized per process and with a file
  lock per host.
- Tokens, authorization codes, PKCE verifiers and authorization URLs with token hints are never logged or printed.
- Access tokens are sent only to `api_base` and refresh tokens only to `auth_base`; both must be https except for
  loopback addresses.
- ID tokens are verified (RS256 against OpenAI's published JWKS, issuer, audience, expiry, nonce) before a
  credential is stored.
- The runtime uses the Python standard library only. CI pins every GitHub Action by commit SHA, the lint and build
  tools by hash, and the LiteLLM images by digest, and never installs LiteLLM from PyPI.
