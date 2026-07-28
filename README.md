---
title: FramePick Backend
sdk: docker
app_port: 7860
pinned: false
---

# FramePick Backend

Containerized CapCut template download, frame extraction, slot analysis, and
visual LLM judgement API for the FramePick frontend.

## Required secrets

- `GPT_AK`: visual LLM access key.
- `FRAMEPICK_API_TOKEN`: shared token used only by the trusted frontend proxy.
- `CAPCUT_REQUEST_HEADERS_JSON`: valid CapCut request headers as one JSON object.
  Keep this value in the hosting provider's secret store and rotate it when the
  upstream session expires.

## Optional variables

- `FRAMEPICK_ALLOWED_ORIGIN`
- `FRAMEPICK_MAX_ACTIVE_JOBS` (default: `2`)
- `FRAMEPICK_MAX_JOBS_PER_HOUR` (default: `20`)
- `FRAMEPICK_MAX_REQUEST_IDS` (default: `3`)
- `CAPCUT_TEMPLATE_ENDPOINT`: metadata endpoint override.

The unauthenticated health endpoint is available at `/api/health`. All job and
file routes require `X-FramePick-Token` when `FRAMEPICK_API_TOKEN` is set.
