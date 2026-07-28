#!/usr/bin/env python3
"""Fetch CapCut template metadata without embedding session credentials."""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

import requests


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = (
    "https://feed32-normal-sg.capcutapi.com/lv/v1/replicate/multi_get_templates"
    "?sys_region=US&device_platform=iphone&user_type=personal_user&version_code=17.8.0"
    "&first_launch=0&version_code_num=17008000&resolution=&language=en"
    "&device_id=7049272014394263042&device_type=iPhone12,1&region=VN"
    "&vid=E21F5186-AB4D-4B85-ACA0-F3A047C79EBC"
    "&idfv=E21F5186-AB4D-4B85-ACA0-F3A047C79EBC&carrier_region=&channel=inhouse"
    "&sys_language=zh&aid=3006&app_name=vicut&effect_sdk_version=21.3.0"
    "&device_brand=Apple&os_version=26.2&iid=7638558450520295169&ssmix=a"
    "&mcc_mnc=&version_name=17.8.0&subdivision_id=&update_version_code=17.8.0.01"
)


def _request_headers() -> Dict[str, str]:
    raw_headers = os.environ.get("CAPCUT_REQUEST_HEADERS_JSON", "").strip()
    if not raw_headers:
        raise RuntimeError("CAPCUT_REQUEST_HEADERS_JSON is not configured")

    parsed = json.loads(raw_headers)
    if not isinstance(parsed, dict):
        raise ValueError("CAPCUT_REQUEST_HEADERS_JSON must be a JSON object")

    headers = {
        str(key).strip(): str(value)
        for key, value in parsed.items()
        if str(key).strip() and value is not None
    }
    if not headers:
        raise ValueError("CAPCUT_REQUEST_HEADERS_JSON contains no usable headers")
    return headers


def get_template(template_id: str) -> Optional[Dict]:
    """Return one template detail object for the requested template ID."""
    endpoint = os.environ.get("CAPCUT_TEMPLATE_ENDPOINT", DEFAULT_ENDPOINT).strip()
    payload = {
        "enter_from": "tiktok_anchor_template_lynx",
        "id": [str(template_id)],
        "sdk_version": "170.0.0",
    }

    try:
        response = requests.post(
            endpoint,
            headers=_request_headers(),
            json=payload,
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        templates = data.get("data", {}).get("templates", [])
        if not templates:
            logger.error(
                "Template endpoint returned no templates: ret=%s errmsg=%s",
                data.get("ret"),
                data.get("errmsg") or data.get("message"),
            )
            return None
        return templates[0]
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.error("Invalid CapCut request configuration or response: %s", exc)
    except requests.RequestException as exc:
        logger.error("CapCut template request failed: %s", exc)
    except RuntimeError as exc:
        logger.error("CapCut template request is not configured: %s", exc)
    return None
