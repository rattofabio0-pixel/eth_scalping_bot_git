"""LLM-assisted crypto sentiment filter with cached external signals."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any

import requests
from requests import RequestException

import config
from utils.logger import get_logger

try:
    from anthropic import Anthropic, APIConnectionError, APIStatusError
except ImportError:  # pragma: no cover
    Anthropic = None  # type: ignore[assignment]
    APIConnectionError = APIStatusError = Exception  # type: ignore[assignment]


log = get_logger()


class SentimentFilter:
    """Classify macro crypto sentiment and veto trades during high-confidence risk-off periods."""

    def __init__(self) -> None:
        """Initialize cache state and Anthropic client."""
        self._cache: dict[str, Any] | None = None
        self._cache_until = datetime.min.replace(tzinfo=timezone.utc)
        self._lock = Lock()
        self._anthropic = Anthropic(api_key=config.ANTHROPIC_API_KEY) if Anthropic and config.ANTHROPIC_API_KEY else None

    def fetch_news_headlines(self) -> list[str]:
        """Fetch the top recent ETH-related headlines from CryptoCompare."""
        url = "https://min-api.cryptocompare.com/data/v2/news/"
        params = {"lang": "EN", "categories": "ETH"}
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            payload = response.json()
            data = payload.get("Data", [])
            if isinstance(data, dict):
                data = list(data.values())
            if not isinstance(data, list):
                log.warning("Unexpected CryptoCompare news payload shape: {}", type(data).__name__)
                return []
            items = data[:10]
            return [str(item.get("title", "")).strip() for item in items if item.get("title")]
        except (RequestException, ValueError, KeyError) as exc:
            log.warning("Failed to fetch CryptoCompare headlines: {}", exc)
            return []

    def fetch_fear_greed(self) -> dict[str, Any]:
        """Fetch the Alternative.me Fear & Greed Index."""
        try:
            response = requests.get("https://api.alternative.me/fng/", timeout=10)
            response.raise_for_status()
            payload = response.json()
            item = payload.get("data", [{}])[0]
            return {
                "value": int(item.get("value", 50)),
                "classification": item.get("value_classification", "Neutral"),
                "timestamp": item.get("timestamp"),
            }
        except (RequestException, ValueError, KeyError, TypeError) as exc:
            log.warning("Failed to fetch Fear & Greed Index: {}", exc)
            return {"value": 50, "classification": "Neutral", "timestamp": None}

    def fetch_funding_rate(self) -> float:
        """Fetch the latest Binance ETHUSDT perpetual funding rate."""
        url = "https://fapi.binance.com/fapi/v1/fundingRate"
        params = {"symbol": "ETHUSDT", "limit": 1}
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            payload = response.json()
            if not payload:
                return 0.0
            return float(payload[-1].get("fundingRate", 0.0))
        except (RequestException, ValueError, KeyError, TypeError) as exc:
            log.warning("Failed to fetch Binance funding rate: {}", exc)
            return 0.0

    def _fallback_classify(self, headlines: list[str], fear_greed: dict[str, Any], funding_rate: float) -> dict[str, Any]:
        """Classify sentiment deterministically when Claude is unavailable."""
        negative_terms = {"hack", "exploit", "lawsuit", "sec", "crash", "liquidation", "outflow", "ban"}
        positive_terms = {"approval", "inflow", "upgrade", "rally", "etf", "partnership", "record", "adoption"}
        text = " ".join(headlines).lower()
        negative_hits = sum(term in text for term in negative_terms)
        positive_hits = sum(term in text for term in positive_terms)
        fng_value = int(fear_greed.get("value", 50))
        score = 0
        score += 1 if fng_value >= 60 else -1 if fng_value <= 35 else 0
        score += 1 if funding_rate > 0 else -1 if funding_rate < -0.0002 else 0
        score += positive_hits - negative_hits
        if score <= -2:
            sentiment = "RISK_OFF"
            confidence = min(0.85, 0.55 + abs(score) * 0.08)
        elif score >= 2:
            sentiment = "RISK_ON"
            confidence = min(0.85, 0.55 + score * 0.08)
        else:
            sentiment = "NEUTRAL"
            confidence = 0.55
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "reasoning": "Fallback classifier based on headlines, Fear & Greed, and funding rate.",
        }

    def _call_claude(self, headlines: list[str], fear_greed: dict[str, Any], funding_rate: float) -> dict[str, Any]:
        """Call Claude and parse the requested JSON sentiment response."""
        if self._anthropic is None:
            return self._fallback_classify(headlines, fear_greed, funding_rate)
        prompt = (
            "Classify ETH/crypto macro sentiment for a 1-minute ETH/USDT scalping bot. "
            "Return only JSON with keys sentiment, confidence, reasoning. "
            "sentiment must be one of RISK_ON, NEUTRAL, RISK_OFF.\n\n"
            f"Headlines: {json.dumps(headlines[:10])}\n"
            f"Fear & Greed: {json.dumps(fear_greed)}\n"
            f"ETHUSDT funding rate: {funding_rate}"
        )
        try:
            response = self._anthropic.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=300,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise ValueError(f"Claude response did not contain JSON: {text}")
            result = json.loads(match.group(0))
            sentiment = result.get("sentiment", "NEUTRAL")
            if sentiment not in {"RISK_ON", "NEUTRAL", "RISK_OFF"}:
                sentiment = "NEUTRAL"
            return {
                "sentiment": sentiment,
                "confidence": float(result.get("confidence", 0.5)),
                "reasoning": str(result.get("reasoning", ""))[:1000],
            }
        except (APIConnectionError, APIStatusError, RequestException, ValueError, KeyError, TypeError) as exc:
            log.warning("Claude sentiment classification failed: {}", exc)
            return self._fallback_classify(headlines, fear_greed, funding_rate)

    def classify(self) -> dict[str, Any]:
        """Return cached or freshly classified sentiment data."""
        with self._lock:
            now = datetime.now(timezone.utc)
            if self._cache is not None and now < self._cache_until:
                return self._cache
            headlines = self.fetch_news_headlines()
            fear_greed = self.fetch_fear_greed()
            funding_rate = self.fetch_funding_rate()
            result = self._call_claude(headlines, fear_greed, funding_rate)
            result["headlines"] = headlines
            result["fear_greed"] = fear_greed
            result["funding_rate"] = funding_rate
            result["updated_at"] = now.isoformat()
            self._cache = result
            self._cache_until = now + timedelta(minutes=15)
            log.info("Sentiment classified: {}", result)
            return result

    def should_allow_trading(self) -> bool:
        """Return False when sentiment is high-confidence risk-off."""
        result = self.classify()
        return not (result.get("sentiment") == "RISK_OFF" and float(result.get("confidence", 0.0)) > 0.7)
