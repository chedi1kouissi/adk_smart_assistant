# travel_agent/agent.py
import logging, re
from pathlib import Path
from typing import List, Optional

import requests
from PyPDF2 import PdfReader
from google.adk.agents import Agent

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ---------- Paths ----------
PDF_PATH = Path(__file__).resolve().parent.parent / "TripPlan(Italy).pdf"

# ---------- Load PDF once ----------
def _read_pdf_text(path: Path) -> str:
    if not path.exists():
        return ""
    parts: List[str] = []
    with open(path, "rb") as f:
        reader = PdfReader(f)
        for p in reader.pages:
            parts.append(p.extract_text() or "")
    return "\n".join(parts).strip()

PDF_TEXT = _read_pdf_text(PDF_PATH)

# ---------- Tool: return FULL itinerary ----------
def get_itinerary() -> dict:
    """Returns the entire itinerary text so the LLM can answer strictly from it."""
    if not PDF_TEXT:
        return {"status": "error", "report": "Trip itinerary not found."}
    return {"status": "success", "report": PDF_TEXT}

# ---------- Helpers for day -> city inference ----------
DAY_HEADER = re.compile(r"(?im)^\s*Day\s*(\d+)\s*[-–—]\s*(.+)$")

def _day_to_city_from_title(title: str) -> Optional[str]:
    """
    Try to pull a city name out of a day title like:
      'Arrival in Rome' -> Rome
      'Florence Excursion' -> Florence
      'Vatican City & Departure' -> Vatican City
    """
    title = title.strip()
    m = re.search(r"\b(in|to)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)", title)
    if m:
        return m.group(2)
    # fallback: first capitalized token/phrase
    m2 = re.search(r"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)", title)
    return m2.group(1) if m2 else None

def infer_city_for_day(day_num: int) -> Optional[str]:
    """Parse the PDF and map Day 1/2/3 ... headers to a likely city."""
    if not PDF_TEXT:
        return None
    for line in PDF_TEXT.splitlines():
        m = DAY_HEADER.match(line)
        if not m:
            continue
        d = int(m.group(1))
        if d == day_num:
            return _day_to_city_from_title(m.group(2)) or None
    return None

# ---------- Weather tools (Open-Meteo; no API keys) ----------
def api_request(url: str, params: dict | None = None) -> dict:
    try:
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        data = r.json()
        logger.debug("Weather API response: %s", data)
        return data
    except Exception as err:
        return {"error": f"{type(err).__name__}: {err}"}

def location_to_lat_long(location: str) -> dict:
    """
    Given a city/location name, return geocoded lat/lon (Open-Meteo geocoding).
    """
    logger.info("location_to_lat_long(%s)", location)
    return api_request(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": location, "count": 1, "language": "en", "format": "json"},
    )

def lat_long_to_weather(latitude: str, longitude: str) -> dict:
    """
    Given latitude/longitude, return a 7-day daily forecast (LLM will pick the day it needs).
    """
    logger.info("lat_long_to_weather(%s, %s)", latitude, longitude)
    return api_request(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": latitude,
            "longitude": longitude,
            "timezone": "auto",
            "daily": ",".join(
                [
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "precipitation_sum",
                    "precipitation_probability_max",
                    "uv_index_max",
                    "wind_speed_10m_max",
                    "sunrise",
                    "sunset",
                ]
            ),
        },
    )

# ---------- Agent ----------
ERROR_MSG = 'The information is not available , you can ask one of the guides.'

instruction_prompt = f"""
You are TripBot.

ALWAYS call get_itinerary() first to load the FULL itinerary text into context. For any NON-WEATHER question,
answer STRICTLY using ONLY that itinerary text. If the answer is not present, reply exactly:
"{ERROR_MSG}"

WEATHER BEHAVIOR:
- Weather intent is detected by words like: weather, forecast, temperature, rain, wind, UV, sunrise, sunset, wear, outfit, clothes.
- If the user mentions a specific city, use it. If they say "first day", "day 1/2/3 ....", infer the city from the Day by calling infer_city_for_day(<day number>).
 
- If you can't infer a city, ask the user to provide one.

ONCE you know the city:
  1) Call location_to_lat_long(<city>) to get latitude/longitude.
  2) Call lat_long_to_weather(latitude, longitude) to get daily forecasts.
  3) If the user asked general weather , summarize the NEXT 7 DAYS succinctly.
  4) If the user asked for a specific day (e.g., "first day", "day 2", "tomorrow") OR asked "what should I wear",
     focus on ONE DAY ONLY (the requested day) and provide a brief, practical answer (no 7-day list).
     Use the day's temperature range, rain, wind, and UV to give clear outfit advice.

FORMAT EXAMPLES:

- General 7-day:
  For the next 7 days in <city>:
  • Temp: brief range summary
  • Rain: brief summary
  • Wind: brief max summary
  • UV: brief max summary

- Single-day / outfit:
  For <day label> in <city>:
  • Temp: <min–max>°C
  • Rain/Wind/UV: short facts
  • Outfit: <one concise line of advice>

NEVER invent facts outside the itinerary for non-weather queries.
"""

root_agent = Agent(
    name="pdf_weather_agent",
    model="gemini-2.5-flash",
    description="Answers strictly from the full itinerary PDF; for weather (and outfit) it does real-time lookup and uses the itinerary to infer the city/day.",
    instruction=instruction_prompt,
    tools=[get_itinerary,infer_city_for_day,location_to_lat_long, lat_long_to_weather],
)
