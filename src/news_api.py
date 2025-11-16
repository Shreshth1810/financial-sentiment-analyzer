import os
import requests
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.getenv("NEWSAPI_KEY")
BASE = "https://newsapi.org/v2/everything"

def search_news(query, page_size=20):
    if not API_KEY:
        raise RuntimeError("NEWSAPI_KEY not set in .env")
    params = {
        "q": query,
        "language": "en",
        "pageSize": page_size,
        "sortBy": "publishedAt",
        "apiKey": API_KEY
    }
    r = requests.get(BASE, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    return [a["title"] for a in data.get("articles", []) if a.get("title")]
