import os
import json
import datetime
import requests
import feedparser
from bs4 import BeautifulSoup
from google import genai
from pydantic import BaseModel

# --- 1. VÕRUMAA AVALIKUD VEEBILEHED ---
WEB_SOURCES = [
    "https://vorukannel.ee/sundmused/",
    "https://voruvald.ee/sundmused",
    "https://rougevald.ee/sundmused",
    "https://antsla.ee/sundmused",
    "https://setomaa.ee/sundmused",
    "https://visitvoru.ee/sundmused",
    "https://vorulinnagalerii.ee/",
    "https://vastseliinalinnus.ee/sundmused/"
]

# --- 2. RSS-VOOD (sh Facebooki lehed nt RSS.app või FetchRSS kaudu) ---
RSS_SOURCES = [
    # Näide: lisa siia oma loodud Facebooki lehtede RSS-lingid
    # "https://rss.app/feeds/SINU_VORU_KANNEL_FB_FEED.xml",
    # "https://rss.app/feeds/SINU_ROUGE_RAHVAMAJA_FB_FEED.xml",
]

class Event(BaseModel):
    title: str
    date: str          # Formaat: YYYY-MM-DD
    time: str          # Formaat: HH:MM või "Määramata"
    location: str      # Nt "Võru Kannel", "Vastseliina linnus"
    municipality: str  # "Võru linn", "Võru vald", "Rõuge vald", "Antsla vald" või "Setomaa vald"
    category: str      # "Kontsert", "Teater", "Sport", "Näitus", "Kogukond", "Muu"
    description: str   # Lühikirjeldus (1-2 lauset)
    source_url: str

class EventList(BaseModel):
    events: list[Event]

def fetch_web_text(url: str) -> str:
    try:
        headers = {"User-Agent": "VorumaaEventsBot/1.0"}
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
            
        text = soup.get_text(separator="\n", strip=True)
        return text[:15000]
    except Exception as e:
        print(f"Viga veebilehe {url} lugemisel: {e}")
        return ""

def fetch_rss_text(feed_url: str) -> str:
    try:
        feed = feedparser.parse(feed_url)
        entries_text = []
        # Võtame viimased 15 postitust
        for entry in feed.entries[:15]:
            title = entry.get("title", "")
            summary = BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(strip=True)
            link = entry.get("link", feed_url)
            published = entry.get("published", "")
            entries_text.append(f"Postitus ({published}): {title} - {summary} [Link: {link}]")
        return "\n".join(entries_text)[:15000]
    except Exception as e:
        print(f"Viga RSS-voo {feed_url} lugemisel: {e}")
        return ""

def extract_events_with_ai(raw_texts: dict) -> list:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    today = datetime.date.today().isoformat()
    
    combined_input = ""
    for source, text in raw_texts.items():
        if text:
            combined_input += f"\n--- ALLIKAS: {source} ---\n{text}\n"

    prompt = f"""
    Oled Võrumaa sündmuste info koondaja. Tänane kuupäev on {today}.
    Analüüsi allolevaid veebilehtede ja sotsiaalmeedia RSS-voogude tekste ning eralda kõik tulevased Võrumaa sündmused.
    - Välista juba toimunud sündmused (varasemad kui {today}).
    - Välista tavalised uudised või teadaanded, mis ei ole konkreetse toimumisajaga sündmused.
    - Eemalda duplikaadid, kui sama sündmus on mitmes kohas.
    - Määra täpne omavalitsus (Võru linn, Võru vald, Rõuge vald, Antsla vald või Setomaa vald).
    - Kui tekstis (nt RSS postituses) on konkreetne sündmuse link, kasuta seda source_url väljal, muidu allika üldlinki.
    
    TEKSTID:
    {combined_input}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": EventList,
            "temperature": 0.1,
        },
    )
    
    parsed = json.loads(response.text)
    return parsed.get("events", [])

def main():
    print("Alustan Võrumaa sündmuste kogumist...")
    raw_texts = {}
    
    for url in WEB_SOURCES:
        print(f"Loen veebilehte: {url}")
        raw_texts[url] = fetch_web_text(url)

    for rss_url in RSS_SOURCES:
        print(f"Loen RSS-voogu: {rss_url}")
        raw_texts[rss_url] = fetch_rss_text(rss_url)

    events = extract_events_with_ai(raw_texts)
    events.sort(key=lambda x: x.get("date", "9999-12-31"))

    # Kellaaeg Eesti ajavööndi järgi (UTC+2 talveajal)
    est_time = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)

    output_data = {
        "last_updated": est_time.strftime("%Y-%m-%d %H:%M"),
        "count": len(events),
        "events": events
    }

    with open("events.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    print(f"Valmis! Salvestati {len(events)} sündmust faili events.json.")

if __name__ == "__main__":
    main()
