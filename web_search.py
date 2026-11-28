import re
import sys
import gc

SEARCH_TRIGGERS = [
    r"\b(berita|news|terbaru|latest|update|hari ini|today|sekarang)\b",
    r"\b(cuaca|weather|suhu|hujan)\b",
    r"\b(harga|price|kurs|berapa harga)\b",
    r"\b(kapan rilis|release date|jadwal|schedule|skor|hasil pertandingan)\b",
    r"\b(cariin|carikan|search|google|cek di internet|look up|find out)\b",
    r"\b(siapa pemenang|who won|apa itu|who is|what happened|berapa)\b",
    r"(最新|ニュース|天気|調べて|検索|いくら|いつ)",
]

def needs_search(text: str) -> bool:
    clean = text.strip().lower()
    if clean.startswith("!search "):
        return True
    if re.search(r"\b(jam berapa|what time|今何時)\b", clean):
        return False
    return any(re.search(pattern, clean) for pattern in SEARCH_TRIGGERS)

def clean_search_query(text: str) -> str:
    """Membuang panggilan nama & basa-basi setelah tanda tanya agar query fokus."""
    q = text.strip()
    if q.lower().startswith("!search "):
        q = q[8:].strip()
    # Hapus sapaan "liana" di awal/akhir
    q = re.sub(r"^(hey\s+|hi\s+|halo\s+)?liana[,:\s]*", "", q, flags=re.IGNORECASE)
    # Jika ada tanda tanya (misal: "whats the weather in bandung? if its raining..."), ambil kalimat tanyanya saja
    if "?" in q:
        q = q.split("?")[0].strip()
    return q

def search_web(query: str, max_results: int = 3) -> str:
    try:
        from ddgs import DDGS
        clean_q = clean_search_query(query)
        with DDGS() as ddgs:
            results = list(ddgs.text(clean_q, max_results=max_results))
        
        if not results:
            return ""
        
        formatted = []
        for idx, r in enumerate(results, 1):
            title = r.get("title", "")
            body = r.get("body", "")
            formatted.append(f"{idx}. {title}: {body}")
        
        return "\n".join(formatted)
    except Exception as e:
        print(f"[WebSearch Error] {e}")
        return ""

def unload_search_module():
    targets = [m for m in sys.modules if m == "web_search" or m.startswith("ddgs")]
    for mod in targets:
        sys.modules.pop(mod, None)
    gc.collect()