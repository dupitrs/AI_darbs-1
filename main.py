import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from huggingface_hub import InferenceClient

# Konfig ielāde
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_MODEL = os.getenv("HF_SUMMARIZATION_MODEL", "facebook/bart-large-cnn").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
if not OPENAI_API_KEY:
    raise ValueError("Trūkst OPENAI_API_KEY .env failā.")
if not HF_TOKEN:
    raise ValueError("Trūkst HF_TOKEN .env failā.")

# Klienti izveide
oa = OpenAI(api_key=OPENAI_API_KEY)
hf = InferenceClient(token=HF_TOKEN, model=HF_MODEL)

# Palīgfunkcijas
def read_textfile(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fails nav atrasts: {p}")
    if p.suffix.lower() != ".txt":
        raise ValueError("Lūdzu lieto .txt failu.")
    t = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not t:
        raise ValueError("Teksta fails ir tukšs.")
    return t

def chunk(text: str, max_chars: int = 2800):
    for i in range(0, len(text), max_chars):
        yield text[i:i+max_chars]

# Kopsavilkums
def hf_summarize_long(text: str) -> str:
    parts = []
    for piece in chunk(text):
        s = hf.summarization(piece)
        parts.append(s.summary_text.strip())
    if len(parts) == 1:
        return parts[0]
    merged = "\n".join(f"- {p}" for p in parts)
    final = hf.summarization(
        "Apvieno šos punktus vienā skaidrā, 5–8 punktu kopsavilkumā latviski:\n" + merged
    )
    return final.summary_text.strip()

# OpenAI 
def openai_chat(system: str, user: str) -> str:
    resp = oa.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()

# Galvenā funkcija
def main():
    input_file = "ievadestxt.txt"
    text = read_textfile(input_file)

    print("[1/3] Kopsavilkums (HF)…")
    summary = hf_summarize_long(text)
    print("\n--- Kopsavilkums ---\n" + summary)

    print("\n[2/3] Atslēgvārdi (OpenAI)…")
    kw_prompt = (
        "Izveido 10 atslēgvārdus (viens vārds vai īsa frāze) par šo tekstu latviski. "
        "Atgriez tikai komatsarakstu bez paskaidrojumiem.\n\n" + text[:8000]
    )
    keywords = openai_chat(
        "Tu ģenerē īsus, precīzus atslēgvārdus latviešu valodā.",
        kw_prompt
    )
    print("\n--- Atslēgvārdi ---\n" + keywords)

    print("\n[3/3] Jautājumi (OpenAI)…")
    q_prompt = (
        "Par zemāk esošo tekstu izveido 5 testveida jautājumus latviski. "
        "Katram jautājumam 4 varianti (A–D) un lauks 'pareizā_atbilde' (A/B/C/D). "
        "Atgriez derīgu JSON masīvu.\n\n" + text[:8000]
    )
    q_json = openai_chat(
        "Tu esi mācību palīgs, kas veido viennozīmīgus testus ar 4 variantiem.",
        q_prompt
    )

    try:
        questions = json.loads(q_json)
    except Exception:
        questions = None

    print("\n--- Jautājumi ---")
    if isinstance(questions, list):
        for i, q in enumerate(questions, 1):
            print(f"\n{i}. {q.get('jautajums','')}")
            print(f"   A) {q.get('A','')}")
            print(f"   B) {q.get('B','')}")
            print(f"   C) {q.get('C','')}")
            print(f"   D) {q.get('D','')}")
            print(f"   Pareizā atbilde: {q.get('pareizā_atbilde','')}")
    else:
        print(q_json)  # ja JSON nav derīgs, parāda visu tekstu

    outdir = Path("rezultati")
    outdir.mkdir(exist_ok=True)
    (outdir / "kopsavilkums.txt").write_text(summary, encoding="utf-8")
    (outdir / "atslegvardi.txt").write_text(keywords, encoding="utf-8")
    if isinstance(questions, list):
        (outdir / "jautajumi.json").write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        (outdir / "jautajumi_raw.txt").write_text(q_json, encoding="utf-8")

    print("\n✅ Gatavs! Rezultāti saglabāti mapē: rezultati/")

if __name__ == "__main__":
    main()
