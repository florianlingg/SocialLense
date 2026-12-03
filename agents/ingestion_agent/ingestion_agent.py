import os
import json
import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader
from crewai import Agent, Task, Crew, LLM

load_dotenv()

CSV_PATH = "agents/ingestion_agent/csv1_raw.csv"
CSV_COLUMNS = [
    "Platform", "Community", "Post ID", "Topic", "Type",
    "Original Post", "Reply To", "User", "Date", "Time", "Content"
]

ingestion_llm = LLM(
    model="gemini/gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.0
)

ingestion_agent = Agent(
    role="Data-Ingestion & Preprocessing Specialist",
    goal="Extrahiere Social-Media-Beiträge exakt aus PDF-Texten in ein valides JSON-Array.",
    backstory="Du bist ein präziser Daten-Ingenieur. Du gibst ausschließlich valides JSON zurück.",
    llm=ingestion_llm,
    verbose=False  # Terminal bleibt übersichtlich und schnell
)

def save_and_deduplicate(raw_llm_output: str) -> str:
    clean_json = (
        raw_llm_output.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    start = clean_json.find("[")
    end = clean_json.rfind("]") + 1
    if start != -1 and end > start:
        clean_json = clean_json[start:end]

    records = json.loads(clean_json)
    new_df = pd.DataFrame(records)

    for col in CSV_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = ""
    new_df = new_df[CSV_COLUMNS].astype(str).fillna("")

    if os.path.exists(CSV_PATH):
        existing_df = pd.read_csv(CSV_PATH, dtype=str).fillna("")
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        before = len(combined_df)
        combined_df = combined_df.drop_duplicates(subset=["Post ID"], keep="last")
        removed = before - len(combined_df)
    else:
        combined_df = new_df
        removed = 0

    combined_df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    return f"Gesamt in {CSV_PATH}: {len(combined_df)} Zeilen ({removed} Dubletten bereinigt)."

def run_ingestion(pdf_path: str, max_pages: int | None = None, pages_per_chunk: int = 3) -> str:
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    limit = min(total_pages, max_pages) if max_pages else total_pages
    print(f"Starte Verarbeitung von {limit} (von {total_pages}) Seiten in {pages_per_chunk}er-Blöcken...")

    last_status = ""
    for start_page in range(0, limit, pages_per_chunk):
        end_page = min(start_page + pages_per_chunk, limit)
        chunk_text = "\n".join(reader.pages[i].extract_text() or "" for i in range(start_page, end_page))
        print(f"-> Verarbeite Seiten {start_page + 1} bis {end_page}...")

        task = Task(
            description=f"""
            Zerlege den folgenden PDF-Text in einzelne Beiträge (Ausgangspost + jede Antwort).
            Gib AUSSCHLIESSLICH ein valides JSON-Array zurück (keinen Text davor oder danach!).
            Jedes Objekt im Array MUSS exakt diese 11 Keys haben:
            - "Platform": z.B. "Reddit", "Kununu" oder "Finanztip"
            - "Community": z.B. "Finanzen" (ohne 'r/')
            - "Post ID": z.B. "T001-P" oder "C00014"
            - "Topic": Titel des Threads
            - "Type": "Ausgangspost" oder "Antwort"
            - "Original Post": Post-ID des Ausgangsposts (z.B. "T001-P")
            - "Reply To": Post-ID, auf die geantwortet wird (bei Ausgangspost leer lassen "")
            - "User": Benutzername ohne 'u/'
            - "Date": Datum im Format TT.MM.JJJJ
            - "Time": Uhrzeit im Format HH:MM
            - "Content": Der wortwörtliche, unveränderte Beitragstext

            PDF-TEXT:
            {chunk_text}
            """,
            expected_output="Ein valides JSON-Array mit allen Beiträgen.",
            agent=ingestion_agent
        )

        crew = Crew(agents=[ingestion_agent], tasks=[task], verbose=False)
        result = str(crew.kickoff())
        last_status = save_and_deduplicate(result)
        print(f"   Fertig: {last_status}")

    return last_status

if __name__ == "__main__":
    print(run_ingestion("agents/ingestion_agent/test.pdf", max_pages=None, pages_per_chunk=5))

