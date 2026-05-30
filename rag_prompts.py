from collections.abc import Callable
from typing import Any

# Zapytania testowe
CONTENT_QUERIES = [
    "Czym jest sztuczna inteligencja?",
    "Jakie są główne zastosowania AI w marketingu?",
]

HALLUCINATION_QUERY = "Kto wygrał mundial 1998?"

# Przykładowe style promptów
EXPERIMENT_STYLES = ["default", "pirate", "short", "reviewer"]

PROMPT_INSTRUCTIONS: dict[str, str] = {
    # Language: polski + grounded
    "default": (
        "Odpowiedz po polsku wyłącznie na podstawie kontekstu. "
        "Jeśli kontekst nie zawiera odpowiedzi, napisz wprost: "
        "'Brak informacji w dostarczonym fragmencie.'"
    ),
    # Style: pirate
    "pirate": (
        "Odpowiedz jak pirat (Arr, matey), ale TYLKO z faktów z kontekstu. "
        "Brak informacji = powiedz, że w skarbnicach wiedzy nie ma tej odpowiedzi."
    ),
    # Style: recenzent
    "reviewer": (
        "Jesteś sceptycznym recenzentem. Przy każdym twierdzeniu dodaj etykietę "
        "[supported] lub [unsupported by context]. Nie dodawaj faktów spoza kontekstu."
    ),
    # Style: krótkie odpowiedzi max 50 słów
    "short": (
        "Maksymalnie 50 słów. Tylko fakty z kontekstu. "
        "Brak odpowiedzi = jedno zdanie odmowy."
    ),
}


def build_prompt(context: str, query: str, style: str = "default") -> str:
    instructions = PROMPT_INSTRUCTIONS.get(style, PROMPT_INSTRUCTIONS["default"])
    return f"""{instructions}

Kontekst (fragment PDF):
{context}

Pytanie użytkownika: {query}
"""


def run_rag_experiments(
    model: Any,
    rag_fn: Callable[..., str],
):
    test_query = CONTENT_QUERIES[0]

    print("\n" + "=" * 60)
    print("RAG - różne style promptu")
    print("=" * 60)
    for style in EXPERIMENT_STYLES:
        print(f"\n--- STYL: {style} | pytanie: {test_query} ---")
        print(rag_fn(model, test_query, style=style))

    print("\n" + "=" * 60)
    print("RAG — zapytania merytoryczne (styl: default)")
    print("=" * 60)
    for q in CONTENT_QUERIES:
        print(f"\n--- Pytanie: {q} ---")
        print(rag_fn(model, q, style="default"))

    print("\n" + "=" * 60)
    print("Halucynacje próbka (styl: default)")
    print("=" * 60)
    print(f"\n--- Pytanie: {HALLUCINATION_QUERY} ---")
    print(rag_fn(model, HALLUCINATION_QUERY, style="default"))
    print("=" * 60)
