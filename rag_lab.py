import json
import os

import fitz
import numpy as np
import requests
import torch
from google import genai
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient
from sentence_transformers import SentenceTransformer

from rag_prompts import build_prompt, run_rag_experiments

# define data source and destination
## the document origin destination from which document will be downloaded 
pdf_url = "https://www.iab.org.pl/wp-content/uploads/2024/04/Przewodnik-po-sztucznej-inteligencji-2024_IAB-Polska.pdf"
## local destination of the document
file_name = "Przewodnik-po-sztucznej-inteligencji-2024_IAB-Polska.pdf"
## local destination of the processed document 
file_json = "Przewodnik-po-sztucznej-inteligencji-2024_IAB-Polska.json"
## local destination of the embedded pages of the document
embeddings_json = "Przewodnik-po-sztucznej-inteligencji-2024_IAB-Polska-Embeddings.json"
## local destination of all above local required files
data_dir = "./data"

# Milvus
host = "localhost"
port = "19530"
COLLECTION_NAME = "rag_texts_and_embeddings"
VECTOR_LENGTH = 768  # check the dimensionality for Silver Retriever Base (v1.1) model

# Embedding model
model_name = "ipipan/silver-retriever-base-v1.1"

#Gemini
MODEL = "gemini-2.5-flash"

# Flagi (przyspieszają ponowne uruchomienia)
RUN_DOWNLOAD = False
RUN_EXTRACT = False
RUN_EMBED = False
RUN_MILVUS_SETUP = False
RUN_INSERT = False
RUN_RAG_DEMO = True

milvus_client = MilvusClient(host=host, port=port)

# Schema + kolekcja + indeks
id_field = FieldSchema(
    name="id", dtype=DataType.INT64, is_primary=True, description="Primary id"
)
text = FieldSchema(
    name="text", dtype=DataType.VARCHAR, max_length=4096, description="Page text"
)
embedding_text = FieldSchema(
    "embedding",
    dtype=DataType.FLOAT_VECTOR,
    dim=VECTOR_LENGTH,
    description="Embedded text",
)

fields = [id_field, text, embedding_text]

schema = CollectionSchema(
    fields=fields,
    auto_id=True,
    enable_dynamic_field=True,
    description="RAG Texts collection",
)


def setup_milvus_collection():
    milvus_client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
    )

    index_params = milvus_client.prepare_index_params()

    index_params.add_index(
        field_name="embedding",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 4, "efConstruction": 64},  # lower values for speed
    )

    milvus_client.create_index(
        collection_name=COLLECTION_NAME,
        index_params=index_params,
    )
    # checkout our collection
    print(milvus_client.list_collections())
    # describe our collection
    print(milvus_client.describe_collection(COLLECTION_NAME))


# download data
def download_pdf_data(pdf_url: str, file_name: str) -> None:
    response = requests.get(pdf_url, stream=True)
    response.raise_for_status()
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, file_name), "wb") as file:
        for block in response.iter_content(chunk_size=1024):
            if block:
                file.write(block)


# prepare data
def extract_pdf_text(file_name, file_json):
    document = fitz.open(os.path.join(data_dir, file_name))
    pages = []

    for page_num in range(len(document)):
        page = document.load_page(page_num)
        page_text = page.get_text()
        pages.append({"page_num": page_num, "text": page_text})

    with open(os.path.join(data_dir, file_json), "w") as file:
        json.dump(pages, file, indent=4, ensure_ascii=False)


# vectorize data
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(model_name, device=device)


def generate_embeddings(file_json, embeddings_json, model):
    pages = []
    with open(os.path.join(data_dir, file_json), "r") as file:
        data = json.load(file)

    for page in data:
        pages.append(page["text"])

    embeddings = model.encode(pages)

    embeddings_paginated = []
    for page_num in range(len(embeddings)):
        embeddings_paginated.append({"page_num": page_num, "embedding": embeddings[page_num].tolist()})

    with open(os.path.join(data_dir, embeddings_json), "w") as file:
        json.dump(embeddings_paginated, file, indent=4, ensure_ascii=False)


# Insert do Milvus
def insert_embeddings(file_json, embeddings_json, client=milvus_client):
    rows = []
    with open(os.path.join(data_dir, file_json), "r") as t_f, open(os.path.join(data_dir, embeddings_json), "r") as e_f:
        text_data, embedding_data = json.load(t_f), json.load(e_f)
        text_data =  list(map(lambda d: d["text"], text_data))
        embedding_data = list(map(lambda d: d["embedding"], embedding_data))
        
        for page, (text, embedding) in enumerate(zip(text_data, embedding_data)):
            rows.append({"text":text, "embedding": embedding})

    client.insert(collection_name="rag_texts_and_embeddings", data=rows)



# search
def search(model, query, client=milvus_client):
    embedded_query = model.encode(query).tolist()
    result = client.search(
        collection_name="rag_texts_and_embeddings", 
        data=[embedded_query], 
        limit=1,
        search_params={"metric_type": "L2"},
        output_fields=["text"]
    )
    return result


def context_from_search_result(result) -> str:
    """Wyciąga tekst strony z odpowiedzi MilvusClient.search."""
    if not result or not result[0]:
        return ""
    hit = result[0][0]
    entity = hit.get("entity") or {}
    return entity.get("text") or hit.get("text") or ""


# Gemini API
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_KEY)


def generate_response(prompt: str):
    try:
         # Send request to Gemini 2.5 Flash API and get the response
        response = gemini_client.models.generate_content(
            model=MODEL,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        print(f"Error generating response: {e}")
        return None


def rag(model, query: str, style: str = "default") -> str:
    search_result = search(model, query)
    context = context_from_search_result(search_result)
    if not context.strip():
        return "Brak trafienia w bazie wektorowej — nie można zbudować RAG."
    prompt = build_prompt(context, query, style=style)
    answer = generate_response(prompt)
    return answer or "Brak odpowiedzi z Gemini."


# Pipeline
def main() -> None:
    if RUN_DOWNLOAD:
        print("Pobieranie PDF...")
        download_pdf_data(pdf_url, file_name)

    if RUN_EXTRACT:
        print("Ekstrakcja stron...")
        extract_pdf_text(file_name, file_json)

    if RUN_EMBED:
        print("Embedding stron (może chwilę potrwać)...")
        generate_embeddings(file_json, embeddings_json, model)

    if RUN_MILVUS_SETUP:
        print("Konfiguracja kolekcji Milvus...")
        setup_milvus_collection()

    if RUN_INSERT:
        print("Insert do Milvus...")
        insert_embeddings(file_json, embeddings_json)

    milvus_client.load_collection(COLLECTION_NAME)

    # Tylko search
    print("\n=== Search (bez LLM) ===")
    result = search(model, query="Czym jest sztuczna inteligencja")
    print(result)

    if not RUN_RAG_DEMO:
        return

    if not GEMINI_KEY:
        print("\nBrak GEMINI_API_KEY — pomiń RAG, ustaw: export GEMINI_API_KEY=...")
        return

    # Pełny RAG + eksperymenty z promptem (lab krok 5–6, prompty w rag_prompts.py)
    run_rag_experiments(model, rag)


if __name__ == "__main__":
    main()