# Fashion Search: natural-language product search over a Myntra catalogue

A course project that answers shopping requests written in plain English. It retrieves products by meaning, re-ranks them, and has GPT-3.5 write a recommendation.

## Problem

Keyword filters handle "blue kurta" but struggle with a request such as "a versatile black leather jacket for different occasions, preferably XL". This notebook searches 14,214 catalogue entries by the meaning of their descriptions and returns a short, cited answer.

## Architecture

```mermaid
flowchart TD
    A[Myntra CSV<br/>14,214 products] --> B[Product descriptions]
    B -->|text-embedding-ada-002| C[(ChromaDB<br/>product collection)]
    Q[User query] --> D{Similar query<br/>in cache?<br/>distance <= 0.2}
    D -->|yes| E[Cached results]
    D -->|no| F[Vector search]
    C --> F
    F --> G[(ChromaDB<br/>query cache)]
    F --> H[Cross-encoder re-rank<br/>ms-marco-MiniLM-L-6-v2]
    E --> H
    H --> I[GPT-3.5 Turbo<br/>writes the answer]
    I --> J[Answer and product images]
```

## Setup

The notebook was written for Google Colab. These steps come from reading the code and have not been re-run.

1. Download the Myntra fashion dataset from Kaggle. TODO: add the exact dataset link.
2. In Google Drive, create `FashionSearchAI-MyntraDataset-main/` containing `Fashion Dataset v2.csv` and an `images/` folder.
3. Put your OpenAI API key in `GPT_API_Key_2.txt` in that folder. Never commit this file.
4. Open `Fashion_Search_AI_(Myntra_Dataset).ipynb` in Colab and run the cells in order. The first cell installs:

```bash
pip install pdfplumber tiktoken openai chromadb sentence-transformers
```

5. When asked, type a query.

Embedding the catalogue and generating answers both call the OpenAI API, which costs money. Package versions are not pinned.

## Demo

TODO: screenshot of a query and its retrieved products.

TODO: screenshot of the generated answer.

## What I learned / limitations

**What the run showed**

- For a query asking for the Ishin brand, vector search placed the Ishin outfit first, but the cross-encoder moved it to last of three. Re-ranking did not improve this result.

**Limitations**

- Only the description is embedded. The code looks for a `name` key, but the field is stored as `Name`, so product names are left out.
- Brand, price, colour and rating are stored as metadata but never used to filter results.
- The "semantic top 3" table sorts distance in descending order, which puts the weakest match first.
- The prompt passes a whole table to the model as text, and nothing checks the answer against the retrieved products.
- There is no evaluation set, so search quality is judged by eye.
- File paths are tied to one Google Drive layout.

**What I learned**

TODO: two or three points in your own words that you can explain in an interview.
