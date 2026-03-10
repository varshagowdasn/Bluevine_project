"""
Bluevine Case Study - Open Library Books Analysis
Author: Solution script
Description: Fetches book data from Open Library API for a list of ISBNs,
             caches the data locally, and answers 12 analytical questions
             using pandas.
"""

import json
import os
import re
import time
import requests
import pandas as pd
from collections import Counter
import dotenv


# Configuration

dotenv.load_dotenv()
ISBN_FILE = os.getenv("ISBN_FILE", "books-isbns.txt")
CACHE_FILE = os.getenv("CACHE_FILE", "books_cache.json")
API_TIMEOUT = 2          # seconds per request before giving up
API_DELAY   = 0.05       # small delay between requests (seconds)


# 1. Data Acquisition

def load_isbns(path: str) -> list[str]:
    """Read ISBNs from a plain-text file (one per line)."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def fetch_book(isbn: str, session: requests.Session) -> dict | None:
    """
    Fetch a single book record from the Open Library Books API.
    Returns the raw JSON dict, or None when the ISBN is not found / times out.
    """
    url = f"https://openlibrary.org/api/books?bibkeys=ISBN:{isbn}&format=json&jscmd=data"
    try:
        resp = session.get(url, timeout=API_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        key  = f"ISBN:{isbn}"
        return data.get(key)          # None when ISBN is missing in OL
    except Exception:
        return None


def fetch_all_books(isbns: list[str]) -> dict:
    """
    Fetch every ISBN, returning a mapping  {isbn: record_or_None}.
    If a local cache exists it is used instead of hitting the API.
    """
    if os.path.exists(CACHE_FILE):
        print(f"[INFO] Loading data from cache '{CACHE_FILE}' ...")
        with open(CACHE_FILE) as f:
            return json.load(f)

    print(f"[INFO] Cache not found – fetching {len(isbns)} ISBNs from Open Library ...")
    raw: dict = {}
    session = requests.Session()

    for i, isbn in enumerate(isbns, 1):
        raw[isbn] = fetch_book(isbn, session)
        if i % 50 == 0:
            print(f"  ... fetched {i}/{len(isbns)}")
        time.sleep(API_DELAY)

    with open(CACHE_FILE, "w") as f:
        json.dump(raw, f, indent=4)
    print(f"[INFO] Data saved to '{CACHE_FILE}'.")
    return raw

# 2. Data Parsing → pandas DataFrame


def extract_record(isbn: str, data: dict) -> dict:
    """
    Flatten one Open Library record into a plain dict suitable for a
    DataFrame row.  Every field is made robust to missing values.
    """
    def safe_list_of_names(items):
        """[{"name": "X"}, ...] → ["X", ...]"""
        if not items:
            return []
        return [i.get("name", "") for i in items if isinstance(i, dict)]

    def safe_identifiers(data):
        return data.get("identifiers", {})

    title       = data.get("title", "").strip()
    authors     = safe_list_of_names(data.get("authors"))
    publishers  = safe_list_of_names(data.get("publishers"))

    # Goodreads id lives inside identifiers.goodreads
    identifiers = safe_identifiers(data)
    goodreads   = identifiers.get("goodreads", [])

    # Page count
    pages = data.get("number_of_pages")

    # Publish date – stored as a free-form string like "January 1, 1999" or "1999"
    publish_date = data.get("publish_date", "")

    # Description can be a plain string or {"type": ..., "value": "..."}
    desc = data.get("notes") or data.get("description") or ""
    if isinstance(desc, dict):
        desc = desc.get("value", "")

    # First sentence
    first_sentence = data.get("first_sentence", {})
    if isinstance(first_sentence, dict):
        first_sentence = first_sentence.get("value", "")
    elif not isinstance(first_sentence, str):
        first_sentence = ""


    last_modified = data.get("last_modified", {})
    if isinstance(last_modified, dict):
        last_modified = last_modified.get("value", "")

    return {
        "isbn":           isbn,
        "title":          title,
        "authors":        authors,           # list of strings
        "publishers":     publishers,        # list of strings
        "goodreads":      goodreads,         # list of ids (may be empty)
        "pages":          pages,             # int or None
        "publish_date":   publish_date,      # raw string
        "description":    desc,
        "first_sentence": first_sentence,
        "last_modified":  last_modified,     # ISO-ish datetime string
    }


def build_dataframe(raw: dict) -> pd.DataFrame:
    """
    Turn the {isbn: record} mapping into a DataFrame.
    ISBNs that returned None (not found) are dropped.
    """
    rows = []
    for isbn, data in raw.items():
        if data is None:
            continue
        rows.append(extract_record(isbn, data))
    df = pd.DataFrame(rows)
    return df


#data helpers

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

def parse_year(s: str) -> int | None:
    """Extract a 4-digit year from a free-form date string."""
    m = re.search(r'\b(1[0-9]{3}|2[0-9]{3})\b', str(s))
    return int(m.group()) if m else None


def parse_month(s: str) -> int | None:
    """
    Extract a month (1-12) from a free-form date string.
    Handles 'January 1999', 'Jan 1999', '01/1999', '1999-01', etc.
    """
    s = str(s)
    # Numeric month in ISO-ish or slash formats: 2001-03, 03/2001, 2001/03
    m = re.search(r'\b(0?[1-9]|1[0-2])[/-](1[0-9]{3}|2[0-9]{3})\b', s)
    if m:
        return int(m.group(1))
    m = re.search(r'\b(1[0-9]{3}|2[0-9]{3})[/-](0?[1-9]|1[0-2])\b', s)
    if m:
        return int(m.group(2))
    
    for abbr, num in MONTH_MAP.items():
        if re.search(r'\b' + abbr, s.lower()):
            return num
    return None


# Answer the Questions
def answer_questions(df: pd.DataFrame, out_file) -> None:

    def log(msg=""):
        print(msg)
        out_file.write(msg + "\n")

    # Normalise title for de-duplication (lower-case, stripped)
    df["title_norm"] = df["title"].str.lower().str.strip()

    # Year and month parsed from the raw publish_date string
    df["pub_year"]  = df["publish_date"].apply(parse_year)
    df["pub_month"] = df["publish_date"].apply(parse_month)

    # Year of last_modified (for Q10)
    df["mod_year"] = df["last_modified"].apply(parse_year)

    # ── Q1: How many different books are in the list? 
    # "Different" means different title (case-insensitive), per the instructions.
    num_books = df["title_norm"].nunique()
    log(f"Q1  | Number of different books: {num_books}")

    # ── Q2: Book with the most different ISBNs 
    isbn_counts = df.groupby("title_norm")["isbn"].count()
    top_title_norm = isbn_counts.idxmax()
    # Retrieve a representative display title
    top_title = df.loc[df["title_norm"] == top_title_norm, "title"].iloc[0]
    log(f"Q2  | Book with most ISBNs: '{top_title}' ({isbn_counts.max()} ISBNs)")

    # ── Q3: Books without a goodreads id 
    # Work at the unique-title level; a title "has" a goodreads id if at least
    # one of its ISBN rows carries one.
    def has_goodreads(series):
        return series.apply(lambda lst: len(lst) > 0).any()

    title_goodreads = (
        df.groupby("title_norm")["goodreads"]
        .apply(has_goodreads)
    )
    no_goodreads = (~title_goodreads).sum()
    log(f"Q3  | Books without a Goodreads id: {no_goodreads}")

    # ── Q4: Books with more than one author 
    first_per_title = df.drop_duplicates(subset="title_norm", keep="first")
    multi_author = first_per_title["authors"].apply(lambda a: len(a) > 1).sum()
    log(f"Q4  | Books with more than one author: {multi_author}")

    # ── Q5: Number of books per publisher 
    publisher_df = (
        first_per_title
        .explode("publishers")
        .dropna(subset=["publishers"])
    )
    publisher_df = publisher_df[publisher_df["publishers"].str.strip() != ""]
    books_per_pub = (
        publisher_df
        .groupby("publishers")["title_norm"]
        .nunique()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"publishers": "publisher", "title_norm": "book_count"})
    )
    log("Q5  | Number of books per publisher (top 20 shown):")
    log(books_per_pub.head(20).to_string(index=False))

    # ── Q6: Median number of pages ────────────────────────────────────────────
    pages_series = first_per_title["pages"].dropna()
    median_pages = pages_series.median()
    log(f"Q6  | Median number of pages: {median_pages}")

    # ── Q7: Month with most published books ───────────────────────────────────
    month_counts = (
        first_per_title["pub_month"]
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
    )
    if not month_counts.empty:
        top_month_num = month_counts.idxmax()
        import calendar
        top_month_name = calendar.month_name[top_month_num]
        log(f"Q7  | Month with most published books: {top_month_name} ({month_counts.max()} books)")
    else:
        log("Q7  | Could not determine month (no month data available).")

    # ── Q8: Longest word in descriptions / first sentences ───────────────────
    def extract_words(text):
        return re.findall(r"[a-zA-Z'-]+", str(text))

    all_words: list[tuple[str, str]] = []   # (word, title)
    for _, row in first_per_title.iterrows():
        combined = row["description"] + " " + row["first_sentence"]
        for w in extract_words(combined):
            # Strip leading/trailing apostrophes/hyphens that aren't really part of the word
            w_clean = w.strip("'-")
            if w_clean:
                all_words.append((w_clean, row["title"]))

    if all_words:
        max_len = max(len(w) for w, _ in all_words)
        longest = [(w, t) for w, t in all_words if len(w) == max_len]
        # De-duplicate (same word may appear in multiple books)
        seen = set()
        unique_longest = []
        for w, t in longest:
            key = w.lower()
            if key not in seen:
                seen.add(key)
                unique_longest.append((w, t))
        for w, t in unique_longest:
            log(f"Q8  | Longest word: '{w}' ({len(w)} chars) — in book: '{t}'")
    else:
        log("Q8  | No description/first-sentence text found.")

    # ── Q9: Last book published in the list ───────────────────────────────────
    has_year = first_per_title.dropna(subset=["pub_year"])
    if not has_year.empty:
        last_row = has_year.loc[has_year["pub_year"].idxmax()]
        log(f"Q9  | Last published book: '{last_row['title']}' ({int(last_row['pub_year'])})")
    else:
        log("Q9  | Could not determine (no year data).")

    # ── Q10: Year of the most recently updated entry ──────────────────────────
    has_mod = df.dropna(subset=["mod_year"])
    if not has_mod.empty:
        most_recent_year = int(has_mod["mod_year"].max())
        log(f"Q10 | Year of most recently updated entry: {most_recent_year}")
    else:
        log("Q10 | Could not determine (no last_modified data).")

    # ── Q11: Second book of the author with the most titles ───────────────────
    # Step 1 – build a tidy (author, title, pub_year) table
    author_df = (
        first_per_title
        .explode("authors")
        .dropna(subset=["authors"])
    )
    author_df = author_df[author_df["authors"].str.strip() != ""]

    # Author with highest count of distinct titles
    titles_per_author = author_df.groupby("authors")["title_norm"].nunique()
    top_author = titles_per_author.idxmax()

    # All titles for that author, sorted by pub_year
    top_author_books = (
        author_df[author_df["authors"] == top_author]
        .drop_duplicates(subset="title_norm")
        .sort_values("pub_year")
        .reset_index(drop=True)
    )
    if len(top_author_books) >= 2:
        second_book = top_author_books.iloc[1]["title"]
        log(f"Q11 | Author with most titles: '{top_author}' ({titles_per_author.max()} titles)")
        log(f"Q11 | Their second published book: '{second_book}'")
    else:
        log(f"Q11 | Author '{top_author}' has fewer than 2 books with date data.")

    # ── Q12: (publisher, author) pair with most books ─────────────────────────
    pa_df = (
        first_per_title
        .explode("publishers")
        .explode("authors")
    )
    pa_df = pa_df[
        pa_df["publishers"].notna() & (pa_df["publishers"].str.strip() != "") &
        pa_df["authors"].notna()    & (pa_df["authors"].str.strip() != "")
    ]
    pa_counts = (
        pa_df
        .groupby(["publishers", "authors"])["title_norm"]
        .nunique()
        .reset_index()
        .rename(columns={"title_norm": "book_count"})
        .sort_values("book_count", ascending=False)
    )
    if not pa_counts.empty:
        top_pa = pa_counts.iloc[0]
        log(f"Q12 | Top (publisher, author) pair: ('{top_pa['publishers']}', '{top_pa['authors']}') "
            f"with {top_pa['book_count']} book(s)")
    else:
        log("Q12 | Could not determine (no publisher+author data).")



#main function
if __name__ == "__main__":
    answers_file = open("answers.txt", "w")

    def log_main(msg=""):
        print(msg)
        answers_file.write(msg + "\n")

    # 1. Load ISBNs
    isbns = load_isbns(ISBN_FILE)
    log_main(f"[INFO] Loaded {len(isbns)} ISBNs from '{ISBN_FILE}'.")

    # 2. Fetch / load from cache
    raw = fetch_all_books(isbns)
    found = sum(1 for v in raw.values() if v is not None)
    log_main(f"[INFO] Found data for {found}/{len(isbns)} ISBNs.\n")

    # 3. Build DataFrame
    df = build_dataframe(raw)
    log_main(f"[INFO] DataFrame shape: {df.shape}  (rows=ISBNs with data, cols=fields)\n")
    log_main("=" * 60)

    # 4. Answer the questions (pass file handle so answers are written too)
    answer_questions(df, answers_file)

    answers_file.close()
    print("answers.txt has been saved.")