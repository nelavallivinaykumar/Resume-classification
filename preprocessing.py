import re
import spacy

# Load spacy model for lemmatisation and stop words
nlp = spacy.load("en_core_web_sm")

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE   = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|in|org|net)/\S*)")
PHONE_RE = re.compile(r"(\+?\d[\d\s().-]{7,}\d)")

TECH_TERMS = [  # (pattern, replacement) — order matters
    (r"c\+\+", " cplusplus "), (r"c#", " csharp "), (r"\.net\b", " dotnet "),
    (r"asp\.net", " aspdotnet "), (r"pl\s*/\s*sql", " plsql "), (r"t-sql", " tsql "),
    (r"ms[\s-]?sql(\s*server)?", " sqlserver "), (r"sql\s+server", " sqlserver "),
    (r"node\.?js", " nodejs "), (r"react\.?js", " react "), (r"vue\.?js", " vuejs "),
    (r"next\.?js", " nextjs "), (r"express\.?js", " expressjs "), (r"angular\.?js", " angularjs "),
    (r"html5", " html "), (r"css3", " css "), (r"es6", " es6 "),
    (r"power\s*bi", " powerbi "), (r"people\s*soft", " peoplesoft "),
    (r"rest\s*ful|rest\s+apis?", " restapi "), (r"ci\s*/\s*cd", " cicd "),
]
TECH_RE = [(re.compile(p), r) for p, r in TECH_TERMS]

RESUME_STOPWORDS = {
    "resume", "curriculum", "vitae", "cv", "name", "email", "mail", "phone", "mobile", "contact",
    "address", "objective", "summary", "profile", "career", "professional", "experience",
    "experienced", "year", "years", "month", "months", "date", "present", "till", "current",
    "company", "organization", "organisation", "client", "project", "projects", "role", "roles",
    "responsibility", "responsibilities", "responsible", "duty", "duties", "work", "worked",
    "working", "skill", "skills", "technical", "knowledge", "good", "strong", "excellent",
    "ability", "able", "involve", "involved", "use", "used", "using", "include", "including",
    "etc", "like", "well", "also", "various", "different", "new", "team", "member", "pvt", "ltd",
    "limited", "private", "technologies", "technology", "solution", "solutions", "india",
    "hyderabad", "bangalore", "bengaluru", "chennai", "pune", "mumbai", "delhi", "noida",
    "university", "college", "school", "board", "degree", "bachelor", "master", "btech", "mtech",
    "personal", "detail", "details", "declaration", "hereby", "declare", "true", "best",
    "belief", "place", "father", "gender", "male", "female", "marital", "status", "married",
    "single", "nationality", "indian", "language", "languages", "known", "birth", "dob",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec",
}
STOPWORDS = nlp.Defaults.stop_words | RESUME_STOPWORDS

def name_tokens(file_name: str) -> set:
    # Tokens from the file name that are likely the candidate's name (PII), e.g. 'Ganesh', 'Alladi'.
    stem = re.sub(r"\.(docx?|pdf)$", "", file_name, flags=re.I)
    stem = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)          # split CamelCase names
    toks = set(re.findall(r"[A-Za-z]{3,}", stem.lower()))
    role_words = {"peoplesoft", "admin", "fscm", "finance", "dba", "react", "reactjs", "developer",
                  "dev", "sql", "workday", "resume", "hexaware", "musquare", "technologies", "internship",
                  "senior", "hcm", "consultant", "lead", "software", "engineer", "java", "net"}
    toks = toks - role_words
    compact = "".join(sorted(toks, key=len, reverse=True))  # e.g. 'rajupavanakumari'
    return toks, compact

def is_name_token(w, names):
    toks, compact = names
    return w in toks or (len(w) >= 4 and w in compact)

def basic_clean(text: str, file_name: str = "") -> str:
    # PII removal + normalisation, *before* lemmatisation.
    t = EMAIL_RE.sub(" ", text)
    t = URL_RE.sub(" ", t)
    t = PHONE_RE.sub(" ", t)
    t = t.lower()
    for pat, rep in TECH_RE:
        t = pat.sub(rep, t)
    t = re.sub(r"[^a-z\s]", " ", t)                 # numbers, punctuation, special chars
    names = name_tokens(file_name)
    t = " ".join(w for w in t.split() if not is_name_token(w, names))
    return re.sub(r"\s+", " ", t).strip()

def lemmatize_docs(texts):
    out = []
    for doc in nlp.pipe(texts, batch_size=16):
        toks = [tok.lemma_ for tok in doc
                if tok.is_alpha and len(tok) >= 2 and tok.lower_ not in STOPWORDS]
        out.append(" ".join(t for t in toks if t not in STOPWORDS and len(t) >= 2))
    return out

