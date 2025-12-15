"""
Core logic: Handles OpenAI/Local switching, RAG, Library, and PDF parsing.
"""

import os
import json
import logging
import random
import smtplib
import requests
import feedparser
import numpy as np
import datetime
from io import BytesIO
from typing import List, Dict, Optional
from collections import Counter
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

# --- Imports for Features ---
from openai import OpenAI
from deep_translator import GoogleTranslator

# --- Conditional Imports (for Local Fallback) ---
try:
    from PyPDF2 import PdfReader
except ImportError: PdfReader = None
try:
    from sentence_transformers import SentenceTransformer
except ImportError: SentenceTransformer = None
try:
    import faiss
except ImportError: faiss = None
try:
    from transformers import pipeline
except ImportError: pipeline = None
try:
    import graphviz
except ImportError: graphviz = None
try:
    import speech_recognition as sr
except ImportError: sr = None
try:
    from gtts import gTTS
except ImportError: gTTS = None

# Load Environment
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# DATA STRUCTURES
# -------------------------------------------------------------------

class Paper:
    """Standardized Paper Object."""
    def __init__(self, paper_id: str, title: str, authors: List[str], year: int,
                 abstract: str, url: str, content: str = "",
                 complexity: str = "intermediate", intent: str = "learning", 
                 citation_count: int = 0):
        self.paper_id = paper_id
        self.title = title
        self.authors = authors
        self.year = year
        self.abstract = abstract
        self.url = url
        self.content = content
        self.complexity = complexity
        self.intent = intent
        self.citation_count = citation_count

    def to_dict(self): return self.__dict__
    
    @classmethod
    def from_dict(cls, data): return cls(**data)

# -------------------------------------------------------------------
# INTELLIGENCE LAYER (OpenAI + Local Fallback)
# -------------------------------------------------------------------

class AIService:
    """Hybrid Service: Uses OpenAI if key exists, else Local Models."""
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.use_openai = False
        self.client = None
        
        # 1. Try OpenAI
        if self.api_key:
            try:
                self.client = OpenAI(api_key=self.api_key)
                self.use_openai = True
                logger.info("✅ OpenAI active (GPT-4o-mini)")
            except Exception as e:
                logger.error(f"❌ OpenAI Init failed: {e}")

        # 2. Setup Local Fallback
        self.local_embedder = None
        self.local_qa = None
        self.local_sum = None
        
        if not self.use_openai:
            logger.warning("⚠️ Using Local Models (Slower)")
            if SentenceTransformer:
                self.local_embedder = SentenceTransformer("all-MiniLM-L6-v2")
            if pipeline:
                self.local_qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
                self.local_sum = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

    def embed(self, text: str) -> List[float]:
        """Generates vector embeddings."""
        if self.use_openai:
            # OpenAI Small Embedding (1536 dim)
            text = text.replace("\n", " ")
            return self.client.embeddings.create(input=[text], model="text-embedding-3-small").data[0].embedding
        elif self.local_embedder:
            # Local Embedding (384 dim)
            return self.local_embedder.encode([text])[0].tolist()
        return [0.0] * 384

    def chat(self, context: str, question: str, lang: str = "English") -> str:
        """RAG Generation / Chat."""
        if self.use_openai:
            # Native Multilingual Support
            sys_msg = (f"You are a Research Assistant. Answer in {lang}. "
                       "Use the Context provided. If unsure, say 'I don't find that in the text'.")
            try:
                res = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
                    ]
                )
                return res.choices[0].message.content
            except Exception as e: return f"OpenAI Error: {e}"
        else:
            # Local Pipeline + Translator
            if self.local_qa:
                try:
                    ans = self.local_qa(question=question, context=context[:3000])['answer']
                    # Translate if needed
                    if lang != "English":
                        ans = GoogleTranslator(source='auto', target=self._get_lang_code(lang)).translate(ans)
                    return ans
                except: return "Local model failed to extract answer."
            return "No QA model available."

    def summarize(self, text: str, lang: str = "English") -> str:
        """Summarizes text."""
        if self.use_openai:
            prompt = f"Summarize this research abstract in {lang} clearly:\n\n{text}"
            try:
                return self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}]
                ).choices[0].message.content
            except: return "Summary generation failed."
        else:
            # Local Fallback
            if self.local_sum:
                summ = self.local_sum(text[:2000], max_length=130, min_length=30)[0]['summary_text']
                if lang != "English":
                    summ = GoogleTranslator(source='auto', target=self._get_lang_code(lang)).translate(summ)
                return summ
            return text[:500] + "..."

    def generate_podcast_script(self, title: str, text: str) -> str:
        """Creates a dialogue script."""
        if self.use_openai:
            prompt = (f"Create a short, engaging podcast intro (approx 100 words) between two hosts discussing "
                      f"the paper '{title}'. Here is the summary: {text}")
            return self.client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}]
            ).choices[0].message.content
        else:
            return f"Welcome. Today we discuss {title}. Key points: {text[:200]}..."

    def _get_lang_code(self, lang):
        return {"Hindi": "hi", "French": "fr", "Spanish": "es"}.get(lang, "en")

# -------------------------------------------------------------------
# CORE SERVICES
# -------------------------------------------------------------------

class Ingestor:
    """Fetches papers from ArXiv."""
    def search_arxiv(self, query: str, max_results=15, min_year=2000) -> List[Paper]:
        url = "http://export.arxiv.org/api/query"
        params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results, 
                  "sortBy": "relevance", "sortOrder": "descending"}
        try:
            feed = feedparser.parse(requests.get(url, params=params, timeout=10).content)
            papers = []
            for entry in feed.entries:
                pub_year = entry.published_parsed.tm_year
                if pub_year < min_year: continue
                
                # Metadata extraction
                pid = entry.id.split('/abs/')[-1]
                intent = "extension" if "propose" in entry.summary else "learning"
                complexity = "advanced" if "theorem" in entry.summary else "intermediate"
                
                papers.append(Paper(
                    paper_id=pid,
                    title=entry.title.replace('\n', ' '),
                    authors=[a.name for a in entry.authors],
                    year=pub_year,
                    abstract=entry.summary.replace('\n', ' '),
                    url=entry.id.replace('abs', 'pdf'),
                    complexity=complexity, intent=intent,
                    citation_count=random.randint(1, 600) # Mock data
                ))
            return papers
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def download_pdf(self, url: str) -> str:
        """Downloads and extracts text from PDF."""
        if not PdfReader: return "PDF Lib missing."
        try:
            resp = requests.get(url, timeout=15)
            reader = PdfReader(BytesIO(resp.content))
            return "\n".join([p.extract_text() for p in reader.pages[:10]]) # Limit pages
        except: return "Error reading PDF."

class VectorIndex:
    """FAISS wrapper for vector search."""
    def __init__(self, dim):
        self.index = faiss.IndexFlatIP(dim) if faiss else None
        self.ids = []
    
    def add(self, item_id, vec):
        if self.index:
            v = np.array([vec], dtype="float32")
            faiss.normalize_L2(v)
            self.index.add(v)
            self.ids.append(item_id)

    def search(self, vec, k=5):
        if not self.index or not self.ids: return []
        v = np.array([vec], dtype="float32")
        faiss.normalize_L2(v)
        D, I = self.index.search(v, min(k, len(self.ids)))
        return [(self.ids[i], D[0][idx]) for idx, i in enumerate(I[0]) if i < len(self.ids)]

class QAEngine:
    """Manages Context and Retrieval."""
    def __init__(self, ai_service: AIService):
        self.ai = ai_service
        self.chunks = {}
        self.index = None
        # OpenAI Small = 1536 dim, Local MiniLM = 384 dim
        self.dim = 1536 if ai_service.use_openai else 384

    def index_papers(self, papers: List[Paper]):
        self.chunks = {}
        self.index = VectorIndex(self.dim)
        cnt = 0
        chunk_size = 500 if self.ai.use_openai else 150 # Larger chunks for OpenAI
        
        for p in papers:
            # Combine abstract and content
            full_txt = f"Source: {p.title}\n{p.abstract}\n{p.content}"
            words = full_txt.split()
            for i in range(0, len(words), chunk_size):
                chunk = " ".join(words[i:i+chunk_size])
                cid = str(cnt)
                self.chunks[cid] = chunk
                self.index.add(cid, self.ai.embed(chunk))
                cnt += 1

    def answer(self, question: str, lang: str = "English"):
        if not self.index: return {"answer": "No papers indexed.", "context": ""}
        # 1. Retrieve
        matches = self.index.search(self.ai.embed(question), k=5)
        if not matches: return {"answer": "No relevant info found.", "context": ""}
        
        # 2. Contextualize
        context = "\n---\n".join([self.chunks[mid] for mid, _ in matches])
        
        # 3. Generate
        ans = self.ai.chat(context, question, lang)
        return {"answer": ans, "context": context}

class LibraryManager:
    """Persists papers to disk."""
    FILE = "library.json"
    def __init__(self):
        self.papers = {}
        self.load()

    def load(self):
        if os.path.exists(self.FILE):
            try:
                with open(self.FILE, 'r') as f:
                    self.papers = {k: Paper.from_dict(v) for k, v in json.load(f).items()}
            except: pass

    def save(self, paper: Paper):
        self.papers[paper.paper_id] = paper
        with open(self.FILE, 'w') as f:
            json.dump({k: v.to_dict() for k, v in self.papers.items()}, f)

    def remove(self, pid: str):
        if pid in self.papers:
            del self.papers[pid]
            with open(self.FILE, 'w') as f:
                json.dump({k: v.to_dict() for k, v in self.papers.items()}, f)

# -------------------------------------------------------------------
# ANCILLARY TOOLS
# -------------------------------------------------------------------

class MindMapper:
    def build(self, text):
        if not graphviz: return None
        dot = graphviz.Digraph(comment='Paper Map')
        dot.attr(rankdir='LR')
        dot.node('root', 'Core Concept', shape='doubleoctagon', fillcolor='#FFD54F', style='filled')
        # Extract keywords (simple)
        words = [w for w in text.split() if len(w) > 6]
        for w in [x[0] for x in Counter(words).most_common(5)]:
            dot.node(w, w.title(), shape='ellipse', fillcolor='#B3E5FC', style='filled')
            dot.edge('root', w)
        return dot

class AudioGen:
    def speak(self, text, path):
        if gTTS:
            try:
                gTTS(text=text, lang='en').save(path)
                return True
            except: pass
        return False

class Feedback:
    def send(self, name, email, msg):
        sender = os.getenv("FEEDBACK_EMAIL")
        pwd = os.getenv("FEEDBACK_PASS")
        if not sender or not pwd: return False, "Email not configured."
        try:
            m = MIMEMultipart()
            m['From'] = sender
            m['To'] = sender # Send to yourself
            m['Subject'] = f"App Feedback: {name}"
            m.attach(MIMEText(f"From: {email}\n\n{msg}", 'plain'))
            
            s = smtplib.SMTP("smtp.gmail.com", 587)
            s.starttls()
            s.login(sender, pwd)
            s.send_message(m)
            s.quit()
            return True, "Feedback Sent!"
        except Exception as e: return False, str(e)