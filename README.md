# Research Paper RAG

A production-ready Retrieval Augmented Generation (RAG) application that enables intelligent search and question-answering over research papers.

**Live Demo**: Upload PDFs → Ask questions → Get answers with source citations and similarity scores.

## 🎯 What This Does

- **PDF Ingestion**: Upload multiple research papers at once
- **Semantic Chunking**: Intelligently splits documents into overlapping chunks for better retrieval
- **Dense Embeddings**: Uses sentence-transformers for semantic understanding (not keyword matching)
- **Vector Search**: FAISS-powered similarity search for instant retrieval
- **LLM Augmentation**: Ollama integration for local, private inference
- **Source Attribution**: Every answer shows exactly which papers/pages support it
- **Relevance Scoring**: Similarity scores (0-1) for transparency

## 🏗️ Architecture

```
User Uploads PDF
    ↓
[PDFLoader] → Extract text + page numbers
    ↓
[Chunker] → Split into 500-word overlapping chunks
    ↓
[Embedder] → sentence-transformers (all-MiniLM-L6-v2)
    ↓
[VectorStore] → FAISS IndexFlatIP (384-dim embeddings)
    ↓
User Asks Question
    ↓
[Embedder] → Embed query
    ↓
[VectorSearch] → Retrieve top-3 most similar chunks
    ↓
[PromptBuilder] → Construct RAG prompt with context
    ↓
[LLM] → Ollama (tinyllama/mistral) generates answer
    ↓
Display Answer + Source Citations + Scores
```

## 🔧 Key Technical Decisions

### Why Sentence-Transformers?
- **Semantic understanding** over keyword matching
- Pre-trained on massive corpus (captures meaning, not just words)
- Fast inference (~50ms per chunk on CPU)
- Small model size (384-dim vectors fit easily in memory)

### Why FAISS?
- **O(1) approximate nearest neighbor search** instead of O(n)
- IndexFlatIP for inner-product similarity (matches cosine similarity at scale)
- Works entirely in-memory, no database overhead

### Why Ollama?
- **Local inference** (no API costs, data stays private)
- Supports multiple model sizes (tinyllama → mistral → llama2)
- Works offline, no internet required

### Why Overlapping Chunks?
- **Context preservation** — chunks don't arbitrarily split mid-thought
- **Relevance boost** — same concept appears in multiple chunks
- **Better recall** — queries match more often

## 📦 Installation

### Prerequisites
- Python 3.9+
- Ollama ([download](https://ollama.ai))
- 8GB+ RAM (tinyllama: 4GB+, mistral: 8GB+)

### Setup (5 minutes)

```bash
# 1. Clone repo
git clone https://github.com/yourusername/research-paper-rag.git
cd research-paper-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull Ollama model (separate terminal)
ollama pull tinyllama  # ~1.1B params, 6GB RAM
# OR
ollama pull mistral    # ~7B params, 8GB+ RAM

# 5. Start Ollama server
ollama serve

# 6. Run app (new terminal)
streamlit run app.py
```

Opens at `http://localhost:8501`

## 💡 Usage

1. **Upload Papers**: Click "Upload Research Papers" → select PDFs
2. **Wait**: App chunks, embeds, and indexes (visible in console logs)
3. **Ask Question**: Type any question about the papers
4. **Get Answer**: Model searches papers → generates answer with citations
5. **Review Sources**: Expand each source to see supporting text + similarity score

### Example Queries
- "How does ColBERT improve retrieval speed?"
- "What are the key differences between RAG and fine-tuning?"
- "What evaluation metrics does this paper use?"

## 📊 Performance

- **Embedding**: ~50-100ms per 500-word chunk (CPU)
- **Search**: <5ms for top-3 retrieval (FAISS)
- **LLM Generation**: 5-15 seconds (depends on model + prompt length)
- **Memory**: tinyllama uses ~4GB, mistral uses ~8GB

## 🎓 What I Learned Building This

### Vector Databases & Embeddings
- Importance of **semantic similarity** over keyword matching
- How embedding dimension trade-offs affect quality vs speed
- FAISS optimization strategies (IndexFlatIP vs IVF for scale)

### RAG Architecture
- **Retrieval quality** is 80% of RAG performance (garbage in → garbage out)
- Chunk size and overlap directly impact answer quality
- Prompt engineering matters as much as retrieval

### Streamlit & Session State
- Stateful components (models, vector store) must persist across reruns
- Efficient file handling with temp directories
- Smart caching prevents reprocessing

### Production Considerations
- Local inference vs API trade-offs (cost, latency, privacy)
- Model size selection based on hardware constraints
- Error handling for graceful degradation

## 🚀 Future Enhancements

- [ ] **Sidebar UI**: Paper summaries, upload history, stats
- [ ] **Chat History**: Persistent conversation with papers
- [ ] **Comparison Reports**: Analyze differences between papers
- [ ] **PDF Export**: Answers + citations as formatted PDF
- [ ] **Advanced Filtering**: By author, year, keywords
- [ ] **Metadata Extraction**: Auto-parse title, authors, abstract
- [ ] **Multi-Modal**: Support images + tables from PDFs
- [ ] **Fine-tuned Embeddings**: Train on domain-specific papers
- [ ] **Reranking**: Use cross-encoder for quality check

## 📁 Project Structure

```
research-paper-rag/
├── app.py                 # Streamlit UI
├── requirements.txt       # Dependencies
├── README.md             # This file
└── src/
    ├── __init__.py
    ├── models.py         # Data classes
    ├── pdf_loader.py     # PDF extraction (pdfplumber)
    ├── chunker.py        # Document chunking
    ├── embedder.py       # sentence-transformers wrapper
    ├── vector_store.py   # FAISS wrapper
    ├── prompt_builder.py # RAG prompt construction
    └── llm.py            # Ollama wrapper
```

## 🔬 Testing the Pipeline

Try these to verify everything works:

```bash
# Test embeddings
python -c "from src.embedder import Embedder; e = Embedder(); print(e.embed_query('test'))"

# Test FAISS
python -c "from src.vector_store import VectorStore; vs = VectorStore(); print('FAISS ready')"

# Check Ollama
ollama list  # Should show tinyllama or mistral
```

## ⚠️ Limitations

- **Single-machine only** (scale to distributed with Milvus/Pinecone)
- **In-memory vector store** (suitable for <10k chunks)
- **Exact match retrieval** (could add reranking for quality)
- **No structured data** (only plain text extraction)
- **CPU-only** (GPU support requires different torch build)

## 🛠️ Troubleshooting

**"CUDA_Host buffer allocation failed"**
- Your machine doesn't have enough RAM for the model
- Use `tinyllama` instead of `mistral` (1.1B vs 7B parameters)

**"Connection error to Ollama"**
- Make sure `ollama serve` is running in another terminal
- Check http://localhost:11434 is accessible

**"No results found"**
- Papers may not have loaded — check "Uploaded Documents" expander
- Try a simpler query first

**"First load is slow"**
- Sentence-transformers downloads ~100MB model on first run
- Subsequent loads use cache — much faster

## 📚 Learning Resources

- [Sentence-Transformers Docs](https://www.sbert.net/)
- [FAISS Wiki](https://github.com/facebookresearch/faiss/wiki)
- [RAG Fundamentals](https://arxiv.org/abs/2005.11401) — Lewis et al.
- [Ollama Models](https://ollama.ai/library)

## 📝 License

MIT

## 🤝 Contributing

Contributions welcome! Fork → feature branch → PR

Ideas:
- Better chunking strategies
- Additional embedding models
- Streaming LLM responses
- Web UI improvements

## 📧 Questions?

Open an issue or reach out. Happy to discuss RAG, embeddings, or anything else!

---

**Built with**: Streamlit • Sentence-Transformers • FAISS • Ollama • pdfplumber

**Status**: ✅ Working (local inference, single machine, CPU/GPU agnostic)