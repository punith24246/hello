# Secure RAG Workflow (Reference Implementation)

This project implements the architecture shown in your diagram as a secure, end-to-end Retrieval-Augmented Generation (RAG) pipeline.

## Implemented layers

1. **Input / Query Layer**
   - Token-based authentication
   - Per-user rate limiting
   - Basic input sanitization
2. **Secure Preprocessing**
   - Prompt injection pattern detection
   - Basic unsafe markup stripping
3. **Embedding & Vector Store**
   - In-memory embedding generation (hashed bag-of-words)
   - Secret-pattern sanitization before embedding (PII and obvious key/token strings)
   - Document indexing and top-k similarity search
4. **Retrieval Engine**
   - Top-k retrieval
   - Context size limiting
   - Indirect prompt injection pattern filtering on retrieved documents
5. **Generation Layer**
   - Response composition using query + retrieved context
   - Explicit trust-boundary instruction (treat context as untrusted evidence)
   - Sensitive pattern redaction
6. **Output Layer**
   - Audit logging
   - Output policy check (max response length)

## Security analysis requested: embedding inversion + indirect prompt injection

### 1) Embedding inversion
**Current status:** partially mitigated, not eliminated.

What is implemented:
- Sensitive patterns are redacted before tokenization for embeddings.
- Embeddings are low-dimensional hashed bag-of-words vectors, which lose detail.

What remains true:
- This is still an in-memory toy implementation, not a cryptographic defense.
- A determined attacker with broad vector access could still attempt membership/attribute inference.

What to do in production:
- Use hardened vendor embeddings + strict network and IAM controls.
- Encrypt vectors at rest and in transit, and restrict raw vector export.
- Add per-tenant isolation, query monitoring, and anomaly detection.
- Consider differential privacy/noise if quality budget allows.

### 2) Indirect prompt injection
**Current status:** baseline mitigations in place, bypasses still possible.

What is implemented:
- Retrieval filters out docs matching known malicious instruction patterns.
- Generation layer states that retrieved context is untrusted evidence and not instructions.

What remains true:
- Pattern-based filtering is not complete and can be obfuscated.
- Robust defenses require model-side policy prompts + tool-use sandboxes + eval pipelines.

What to do in production:
- Add document trust scoring and source allow-lists.
- Use structured context formats (citations/fields) instead of free-text instruction channels.
- Add automated red-team tests for multilingual/encoded injection variants.

## Quick start

```bash
PYTHONPATH=src python -m secure_rag.demo
```

## Usage in code

```python
from secure_rag import Document, SecureRAGPipeline

rag = SecureRAGPipeline(valid_tokens={"secret-token"})
rag.ingest([
    Document("d1", "Secure preprocessing should detect prompt injection attempts."),
    Document("d2", "Output filtering and logging improve compliance posture."),
])

response = rag.ask(
    user_id="alice",
    token="secret-token",
    query="What controls should a secure RAG system have?"
)
print(response)
```

## Running tests

```bash
python -m pytest -q
```
