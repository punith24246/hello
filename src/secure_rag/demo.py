from secure_rag import Document, SecureRAGPipeline


if __name__ == "__main__":
    rag = SecureRAGPipeline(valid_tokens={"secret-token"})
    rag.ingest(
        [
            Document("policy-1", "Use input sanitization and strict auth checks for every request."),
            Document("policy-2", "Run prompt injection detection before retrieval and generation."),
            Document("policy-3", "Apply output filtering and audit logging for compliance."),
        ]
    )

    reply = rag.ask(
        user_id="alice",
        token="secret-token",
        query="How do we make a secure RAG pipeline?",
    )
    print(reply)
