# RAG Basic Chat 🤖📚

Um sistema simples e didático de Chatbot Corporativo utilizando a arquitetura **RAG (Retrieval-Augmented Generation)**. Este repositório foi desenvolvido como material prático e de apoio, demonstrando como restringir as respostas de um LLM (Large Language Model) estritamente a uma base de conhecimento local, evitando alucinações.

## 🎯 Funcionalidades

* **Processamento de Documentos:** Fatiamento (*chunking*) de textos e documentos da base de conhecimento.
* **Busca Semântica Vetorial:** Uso de similaridade de cossenos para encontrar os trechos mais relevantes da base de dados local.
* **Geração Aumentada:** Injeção do contexto recuperado no *prompt* para garantir respostas precisas e rastreáveis (com citação explícita da fonte).
* **Mecanismo Anti-Alucinação:** O sistema possui regras de *fallback*, sendo instruído a informar que a resposta não existe caso a pergunta fuja do escopo dos documentos fornecidos.
