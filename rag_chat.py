import numpy as np
from google import genai
from google.genai import types

from sentence_transformers import SentenceTransformer
# ==============================================================================
# LOCAL EMBEDDING INITIALIZATION
# ==============================================================================
# The model is downloaded on the first run and cached locally.
# This specific model supports over 50 languages, including Portuguese.
print("[SYSTEM] Loading local embedding model...")
embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# ==============================================================================
# CONFIGURATION & CLIENT INITIALIZATION
# ==============================================================================
API_KEY = "SECRET_API_KEY"
client = genai.Client(api_key=API_KEY)

# LLM model
GENERATION_MODEL = "gemini-2.5-flash"

# ==============================================================================
# MOCK CORPORATE DATA (Students will replace this with file parsers)
# ==============================================================================
KNOWLEDGE_BASE_TEXT = """
IFSC Canoinhas Campus Security and Lab Policy:
1. Academic laboratories are open from 07:30 AM to 10:30 PM, Monday to Friday.
2. Students are only allowed to stay in the software labs outside class hours if accompanied by a professor or with an explicit written authorization from the Department Coordination.
3. Eating or drinking inside any computer laboratory is strictly prohibited to protect the equipment.
4. Key requests for study rooms must be registered at the campus front desk by presenting a valid institutional student ID card.
5. In case of equipment malfunction, the student must immediately open a technical ticket via the institutional intranet portal.
"""

# ==============================================================================
# RAG CORE MECHANISMS
# ==============================================================================
def split_text_into_chunks(text, chunk_size=150, overlap=30):
    """
    Splits raw text into smaller overlapping chunks to preserve local context.
    """
    chunks = []
    words = text.split()
    
    # Reconstruct text into approximate character-sized chunks using words
    current_chunk = []
    current_length = 0
    
    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1
        if current_length >= chunk_size:
            chunks.append(" ".join(current_chunk))
            # Keep overlap words
            overlap_count = max(1, int(len(current_chunk) * (overlap / chunk_size)))
            current_chunk = current_chunk[-overlap_count:]
            current_length = sum(len(w) + 1 for w in current_chunk)
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def get_vector_embedding(text_content):
    """
    Converts text into a high-dimensional vector using a local open-source model.
    This avoids API rate limits and costs when processing large PDFs.
    """
    try:
        # Generate the embedding locally
        vector = embedding_model.encode(text_content)
        
        # Ensure the output is a standard numpy array for cosine similarity calculation
        return np.array(vector)
        
    except Exception as e:
        print(f"[ERROR] Local embedding generation failed: {e}")
        return None

def calculate_cosine_similarity(vector_a, vector_b):
    """
    Computes the cosine similarity between two numeric vectors.
    Returns a score between -1.0 and 1.0 (where higher means closer).
    """
    dot_product = np.dot(vector_a, vector_b)
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))

# ==============================================================================
# RETRIEVAL & AUGMENTATION ENGINE
# ==============================================================================
def retrieve_relevant_context(user_query, chunks, top_k=2):
    """
    Embeds the user query, compares it against all database chunks,
    and returns the top-k most mathematically similar text blocks.
    """
    print(f"[PROCESS] Embedding user query: '{user_query}'")
    query_vector = get_vector_embedding(user_query)
    if query_vector is None:
        return []

    scored_chunks = []
    print("[PROCESS] Calculating similarity matching across vector space...")
    for index, chunk in enumerate(chunks):
        chunk_vector = get_vector_embedding(chunk)
        if chunk_vector is not None:
            similarity = calculate_cosine_similarity(query_vector, chunk_vector)
            scored_chunks.append({
                "chunk_id": index,
                "text": chunk,
                "score": similarity
            })

    # Sort chunks in descending order based on similarity score
    scored_chunks.sort(key=lambda item: item["score"], reverse=True)
    
    # Display analytical logs to students in the console
    print("\n--- Vector Search Ranking Results ---")
    for rank, item in enumerate(scored_chunks):
        print(f"Rank {rank+1} | Chunk {item['chunk_id']} | Score: {item['score']:.4f} | Text sample: {item['text'][:40]}...")
        
    return scored_chunks[:top_k]

def run_rag_pipeline(user_question):
    """
    Orchestrates the entire RAG pipeline from retrieval to strict generation.
    """
    print("\n========= STEP 1: DOCUMENT PROCESSING =========")
    document_chunks = split_text_into_chunks(KNOWLEDGE_BASE_TEXT)
    print(f"Total compiled document chunks in memory: {len(document_chunks)}")

    print("\n========= STEP 2: RETRIEVAL STEP =========")
    retrieved_contexts = retrieve_relevant_context(user_question, document_chunks, top_k=2)
    
    if not retrieved_contexts:
        print("[ERROR] Context retrieval system returned empty results.")
        return

    # Synthesize the extracted pieces into a single reference block
    context_payload = "\n\n".join([f"[Source: Chunk {c['chunk_id']}]\n{c['text']}" for c in retrieved_contexts])

    print("\n========= STEP 3: PROMPT AUGMENTATION & LLM =========")
    
    # Strict anchoring prompt engineering strategy
    augmented_prompt = f"""
    You are a highly reliable corporate customer service assistant. 
    Your core mission is to answer the user's question using EXCLUSIVELY the provided context below.

    CRITICAL RULES:
    1. Ground your response entirely on the provided facts. Do not use external or pre-trained knowledge.
    2. If the text does not contain the answer, state clearly: "Infelizmente, não encontrei essa informação nos manuais fornecidos."
    3. Always cite the Source identifier (e.g., [Source: Chunk X]) alongside the specific fact used.
    4. Provide the final response in Portuguese (pt-BR).

    PROVIDED CONTEXT MATERIAL:
    {context_payload}

    USER QUESTION:
    {user_question}

    FINAL ANSWER:
    """

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=augmented_prompt,
            config=types.GenerateContentConfig(
                temperature=0.1 # Low temperature enforces factual adherence
            )
        )
        print("\n========= FINAL SYSTEM RESPONSE =========")
        print(response.text)
        
    except Exception as e:
        print(f"[ERROR] Generation pipeline failed: {e}")

# ==============================================================================
# PIPELINE EXECUTION
# ==============================================================================
if __name__ == "__main__":
    # Test Case 1: Information is present in the document
    run_rag_pipeline("Posso comer um sanduíche dentro do laboratório de informática?")
    
    # Test Case 2: Information is missing from the document (Tests strict grounding)
    #run_rag_pipeline("Qual é o horário de funcionamento da biblioteca do campus?")