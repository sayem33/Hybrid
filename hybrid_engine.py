import openai
import os
from dotenv import load_dotenv
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import hashlib

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

FINE_TUNED_MODEL = os.getenv("FINE_TUNED_MODEL_ID", "ft:gpt-4o-2024-08-06:personal::XXXXXX")
VECTOR_STORE_DIR = "vector_store"
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

def get_embedding(text, model="text-embedding-ada-002"):
    """Get embedding for text using OpenAI API."""
    text = text.replace("\n", " ")
    response = openai.Embedding.create(input=[text], model=model)
    return response['data'][0]['embedding']

def chunk_text(text, chunk_size=500):
    """Split text into chunks of approximately chunk_size words."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def create_vector_store(pdf_path, pdf_content):
    """Create and store embeddings for PDF content."""
    file_hash = hashlib.md5(pdf_path.encode()).hexdigest()
    store_path = os.path.join(VECTOR_STORE_DIR, f"{file_hash}.pkl")
    
    if os.path.exists(store_path):
        with open(store_path, 'rb') as f:
            return pickle.load(f)
    
    chunks = chunk_text(pdf_content)
    embeddings = []
    for chunk in chunks:
        emb = get_embedding(chunk)
        embeddings.append(emb)
    
    store_data = {"chunks": chunks, "embeddings": embeddings}
    with open(store_path, 'wb') as f:
        pickle.dump(store_data, f)
    
    return store_data

def retrieve_relevant_chunks(query, vector_store, top_k=3):
    """Retrieve top_k most relevant chunks for a query."""
    query_embedding = get_embedding(query)
    
    similarities = cosine_similarity(
        [query_embedding],
        vector_store["embeddings"]
    )[0]
    
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    relevant_chunks = [vector_store["chunks"][i] for i in top_indices]
    
    return "\n\n".join(relevant_chunks)

def hybrid_generate(prompt, pdf_path=None, pdf_content=None, model=None):
    """Generate content using Hybrid approach: RAG retrieval + fine-tuned model."""
    if model is None:
        model = FINE_TUNED_MODEL
    
    if "XXXXXX" in model:
        return "Error: FINE_TUNED_MODEL_ID not set in .env file"
    
    # Step 1: Retrieve relevant context using RAG if pdf_content is provided
    relevant_context = ""
    if pdf_content and pdf_path:
        try:
            vector_store = create_vector_store(pdf_path, pdf_content)
            relevant_context = retrieve_relevant_chunks(prompt, vector_store, top_k=3)
        except:
            # Fallback to using raw content if RAG fails
            relevant_context = pdf_content[:2000]
    
    # Step 2: Construct enhanced prompt with retrieved context
    if relevant_context:
        enhanced_prompt = f"Based on the following relevant content:\n\n{relevant_context}\n\n{prompt}"
    else:
        enhanced_prompt = prompt
    
    # Step 3: Pass to fine-tuned model
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a Requirements Engineering teaching assistant that generates high-quality educational content."},
                {"role": "user", "content": enhanced_prompt}
            ],
            max_tokens=500
        )
        return response["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error: {e}"

def hybrid_generate_quiz(pdf_path, pdf_content, difficulty):
    """Generate quiz using Hybrid approach: RAG retrieval + fine-tuned model."""
    # Step 1: Retrieve relevant context using RAG
    try:
        vector_store = create_vector_store(pdf_path, pdf_content)
        query = f"Generate quiz questions about the main concepts at {difficulty} difficulty level"
        relevant_context = retrieve_relevant_chunks(query, vector_store, top_k=5)
    except:
        relevant_context = pdf_content[:2000]
    
    # Step 2: Construct prompt with retrieved context
    prompt = f"""Based on the following course material:
{relevant_context}

Generate 3 {difficulty.upper()} multiple-choice questions (4 options A-D) about Requirements Engineering concepts. Include answer key and explanations."""
    
    # Step 3: Pass to fine-tuned model
    try:
        response = openai.ChatCompletion.create(
            model=FINE_TUNED_MODEL,
            messages=[
                {"role": "system", "content": "You are a Requirements Engineering teaching assistant that generates high-quality educational content."},
                {"role": "user", "content": prompt}
            ]
        )
        return response['choices'][0]['message']['content']
    except Exception as e:
        return f"Error: {e}"

