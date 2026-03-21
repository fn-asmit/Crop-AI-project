"""
CropAI Local AI Chatbot - RAG Server
Uses Ollama (Qwen 2.5 3B) + Plant Disease PDF for knowledge-based Q&A
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from PyPDF2 import PdfReader
import ollama
import os
import json

app = Flask(__name__)
CORS(app)

# --- Configuration ---
MODEL_NAME = "qwen2.5:1.5b-instruct-q8_0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "Plant_Diseases_Guide.pdf")
CHUNK_SIZE = 800  # characters per chunk
CHUNK_OVERLAP = 100

# --- Knowledge Base ---
knowledge_chunks = []


def extract_pdf_text(pdf_path):
    """Extract all text from a PDF file."""
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks for better context retrieval."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def find_relevant_chunks(query, chunks, top_k=5):
    """Simple keyword-based retrieval: find chunks most relevant to the query."""
    query_words = set(query.lower().split())
    scored = []
    for i, chunk in enumerate(chunks):
        chunk_lower = chunk.lower()
        score = sum(1 for word in query_words if word in chunk_lower)
        # Boost score for exact phrase matches
        if query.lower() in chunk_lower:
            score += 10
        scored.append((score, i, chunk))
    
    scored.sort(key=lambda x: x[0], reverse=True)
    
    results = []
    for i in range(min(len(scored), top_k)):
        score, idx, chunk = scored[i]
        if score > 0:
            results.append(chunk)
    return results


def load_knowledge_base():
    """Load and chunk the PDF on startup."""
    global knowledge_chunks
    
    if not os.path.exists(PDF_PATH):
        print(f"WARNING: PDF not found at {PDF_PATH}")
        return
    
    print(f"Loading PDF: {PDF_PATH}")
    text = extract_pdf_text(PDF_PATH)
    knowledge_chunks = chunk_text(text)
    print(f"Loaded {len(knowledge_chunks)} knowledge chunks from PDF ({len(text)} characters total)")


# --- API Endpoints ---

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages with RAG-enhanced responses."""
    data = request.json
    user_message = data.get('message', '')
    
    if not user_message and 'field_data' not in data:
        return jsonify({'error': 'Message or field data is required'}), 400
    
    # Process field data
    field_data = data.get('field_data', {})
    weather_info = field_data.get('weather', {})
    weather_words = f"Temp: {weather_info.get('temp', 'Unknown')}°C, Humidity: {weather_info.get('humidity', 'Unknown')}%, Rain: {'Yes' if weather_info.get('rain') else 'No'}"
    
    field_context = f"""
    FIELD DATA:
    - Current Crop: {field_data.get('current_crop', 'Unknown')}
    - Soil Type: {field_data.get('soil_type', 'Unknown')}
    - Last Crop: {field_data.get('last_crop', 'Unknown')}
    - Last Fertilizer: {field_data.get('last_fertilizer', 'Unknown')}
    - Last Pesticide: {field_data.get('last_pesticide', 'Unknown')}
    - Recent Scan Result: {field_data.get('scan_result', 'Unknown')}
    - Current Weather: {weather_words}
    """

    # Find relevant PDF/Rules chunks
    search_query = f"{field_data.get('current_crop', '')} {field_data.get('soil_type', '')} {field_data.get('last_crop', '')} {weather_words} {field_data.get('scan_result', '')} {user_message}"
    relevant_context = find_relevant_chunks(search_query, knowledge_chunks)
    context_text = "\n---\n".join(relevant_context) if relevant_context else "No specific agricultural rules found in knowledge base."
    
    # Build the prompt with context
    system_prompt = f"""You are CropAI Assistant, an expert agricultural advisor.
Provide clear, actionable advice based on the KNOWLEDGE BASE (Rules) and the current FIELD DATA.

{field_context}

KNOWLEDGE BASE (Agricultural Rules):
{context_text}

AI ASSIGNMENT:
- If current field data matches a rule in the knowledge base (e.g., Rice + High Humidity -> Blast Risk), prioritize that rule.
- If the user asks a question, answer it using both the field data and knowledge base.
- Be concise (3-5 sentences).
- If rules aren't found, use your general expertise but stay focused on the field data."""

    try:
        # Call Ollama with the local Qwen model
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_message if user_message else "Provide a smart suggestion for my plant based on the field data and rules."}
            ]
        )
        
        ai_reply = response['message']['content']
        
        return jsonify({
            'success': True,
            'reply': ai_reply,
            'sources_used': len(relevant_context)
        })
    
    except Exception as e:
        print(f"Ollama Error: {e}")
        return jsonify({'error': f'Local AI error: {str(e)}'}), 500





@app.route('/api/chat/status', methods=['GET'])
def status():
    """Check if the local AI and knowledge base are ready."""
    try:
        # Quick ping to Ollama
        ollama.list()
        return jsonify({
            'ollama_online': True,
            'model': MODEL_NAME,
            'knowledge_chunks': len(knowledge_chunks),
            'pdf_loaded': len(knowledge_chunks) > 0
        })
    except Exception:
        return jsonify({
            'ollama_online': False,
            'model': MODEL_NAME,
            'knowledge_chunks': 0,
            'pdf_loaded': False
        })


# --- Startup ---
if __name__ == '__main__':
    print("="*50)
    print("  CropAI Local AI Server (Qwen 2.5 + PDF RAG)")
    print("="*50)
    
    # Load PDF knowledge base
    load_knowledge_base()
    
    # Check Ollama connection
    try:
        models = ollama.list()
        model_names = [m.model for m in models.models]
        if MODEL_NAME in model_names:
            print(f"Model '{MODEL_NAME}' is ready!")
        else:
            print(f"WARNING: Model '{MODEL_NAME}' not found. Available: {model_names}")
            print(f"Run: ollama pull {MODEL_NAME}")
    except Exception as e:
        print(f"WARNING: Cannot connect to Ollama: {e}")
        print("Make sure Ollama is running (ollama serve)")
    
    print(f"\nStarting server on http://localhost:5001")
    print("="*50)
    app.run(host='0.0.0.0', port=5001, debug=False)
