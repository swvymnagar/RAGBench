from typing import List, Dict, Any, Tuple
import logging
import google.generativeai as genai

logging.basicConfig(level=logging.INFO)

class GeminiLLM:
    def __init__(self, api_key: str = None, model_name: str = "gemini-2.5-flash"):
        if api_key:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model_name)
            self.is_configured = True
            logging.info(f"Initialized Gemini LLM with model: {model_name}")
        else:
            self.is_configured = False
            logging.warning("No API key provided for Gemini LLM. It will operate in Mock mode.")

    def generate_answer(self, query: str, context: List[Tuple[str, float]], corpus: Dict[str, Dict[str, Any]]) -> str:
        """
        Generates an answer using Google Gemini based on the retrieved context.
        """
        if not context:
            return "I could not find any relevant information to answer your question."
            
        # Extract the texts from the retrieved chunks
        context_texts = []
        for doc_id, _ in context:
            doc = corpus.get(doc_id, {})
            text = doc.get("title", "") + " " + doc.get("text", "")
            context_texts.append(text)
            
        combined_context = "\n\n".join([f"[{i+1}] {t}" for i, t in enumerate(context_texts)])
        
        if not self.is_configured:
            # Fallback to mock behavior if no API key is set
            answer = f"**[MOCK MODE - No API Key Set]**\n\nBased on the provided evidence, here is what I found regarding '{query}':\n\n"
            answer += "\n\n".join([f"[{i+1}] {t[:100]}..." for i, t in enumerate(context_texts)])
            return answer

        prompt = f"""
        You are an intelligent assistant for a Retrieval-Augmented Generation (RAG) system. 
        Please answer the user's query using ONLY the provided evidence context below. 
        If the context does not contain the answer, say "I don't know based on the provided context."
        Cite your sources using the bracketed numbers (e.g. [1], [2]).

        Query: {query}

        Context:
        {combined_context}
        """

        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            logging.error(f"Error generating response with Gemini: {e}")
            return f"Error generating response: {e}"
