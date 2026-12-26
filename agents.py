

import os
import re

from google import genai
from dotenv import load_dotenv

from rag_engine import RAGEngine

load_dotenv()


class CustomerSupportSystem:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key or api_key.startswith("paste_"):
            raise ValueError(
                "Please add your Gemini API key to .env"
            )

        self.client = genai.Client(api_key=api_key)

        self.model = os.getenv(
            "GEMINI_MODEL", "gemini-2.5-flash"
        )

        self.rag = RAGEngine()

        self.top_k = int(os.getenv("TOP_K", "4"))

        self.history = []

    def initialize(self):
        """Initialize the customer support system."""
        print("[SYSTEM] Customer Support System Initialized.")
        return self

    def ask_gemini(self, prompt):

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        if not response.text:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return response.text.strip()

    # =================================
    # AGENT 1: QUERY ANALYZER
    # =================================

    def agent1_analyze(self, query):

        print("\n[AGENT 1] QUERY UNDERSTANDING")

        prompt = f"""
You are a professional customer support query analyzer.

Analyze this customer message:

{query}

Identify:
1. Customer intent/category.
2. Customer sentiment: Positive, Negative or Neutral.
3. Whether the customer needs human support.

Return the result in this format:

Category: ...
Sentiment: ...
Human Support Required: Yes/No
"""

        result = self.ask_gemini(prompt)

        print(result)

        return result

    # =================================
    # AGENT 2: RAG RESEARCH AGENT
    # =================================

    def agent2_research(self, query):

        print("\n[AGENT 2] RAG RESEARCH AGENT")

        prompt = f"""
You are a customer support research agent.

Decide whether this question needs company-specific
information from uploaded PDF documents.

Customer question:
{query}

Respond with exactly one word:
SEARCH or NOSEARCH

Use SEARCH for:
- Refund policies
- Orders and delivery policies
- Product information
- Payment policies
- Company procedures
- Business FAQs

Use NOSEARCH for general conversation.
"""

        decision = self.ask_gemini(prompt).strip().upper()

        if not decision or decision.split()[0] != "SEARCH":
            print("[RAG] Retrieval not required.")
            return []

        print("[RAG] Calling PDF retrieval tool...")

        documents = self.rag.search(
            query,
            top_k=self.top_k
        )

        if not documents:
            print("[RAG] No relevant documents found.")

        for doc in documents:
            print(
                f"Source: {doc['source']} | "
                f"Page: {doc['page']} | "
                f"Distance: {doc['distance']}"
            )

        return documents

    # =================================
    # AGENT 3: RESOLUTION AGENT
    # =================================

    def agent3_resolve(self, query, analysis, documents):

        print("\n[AGENT 3] RESOLUTION AGENT")

        if documents:

            context = "\n\n".join(
                [
                    (
                        f"Source: {doc['source']}, "
                        f"Page: {doc['page']}\n"
                        f"Content: {doc['text']}"
                    )
                    for doc in documents
                ]
            )

        else:
            context = (
                "No relevant PDF information was retrieved."
            )

        prompt = f"""
You are an expert customer support resolution agent.

CUSTOMER QUESTION:
{query}

AGENT 1 ANALYSIS:
{analysis}

RETRIEVED DOCUMENT CONTEXT:
{context}

IMPORTANT RULES:

1. Use retrieved documents for company policies.
2. Never invent refund periods, delivery dates,
   prices or company rules.
3. If verified information is unavailable,
   clearly explain that.
4. Give general guidance when appropriate.
5. Recommend human support when necessary.
6. Be polite and concise.
7. Mention PDF sources and page numbers when used.

Generate the final customer response.
"""

        response = self.ask_gemini(prompt)

        print("[AGENT 3] Final response generated.")

        return response

    # =================================
    # COMPLETE MULTI-AGENT WORKFLOW
    # =================================

    def process_query(self, query):

        if not query or not query.strip():
            return {
                "answer": "Please enter a valid question.",
                "analysis": "",
                "documents": [],
                "category": "N/A",
                "sentiment": "N/A"
            }

        analysis = self.agent1_analyze(query)

        documents = self.agent2_research(query)

        answer = self.agent3_resolve(
            query,
            analysis,
            documents
        )

        category_match = re.search(
            r"Category:\s*(.+)",
            analysis,
            re.IGNORECASE
        )

        sentiment_match = re.search(
            r"Sentiment:\s*(.+)",
            analysis,
            re.IGNORECASE
        )

        category = (
            category_match.group(1).strip()
            if category_match else "N/A"
        )

        sentiment = (
            sentiment_match.group(1).strip()
            if sentiment_match else "N/A"
        )

        result = {
            "answer": answer,
            "analysis": analysis,
            "documents": documents,
            "category": category,
            "sentiment": sentiment
        }

        self.history.append(result)

        return result


# Backward compatibility with the old class name
CustomerSupportAgents = CustomerSupportSystem
