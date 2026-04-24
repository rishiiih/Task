# AarogyaAid Product Requirements Document

## User Profile
Indian citizens (25-60) looking for health insurance. They prioritize transparency regarding pre-existing conditions (PEC) and claim settlement ease.

## Recommendation Logic
1. **PEC Filter:** Priority matching of user conditions (e.g., Diabetes) against policy waiting periods.
2. **Financial Fit:** Flags policies where estimated premiums exceed 10% of the user's income band.
3. **Location Awareness:** Adjusts hospital network relevance based on City Tier (Metro/Tier-2/Tier-3).

## Tech Stack Justification
- **Groq (Llama 3):** Chosen for sub-second inference speeds, enabling real-time empathetic conversation.
- **HuggingFace Embeddings:** Local execution ensures health data privacy and zero cost.
- **FastAPI:** Asynchronous handling of RAG operations. 