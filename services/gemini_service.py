"""Google Gemini AI service wrapper for generation, streaming, talks, and news prep."""

from __future__ import annotations

from typing import Generator, Optional

from config import logger, settings
from core.validation import sanitize_untrusted_text


class GeminiService:
    """Centralized wrapper around Google Gemini API with safe degradation."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.gemini_chat_model
        self._client = None

    @property
    def is_configured(self) -> bool:
        return settings.has_gemini_key

    def _get_client(self):
        if not self.is_configured:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Add it in .env or Admin Settings."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.3,
    ) -> str:
        """Generate a complete response from Gemini."""
        if not self.is_configured:
            return (
                "⚠️ Google Gemini API key is not configured yet. "
                "Please add `GEMINI_API_KEY` to your `.env` file to enable live generative AI responses."
            )
        client = self._get_client()
        from google.genai import types

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        resp = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=cfg,
        )
        return (getattr(resp, "text", "") or "").strip()

    def stream_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.3,
    ) -> Generator[str, None, None]:
        """Yield streamed chunks from Gemini (or single notice if unconfigured)."""
        if not self.is_configured:
            yield (
                "⚠️ Google Gemini API key is not configured yet. "
                "Add `GEMINI_API_KEY` in `.env` for live Gemini streaming."
            )
            return
        client = self._get_client()
        from google.genai import types

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        try:
            for chunk in client.models.generate_content_stream(
                model=self.model_name,
                contents=prompt,
                config=cfg,
            ):
                text = getattr(chunk, "text", "")
                if text:
                    yield text
        except Exception as exc:
            logger.error("Gemini streaming failed: %s", exc)
            yield f"\n\n[Generation interrupted: {exc}]"

    def generate_three_minute_talk(
        self,
        *,
        topic: str,
        language: str = "English",
        difficulty: str = "Intermediate",
        rag_context: str = "",
        include_tamil_english_bridge: bool = True,
        include_quiz: bool = True,
        include_flashcards: bool = True,
    ) -> str:
        """Generate a complete, structured 3-minute classroom talk package."""
        clean_topic = sanitize_untrusted_text(topic)
        clean_ctx = sanitize_untrusted_text(rag_context)

        system_inst = (
            "You are an expert classroom communication coach and educator. "
            "Create practical, accurate, engaging 3-minute student speeches (~380-430 spoken words for the main speech). "
            "If reference context is supplied, prioritize factual grounding from it and mention the source."
        )
        bridge_clause = (
            "- Include a **Tamil-English Simplified Explanation & Terminology Bridge** section explaining technical terms clearly."
            if include_tamil_english_bridge
            else ""
        )
        quiz_clause = (
            "- Include **3 Quick Practice Quiz MCQs** (with answer key)."
            if include_quiz
            else ""
        )
        flashcard_clause = (
            "- Include **4 Study Flashcards** (Front / Back)."
            if include_flashcards
            else ""
        )
        grounding_block = (
            f"\n\nGROUNDING REFERENCE CONTEXT (use when relevant):\n{clean_ctx}\n"
            if clean_ctx
            else ""
        )

        prompt = (
            f"Create a complete Three-Minute Talk preparation kit.\n"
            f"Topic: {clean_topic}\n"
            f"Target Language: {language}\n"
            f"Difficulty Level: {difficulty}\n"
            f"Duration Target: 3 minutes (~400 words speech body)\n"
            f"{grounding_block}\n"
            "Required Markdown sections:\n"
            "1. **Attention-Grabbing Introduction** (hook + framing, ~30 seconds)\n"
            "2. **Topic Explanation** (clear core concept simplified for classmates)\n"
            "3. **Key Points (4-6 Structured Points)** (bulleted with speaker cues)\n"
            "4. **Real-World Examples** (2 concrete, relatable examples)\n"
            "5. **Conclusion** (memorable takeaway, ~25 seconds)\n"
            "6. **Printable 3-Minute Speech Notes / Cue Card** (timed 0:00-3:00)\n"
            "7. **Possible Audience Questions & Suggested Answers** (3 Q&As)\n"
            f"{bridge_clause}\n"
            f"{quiz_clause}\n"
            f"{flashcard_clause}\n"
        )
        return self.generate_text(prompt, system_instruction=system_inst, temperature=0.35)

    def analyze_news_article(
        self,
        *,
        article_text: str,
        source_name: str = "Uploaded Article",
        publication_date: str = "",
        source_url: str = "",
        task_mode: str = "full_prep",
        target_language: str = "Both (English & Tamil)",
    ) -> str:
        """Analyze, summarize, translate, and script ONLY verified supplied news content."""
        clean_article = sanitize_untrusted_text(article_text)
        if not clean_article:
            return "Please provide or upload news article text to process."

        system_inst = (
            "You are SMARTCLASS AI News Preparation Assistant for school/college morning assembly. "
            "CRITICAL RULE: Base your output STRICTLY on the supplied article text. "
            "Never invent current events, statistics, dates, quotes, or facts not present in the source text."
        )

        meta_header = f"Source: {source_name}"
        if publication_date:
            meta_header += f" | Published: {publication_date}"
        if source_url:
            meta_header += f" | Link: {source_url}"

        if task_mode == "translate":
            prompt = (
                f"{meta_header}\n\n"
                f"Translate and adapt the following verified news article into {target_language}.\n"
                "Also provide a **Pronunciation Assistance** table for difficult proper nouns, technical terms, or acronyms.\n\n"
                f"ARTICLE TEXT:\n{clean_article}"
            )
        else:
            prompt = (
                f"{meta_header}\n\n"
                "Prepare a complete Morning Assembly News Reading Kit STRICTLY from the article text below:\n"
                "1. **Headline & Key Facts** (who, what, when, where, verified facts only)\n"
                "2. **English Summary** (concise 3-4 sentences)\n"
                "3. **Tamil Summary (தமிழ் சுருக்கம்)** (accurate, natural Tamil 3-4 sentences)\n"
                "4. **English News-Reading Script** (~45-60 seconds spoken delivery with pause markers `[pause]`)\n"
                "5. **Tamil News-Reading Script (தமிழ் செய்தி வாசிப்பு)** (~45-60 seconds spoken delivery)\n"
                "6. **Pronunciation Assistance** (phonetic guide for key names, places, and terms appearing in the text)\n\n"
                f"ARTICLE TEXT:\n{clean_article}"
            )
        return self.generate_text(prompt, system_instruction=system_inst, temperature=0.2)
