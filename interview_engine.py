import os
import json
import re
import whisper
import google.generativeai as genai

# Global cache for Whisper model to prevent reloading
_whisper_model_cache = {}

def get_whisper_model(model_name="tiny"):
    """Load and cache the Whisper model to avoid reloading on every audio response."""
    global _whisper_model_cache
    if model_name not in _whisper_model_cache:
        print(f"Initializing Whisper model '{model_name}' in background...")
        _whisper_model_cache[model_name] = whisper.load_model(model_name)
        print(f"Whisper '{model_name}' model loaded successfully.")
    return _whisper_model_cache[model_name]

class InterviewEngine:
    def __init__(self, api_key=None, model_name="gemini-2.5-flash"):
        self.model_name = model_name
        self.api_key = api_key
        if api_key:
            genai.configure(api_key=api_key)
        elif os.environ.get("GEMINI_API_KEY"):
            genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

    def configure_api(self, api_key):
        """Dynamically configure the Gemini API key."""
        if api_key:
            self.api_key = api_key
            genai.configure(api_key=api_key)
            print("Gemini API key successfully configured.")
            return True
        return False

    def transcribe_audio(self, audio_path, whisper_size="tiny"):
        """Transcribe audio response using local Whisper model."""
        if not audio_path or not os.path.exists(audio_path):
            print(f"Audio file not found: {audio_path}")
            return ""
        try:
            model = get_whisper_model(whisper_size)
            print(f"Transcribing audio file: {audio_path}...")
            result = model.transcribe(audio_path, fp16=False)
            text = result.get("text", "").strip()
            print(f"Transcription result: '{text}'")
            return text
        except Exception as e:
            print(f"Error during audio transcription: {e}")
            return "[Error transcribing audio. Please enter your response in the text field.]"

    def _call_gemini(self, prompt, temperature=0.7):
        """Call Gemini API with error handling."""
        try:
            # Check if API key is configured
            if not self.api_key and not os.environ.get("GEMINI_API_KEY"):
                return "API_KEY_MISSING_ERROR: Gemini API Key is not configured. Please set it in the Settings tab."
                
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(
                prompt,
                generation_config={"temperature": temperature}
            )
            return response.text
        except Exception as e:
            err_msg = str(e)
            print(f"Error calling Gemini: {err_msg}")
            if "API_KEY" in err_msg or "API key" in err_msg or "unauthorized" in err_msg.lower():
                return "API_KEY_INVALID_ERROR: The configured Gemini API key is invalid or unauthorized. Please recheck your key in the Settings tab."
            return f"Error communicating with Gemini: {err_msg}"

    def generate_first_question(self, role, interview_type, topics, resume_context=[]):
        """Generate the opening question for the mock interview."""
        context_str = "\n".join(resume_context) if resume_context else "No resume provided."
        
        prompt = f"""
You are a friendly but highly professional {interview_type} interviewer. 
You are interviewing a candidate for the role of: '{role}'.
Topics/Focus areas specified: {topics if topics else 'General ' + interview_type + ' topics'}.

Candidate's Resume Context (extracted from semantic search):
{context_str}

Your goal is to conduct an interactive, realistic interview. 
Generate exactly ONE opening question. 
- If a resume is uploaded, ground the question in their experience or skills to make it highly personalized (e.g. "I see on your resume that you worked on...").
- If no resume is uploaded, ask a standard but excellent starting question for the selected role/type.
- Make the question clear, engaging, and professional.
- Do NOT output any introductory text, pleasantries, or explanations. Start directly with the question.

Question:
"""
        return self._call_gemini(prompt, temperature=0.7)

    def generate_next_question(self, previous_question, user_answer, role, interview_type, topics, question_num, total_questions, resume_context=[]):
        """Generate the next question based on the user's previous answer."""
        context_str = "\n".join(resume_context) if resume_context else "No resume provided."
        
        prompt = f"""
You are a friendly but strict {interview_type} interviewer conducting a mock session.
Interview Role: '{role}'
Focus Topics: {topics if topics else 'General ' + interview_type}
Question Progress: {question_num} of {total_questions}

The last question you asked:
"{previous_question}"

The candidate's response:
"{user_answer}"

Candidate's Resume Context:
{context_str}

Your task:
1. Provide a brief, natural feedback remark about their answer (e.g., "Excellent explanation", "That makes sense, although in some cases...", "Good points on the behavioral side"). Keep it to 1-2 short sentences.
2. Ask the NEXT interview question. 
   - Dynamically adjust: if their answer was weak, you can ask a minor clarifying sub-question. If it was strong, transition to a new topic or dive deeper.
   - Keep the question professional, concise, and focused on '{role}'.
   - Ground it in the resume context if a relevant point exists.
3. Output ONLY the response (feedback remark + next question). Do NOT output any metadata, wrappers, or headers.

Response:
"""
        return self._call_gemini(prompt, temperature=0.7)

    def evaluate_interview(self, questions, answers, role, interview_type):
        """Perform a complete, structured analysis of all Q&As and generate feedback."""
        if not questions or not answers:
            return {
                "overall_score": 0,
                "strengths": "No data analyzed.",
                "weaknesses": "No data analyzed.",
                "learning_suggestions": "Practice starting mock interviews and completing answers.",
                "evaluations": []
            }
            
        qa_data = []
        for i, (q, a) in enumerate(zip(questions, answers)):
            qa_data.append(f"Question {i+1}: {q}\nCandidate's Answer {i+1}: {a}\n---")
        
        qa_str = "\n".join(qa_data)
        
        prompt = f"""
You are the Head of Talent Acquisition and an expert interviewer. 
Evaluate this completed {interview_type} mock interview for the role of '{role}'.

Here is the dialogue history:
{qa_str}

Perform a rigorous, constructive, and highly professional evaluation. You MUST return your response in the exact JSON format specified below. Do not add any text before or after the JSON block.

JSON Structure:
{{
  "overall_score": [Integer between 0 and 100 representing overall performance],
  "strengths": "[Markdown bulleted list summarizing the key strengths shown by the candidate]",
  "weaknesses": "[Markdown bulleted list highlighting areas of improvement and gaps in knowledge]",
  "learning_suggestions": "[Markdown bulleted list of highly actionable study suggestions, recommended articles, topics, or practices tailored to their weaknesses]",
  "evaluations": [
    {{
      "question": "[The text of Question 1]",
      "answer": "[The text of Answer 1]",
      "score": [Integer score between 0 and 100 for this specific answer],
      "feedback": "[Specific, constructive critique of their response, what they did well, and what was missing]",
      "model_answer": "[A stellar, model answer demonstrating a top-tier response to this question]"
    }}
  ]
}}

Ensure that "evaluations" contains an entry for EVERY question in the interview. Make the feedback professional, and ensure that the JSON is fully valid and clean.
"""
        response_text = self._call_gemini(prompt, temperature=0.4)
        
        # Parse JSON from response
        try:
            # Clean possible markdown block markers
            cleaned_text = response_text.strip()
            if cleaned_text.startswith("```json"):
                cleaned_text = cleaned_text[7:]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            cleaned_text = cleaned_text.strip()
            
            parsed_eval = json.loads(cleaned_text)
            return parsed_eval
        except Exception as e:
            print(f"Error parsing Gemini JSON output: {e}\nFallback parser initiated.")
            return self._fallback_parser(response_text, questions, answers)

    def _fallback_parser(self, text, questions, answers):
        """A robust regex-based fallback parser in case Gemini returns non-valid JSON."""
        # Simple extraction attempts or structured dictionary wrap
        try:
            score_match = re.search(r'"overall_score"\s*:\s*(\d+)', text)
            overall_score = int(score_match.group(1)) if score_match else 70
        except Exception:
            overall_score = 70
            
        strengths = "• Good communication and clear sentence structures.\n• Shows basic understanding of the role concepts."
        weaknesses = "• Could dive deeper into technical specifics.\n• Some responses lacked structured frameworks like STAR."
        suggestions = "• Practice answering behavioral questions using the STAR framework.\n• Read foundational books and documentations for the role."
        
        evals = []
        for q, a in zip(questions, answers):
            evals.append({
                "question": q,
                "answer": a,
                "score": overall_score,
                "feedback": "Your answer covered the basics but can be expanded with real-world examples and core principles.",
                "model_answer": "To answer this question perfectly, state the core concept, provide a concrete structured example, and explain the positive business outcome."
            })
            
        return {
            "overall_score": overall_score,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "learning_suggestions": suggestions,
            "evaluations": evals,
            "raw_output": text  # Keep the raw output for debugging
        }
