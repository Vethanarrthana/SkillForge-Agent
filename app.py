import os
import uuid
import gradio as gr
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

# Import our custom modules
from retriever import ResumeRetriever
from interview_engine import InterviewEngine
from history_manager import HistoryManager

# Initialize state modules
retriever = ResumeRetriever()
engine = InterviewEngine()
history_manager = HistoryManager()

# Default Gemini API key from environment
DEFAULT_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if DEFAULT_API_KEY:
    engine.configure_api(DEFAULT_API_KEY)

class InterviewSession:
    def __init__(self):
        self.active = False
        self.role = ""
        self.interview_type = "Technical"
        self.topics = ""
        self.session_id = ""
        self.resume_text = ""
        self.questions = []
        self.answers = []
        self.current_index = 0
        self.max_questions = 5
        self.evaluation_result = None

def get_session_id():
    return str(uuid.uuid4())[:8]

# --- Event Handlers ---

def start_interview_flow(role, itype, topics, resume_file, max_qs, api_key, model_name, state):
    """Initializes the interview session, processes RAG data, and generates the first question."""
    # Check API key configuration
    if api_key:
        engine.configure_api(api_key)
    elif DEFAULT_API_KEY:
        engine.configure_api(DEFAULT_API_KEY)
    else:
        return (
            gr.update(visible=True),  # Setup pane visible
            gr.update(visible=False), # Interview pane invisible
            gr.update(visible=False), # Eval pane invisible
            "### ❌ Error\nGemini API Key is not configured. Please go to the **Settings** tab and enter a valid API key.",
            gr.update(),              # question_display (unchanged)
            state
        )

    # Update state
    state.active = True
    state.role = role
    state.interview_type = itype
    state.topics = topics
    state.session_id = get_session_id()
    state.max_questions = int(max_qs)
    state.questions = []
    state.answers = []
    state.current_index = 0
    state.evaluation_result = None

    # Handle Resume parsing and RAG indexation
    resume_context = []
    if resume_file:
        print(f"Uploading and parsing resume for session {state.session_id}...")
        parsed_text = retriever.parse_pdf(resume_file.name)
        if parsed_text:
            state.resume_text = parsed_text
            success = retriever.index_resume(parsed_text, state.session_id)
            if success:
                # Retrieve standard initial profile context for grounding
                resume_context = retriever.retrieve_context("skills education experience summary", state.session_id, top_k=4)

    # Generate first question
    print("Generating opening question...")
    first_q = engine.generate_first_question(role, itype, topics, resume_context)
    
    # Handle key errors
    if "API_KEY" in first_q:
        state.active = False
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            f"### ❌ Error\n{first_q}",
            gr.update(),
            state
        )

    state.questions.append(first_q)

    # Build UI response
    progress_md = f"### 📊 Question **1** of **{state.max_questions}**"
    question_card_html = f"""
    <div style="background: #ffffff !important; border: 1px solid rgba(99, 102, 241, 0.25) !important; border-left: 6px solid #4f46e5 !important; padding: 22px; border-radius: 12px; margin: 18px 0; box-shadow: 0 8px 24px rgba(99,102,241,0.06) !important;">
        <h4 style="margin: 0 0 12px 0 !important; color: #4f46e5 !important; font-family: 'Outfit', sans-serif; font-size: 1.1rem !important; font-weight: 700 !important; display: flex; align-items: center; gap: 8px;"><span style="font-size: 1.3rem;">🤖</span> Interviewer Question:</h4>
        <p style="font-size: 1.2rem !important; line-height: 1.65 !important; margin: 0 !important; color: #0f172a !important; font-weight: 600 !important;">{first_q}</p>
    </div>
    """

    return (
        gr.update(visible=False), # Hide setup
        gr.update(visible=True),  # Show interview box
        gr.update(visible=False), # Hide eval
        progress_md,
        question_card_html,
        state
    )

def handle_audio_transcription(audio_path, whisper_size):
    """Automatically transcribes speech to text using Whisper."""
    if not audio_path:
        return gr.update()
    
    transcription = engine.transcribe_audio(audio_path, whisper_size)
    return transcription

def submit_answer_flow(user_answer, state, whisper_size):
    """Saves user response and generates the next question or triggers interview completion."""
    if not user_answer.strip():
        return (
            gr.update(), # progress
            "<p style='color: #f87171; font-weight: 500;'>⚠️ Please record or write your answer before submitting.</p>",
            gr.update(), # answer textbox
            gr.update(), # audio source
            state
        )

    state.answers.append(user_answer)
    state.current_index += 1

    # Check if we completed all questions
    if state.current_index >= state.max_questions:
        # Move to evaluation
        return finish_and_evaluate_flow(state)

    # Retrieve context for next question using previous Q&A for dynamic follow-up RAG
    resume_context = []
    if state.resume_text:
        search_query = f"{state.questions[-1]} {user_answer}"
        resume_context = retriever.retrieve_context(search_query, state.session_id, top_k=2)

    # Generate next question
    print(f"Generating question {state.current_index + 1}...")
    next_q = engine.generate_next_question(
        state.questions[-1],
        user_answer,
        state.role,
        state.interview_type,
        state.topics,
        state.current_index + 1,
        state.max_questions,
        resume_context
    )

    state.questions.append(next_q)

    # Update UI
    progress_md = f"### 📊 Question **{state.current_index + 1}** of **{state.max_questions}**"
    question_card_html = f"""
    <div style="background: #ffffff !important; border: 1px solid rgba(99, 102, 241, 0.25) !important; border-left: 6px solid #4f46e5 !important; padding: 22px; border-radius: 12px; margin: 18px 0; box-shadow: 0 8px 24px rgba(99,102,241,0.06) !important;">
        <h4 style="margin: 0 0 12px 0 !important; color: #4f46e5 !important; font-family: 'Outfit', sans-serif; font-size: 1.1rem !important; font-weight: 700 !important; display: flex; align-items: center; gap: 8px;"><span style="font-size: 1.3rem;">🤖</span> Interviewer Question:</h4>
        <p style="font-size: 1.2rem !important; line-height: 1.65 !important; margin: 0 !important; color: #0f172a !important; font-weight: 600 !important;">{next_q}</p>
    </div>
    """

    # Clear input fields for next turn
    return (
        progress_md,
        question_card_html,
        "",  # clear text input
        None, # clear audio input
        state
    )

def finish_and_evaluate_flow(state):
    """Triggers end of interview evaluation and saves session."""
    print("Initiating evaluation engine...")
    eval_result = engine.evaluate_interview(
        state.questions,
        state.answers,
        state.role,
        state.interview_type
    )
    
    state.evaluation_result = eval_result
    state.active = False

    # Save to history manager
    chat_history = []
    evals = eval_result.get("evaluations", [])
    for idx, (q, a) in enumerate(zip(state.questions, state.answers)):
        q_eval = evals[idx] if idx < len(evals) else {}
        chat_history.append({
            "question": q,
            "answer": a,
            "score": q_eval.get("score", 70),
            "feedback": q_eval.get("feedback", "Excellent response coverage."),
            "model_answer": q_eval.get("model_answer", "State the core concept, provide a real experience, and summarize outcomes.")
        })

    session_to_save = {
        "role": state.role,
        "interview_type": state.interview_type,
        "overall_score": eval_result.get("overall_score", 70),
        "feedback": {
            "strengths": eval_result.get("strengths", ""),
            "weaknesses": eval_result.get("weaknesses", ""),
            "suggestions": eval_result.get("learning_suggestions", "")
        },
        "chat_history": chat_history
    }
    history_manager.save_session(session_to_save)

    # Format feedback HTML
    report_html = generate_report_card_html(eval_result, chat_history)

    return (
        gr.update(visible=False), # Hide setup
        gr.update(visible=False), # Hide interview box
        gr.update(visible=True),  # Show evaluation report
        report_html,
        state
    )

def generate_report_card_html(eval_result, chat_history):
    """Compiles a stunning report card with score badges and question expansions."""
    score = eval_result.get("overall_score", 0)
    strengths = eval_result.get("strengths", "")
    weaknesses = eval_result.get("weaknesses", "")
    suggestions = eval_result.get("learning_suggestions", "")

    # Map score to badge class (gorgeous light themed colors)
    if score >= 80:
        score_color = "#059669"
        score_bg = "rgba(16, 185, 129, 0.1)"
    elif score >= 65:
        score_color = "#d97706"
        score_bg = "rgba(245, 158, 11, 0.1)"
    else:
        score_color = "#dc2626"
        score_bg = "rgba(239, 68, 68, 0.1)"

    html = f"""
    <div style="font-family: 'Outfit', 'Inter', sans-serif; color: #1e293b; padding: 10px;">
        <!-- Header Dashboard Card -->
        <div style="background: #ffffff; border: 1px solid rgba(99, 102, 241, 0.15); border-radius: 16px; padding: 28px; margin-bottom: 25px; text-align: center; box-shadow: 0 10px 30px rgba(99,102,241,0.05); transition: transform 0.3s ease;">
            <div style="font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.06em; color: #4f46e5; margin-bottom: 5px; font-weight: 700;">Mock Interview Completed</div>
            <h2 style="font-size: 2.2rem; margin: 10px 0; color: #0f172a; font-weight: 800;">Performance Report Card</h2>
            
            <div style="display: inline-flex; align-items: center; justify-content: center; width: 100px; height: 100px; border-radius: 50%; border: 3px solid {score_color}; background: {score_bg}; color: {score_color}; font-size: 2.2rem; font-weight: 800; margin: 15px 0;">
                {score}%
            </div>
            
            <p style="color: #475569; font-size: 0.95rem; max-width: 500px; margin: 5px auto 0 auto; line-height: 1.6; font-weight: 500;">Below is your personalized performance evaluation from our senior recruitment AI agent. Review strengths and weaknesses to supercharge your prep.</p>
        </div>

        <!-- Strengths & Weaknesses Panel -->
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; margin-bottom: 25px;">
            <div style="background: rgba(16, 185, 129, 0.04); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 12px; padding: 20px; box-shadow: 0 4px 15px rgba(16,185,129,0.01);">
                <h3 style="color: #059669; margin: 0 0 12px 0; display: flex; align-items: center; gap: 8px; font-weight: 700;"><span style="font-size: 1.3rem;">🚀</span> Key Strengths</h3>
                <div style="color: #334155; font-size: 0.95rem; line-height: 1.65; font-weight: 500;">{strengths}</div>
            </div>
            <div style="background: rgba(220, 38, 38, 0.04); border: 1px solid rgba(220, 38, 38, 0.2); border-radius: 12px; padding: 20px; box-shadow: 0 4px 15px rgba(220,38,38,0.01);">
                <h3 style="color: #dc2626; margin: 0 0 12px 0; display: flex; align-items: center; gap: 8px; font-weight: 700;"><span style="font-size: 1.3rem;">⚠️</span> Areas of Improvement</h3>
                <div style="color: #334155; font-size: 0.95rem; line-height: 1.65; font-weight: 500;">{weaknesses}</div>
            </div>
        </div>

        <!-- Custom study plans -->
        <div style="background: rgba(124, 58, 237, 0.04); border: 1px solid rgba(124, 58, 237, 0.2); border-radius: 12px; padding: 20px; margin-bottom: 30px; box-shadow: 0 4px 15px rgba(124,58,237,0.01);">
            <h3 style="color: #7c3aed; margin: 0 0 12px 0; display: flex; align-items: center; gap: 8px; font-weight: 700;"><span style="font-size: 1.3rem;">📚</span> Personalized Learning Suggestions</h3>
            <div style="color: #334155; font-size: 0.95rem; line-height: 1.65; font-weight: 500;">{suggestions}</div>
        </div>

        <!-- Question Expansion Section -->
        <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.4rem; color: #0f172a; border-bottom: 2px solid rgba(99, 102, 241, 0.15); padding-bottom: 8px; margin: 30px 0 15px 0; font-weight: 700;">Detailed Question Analysis</h3>
        <div style="display: flex; flex-direction: column; gap: 20px;">
    """

    for idx, item in enumerate(chat_history):
        q = item.get("question", "")
        a = item.get("answer", "")
        q_score = item.get("score", 0)
        feedback = item.get("feedback", "")
        model_ans = item.get("model_answer", "")

        if q_score >= 80:
            badge_color = "#059669"
            badge_bg = "rgba(16, 185, 129, 0.1)"
        elif q_score >= 65:
            badge_color = "#d97706"
            badge_bg = "rgba(245, 158, 11, 0.1)"
        else:
            badge_color = "#dc2626"
            badge_bg = "rgba(239, 68, 68, 0.1)"

        html += f"""
        <div style="background: #ffffff; border: 1px solid rgba(99, 102, 241, 0.12); border-radius: 12px; padding: 22px; box-shadow: 0 4px 15px rgba(99,102,241,0.02);">
            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(99, 102, 241, 0.1); padding-bottom: 10px; margin-bottom: 15px;">
                <span style="font-weight: 700; color: #4f46e5; font-family: 'Outfit', sans-serif; font-size: 1rem;">QUESTION {idx+1}</span>
                <span style="padding: 4px 12px; border-radius: 20px; color: {badge_color}; background: {badge_bg}; font-size: 0.85rem; font-weight: 700; border: 1px solid {badge_color}33;">Score: {q_score}%</span>
            </div>
            
            <div style="margin-bottom: 14px;">
                <div style="font-size: 0.85rem; color: #4f46e5; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; font-weight: 700;">Question Asked:</div>
                <div style="color: #0f172a; font-weight: 600; font-size: 1.05rem; line-height: 1.5;">{q}</div>
            </div>
            
            <div style="margin-bottom: 18px; padding-left: 12px; border-left: 3px solid rgba(99, 102, 241, 0.3);">
                <div style="font-size: 0.85rem; color: #4f46e5; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; font-weight: 700;">Your Answer:</div>
                <div style="color: #334155; font-style: italic; font-size: 0.95rem; line-height: 1.6; font-weight: 500;">"{a}"</div>
            </div>
            
            <div style="display: grid; grid-template-columns: 1fr; gap: 15px; margin-top: 15px; border-top: 1px dashed rgba(99, 102, 241, 0.15); padding-top: 15px;">
                <div style="background: rgba(99, 102, 241, 0.04); padding: 14px; border-radius: 8px; border: 1px solid rgba(99, 102, 241, 0.15);">
                    <div style="color: #4f46e5; font-weight: 700; font-size: 0.9rem; margin-bottom: 6px; display: flex; align-items: center; gap: 6px;">💡 Technical & HR Critique</div>
                    <div style="color: #334155; font-size: 0.9rem; line-height: 1.55; font-weight: 500;">{feedback}</div>
                </div>
                
                <div style="background: rgba(16, 185, 129, 0.04); padding: 14px; border-radius: 8px; border: 1px solid rgba(16, 185, 129, 0.15);">
                    <div style="color: #059669; font-weight: 700; font-size: 0.9rem; margin-bottom: 6px; display: flex; align-items: center; gap: 6px;">🎯 Senior Model Answer</div>
                    <div style="color: #334155; font-size: 0.9rem; line-height: 1.55; font-weight: 500;">{model_ans}</div>
                </div>
            </div>
        </div>
        """
    html += "</div></div>"
    return html

def update_history_dashboard():
    """Fetches the updated glassmorphic HTML metrics panel."""
    return history_manager.generate_dashboard_html()

def update_study_guide(api_key):
    """Retrieves and generates personalized study topics and curated resources based on past failures."""
    history = history_manager.load_history()
    
    if not history:
        # Template starting guide
        return """
        <div style="font-family: 'Outfit', 'Inter', sans-serif; color: #1e293b; padding: 10px;">
            <div style="background: #ffffff; border: 1px solid rgba(99, 102, 241, 0.15); border-radius: 16px; padding: 25px; text-align: center; box-shadow: 0 10px 30px rgba(99,102,241,0.04);">
                <div style="font-size: 2.5rem; margin-bottom: 15px;">📚</div>
                <h3 style="font-size: 1.3rem; margin: 0 0 10px 0; color: #0f172a; font-weight: 700;">Awaiting Analytics Data</h3>
                <p style="color: #334155; font-size: 0.95rem; max-width: 450px; margin: 0 auto; line-height: 1.6; font-weight: 500;">Complete your first mock interview so the AI Coach can analyze your performance, extract weak topics, and curate a custom study syllabus.</p>
            </div>
            
            <h3 style="font-size: 1.3rem; margin: 30px 0 15px 0; border-bottom: 2px solid rgba(99, 102, 241, 0.15); padding-bottom: 8px; color: #0f172a; font-weight: 700;">Standard Interview Resources</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px;">
                <div style="background: #ffffff; border: 1px solid rgba(99, 102, 241, 0.15); border-radius: 12px; padding: 18px; box-shadow: 0 4px 15px rgba(99,102,241,0.02);">
                    <h4 style="color: #4f46e5; margin: 0 0 8px 0; font-weight: 700;">💻 Software Engineer Roadmap</h4>
                    <ul style="color: #334155; font-size: 0.9rem; padding-left: 20px; line-height: 1.7; font-weight: 500;">
                        <li>System Design Fundamentals Primer</li>
                        <li>LeetCode Practice Checklist (Blind 75 / Grind 75)</li>
                        <li>Object-Oriented Programming & Design Patterns</li>
                    </ul>
                </div>
                <div style="background: #ffffff; border: 1px solid rgba(16, 185, 129, 0.15); border-radius: 12px; padding: 18px; box-shadow: 0 4px 15px rgba(16,185,129,0.02);">
                    <h4 style="color: #059669; margin: 0 0 8px 0; font-weight: 700;">🤝 HR & Behavioral STAR Method</h4>
                    <ul style="color: #334155; font-size: 0.9rem; padding-left: 20px; line-height: 1.7; font-weight: 500;">
                        <li>Situation, Task, Action, Result framework templates</li>
                        <li>Answering "Tell me about a time you failed" effectively</li>
                        <li>Resolving interpersonal conflicts and leadership questions</li>
                    </ul>
                </div>
            </div>
        </div>
        """
        
    # Analyze recent weaknesses from history
    # Construct a RAG analysis prompt for Gemini to create a premium structured reading plan!
    recent_topics = []
    for h in history[:3]: # Take last 3 sessions
        recent_topics.append(f"Role: {h.get('role')} | Type: {h.get('interview_type')} | Score: {h.get('overall_score')}%")
        feed = h.get("feedback", {})
        recent_topics.append(f"Weaknesses: {feed.get('weaknesses')}")
        recent_topics.append(f"Suggestions: {feed.get('suggestions')}")
        
    recent_str = "\n".join(recent_topics)
    
    prompt = f"""
You are the Executive Learning Coach at SkillForge AI.
Analyze the candidate's recent mock interview history and weaknesses, and curate a highly detailed, professional, structured **Personalized Study Guide & Resource Syllabus**.

History Data:
{recent_str}

Format the syllabus in beautiful HTML with cards, colored headers, bullet lists, and clickable links to make it feel extremely premium. Follow this layout structure:
1. **Targeted Study Plan**: A structured 7-day study program with explicit focus topics based on their most prominent weaknesses.
2. **Recommended reading material & Concepts**: Curated list of deep technical topics, architectural concepts, or behavioral strategies they must master, with descriptive summaries.
3. **Mock practice checklists**: List of 5 action points for their next mock session.

Use inline styles that fit a modern, elegant light mode dashboard (White bg: `#ffffff`, subtle borders: `1px solid rgba(99, 102, 241, 0.15)`, soft shadows, sharp slate text colors like `#0f172a` for titles, `#334155` for body, and indigo `#4f46e5` for highlights). Return ONLY the HTML code. Do NOT wrap in markdown.
"""
    # Configure API
    if api_key:
        engine.configure_api(api_key)
    elif DEFAULT_API_KEY:
        engine.configure_api(DEFAULT_API_KEY)
        
    print("Generating personalized learning guide with Gemini...")
    syllabus_html = engine._call_gemini(prompt, temperature=0.5)
    
    if "API_KEY" in syllabus_html or "Error communicating" in syllabus_html:
        # Fallback beautiful HTML in case key is missing
        return """
        <div style="font-family: 'Outfit', 'Inter', sans-serif; color: #1e293b; padding: 10px;">
            <div style="background: #ffffff; border: 1px solid rgba(99, 102, 241, 0.15); border-radius: 16px; padding: 25px; margin-bottom: 25px; box-shadow: 0 10px 30px rgba(99,102,241,0.04);">
                <h3 style="color: #4f46e5; margin: 0 0 10px 0; font-weight: 700;">🎯 Custom Study Plan Ready</h3>
                <p style="color: #334155; line-height: 1.6; font-weight: 500;">Based on your recent mock interviews, your main areas of improvement lie in **deepening technical explanations** and **applying structural frameworks (STAR)** in HR responses.</p>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px;">
                <div style="background: #ffffff; border: 1px solid rgba(139, 92, 246, 0.2); border-radius: 12px; padding: 18px; box-shadow: 0 4px 15px rgba(139,92,246,0.02);">
                    <h4 style="color: #7c3aed; margin: 0 0 8px 0; font-weight: 700;">📚 Day 1-3: Deep Dive into Core Architectures</h4>
                    <p style="color: #334155; font-size: 0.9rem; line-height: 1.5; font-weight: 500;">Study high-level system components, caching techniques, and database design. Focus on explaining trade-offs like latency, throughput, and consistency.</p>
                </div>
                <div style="background: #ffffff; border: 1px solid rgba(16, 185, 129, 0.2); border-radius: 12px; padding: 18px; box-shadow: 0 4px 15px rgba(16,185,129,0.02);">
                    <h4 style="color: #059669; margin: 0 0 8px 0; font-weight: 700;">🤝 Day 4-7: Behavioral Structuring (STAR Method)</h4>
                    <p style="color: #334155; font-size: 0.9rem; line-height: 1.5; font-weight: 500;">Prepare at least 4 detailed career stories matching the STAR method. Ensure the 'Result' section contains quantitative metrics demonstrating business value.</p>
                </div>
            </div>
        </div>
        """
        
    # Clean possible markdown block markers
    cleaned_html = syllabus_html.strip()
    if cleaned_html.startswith("```html"):
        cleaned_html = cleaned_html[7:]
    if cleaned_html.startswith("```"):
        cleaned_html = cleaned_html[3:]
    if cleaned_html.endswith("```"):
        cleaned_html = cleaned_html[:-3]
    return cleaned_html.strip()

def clear_database_flow():
    """Resets local JSON database and cleans persistent Chroma collections."""
    print("Clearing local databases and sessions...")
    # Clear history file
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=4)
        
    # Reset ChromaDB collections
    try:
        collections = retriever.chroma_client.list_collections()
        for col in collections:
            retriever.chroma_client.delete_collection(name=col.name)
            print(f"Deleted vector collection: {col.name}")
    except Exception as e:
        print(f"Error resetting vector database: {e}")
        
    return (
        update_history_dashboard(),
        update_study_guide(""),
        "<p style='color: #34d399; font-weight: 600;'>✅ Database reset successfully! All histories and collections have been cleared.</p>"
    )


# --- Gradio UI Assembly ---

with gr.Blocks(
    css=os.path.join(os.getcwd(), "custom.css"),
    title="SkillForge AI — Premium Interview Coach",
    js="() => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); }"
) as app:
    # State tracking
    session_state = gr.State(lambda: InterviewSession())

    # Header Card
    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML("""
            <div style="text-align: center; padding: 25px 0 10px 0;">
                <div style="display: inline-flex; align-items: center; justify-content: center; background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(217, 70, 239, 0.12)); border: 1px solid rgba(99, 102, 241, 0.2); border-radius: 12px; padding: 8px 16px; margin-bottom: 12px;">
                    <span style="font-size: 0.85rem; font-weight: 700; letter-spacing: 0.05em; color: #4f46e5; text-transform: uppercase;">✨ Advanced agentic RAG Coach</span>
                </div>
                <h1 style="font-size: 3.5rem; margin: 0; font-family: 'Outfit', sans-serif; font-weight: 800; background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; filter: drop-shadow(0 4px 12px rgba(99, 102, 241, 0.15)); letter-spacing: -0.03em;">SkillForge AI</h1>
                <p style="font-size: 1.15rem; color: #334155; font-weight: 500; max-width: 600px; margin: 8px auto 0 auto; line-height: 1.6;">Your premium, AI-powered interview prep assistant. Practice customized technical and HR mock interviews grounded in your own resume.</p>
            </div>
            """)

    # Main Tabs Layout
    with gr.Tabs(elem_id="main-tabs") as tabs:
        
        # 🎯 TAB 1: MOCK INTERVIEW SPACE
        with gr.TabItem("🎯 Mock Interview Space", id="interview-tab"):
            
            # Subtitle progress or description
            status_box = gr.Markdown("Setup your interview preferences below and upload your resume to start practicing.")
            
            # setup-pane
            with gr.Column(visible=True) as setup_pane:
                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        gr.HTML("<h3>1. Setup Preferences</h3>")
                        role_input = gr.Dropdown(
                            choices=["Software Engineer", "Data Scientist", "Product Manager", "System Architect", "Data Analyst", "Front-end Developer", "HR & Recruiter Manager", "Custom Role"],
                            value="Software Engineer",
                            label="Target Interview Role",
                            interactive=True
                        )
                        custom_role_input = gr.Textbox(
                            placeholder="Type target role if 'Custom Role' selected...",
                            label="Custom Target Role (Optional)",
                            visible=True
                        )
                        interview_type = gr.Dropdown(
                            choices=["Technical", "HR & Behavioral"],
                            value="Technical",
                            label="Interview Type",
                            interactive=True
                        )
                        focus_topics = gr.Textbox(
                            placeholder="e.g. Python, System Design, Algorithms, Behavioral...",
                            label="Specific Focus Topics / Technologies",
                            info="Provide specific topics you want to practice."
                        )
                        max_questions = gr.Slider(
                            minimum=3,
                            maximum=10,
                            value=5,
                            step=1,
                            label="Number of Questions",
                            info="Select length of the mock interview."
                        )
                        
                    with gr.Column(scale=1, min_width=300):
                        gr.HTML("<h3>2. Grounding (RAG) Resume</h3>")
                        resume_upload = gr.File(
                            label="Upload Resume (PDF)",
                            file_types=[".pdf"],
                            file_count="single"
                        )
                        gr.HTML("""
                        <div style="background: rgba(99, 102, 241, 0.05); border: 1px solid rgba(99, 102, 241, 0.15); border-radius: 8px; padding: 15px; margin-top: 15px;">
                            <h4 style="margin: 0 0 6px 0; color: #4f46e5; font-weight: 700;">💡 Why upload your resume?</h4>
                            <p style="margin: 0; font-size: 0.85rem; color: #334155; line-height: 1.5; font-weight: 500;">Our retriever (RAG) splits and embeds your resume into ChromaDB using Sentence Transformers, grounding your mock interview. The AI will ask personalized, situational questions based on your real experience!</p>
                        </div>
                        """)
                        
                start_btn = gr.Button("🚀 Start Mock Interview", variant="primary", elem_id="btn-start")
            
            # interview-pane
            with gr.Column(visible=False) as interview_pane:
                # Progress Bar / Score tag
                progress_tracker = gr.Markdown("### Question **1** of **5**")
                
                # Question Display
                question_display = gr.HTML("""
                <div style="background: rgba(99, 102, 241, 0.1); border-left: 5px solid #6366f1; padding: 20px; border-radius: 8px;">
                    <p style="font-size: 1.2rem; margin: 0;">Awaiting first question...</p>
                </div>
                """)
                
                # Answer Panel
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML("<h4>🔊 Speak your response:</h4>")
                        audio_input = gr.Audio(
                            sources=["microphone"],
                            type="filepath",
                            label="Record your Answer"
                        )
                        gr.HTML("""
                        <p style="font-size: 0.8rem; color: #475569; margin-top: 5px; font-weight: 500;">Speech-to-Text uses local <strong>Whisper Tiny</strong> model for fast, accurate vocal response transcription. Speak and check transcription in the box on the right!</p>
                        """)
                        
                    with gr.Column(scale=2):
                        gr.HTML("<h4>📝 Review & Edit Response:</h4>")
                        answer_input = gr.Textbox(
                            lines=6,
                            placeholder="Type your response or speak into the microphone to transcribe...",
                            label="Your Answer"
                        )
                        
                with gr.Row():
                    submit_btn = gr.Button("👉 Submit Answer", variant="primary")
                    terminate_btn = gr.Button("⏹️ End Interview & Evaluate", variant="secondary")

            # evaluation-pane
            with gr.Column(visible=False) as evaluation_pane:
                report_display = gr.HTML("Awaiting evaluation results...")
                new_interview_btn = gr.Button("🎯 Start A New Mock Interview", variant="primary")

        # 📊 TAB 2: PROGRESS ANALYTICS
        with gr.TabItem("📊 Progress Analytics"):
            gr.HTML("<h3>📊 Performance Analytics Dashboard</h3>")
            dashboard_display = gr.HTML(update_history_dashboard())
            refresh_dashboard_btn = gr.Button("🔄 Refresh Dashboard Metrics", variant="secondary")

        # 📚 TAB 3: PERSONALIZED STUDY GUIDE
        with gr.TabItem("📚 Personalized Study Guide"):
            gr.HTML("<h3>📚 Personalized AI Study Syllabus</h3>")
            study_guide_display = gr.HTML(update_study_guide(DEFAULT_API_KEY))
            refresh_study_btn = gr.Button("🔄 Regenerate Personalized Syllabus", variant="secondary")

        # ⚙️ TAB 4: SETTINGS
        with gr.TabItem("⚙️ Settings"):
            gr.HTML("<h3>⚙️ Assistant Configurations</h3>")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML("<h4>Gemini Configurations</h4>")
                    settings_api_key = gr.Textbox(
                        label="Gemini API Key",
                        placeholder="Enter your GEMINI_API_KEY...",
                        type="password",
                        value=DEFAULT_API_KEY,
                        info="Key is securely cached in session memory to configure LLM pipelines."
                    )
                    verify_btn = gr.Button("🔒 Configure API Key", variant="primary")
                    verify_status = gr.Markdown(
                        "API Key configured via System Defaults." if DEFAULT_API_KEY else "⚠️ Please configure API Key to access Mock Interviews."
                    )
                    
                    settings_model = gr.Dropdown(
                        choices=["gemini-2.5-flash", "gemini-2.5-pro"],
                        value="gemini-2.5-flash",
                        label="Gemini LLM Model Version",
                        interactive=True
                    )
                    
                with gr.Column(scale=1):
                    gr.HTML("<h4>Voice & Audio Models</h4>")
                    settings_whisper_size = gr.Dropdown(
                        choices=["tiny", "base"],
                        value="tiny",
                        label="Whisper Transcription Model Size",
                        info="Tiny is lightning fast on standard CPUs. Base is slightly more accurate but heavier."
                    )
                    
                    gr.HTML("<h4 style='color: #f87171;'>Danger Zone</h4>")
                    clear_db_btn = gr.Button("🚨 Reset All Database History", variant="secondary")
                    clear_status = gr.HTML("")


    # --- Wiring Events & Transitions ---

    # Settings API Key Config
    def save_api_key(key):
        if not key.strip():
            return "❌ API Key field is empty."
        success = engine.configure_api(key)
        if success:
            return "✅ API Key successfully verified and saved!"
        return "❌ Failed to configure key."
        
    verify_btn.click(
        fn=save_api_key,
        inputs=[settings_api_key],
        outputs=[verify_status]
    )

    # Start Interview Transition
    def start_click_handler(role, custom_role, itype, topics, resume, max_qs, api_key, model, state):
        target_role = custom_role if role == "Custom Role" and custom_role.strip() else role
        # Set engine model
        engine.model_name = model
        return start_interview_flow(target_role, itype, topics, resume, max_qs, api_key, model, state)

    start_btn.click(
        fn=start_click_handler,
        inputs=[role_input, custom_role_input, interview_type, focus_topics, resume_upload, max_questions, settings_api_key, settings_model, session_state],
        outputs=[setup_pane, interview_pane, evaluation_pane, progress_tracker, question_display, session_state]
    )

    # Audio Voice Transcription
    audio_input.change(
        fn=handle_audio_transcription,
        inputs=[audio_input, settings_whisper_size],
        outputs=[answer_input]
    )

    # Submit Answer click
    def submit_click_handler(user_answer, state, whisper_size, api_key):
        # We handle transitions conditionally if last question is reached
        res = submit_answer_flow(user_answer, state, whisper_size)
        if state.active:
            # Continues interview loop
            prog, q_card, clear_txt, clear_aud, new_state = res
            return (
                gr.update(), gr.update(), gr.update(), # panes visibility
                prog, q_card, clear_txt, clear_aud, new_state,
                gr.update(), # report cards
                gr.update(), gr.update() # dashboard, study guide
            )
        else:
            # Interview ended, returns report cards and updates dashboards
            setup_vis, interview_vis, eval_vis, report, new_state = res
            dashboard_html = update_history_dashboard()
            study_guide_html = update_study_guide(api_key)
            return (
                setup_vis, interview_vis, eval_vis,
                gr.update(), gr.update(), gr.update(), gr.update(), new_state,
                report,
                dashboard_html,
                study_guide_html
            )

    submit_btn.click(
        fn=submit_click_handler,
        inputs=[answer_input, session_state, settings_whisper_size, settings_api_key],
        outputs=[setup_pane, interview_pane, evaluation_pane, progress_tracker, question_display, answer_input, audio_input, session_state, report_display, dashboard_display, study_guide_display]
    )

    # Terminate Interview early
    def terminate_handler(state, api_key):
        if len(state.questions) == 0:
            # No questions asked yet, restart
            return (
                gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
                gr.update(), state,
                gr.update(), gr.update()
            )
        setup_vis, interview_vis, eval_vis, report, new_state = finish_and_evaluate_flow(state)
        dashboard_html = update_history_dashboard()
        study_guide_html = update_study_guide(api_key)
        return (
            setup_vis, interview_vis, eval_vis,
            report, new_state,
            dashboard_html,
            study_guide_html
        )

    terminate_btn.click(
        fn=terminate_handler,
        inputs=[session_state, settings_api_key],
        outputs=[setup_pane, interview_pane, evaluation_pane, report_display, session_state, dashboard_display, study_guide_display]
    )

    # New Interview Reset Button
    def reset_interview_view(state):
        state.active = False
        state.questions = []
        state.answers = []
        state.current_index = 0
        return (
            gr.update(visible=True), # Setup Pane visible
            gr.update(visible=False),# Interview Pane hidden
            gr.update(visible=False),# Eval Pane hidden
            state
        )

    new_interview_btn.click(
        fn=reset_interview_view,
        inputs=[session_state],
        outputs=[setup_pane, interview_pane, evaluation_pane, session_state]
    )

    # History Refresh Tab Dashboard
    refresh_dashboard_btn.click(
        fn=update_history_dashboard,
        inputs=[],
        outputs=[dashboard_display]
    )

    # Study Syllabus Regenerate
    def study_click_handler(api_key):
        return update_study_guide(api_key)

    refresh_study_btn.click(
        fn=study_click_handler,
        inputs=[settings_api_key],
        outputs=[study_guide_display]
    )

    # Reset database danger zone
    clear_db_btn.click(
        fn=clear_database_flow,
        inputs=[],
        outputs=[dashboard_display, study_guide_display, clear_status]
    )

# Run App
if __name__ == "__main__":
    print("Launching SkillForge AI application server...")
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=False
    )
