import os
import json
import uuid
from datetime import datetime

HISTORY_FILE = os.path.join(os.getcwd(), "interview_history.json")

class HistoryManager:
    def __init__(self):
        self.file_path = HISTORY_FILE
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        """Create an empty history JSON list if it doesn't exist."""
        if not os.path.exists(self.file_path):
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=4)

    def load_history(self):
        """Load and return all completed interview sessions from history."""
        self._ensure_file_exists()
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # Sort by timestamp descending
                if isinstance(data, list):
                    data.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
                    return data
            return []
        except Exception as e:
            print(f"Error loading history: {e}")
            return []

    def save_session(self, session_data):
        """Append a newly completed interview session to history."""
        try:
            history = self.load_history()
            
            # Formulate session data
            session_id = str(uuid.uuid4())[:8]
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            completed_session = {
                "session_id": session_id,
                "timestamp": timestamp,
                "role": session_data.get("role", "General Candidate"),
                "interview_type": session_data.get("interview_type", "General"),
                "overall_score": session_data.get("overall_score", 0),
                "feedback": session_data.get("feedback", {}),
                "chat_history": session_data.get("chat_history", [])
            }
            
            history.append(completed_session)
            
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=4)
                
            print(f"Successfully saved session {session_id} to history.")
            return completed_session
        except Exception as e:
            print(f"Error saving session: {e}")
            return None

    def get_metrics(self):
        """Analyze history and return computed aggregate metrics."""
        history = self.load_history()
        
        if not history:
            return {
                "total_interviews": 0,
                "avg_score": 0,
                "best_score": 0,
                "recent_scores": [],
                "recent_dates": []
            }
            
        scores = [s.get("overall_score", 0) for s in history]
        dates = [s.get("timestamp", "")[:10] for s in history] # YYYY-MM-DD
        
        avg_score = round(sum(scores) / len(scores), 1)
        best_score = max(scores)
        
        return {
            "total_interviews": len(history),
            "avg_score": avg_score,
            "best_score": best_score,
            "recent_scores": scores[:10][::-1],  # Limit to last 10, chronological order
            "recent_dates": dates[:10][::-1]
        }

    def generate_dashboard_html(self):
        """Generates a premium glassmorphic HTML/CSS visual dashboard of progress."""
        history = self.load_history()
        metrics = self.get_metrics()
        
        # Premium Styling
        html = """
        <div class="dashboard-container">
            <style>
                .dashboard-container {
                    font-family: 'Outfit', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                    color: #1e293b !important;
                    padding: 15px 5px;
                }
                .metrics-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                    gap: 20px;
                    margin-bottom: 30px;
                }
                .metric-card {
                    background: #ffffff !important;
                    border: 1px solid rgba(99, 102, 241, 0.15) !important;
                    border-radius: 16px;
                    padding: 24px;
                    text-align: center;
                    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.05) !important;
                    transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.3s ease;
                }
                .metric-card:hover {
                    transform: translateY(-4px);
                    border-color: rgba(99, 102, 241, 0.35) !important;
                    box-shadow: 0 12px 35px rgba(99, 102, 241, 0.12) !important;
                }
                .metric-label {
                    font-size: 0.9rem;
                    text-transform: uppercase;
                    letter-spacing: 0.06em;
                    color: #4f46e5 !important;
                    margin-bottom: 10px;
                    font-weight: 600 !important;
                }
                .metric-value {
                    font-size: 3rem;
                    font-weight: 800;
                    color: #4f46e5 !important;
                    text-shadow: none !important;
                }
                .metric-value.success {
                    color: #10b981 !important;
                    text-shadow: none !important;
                }
                .metric-value.info {
                    color: #0284c7 !important;
                    text-shadow: none !important;
                }
                .section-header {
                    font-size: 1.5rem;
                    font-weight: 700;
                    margin: 35px 0 15px 0;
                    color: #0f172a !important;
                    border-bottom: 2px solid rgba(99, 102, 241, 0.15) !important;
                    padding-bottom: 10px;
                }
                .history-list {
                    display: flex;
                    flex-direction: column;
                    gap: 15px;
                }
                .history-card {
                    background: #ffffff !important;
                    border: 1px solid rgba(99, 102, 241, 0.12) !important;
                    border-radius: 14px;
                    padding: 18px 24px;
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    cursor: pointer;
                    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
                    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.02) !important;
                }
                .history-card:hover {
                    background: #f8fafc !important;
                    border-color: rgba(99, 102, 241, 0.3) !important;
                    transform: translateX(4px) !important;
                }
                .card-left {
                    display: flex;
                    flex-direction: column;
                    gap: 6px;
                }
                .card-title {
                    font-size: 1.15rem;
                    font-weight: 700;
                    color: #0f172a !important;
                }
                .card-meta {
                    display: flex;
                    gap: 12px;
                    font-size: 0.85rem;
                    color: #334155 !important;
                    align-items: center;
                }
                .badge {
                    padding: 4px 10px;
                    border-radius: 9999px;
                    font-size: 0.75rem;
                    font-weight: 700;
                    letter-spacing: 0.02em;
                }
                .badge-tech {
                    background: rgba(99, 102, 241, 0.1) !important;
                    color: #4f46e5 !important;
                    border: 1px solid rgba(99, 102, 241, 0.2) !important;
                }
                .badge-hr {
                    background: rgba(236, 72, 153, 0.1) !important;
                    color: #db2777 !important;
                    border: 1px solid rgba(236, 72, 153, 0.2) !important;
                }
                .card-right {
                    display: flex;
                    align-items: center;
                    gap: 15px;
                }
                .score-ring {
                    width: 50px;
                    height: 50px;
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-weight: 800;
                    font-size: 1rem;
                    border: 2px solid;
                }
                .score-ring.green {
                    border-color: #10b981 !important;
                    color: #10b981 !important;
                    background: rgba(16, 185, 129, 0.1) !important;
                    box-shadow: none !important;
                }
                .score-ring.yellow {
                    border-color: #d97706 !important;
                    color: #d97706 !important;
                    background: rgba(245, 158, 11, 0.1) !important;
                    box-shadow: none !important;
                }
                .score-ring.red {
                    border-color: #dc2626 !important;
                    color: #dc2626 !important;
                    background: rgba(239, 68, 68, 0.1) !important;
                    box-shadow: none !important;
                }
                .empty-state {
                    text-align: center;
                    padding: 50px 30px;
                    background: #ffffff !important;
                    border-radius: 16px;
                    border: 1px dashed rgba(99, 102, 241, 0.2) !important;
                    color: #334155 !important;
                    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.02) !important;
                }
                .empty-icon {
                    font-size: 3rem;
                    margin-bottom: 15px;
                    opacity: 0.8;
                }
            </style>

            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-label">Completed Sessions</div>
                    <div class="metric-value info">{total_interviews}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Average Score</div>
                    <div class="metric-value {score_class}">{avg_score}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Peak Performance</div>
                    <div class="metric-value success">{best_score}%</div>
                </div>
            </div>

            <div class="section-header">Performance Timeline</div>
        """
        
        score_class = "success" if metrics["avg_score"] >= 80 else ("warning" if metrics["avg_score"] >= 65 else "danger")
        if score_class == "warning":
            html = html.replace("{score_class}", "info") # map warning to info color
        elif score_class == "danger":
            html = html.replace("{score_class}", "danger") # keep standard color or violet
        else:
            html = html.replace("{score_class}", "success")
            
        html = html.replace("{total_interviews}", str(metrics["total_interviews"]))
        html = html.replace("{avg_score}", str(metrics["avg_score"]))
        html = html.replace("{best_score}", str(metrics["best_score"]))

        if not history:
            html += """
            <div class="empty-state">
                <div class="empty-icon">🎯</div>
                <h3>Your journey starts here!</h3>
                <p>Launch a mock interview session to see your analytics and detailed report card history.</p>
            </div>
            """
        else:
            html += '<div class="history-list">'
            for session in history:
                sess_id = session.get("session_id", "N/A")
                role = session.get("role", "General")
                itype = session.get("interview_type", "Technical")
                timestamp = session.get("timestamp", "")
                score = session.get("overall_score", 0)
                
                # Format Date
                try:
                    dt = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                    formatted_date = dt.strftime("%b %d, %Y - %I:%M %p")
                except Exception:
                    formatted_date = timestamp
                    
                # Badges & Scores
                badge_class = "badge-tech" if itype.lower() == "technical" else "badge-hr"
                
                if score >= 80:
                    score_ring_class = "green"
                elif score >= 65:
                    score_ring_class = "yellow"
                else:
                    score_ring_class = "red"
                
                html += f"""
                <div class="history-card">
                    <div class="card-left">
                        <div class="card-title">{role}</div>
                        <div class="card-meta">
                            <span class="badge {badge_class}">{itype}</span>
                            <span>{formatted_date}</span>
                            <span>ID: <code style="color: #c084fc;">#{sess_id}</code></span>
                        </div>
                    </div>
                    <div class="card-right">
                        <div class="score-ring {score_ring_class}">{score}%</div>
                    </div>
                </div>
                """
            html += '</div>'
            
        html += '</div>'
        return html
