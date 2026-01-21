import sqlite3
import uuid
import json
from datetime import datetime

DB_PATH = "data/sessions.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Create sessions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL UNIQUE,
        genre TEXT,
        atmosphere_imgs TEXT,
        chosen_atmosphere_imgs TEXT,
        background_imgs TEXT,
        ratings TEXT,
        found_photographers TEXT,
        desired_traits TEXT,
        visual_style_query TEXT,
        w_visual REAL,
        w_personality REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # Drop the old photographer_ratings table if it exists
    cursor.execute("DROP TABLE IF EXISTS photographer_ratings")
    
    # Add the 'ratings' column to the sessions table if it doesn't exist (for migration)
    try:
        cursor.execute("ALTER TABLE sessions ADD COLUMN ratings TEXT")
        cursor.execute("ALTER TABLE sessions ADD COLUMN found_photographers TEXT")
        cursor.execute("ALTER TABLE sessions ADD COLUMN desired_traits TEXT")
        cursor.execute("ALTER TABLE sessions ADD COLUMN visual_style_query TEXT")
        cursor.execute("ALTER TABLE sessions ADD COLUMN w_visual REAL")
        cursor.execute("ALTER TABLE sessions ADD COLUMN w_personality REAL")
    except sqlite3.OperationalError:
        # Column already exists
        pass

    conn.commit()
    conn.close()

def create_session():
    session_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Use REPLACE INTO to ensure the session is always present.
    # This will create a new session or replace an existing one if the session_id somehow already exists.
    cursor.execute("REPLACE INTO sessions (session_id) VALUES (?)", (session_id,))
    conn.commit()
    session_db_id = cursor.lastrowid
    conn.close()
    return session_id, session_db_id

def update_session(session_id, genre=None, atmosphere_imgs=None, chosen_atmosphere_imgs=None, background_imgs=None, found_photographers=None, desired_traits=None, visual_style_query=None, w_visual=None, w_personality=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    fields_to_update = []
    params = []

    if genre is not None:
        fields_to_update.append("genre = ?")
        params.append(genre)
    if atmosphere_imgs is not None:
        fields_to_update.append("atmosphere_imgs = ?")
        params.append(json.dumps(atmosphere_imgs))
    if chosen_atmosphere_imgs is not None:
        fields_to_update.append("chosen_atmosphere_imgs = ?")
        params.append(json.dumps(chosen_atmosphere_imgs))
    if background_imgs is not None:
        fields_to_update.append("background_imgs = ?")
        params.append(json.dumps(background_imgs))
    if found_photographers is not None:
        fields_to_update.append("found_photographers = ?")
        params.append(json.dumps(found_photographers))
    if desired_traits is not None:
        fields_to_update.append("desired_traits = ?")
        params.append(json.dumps(desired_traits))
    if visual_style_query is not None:
        fields_to_update.append("visual_style_query = ?")
        params.append(visual_style_query)
    if w_visual is not None:
        fields_to_update.append("w_visual = ?")
        params.append(w_visual)
    if w_personality is not None:
        fields_to_update.append("w_personality = ?")
        params.append(w_personality)

    if not fields_to_update:
        return

    params.append(session_id)
    
    query = f"UPDATE sessions SET {', '.join(fields_to_update)} WHERE session_id = ?"
    cursor.execute(query, tuple(params))
    conn.commit()
    conn.close()

def get_ratings(session_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT ratings FROM sessions WHERE session_id = ?", (session_id,))
    result = cursor.fetchone()
    conn.close()
    if result and result[0]:
        return json.loads(result[0])
    return {}

def save_ratings(session_id, new_ratings):
    existing_ratings = get_ratings(session_id)
    
    # Merge new ratings into existing ones
    existing_ratings.update(new_ratings)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE sessions SET ratings = ? WHERE session_id = ?",
        (json.dumps(existing_ratings), session_id)
    )
    conn.commit()
    conn.close()

if __name__ == '__main__':
    init_db()
    print("Database initialized.")
