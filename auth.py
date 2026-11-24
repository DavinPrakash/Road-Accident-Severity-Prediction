
import sqlite3
import hashlib
import os
import json

# ==========================================
# 1. DATABASE PATH
# ==========================================

DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "accident_history.db"
)


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def connect_db():
    return sqlite3.connect(DB_PATH)


# ==========================================
# 3. CREATE DATABASE TABLES
# ==========================================

def create_database():

    conn = connect_db()
    cursor = conn.cursor()

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
    """)

    # Prediction history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            severity TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            probabilities TEXT,
            prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


# ==========================================
# 4. PASSWORD HASHING
# ==========================================

def hash_password(password):

    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


# ==========================================
# 5. REGISTER USER
# ==========================================

def register_user(username, email, password):

    conn = connect_db()
    cursor = conn.cursor()

    try:

        cursor.execute("""
            INSERT INTO users (
                username,
                email,
                password_hash
            )
            VALUES (?, ?, ?)
        """, (
            username.strip(),
            email.strip().lower(),
            hash_password(password)
        ))

        conn.commit()

        return True, "Registration successful!"

    except sqlite3.IntegrityError:

        return False, "Username or email already exists."

    finally:

        conn.close()


# ==========================================
# 6. LOGIN USER
# ==========================================

def login_user(username, password):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, username
        FROM users
        WHERE username = ?
        AND password_hash = ?
    """, (
        username.strip(),
        hash_password(password)
    ))

    user = cursor.fetchone()

    conn.close()

    return user


# ==========================================
# 7. SAVE PREDICTION
# ==========================================

def save_prediction(
    user_id,
    severity,
    latitude,
    longitude,
    probabilities
):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO prediction_history (
            user_id,
            severity,
            latitude,
            longitude,
            probabilities
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        user_id,
        severity,
        latitude,
        longitude,
        json.dumps(probabilities)
    ))

    conn.commit()
    conn.close()


# ==========================================
# 8. GET USER PREDICTION HISTORY
# ==========================================

def get_user_predictions(user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            severity,
            latitude,
            longitude,
            probabilities,
            prediction_date
        FROM prediction_history
        WHERE user_id = ?
        ORDER BY prediction_date DESC
    """, (user_id,))

    records = cursor.fetchall()

    conn.close()

    return records


# ==========================================
# 9. DELETE A USER'S PREDICTION
# ==========================================

def delete_prediction(prediction_id, user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM prediction_history
        WHERE id = ? AND user_id = ?
    """, (prediction_id, user_id))

    conn.commit()

    deleted = cursor.rowcount > 0

    conn.close()

    return deleted
