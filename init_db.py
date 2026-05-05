import sqlite3
import os

def init_db():
    db_path = 'diabetes.db'
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create predictions table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        gender TEXT,
        pregnancies INTEGER,
        glucose REAL,
        blood_pressure REAL,
        insulin REAL,
        bmi REAL,
        pedigree_function REAL,
        age INTEGER,
        prediction TEXT,
        probability REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    conn.commit()
    conn.close()
    print(f"Database initialized at {db_path}")

if __name__ == "__main__":
    init_db()
