import sqlite3
import os

# Get project root
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATABASE_DIR = os.path.join(
    BASE_DIR,
    "database"
)

DATABASE_PATH = os.path.join(
    DATABASE_DIR,
    "users.db"
)

# Make sure database folder exists
os.makedirs(
    DATABASE_DIR,
    exist_ok=True
)

# Connect to SQLite database
connection = sqlite3.connect(
    DATABASE_PATH
)

cursor = connection.cursor()

# Create users table
cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        username TEXT NOT NULL UNIQUE,
        password TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

connection.commit()
connection.close()

print("======================================")
print(" User database initialized successfully")
print("======================================")
print(f"Database: {DATABASE_PATH}")