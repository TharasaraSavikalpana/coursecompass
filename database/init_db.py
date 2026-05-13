import sqlite3
from pathlib import Path

def init_db(db_path: str = 'database/coursecompass.db', schema_path: str = 'database/schema.sql'):
    """Initialize the SQLite database with the defined schema."""
    
    # Ensure database directory exists
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Connecting to database at {db_path}...")
    conn = sqlite3.connect(db_path)
    
    # Note: SQLite needs foreign keys explicitly enabled per connection
    conn.execute("PRAGMA foreign_keys = ON;")
    
    print(f"Executing schema from {schema_path}...")
    try:
        with open(schema_path, 'r') as f:
            schema_script = f.read()
            # execute_script handles multiple statements separated by semicolons
            conn.executescript(schema_script)
        
        print("Schema successfully applied!")
        
        # Verify table creation
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        print(f"Tables created: {[t[0] for t in tables]}")
        
    except sqlite3.Error as e:
        print(f"An error occurred while executing the SQL script: {e}")
    finally:
        conn.commit()
        conn.close()

if __name__ == '__main__':
    init_db()
