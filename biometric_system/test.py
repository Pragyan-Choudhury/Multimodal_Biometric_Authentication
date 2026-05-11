import sqlite3
import sys
import os

# Find the DB
db_path = "store/biometric.db"
if not os.path.exists(db_path):
    print("ERROR: DB not found at", db_path)
    sys.exit(1)

conn = sqlite3.connect(db_path)

# 1. All tables and schema
print("\n===== TABLES & SCHEMA =====")
tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
for (tname,) in tables:
    print(f"\nTABLE: {tname}")
    cols = conn.execute(f"PRAGMA table_info({tname})").fetchall()
    for col in cols:
        print(f"  col {col[0]}: name={col[1]}, type={col[2]}")

# 2. Row counts
print("\n===== ROW COUNTS =====")
for (tname,) in tables:
    count = conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
    print(f"  {tname}: {count} rows")

# 3. Sample data from each table
print("\n===== SAMPLE DATA =====")
for (tname,) in tables:
    print(f"\n-- {tname} (first 3 rows) --")
    rows = conn.execute(f"SELECT * FROM {tname} LIMIT 3").fetchall()
    for row in rows:
        summary = []
        for val in row:
            if isinstance(val, bytes):
                summary.append(f"<blob len={len(val)}>")
            elif isinstance(val, str) and len(val) > 60:
                summary.append(val[:60] + "...")
            else:
                summary.append(str(val))
        print("  ", " | ".join(summary))

# 4. If face_embeddings exists, check blob size (tells us embedding dimension)
print("\n===== EMBEDDING DIMENSIONS =====")
for (tname,) in tables:
    cols = conn.execute(f"PRAGMA table_info({tname})").fetchall()
    for col in cols:
        if col[2].upper() in ("BLOB", "") or "embed" in col[1].lower():
            try:
                row = conn.execute(f"SELECT {col[1]} FROM {tname} WHERE {col[1]} IS NOT NULL LIMIT 1").fetchone()
                if row and isinstance(row[0], bytes):
                    import numpy as np
                    arr = np.frombuffer(row[0], dtype=np.float32)
                    print(f"  {tname}.{col[1]}: blob -> float32 array of shape {arr.shape}")
            except Exception as e:
                print(f"  {tname}.{col[1]}: could not parse - {e}")

# 5. Print database.py source
print("\n===== memory/database.py SOURCE =====")
try:
    with open("memory/database.py", "r") as f:
        print(f.read())
except FileNotFoundError:
    print("ERROR: memory/database.py not found")

conn.close()
print("\n===== DONE =====")