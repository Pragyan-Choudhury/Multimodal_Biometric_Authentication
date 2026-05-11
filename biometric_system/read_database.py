"""
Adhoc script to display all biometric database records.
"""

from memory.database import _conn

def main():
    conn = _conn()
    cursor = conn.cursor()

    print("\n===== PERSONS TABLE =====")
    persons = cursor.execute("SELECT * FROM persons where person_id= 'pragyan'").fetchall()
    for row in persons:
        print(dict(row))

    print("\n===== FACE_EMBEDDINGS TABLE =====")
    faces = cursor.execute("SELECT * FROM face_embeddings where person_id='pragyan'").fetchall()
    for row in faces:
        print(dict(row))

if __name__ == "__main__":
    main()