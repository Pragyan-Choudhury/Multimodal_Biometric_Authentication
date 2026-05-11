"""
Adhoc script to delete a person and all related biometric records.
"""

from memory.database import _conn

PERSON_ID = "pragyan"   # 👈 change here


def main():
    conn = _conn()
    cursor = conn.cursor()

    # Check if person exists
    person = cursor.execute(
        "SELECT * FROM persons WHERE person_id=?",
        (PERSON_ID,)
    ).fetchone()

    if not person:
        print(f"❌ Person '{PERSON_ID}' not found.")
        return

    print(f"⚠ Found person: {PERSON_ID}")
    print("Deleting related records...")

    # Delete face embeddings
    cursor.execute(
        "DELETE FROM face_embeddings WHERE person_id=?",
        (PERSON_ID,)
    )

    # Delete voice embeddings (if table exists in your DB)
    try:
        cursor.execute(
            "DELETE FROM voice_embeddings WHERE person_id=?",
            (PERSON_ID,)
        )
    except Exception:
        pass  # ignore if table doesn't exist

    # Delete person record
    cursor.execute(
        "DELETE FROM persons WHERE person_id=?",
        (PERSON_ID,)
    )

    conn.commit()
    conn.close()

    print(f"✅ Successfully deleted '{PERSON_ID}' and all related data.")


if __name__ == "__main__":
    main()