import numpy as np
from memory.database import (
    load_all_face_embeddings,
    get_all_persons,
    load_voice_embeddings
)

def load_data():
    face_embs, face_ids, _ = load_all_face_embeddings()

    persons = get_all_persons()

    voice_data = {}
    for p in persons:
        pid = p["person_id"]
        voice_data[pid] = load_voice_embeddings(pid)

    return face_embs, face_ids, voice_data