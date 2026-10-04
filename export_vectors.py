import json
import numpy as np

def save_track_vectors(track_id, frame_idx, geo_vec, app_vec):
    """Saves complete vector representations for coordinator verification."""
    # 1. Save raw binary tensors for downstream similarity math
    np.save(f"track_{track_id}_frame_{frame_idx}_geo.npy", geo_vec)
    np.save(f"track_{track_id}_frame_{frame_idx}_app.npy", app_vec)

    # 2. Save human-readable JSON
    payload = {
        "track_id": int(track_id),
        "frame_index": int(frame_idx),
        "geometric_dimensions": len(geo_vec),
        "geometric_vector_32d": [round(float(x), 5) for x in geo_vec],
        "appearance_dimensions": len(app_vec),
        "appearance_vector_512d": [round(float(x), 5) for x in app_vec],
        "l2_norm": round(float(np.linalg.norm(app_vec)), 4)
    }

    with open(f"track_{track_id}_vector_sample.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[✓] Exported full 544-dim vector payload for Track {track_id} to JSON & NPY")