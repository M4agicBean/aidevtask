from huggingface_hub import snapshot_download

from nuextract import MODEL_DIR, MODEL_ID, REVISION

if __name__ == "__main__":
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_DIR)
    print(f"Model gotowy: {MODEL_DIR}")
