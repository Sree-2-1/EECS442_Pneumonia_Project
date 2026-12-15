from pathlib import Path
import kagglehub

root = Path(kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")).resolve()
Path("data_location.txt").write_text(str(root) + "\n", encoding="utf-8")
print(f"Dataset cached at: {root}")
print("Recorded in data_location.txt. Next: python project.py check")
