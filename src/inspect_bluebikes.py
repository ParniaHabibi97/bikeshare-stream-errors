from pathlib import Path
import zipfile
import pandas as pd

raw_dir = Path("data/raw/bluebikes")

if not raw_dir.exists():
    raise FileNotFoundError(f"Folder not found: {raw_dir.resolve()}")

files = sorted(p for p in raw_dir.iterdir() if p.is_file())
if not files:
    print("No files found in", raw_dir.resolve())

for path in files:
    print("\n" + "=" * 60)
    print(f"FILE: {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB)")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, nrows=5)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            csv_names = [
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and "__MACOSX" not in n
            ]
            print("CSV inside zip:", csv_names)
            if not csv_names:
                print("No CSV found inside zip!")
                continue
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f, nrows=5)
    else:
        print("Skipped (not csv/zip)")
        continue

    print("Columns:", list(df.columns))
    print("\ndtypes:")
    print(df.dtypes)
    print("\nhead(3):")
    print(df.head(3).to_string())