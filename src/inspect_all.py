import json
from pathlib import Path
import zipfile
import pandas as pd

RAW_DIR = Path("data/raw")


def peek_json_keys(stream) -> tuple[list[str], str | None]:
    """فقط ابتدای فایل JSON را می‌خواند تا بدون لود کامل، کلیدها را سریع برگرداند."""
    decoder = json.JSONDecoder()
    data = b""
    for chunk_size in (65_536, 262_144, 1_048_576):
        more = stream.read(chunk_size - len(data))
        if not more and data:
            break
        data += more
        text = data.decode("utf-8-sig", errors="replace").lstrip()
        if not text:
            return [], "empty_json"
        if text[0] == "[":
            text = text[1:].lstrip()
            if text.startswith("]"):
                return [], "empty_json_array"
        if text[0] == "{":
            try:
                obj, _ = decoder.raw_decode(text)
                if isinstance(obj, dict):
                    return list(obj.keys()), None
            except json.JSONDecodeError:
                continue
        else:
            break
    return [], "json_header_too_large_or_invalid"


def peek_file(path: Path) -> tuple[list[str], list[str], str | None]:
    """فقط ابتدای فایل را می‌خواند تا ستون‌ها و وضعیت فایل مشخص شود."""
    ext = path.suffix.lower()
    if ext == ".csv":
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(path, nrows=3, dtype=str, encoding=enc)
                return list(df.columns), [path.name], None
            except UnicodeDecodeError:
                continue
        return [], [], "encoding_error"

    if ext == ".json":
        try:
            with open(path, "rb") as f:
                cols, err = peek_json_keys(f)
            return cols, [path.name], err
        except Exception as exc:
            return [], [], f"json_error: {exc}"

    if ext == ".zip":
        try:
            with zipfile.ZipFile(path) as zf:
                inner = [
                    n for n in zf.namelist()
                    if not n.endswith("/")
                    and "__MACOSX" not in n
                    and not Path(n).name.startswith("._")
                    and n.lower().endswith((".csv", ".json"))
                ]
                if not inner:
                    return [], [], "no_csv_or_json_in_zip"
                first = inner[0]
                if first.lower().endswith(".csv"):
                    for enc in ("utf-8-sig", "latin-1"):
                        try:
                            with zf.open(first) as f:
                                df = pd.read_csv(f, nrows=3, dtype=str, encoding=enc)
                            return list(df.columns), inner, None
                        except UnicodeDecodeError:
                            continue
                    return [], inner, "encoding_error"
                else:
                    with zf.open(first) as f:
                        cols, err = peek_json_keys(f)
                    return cols, inner, err
        except zipfile.BadZipFile:
            return [], [], "corrupt_zip"

    return [], [], f"unsupported_ext ({ext})"


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Folder not found: {RAW_DIR.resolve()}")

    systems = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    for sys_dir in systems:
        files = sorted(p for p in sys_dir.iterdir() if p.is_file())
        print("\n" + "=" * 70, flush=True)
        print(f"SYSTEM: {sys_dir.name} ({len(files)} files)", flush=True)
        if not files:
            print("  [EMPTY]", flush=True)
            continue

        schema_groups: dict[tuple[str, ...], list[str]] = {}
        issues: list[str] = []

        for idx, path in enumerate(files, start=1):
            print(f"  [{idx}/{len(files)}] checking {path.name}...", end="\r", flush=True)
            cols, inner, err = peek_file(path)
            if err:
                issues.append(f"  ! {path.name}: {err}")
                continue
            if len(inner) > 1:
                issues.append(f"  * {path.name}: multiple files inside zip -> {inner}")
            schema_groups.setdefault(tuple(cols), []).append(path.name)

        print(" " * 100, end="\r", flush=True)
        print(f"  Distinct schemas found: {len(schema_groups)}", flush=True)
        for i, (cols, names) in enumerate(schema_groups.items(), start=1):
            label = f"{names[0]}" if len(names) == 1 else f"{names[0]} ... {names[-1]}"
            print(f"  Schema #{i} ({len(names)} files: {label}):", flush=True)
            print(f"    Columns ({len(cols)}): {list(cols)}", flush=True)

        if issues:
            print("  Notes / Issues:", flush=True)
            for line in issues:
                print(line, flush=True)


if __name__ == "__main__":
    main()