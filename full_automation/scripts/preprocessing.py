import os
import re
import json
import xml.etree.ElementTree as ET
import pandas as pd

# Define exact 2-year target cohorts spanning ages 16 through 65
TARGET_COHORTS = {f"{i}-{i+1}" for i in range(16, 65, 2)}
XML_ID_ATTR = "{http://www.w3.org/XML/1998/namespace}id"


def local_name(tag: str) -> str:
    """Strips XML namespace URI if present."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def get_child_or_attr(elem: ET.Element, child_names: list[str], attr_names: list[str], default: str = "") -> str:
    """Reads text from the first matching child element, or falls back to element attributes."""
    for attr in attr_names:
        val = elem.get(attr)
        if val is not None and str(val).strip():
            return str(val).strip()

    for child in elem:
        if local_name(child.tag) in child_names:
            text = "".join(child.itertext()).strip()
            if text:
                return text

    return default


def normalize_gender(raw_gender: str) -> str:
    g = raw_gender.strip().upper()
    if g in {"F", "FEMALE"}:
        return "Female"
    if g in {"M", "MALE"}:
        return "Male"
    return raw_gender.strip() or "Unknown"


def get_2_year_bucket(age_str) -> str | None:
    """Maps exact integer ages into rigid 2-year forensic target brackets (16-65 range)."""
    if age_str is None:
        return None
    match = re.search(r"\b(\d{1,3})\b", str(age_str).strip())
    if not match:
        return None
    age = int(match.group(1))
    if age < 16 or age > 65:
        return None

    lower = (age // 2) * 2
    upper = lower + 1
    bucket = f"{lower}-{upper}"
    return bucket if bucket in TARGET_COHORTS else None


def parse_bnc2014_local(xml_dir: str) -> pd.DataFrame:
    dataset = []

    for root_dir, dirs, files in os.walk(xml_dir):
        dirs[:] = [d for d in dirs if d != ".venv"]

        for file in files:
            if not file.endswith(".xml"):
                continue

            file_path = os.path.join(root_dir, file)
            try:
                tree = ET.parse(file_path)
                root = tree.getroot()

                speakers_meta: dict[str, dict[str, str | None]] = {}
                for elem in root.iter():
                    if local_name(elem.tag) != "speaker":
                        continue

                    s_id = elem.get("id") or elem.get(XML_ID_ATTR)
                    if not s_id:
                        continue

                    raw_age = get_child_or_attr(
                        elem,
                        child_names=["exactage", "age", "age_exact"],
                        attr_names=["age", "exact_age", "age_exact"],
                    )
                    raw_gender = get_child_or_attr(
                        elem,
                        child_names=["gender", "sex"],
                        attr_names=["gender", "sex"],
                        default="Unknown",
                    )
                    social_cls = get_child_or_attr(
                        elem,
                        child_names=["socgrade", "nssec", "social_class", "social_grade"],
                        attr_names=["socialClass", "social_grade", "social_class"],
                        default="Unknown",
                    )
                    origin_reg = get_child_or_attr(
                        elem,
                        child_names=["dialect_rep", "hab_city", "dialect_l2", "birthplace", "locale"],
                        attr_names=["dialect_region", "locale", "region"],
                        default="Unknown",
                    )

                    speakers_meta[s_id.strip().lstrip("#")] = {
                        "age_bucket": get_2_year_bucket(raw_age),
                        "gender": normalize_gender(raw_gender),
                        "social_class": social_cls,
                        "origin": origin_reg,
                    }

                for elem in root.iter():
                    if local_name(elem.tag) != "u":
                        continue

                    speaker_id = (elem.get("who") or "").strip().lstrip("#")
                    meta = speakers_meta.get(speaker_id)

                    if not meta or not meta["age_bucket"]:
                        continue

                    text_content = " ".join("".join(elem.itertext()).split()).strip()
                    if len(text_content.split()) < 5:
                        continue

                    dataset.append({
                        "text": text_content,
                        "age_bucket": meta["age_bucket"],
                        "gender": meta["gender"],
                        "social_class": meta["social_class"],
                        "origin": meta["origin"],
                    })
            except Exception as e:
                print(f"Skipping file {file}: {e}")

    return pd.DataFrame(dataset)


def export_to_vertex_jsonl(df: pd.DataFrame, output_path: str) -> None:
    """Exports structured BNC2014 records so training scripts can predict age, gender, and optional attributes."""
    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            payload = {
                "conversation": row["text"],
                "age": row["age_bucket"],
                "gender": row["gender"],
                "social_class": row["social_class"],
                "origin": row["origin"],
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raw_dir = "./untagged"
    print("Parsing local BNC2014 XML corpus for 16-65 target age cohorts...")
    df_clean = parse_bnc2014_local(raw_dir)

    if df_clean.empty:
        print("Warning: No matching records found. Verify XML paths and tag names.")
    else:
        min_size = df_clean["age_bucket"].value_counts().min()
        balanced_parts = [
            group.sample(n=min_size, random_state=42)
            for _, group in df_clean.groupby("age_bucket", sort=False)
        ]
        balanced_df = pd.concat(balanced_parts, ignore_index=True)

        export_to_vertex_jsonl(balanced_df, "train_data.jsonl")
        print(f"Successfully exported {len(balanced_df)} balanced rows to train_data.jsonl")