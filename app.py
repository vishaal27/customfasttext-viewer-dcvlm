#!/usr/bin/env python3
"""
Unified FastText Viewer - Streamlit interface for Custom FastText annotations.

Supports all 4 data types:
- TEXT_ONLY: Pure text conversations (flan, flanv2, etc.)
- INSTRUCTION_TUNING: Image + conversation (sharegpt4v, llava_595k, etc.)
- CAPTIONING: Image + caption (datacomp_1b, coco_caption, etc.)
- MULTIMODAL_DOCUMENT: Interleaved images and text (mint_html_*, omnicc_*, etc.)
"""
from __future__ import annotations

import json
import os
import random
import re
import tarfile
from dataclasses import dataclass, field
from enum import Enum, auto
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import streamlit as st
from PIL import Image


def st_rerun():
    """Backwards-compatible rerun for older Streamlit versions."""
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


# =============================================================================
# Configuration
# =============================================================================

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]

ANNOTATION_ROOT = Path(
    os.environ.get(
        "FASTTEXT_ANNOTATION_ROOT",
        "/p/data1/datasets/mmlaion/dmt_small_ray_testing_outputs/output_jsons_customfasttextcleaned_m",
    )
)
TAR_ROOT = Path(
    os.environ.get(
        "FASTTEXT_TAR_ROOT",
        "/p/data1/datasets/mmlaion/dmt_shared/pools/debug_pool_m",
    )
)
PACK_ROOT_ENV = os.environ.get("FASTTEXT_PACK_ROOT", "").strip()
PACK_ROOT = Path(PACK_ROOT_ENV) if PACK_ROOT_ENV else (APP_DIR / "data")
CACHE_ROOT = Path(
    os.environ.get(
        "FASTTEXT_VIEWER_CACHE",
        str(APP_DIR / "cache"),
    )
)

# Score keys in annotations
FASTTEXT_SCORE_KEYS = [
    "custom_fasttext_val_fasttext_score",
    "custom_fasttext_core_fasttext_score",
    "custom_fasttext_val_clean_fasttext_score",
    "custom_fasttext_val_clean_keepopt_fasttext_score",
    "custom_fasttext_core_clean_fasttext_score",
    "custom_fasttext_core_clean_keepopt_fasttext_score",
]

MODEL_LABELS = {
    "custom_fasttext_val_fasttext_score": "Validation",
    "custom_fasttext_core_fasttext_score": "Core",
    "custom_fasttext_val_clean_fasttext_score": "Val Clean",
    "custom_fasttext_val_clean_keepopt_fasttext_score": "Val Clean KeepOpt",
    "custom_fasttext_core_clean_fasttext_score": "Core Clean",
    "custom_fasttext_core_clean_keepopt_fasttext_score": "Core Clean KeepOpt",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_SAMPLE_COUNT = 50
DEFAULT_MAX_IMAGES = 12
DEFAULT_MAX_TEXT_CHARS = 4096
DEFAULT_IMAGE_MAX_SIZE = 384


# =============================================================================
# Data Types
# =============================================================================

class SampleDataType(Enum):
    """Enum representing the different types of samples."""
    TEXT_ONLY = auto()
    INSTRUCTION_TUNING = auto()
    CAPTIONING = auto()
    MULTIMODAL_DOCUMENT = auto()


# Dataset to type mapping (known datasets)
DATASET_TYPE_MAP: Dict[str, SampleDataType] = {
    # Text-only datasets
    "flan": SampleDataType.TEXT_ONLY,
    "flanv2": SampleDataType.TEXT_ONLY,
    "ultrachat_200k": SampleDataType.TEXT_ONLY,
    "no_robots": SampleDataType.TEXT_ONLY,
    "openai_summarize_tldr": SampleDataType.TEXT_ONLY,
    "unnatural_instructions": SampleDataType.TEXT_ONLY,
    "long_alpaca": SampleDataType.TEXT_ONLY,
    "long-instruction-with-paraphrasing": SampleDataType.TEXT_ONLY,
    "long-qlora": SampleDataType.TEXT_ONLY,
    "llama3_magpie_pro": SampleDataType.TEXT_ONLY,
    "kopen-hq-hermes-25-60K": SampleDataType.TEXT_ONLY,
    "glaive-code-assistant": SampleDataType.TEXT_ONLY,
    "code-feedback": SampleDataType.TEXT_ONLY,
    "metamathqa": SampleDataType.TEXT_ONLY,
    "infinitymath": SampleDataType.TEXT_ONLY,
    # Captioning datasets
    "datacomp_1b": SampleDataType.CAPTIONING,
    "grit_caption": SampleDataType.CAPTIONING,
    "internvl_sa1b_caption": SampleDataType.CAPTIONING,
    "relaion-2b-en-vol-1-unpacked-TEST": SampleDataType.CAPTIONING,
    "relaion-2b-en-vol-2-unpacked-TEST": SampleDataType.CAPTIONING,
    # Multimodal document datasets (interleaved)
    "mint_html_matteo": SampleDataType.MULTIMODAL_DOCUMENT,
    "mint_html_vishaal": SampleDataType.MULTIMODAL_DOCUMENT,
    "omnicc_mehdi": SampleDataType.MULTIMODAL_DOCUMENT,
    "omnicc_vishaal": SampleDataType.MULTIMODAL_DOCUMENT,
    "multimodal_textbook": SampleDataType.MULTIMODAL_DOCUMENT,
    # Instruction tuning datasets (image + conversation)
    "sharegpt4v": SampleDataType.INSTRUCTION_TUNING,
    "coco_caption": SampleDataType.INSTRUCTION_TUNING,
    "as_v2": SampleDataType.INSTRUCTION_TUNING,
    "inaturalist2018": SampleDataType.INSTRUCTION_TUNING,
    "openimages_caption": SampleDataType.INSTRUCTION_TUNING,
    "sharegpt4o": SampleDataType.INSTRUCTION_TUNING,
    "llava_595k": SampleDataType.INSTRUCTION_TUNING,
    "llava_med_finetune": SampleDataType.INSTRUCTION_TUNING,
    "lrv_instruction": SampleDataType.INSTRUCTION_TUNING,
    "mmc_instruct": SampleDataType.INSTRUCTION_TUNING,
    "mmdu": SampleDataType.INSTRUCTION_TUNING,
    "mminstruct": SampleDataType.INSTRUCTION_TUNING,
    "som_llava": SampleDataType.INSTRUCTION_TUNING,
    "spiqa": SampleDataType.INSTRUCTION_TUNING,
    "svit": SampleDataType.INSTRUCTION_TUNING,
    "sea-vl": SampleDataType.INSTRUCTION_TUNING,
    "docmatix": SampleDataType.INSTRUCTION_TUNING,
    "docreason25k": SampleDataType.INSTRUCTION_TUNING,
    "docstruct4m": SampleDataType.INSTRUCTION_TUNING,
    "ai2d": SampleDataType.INSTRUCTION_TUNING,
    "art500k": SampleDataType.INSTRUCTION_TUNING,
    "chart2text": SampleDataType.INSTRUCTION_TUNING,
    "clevr_math": SampleDataType.INSTRUCTION_TUNING,
    "cosyn400k": SampleDataType.INSTRUCTION_TUNING,
    "est_vqa": SampleDataType.INSTRUCTION_TUNING,
    "geometry3k": SampleDataType.INSTRUCTION_TUNING,
    "geomverse": SampleDataType.INSTRUCTION_TUNING,
    "geoqa_plus": SampleDataType.INSTRUCTION_TUNING,
    "iconqa": SampleDataType.INSTRUCTION_TUNING,
    "kvqa": SampleDataType.INSTRUCTION_TUNING,
    "mavis_geometry": SampleDataType.INSTRUCTION_TUNING,
    "ocr_vqa": SampleDataType.INSTRUCTION_TUNING,
    "okvqa": SampleDataType.INSTRUCTION_TUNING,
    "pathvqa": SampleDataType.INSTRUCTION_TUNING,
    "st-vqa": SampleDataType.INSTRUCTION_TUNING,
    "textvqa": SampleDataType.INSTRUCTION_TUNING,
    "unigeo_proving": SampleDataType.INSTRUCTION_TUNING,
    "vistext": SampleDataType.INSTRUCTION_TUNING,
    "vsr": SampleDataType.INSTRUCTION_TUNING,
    "websight": SampleDataType.INSTRUCTION_TUNING,
    "multiui": SampleDataType.INSTRUCTION_TUNING,
    "hme100k": SampleDataType.INSTRUCTION_TUNING,
    "iam": SampleDataType.INSTRUCTION_TUNING,
    "casia": SampleDataType.INSTRUCTION_TUNING,
    "chinese_ocr": SampleDataType.INSTRUCTION_TUNING,
    "mtwi": SampleDataType.INSTRUCTION_TUNING,
}

TYPE_COLORS = {
    "TEXT_ONLY": "#3b82f6",  # blue
    "INSTRUCTION_TUNING": "#8b5cf6",  # purple
    "CAPTIONING": "#22c55e",  # green
    "MULTIMODAL_DOCUMENT": "#f97316",  # orange
}

TYPE_LABELS = {
    "TEXT_ONLY": "Text-Only",
    "INSTRUCTION_TUNING": "Instruction",
    "CAPTIONING": "Captioning",
    "MULTIMODAL_DOCUMENT": "MMDoc",
}


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class Asset:
    """Represents a single asset (image or text) in a sample."""
    index: int
    asset_type: str  # "image" or "text"
    content: Union[Path, str]  # Path for images, str for text


@dataclass
class SampleRecord:
    """Represents a processed sample with all its data."""
    sample_id: str
    score: Optional[float]
    data_type: str  # Store as string for Streamlit session state compatibility
    meta: Dict[str, Any]
    assets: List[Asset] = field(default_factory=list)
    conversation: Optional[List[Dict[str, str]]] = None


# =============================================================================
# Helper Functions
# =============================================================================

def get_dataset_type(dataset: str) -> str:
    """Get the data type for a dataset, with fallback detection. Returns string for session state compatibility."""
    if dataset in DATASET_TYPE_MAP:
        return DATASET_TYPE_MAP[dataset].name
    # Fallback: check prefixes
    if dataset.startswith("mint_html_") or dataset.startswith("omnicc_"):
        return SampleDataType.MULTIMODAL_DOCUMENT.name
    # Default to instruction tuning (most common)
    return SampleDataType.INSTRUCTION_TUNING.name


def extract_language(annotation: Dict) -> Optional[str]:
    """Extract top language from lingua annotation."""
    lingua = annotation.get("language_detection_annotation_lingua_top3")
    if isinstance(lingua, list) and lingua:
        top = lingua[0]
        if isinstance(top, dict):
            return top.get("lang")
    return None


def parse_conversation(text: str) -> List[Dict[str, str]]:
    """
    Parse conversation text format.

    Format:
    human:<image>
    What is the girl eating?<EOCL>
    gpt:The girl is eating a dessert.<EOCL>
    """
    turns = []
    # Split by <EOCL> to get individual turns
    parts = text.split("<EOCL>")

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Check for speaker prefix
        if part.startswith("human:"):
            content = part[6:].strip()
            # Remove image tokens
            content = re.sub(r"<image[^>]*>", "[IMAGE]", content, flags=re.IGNORECASE)
            turns.append({"role": "human", "content": content})
        elif part.startswith("gpt:"):
            content = part[4:].strip()
            turns.append({"role": "gpt", "content": content})
        else:
            # No prefix, append to previous or create new
            if turns:
                turns[-1]["content"] += "\n" + part
            else:
                turns.append({"role": "unknown", "content": part})

    return turns


def parse_member_index(name: str) -> Tuple[str, int]:
    """
    Parse sample ID and asset index from a tar member name.

    Examples:
    - "000000001.0.txt" -> ("000000001", 0)
    - "000000001.1.jpg" -> ("000000001", 1)
    - "0.jpg" -> ("0", 0)
    - "0.conversations.txt" -> ("0", 0)
    """
    parts = name.split(".")
    if len(parts) < 2:
        return name, 0

    sample_id = parts[0]

    # Check if second part is numeric (indexed format like "000000001.0.txt")
    if len(parts) >= 3 and parts[1].isdigit():
        return sample_id, int(parts[1])

    # Non-indexed format (like "0.jpg" or "0.conversations.txt")
    return sample_id, 0


# =============================================================================
# Dataset Listing
# =============================================================================

@st.cache_data(show_spinner=False)
def list_live_datasets(annotation_root: str, type_filter: Optional[str] = None) -> List[str]:
    """List available datasets in annotation root, optionally filtered by type."""
    root = Path(annotation_root)
    if not root.exists():
        return []
    datasets = []
    for dataset_dir in root.iterdir():
        if dataset_dir.is_dir() and dataset_dir.name != "logs":
            if type_filter is None or get_dataset_type(dataset_dir.name) == type_filter:
                datasets.append(dataset_dir.name)
    return sorted(datasets)


@st.cache_data(show_spinner=False)
def list_pack_datasets(pack_root: str, type_filter: Optional[str] = None) -> List[str]:
    """List datasets in packed root, optionally filtered by type."""
    root = Path(pack_root)
    if not root.exists():
        return []
    datasets = []
    for dataset_dir in root.iterdir():
        if dataset_dir.is_dir():
            if type_filter is None or get_dataset_type(dataset_dir.name) == type_filter:
                datasets.append(dataset_dir.name)
    return sorted(datasets)


@st.cache_data(show_spinner=False)
def list_annotation_shards(annotation_root: str, dataset: str) -> List[str]:
    """List annotation JSON files for a dataset."""
    dataset_path = Path(annotation_root) / dataset
    if not dataset_path.exists():
        return []
    return sorted(p.name for p in dataset_path.glob("*.json"))


@st.cache_data(show_spinner=False)
def list_pack_shards(pack_root: str, dataset: str) -> List[str]:
    """List packed shards for a dataset."""
    dataset_path = Path(pack_root) / dataset
    if not dataset_path.exists():
        return []
    shards = []
    for shard_dir in dataset_path.iterdir():
        if shard_dir.is_dir() and (shard_dir / "samples.json").exists():
            shards.append(shard_dir.name)
    return sorted(shards)


# =============================================================================
# Asset Extraction
# =============================================================================

def should_read_image(candidates: List[Tuple[int, bytes]], index: int, max_images: int) -> bool:
    """Check if we should read this image based on current candidates."""
    if len(candidates) < max_images:
        return True
    current_max = max(candidates, key=lambda item: item[0])[0]
    return index < current_max


def add_image_candidate(
    candidates: List[Tuple[int, bytes]], index: int, data: bytes, max_images: int
) -> None:
    """Add image to candidates, maintaining max limit."""
    candidates.append((index, data))
    candidates.sort(key=lambda item: item[0])
    if len(candidates) > max_images:
        candidates.pop()


def extract_captioning_assets(
    tar_path: Path,
    sample_ids: Iterable[str],
    dataset: str,
    shard: str,
    max_image_size: int,
    cache_root: Path,
) -> Dict[str, Tuple[Optional[Path], Optional[str]]]:
    """Extract image and caption from captioning-style tar."""
    chosen = set(sample_ids)
    images: Dict[str, bytes] = {}
    captions: Dict[str, str] = {}

    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            name = member.name
            if "." not in name:
                continue

            base = name.split(".", 1)[0]
            if base not in chosen:
                continue

            ext = Path(name).suffix.lower()

            if ext in IMAGE_EXTS and base not in images:
                extracted = tf.extractfile(member)
                if extracted:
                    images[base] = extracted.read()
            elif ext == ".txt" and "phash" not in name and "sha256" not in name:
                extracted = tf.extractfile(member)
                if extracted:
                    captions[base] = extracted.read().decode("utf-8", errors="replace").strip()

    results: Dict[str, Tuple[Optional[Path], Optional[str]]] = {}
    for sample_id in chosen:
        image_path = None
        if sample_id in images:
            out_path = cache_root / dataset / shard / f"{sample_id}.jpg"
            if not out_path.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    image = Image.open(BytesIO(images[sample_id]))
                    image = image.convert("RGB")
                    image.thumbnail((max_image_size, max_image_size))
                    image.save(out_path, format="JPEG", quality=85, optimize=True)
                except Exception:
                    pass
            if out_path.exists():
                image_path = out_path

        caption = captions.get(sample_id)
        results[sample_id] = (image_path, caption)

    return results


def extract_instruction_assets(
    tar_path: Path,
    sample_ids: Iterable[str],
    dataset: str,
    shard: str,
    max_images: int,
    max_image_size: int,
    cache_root: Path,
) -> Dict[str, Tuple[List[Path], Optional[List[Dict[str, str]]]]]:
    """Extract images and conversation from instruction-tuning tar."""
    chosen = set(sample_ids)
    image_candidates: Dict[str, List[Tuple[int, bytes]]] = {sid: [] for sid in chosen}
    conversations: Dict[str, str] = {}

    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            name = member.name
            if "." not in name:
                continue

            sample_id, index = parse_member_index(name)
            if sample_id not in chosen:
                continue

            ext = Path(name).suffix.lower()

            if ext in IMAGE_EXTS:
                candidates = image_candidates[sample_id]
                if not should_read_image(candidates, index, max_images):
                    continue
                extracted = tf.extractfile(member)
                if extracted:
                    add_image_candidate(candidates, index, extracted.read(), max_images)
            elif name.endswith(".conversations.txt"):
                extracted = tf.extractfile(member)
                if extracted:
                    conversations[sample_id] = extracted.read().decode("utf-8", errors="replace")

    results: Dict[str, Tuple[List[Path], Optional[List[Dict[str, str]]]]] = {}
    for sample_id in chosen:
        image_paths = []
        for index, data in sorted(image_candidates.get(sample_id, []), key=lambda x: x[0]):
            out_path = cache_root / dataset / shard / sample_id / f"{index}.jpg"
            if not out_path.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    image = Image.open(BytesIO(data))
                    image = image.convert("RGB")
                    image.thumbnail((max_image_size, max_image_size))
                    image.save(out_path, format="JPEG", quality=85, optimize=True)
                except Exception:
                    continue
            if out_path.exists():
                image_paths.append(out_path)

        conv = None
        if sample_id in conversations:
            conv = parse_conversation(conversations[sample_id])

        results[sample_id] = (image_paths, conv)

    return results


def extract_mmdoc_assets(
    tar_path: Path,
    sample_ids: Iterable[str],
    dataset: str,
    shard: str,
    max_images: int,
    max_text_chars: int,
    max_image_size: int,
    cache_root: Path,
) -> Dict[str, List[Asset]]:
    """Extract interleaved images and text from multimodal document tar."""
    chosen = set(sample_ids)
    image_candidates: Dict[str, List[Tuple[int, bytes]]] = {sid: [] for sid in chosen}
    text_candidates: Dict[str, List[Tuple[int, bytes]]] = {sid: [] for sid in chosen}

    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            name = member.name
            if "phash.txt" in name or "sha256.txt" in name:
                continue
            if "." not in name:
                continue

            sample_id, index = parse_member_index(name)
            if sample_id not in chosen:
                continue

            ext = Path(name).suffix.lower()

            if ext in IMAGE_EXTS:
                candidates = image_candidates[sample_id]
                if not should_read_image(candidates, index, max_images):
                    continue
                extracted = tf.extractfile(member)
                if extracted:
                    add_image_candidate(candidates, index, extracted.read(), max_images)
            elif ext == ".txt":
                extracted = tf.extractfile(member)
                if extracted:
                    text_candidates[sample_id].append((index, extracted.read()))

    results: Dict[str, List[Asset]] = {}
    for sample_id in chosen:
        assets: List[Asset] = []

        # Process images
        for index, data in image_candidates.get(sample_id, []):
            out_path = cache_root / dataset / shard / sample_id / f"{index}.jpg"
            if not out_path.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    image = Image.open(BytesIO(data))
                    image = image.convert("RGB")
                    image.thumbnail((max_image_size, max_image_size))
                    image.save(out_path, format="JPEG", quality=85, optimize=True)
                except Exception:
                    continue
            assets.append(Asset(index=index, asset_type="image", content=out_path))

        # Process text
        total_chars = 0
        for index, data in sorted(text_candidates.get(sample_id, []), key=lambda x: x[0]):
            text = data.decode("utf-8", errors="replace").strip()
            if total_chars + len(text) > max_text_chars:
                remaining = max_text_chars - total_chars
                if remaining > 10:
                    text = text[:remaining - 3] + "..."
                    assets.append(Asset(index=index, asset_type="text", content=text))
                break
            assets.append(Asset(index=index, asset_type="text", content=text))
            total_chars += len(text)

        # Sort by index for interleaved display
        assets.sort(key=lambda a: a.index)
        results[sample_id] = assets

    return results


def extract_textonly_assets(
    tar_path: Path,
    sample_ids: Iterable[str],
) -> Dict[str, Optional[List[Dict[str, str]]]]:
    """Extract conversation from text-only tar."""
    chosen = set(sample_ids)
    conversations: Dict[str, str] = {}

    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            name = member.name
            if not name.endswith(".conversations.txt"):
                continue

            sample_id = name.split(".", 1)[0]
            if sample_id not in chosen:
                continue

            extracted = tf.extractfile(member)
            if extracted:
                conversations[sample_id] = extracted.read().decode("utf-8", errors="replace")

    results: Dict[str, Optional[List[Dict[str, str]]]] = {}
    for sample_id in chosen:
        conv = None
        if sample_id in conversations:
            conv = parse_conversation(conversations[sample_id])
        results[sample_id] = conv

    return results


# =============================================================================
# Sample Loading
# =============================================================================

def sort_samples(samples: List[SampleRecord]) -> List[SampleRecord]:
    """Sort samples by score descending, None last."""
    return sorted(
        samples,
        key=lambda item: (
            item.score is None,
            -item.score if item.score is not None else float("inf"),
        ),
    )


def load_live_samples(
    dataset: str,
    model: str,
    count: int,
    max_images: int,
    max_text_chars: int,
    max_image_size: int,
    annotation_root: Path,
    tar_root: Path,
    cache_root: Path,
) -> Tuple[str, str, List[SampleRecord]]:
    """Load samples in live mode from tars + annotations."""
    data_type = get_dataset_type(dataset)
    shard_files = list_annotation_shards(str(annotation_root), dataset)

    if not shard_files:
        raise FileNotFoundError(f"No annotation JSON files found for {dataset}")

    json_name = random.choice(shard_files)
    json_path = annotation_root / dataset / json_name
    shard = json_path.stem
    tar_path = tar_root / dataset / f"{shard}.tar"

    with json_path.open("r") as f:
        annotations = json.load(f)

    sample_ids = list(annotations.keys())
    if not sample_ids:
        return json_name, tar_path.name, []

    chosen = random.sample(sample_ids, min(count, len(sample_ids)))
    records: List[SampleRecord] = []

    if data_type == "CAPTIONING":
        extracted = extract_captioning_assets(
            tar_path, chosen, dataset, shard, max_image_size, cache_root
        )
        for sample_id in chosen:
            annotation = annotations.get(sample_id, {})
            image_path, caption = extracted.get(sample_id, (None, None))
            assets = []
            if image_path:
                assets.append(Asset(index=0, asset_type="image", content=image_path))
            if caption:
                assets.append(Asset(index=1, asset_type="text", content=caption))

            records.append(SampleRecord(
                sample_id=sample_id,
                score=annotation.get(model),
                data_type=data_type,
                meta={
                    "language": extract_language(annotation),
                    "length_chars": annotation.get("length_chars"),
                },
                assets=assets,
            ))

    elif data_type == "INSTRUCTION_TUNING":
        extracted = extract_instruction_assets(
            tar_path, chosen, dataset, shard, max_images, max_image_size, cache_root
        )
        for sample_id in chosen:
            annotation = annotations.get(sample_id, {})
            image_paths, conv = extracted.get(sample_id, ([], None))
            assets = [Asset(index=i, asset_type="image", content=p) for i, p in enumerate(image_paths)]

            records.append(SampleRecord(
                sample_id=sample_id,
                score=annotation.get(model),
                data_type=data_type,
                meta={
                    "language": extract_language(annotation),
                    "length_chars": annotation.get("length_chars"),
                },
                assets=assets,
                conversation=conv,
            ))

    elif data_type == "MULTIMODAL_DOCUMENT":
        extracted = extract_mmdoc_assets(
            tar_path, chosen, dataset, shard, max_images, max_text_chars, max_image_size, cache_root
        )
        for sample_id in chosen:
            annotation = annotations.get(sample_id, {})
            assets = extracted.get(sample_id, [])

            records.append(SampleRecord(
                sample_id=sample_id,
                score=annotation.get(model),
                data_type=data_type,
                meta={
                    "language": extract_language(annotation),
                    "length_chars": annotation.get("length_chars"),
                },
                assets=assets,
            ))

    elif data_type == "TEXT_ONLY":
        extracted = extract_textonly_assets(tar_path, chosen)
        for sample_id in chosen:
            annotation = annotations.get(sample_id, {})
            conv = extracted.get(sample_id)

            records.append(SampleRecord(
                sample_id=sample_id,
                score=annotation.get(model),
                data_type=data_type,
                meta={
                    "language": extract_language(annotation),
                    "length_chars": annotation.get("length_chars"),
                },
                conversation=conv,
            ))

    return json_name, tar_path.name, sort_samples(records)


def load_pack_samples(
    dataset: str,
    model: str,
    count: int,
    pack_root: Path,
) -> Tuple[str, str, List[SampleRecord]]:
    """Load samples from packed directory."""
    data_type = get_dataset_type(dataset)
    shards = list_pack_shards(str(pack_root), dataset)

    if not shards:
        raise FileNotFoundError(f"No packed shards found for {dataset}")

    shard = random.choice(shards)
    shard_dir = pack_root / dataset / shard
    data = json.loads((shard_dir / "samples.json").read_text())
    samples = data.get("samples", [])

    if not samples:
        return shard, data.get("tar", ""), []

    selected = random.sample(samples, min(count, len(samples)))
    records: List[SampleRecord] = []

    for sample in selected:
        sample_id = str(sample.get("sample_id"))
        scores = sample.get("scores", {})
        meta = sample.get("meta", {})

        # Build assets from packed data
        assets: List[Asset] = []
        if "assets" in sample:
            for asset_data in sample["assets"]:
                if asset_data["type"] == "image":
                    assets.append(Asset(
                        index=asset_data["index"],
                        asset_type="image",
                        content=shard_dir / asset_data["content"],
                    ))
                else:
                    assets.append(Asset(
                        index=asset_data["index"],
                        asset_type="text",
                        content=asset_data["content"],
                    ))

        # Parse conversation if present
        conv = None
        if "conversation" in sample:
            conv = sample["conversation"]

        records.append(SampleRecord(
            sample_id=sample_id,
            score=scores.get(model),
            data_type=data_type,
            meta=meta,
            assets=assets,
            conversation=conv,
        ))

    return shard, data.get("tar", ""), sort_samples(records)


# =============================================================================
# Rendering
# =============================================================================

def render_conversation(conversation: List[Dict[str, str]]) -> None:
    """Render a conversation as styled bubbles."""
    for turn in conversation:
        role = turn.get("role", "unknown")
        content = turn.get("content", "")

        if role == "human":
            st.markdown(
                f"<div style='background-color: #f3f4f6; padding: 10px; "
                f"border-radius: 10px; margin: 5px 0; border-left: 3px solid #6b7280;'>"
                f"<strong>Human:</strong> {content}</div>",
                unsafe_allow_html=True,
            )
        elif role == "gpt":
            st.markdown(
                f"<div style='background-color: rgba(12, 124, 106, 0.1); padding: 10px; "
                f"border-radius: 10px; margin: 5px 0; border-left: 3px solid #0c7c6a;'>"
                f"<strong>Assistant:</strong> {content}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='background-color: #fef3c7; padding: 10px; "
                f"border-radius: 10px; margin: 5px 0;'>{content}</div>",
                unsafe_allow_html=True,
            )


def render_sample(sample: SampleRecord, model_label: str) -> None:
    """Render a sample based on its type."""
    # Score and type badge
    score_display = "N/A" if sample.score is None else f"{sample.score:.4f}"
    type_color = TYPE_COLORS.get(sample.data_type, "#gray")
    type_label = TYPE_LABELS.get(sample.data_type, "Unknown")

    st.markdown(
        f"<div style='display: flex; align-items: center; gap: 10px; margin-bottom: 10px;'>"
        f"<span style='font-size: 1.1rem; font-weight: 700; color: #0c7c6a;'>{model_label}: {score_display}</span>"
        f"<span style='background-color: {type_color}; color: white; padding: 2px 8px; "
        f"border-radius: 12px; font-size: 0.8rem;'>{type_label}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Metadata row
    meta_cols = st.columns(3)
    meta_cols[0].markdown(f"**Sample**: {sample.sample_id}")
    meta_cols[1].markdown(f"**Lang**: {sample.meta.get('language', 'n/a')}")
    meta_cols[2].markdown(f"**Chars**: {sample.meta.get('length_chars', 'n/a')}")

    # Content based on type
    if sample.data_type == "CAPTIONING":
        # Image + caption
        for asset in sample.assets:
            if asset.asset_type == "image":
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.image(str(asset.content), use_column_width=True)
            elif asset.asset_type == "text":
                st.markdown(
                    f"<div style='background-color: rgba(255,255,255,0.7); padding: 10px; "
                    f"border-radius: 5px; margin: 5px 0; border-left: 3px solid #22c55e;'>"
                    f"<strong>Caption:</strong> {asset.content}</div>",
                    unsafe_allow_html=True,
                )

    elif sample.data_type == "INSTRUCTION_TUNING":
        # Images first, then conversation
        image_cols = st.columns(4)
        img_idx = 0
        for asset in sample.assets:
            if asset.asset_type == "image":
                with image_cols[img_idx % 4]:
                    st.image(str(asset.content), use_column_width=True)
                img_idx += 1

        if sample.conversation:
            st.divider()
            render_conversation(sample.conversation)
        elif not sample.assets:
            st.caption("No content found.")

    elif sample.data_type == "MULTIMODAL_DOCUMENT":
        # Interleaved images and text
        if not sample.assets:
            st.caption("No content found.")
            return

        for asset in sample.assets:
            if asset.asset_type == "image":
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.image(str(asset.content), use_column_width=True)
            elif asset.asset_type == "text":
                st.markdown(
                    f"<div style='background-color: rgba(255,255,255,0.7); padding: 10px; "
                    f"border-radius: 5px; margin: 5px 0; border-left: 3px solid #f97316;'>"
                    f"{asset.content}</div>",
                    unsafe_allow_html=True,
                )

    elif sample.data_type == "TEXT_ONLY":
        # Conversation only
        if sample.conversation:
            render_conversation(sample.conversation)
        else:
            st.caption("No conversation found.")


# =============================================================================
# Styling
# =============================================================================

def inject_styles() -> None:
    """Inject custom CSS styles."""
    st.markdown(
        """
        <style>
        .stApp {
          background:
            radial-gradient(circle at 20% 20%, rgba(212, 123, 47, 0.08), transparent 42%),
            radial-gradient(circle at 80% 5%, rgba(12, 124, 106, 0.12), transparent 38%),
            linear-gradient(180deg, #f8f1e5 0%, #f5f7f2 60%, #f8f1e5 100%);
          color: #1f2a33;
          font-family: "Space Grotesk", "Fira Sans", "Nimbus Sans", sans-serif;
        }
        .block-container {
          padding-top: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Main App
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="FastText Viewer", layout="wide")
    inject_styles()

    st.title("FastText Quality Viewer")
    st.caption("Explore Custom FastText annotations across all data types.")

    # Check data availability
    live_available = ANNOTATION_ROOT.exists() and TAR_ROOT.exists()
    pack_available = PACK_ROOT is not None and PACK_ROOT.exists()

    if not live_available and not pack_available:
        st.error("No data sources found. Set FASTTEXT_PACK_ROOT or ensure local roots exist.")
        return

    # Sidebar controls
    st.sidebar.header("Settings")

    # Data source
    mode_options = []
    if live_available:
        mode_options.append("Live (tars + annotations)")
    if pack_available:
        mode_options.append("Packed (pre-exported)")

    mode = st.sidebar.radio("Data source", mode_options, index=0)

    # Type filter
    type_options = ["All Types", "Text-Only", "Instruction", "Captioning", "MMDoc"]
    type_filter_label = st.sidebar.radio("Filter by type", type_options, index=0)

    type_filter_map = {
        "All Types": None,
        "Text-Only": "TEXT_ONLY",
        "Instruction": "INSTRUCTION_TUNING",
        "Captioning": "CAPTIONING",
        "MMDoc": "MULTIMODAL_DOCUMENT",
    }
    type_filter = type_filter_map.get(type_filter_label)

    # Get datasets based on mode and filter
    if mode.startswith("Live"):
        datasets = list_live_datasets(str(ANNOTATION_ROOT), type_filter)
    else:
        datasets = list_pack_datasets(str(PACK_ROOT), type_filter)

    if not datasets:
        st.error(f"No datasets found for filter: {type_filter_label}")
        return

    # Dataset selector
    dataset = st.sidebar.selectbox("Dataset", datasets)

    # Score model selector
    model = st.sidebar.selectbox(
        "Score model",
        FASTTEXT_SCORE_KEYS,
        format_func=lambda k: MODEL_LABELS.get(k, k),
    )

    # Sample count
    count = st.sidebar.number_input(
        "Samples",
        min_value=1,
        max_value=200,
        value=DEFAULT_SAMPLE_COUNT,
    )

    # Additional options for live mode
    if mode.startswith("Live"):
        max_images = st.sidebar.number_input(
            "Max images per sample",
            min_value=1,
            max_value=50,
            value=DEFAULT_MAX_IMAGES,
        )
        max_text_chars = st.sidebar.number_input(
            "Max text chars",
            min_value=200,
            max_value=16000,
            value=DEFAULT_MAX_TEXT_CHARS,
        )
    else:
        max_images = DEFAULT_MAX_IMAGES
        max_text_chars = DEFAULT_MAX_TEXT_CHARS

    # Load button
    if st.sidebar.button("Load random shard"):
        st.session_state.pop("payload", None)
        st.session_state["sample_idx"] = 0

    # Clear payload if model changed (so scores are reloaded for new model)
    if st.session_state.get("last_model") != model:
        st.session_state.pop("payload", None)
        st.session_state["last_model"] = model

    # Load samples
    if "payload" not in st.session_state:
        with st.spinner("Loading samples..."):
            try:
                if mode.startswith("Live"):
                    json_name, tar_name, samples = load_live_samples(
                        dataset=dataset,
                        model=model,
                        count=int(count),
                        max_images=int(max_images),
                        max_text_chars=int(max_text_chars),
                        max_image_size=DEFAULT_IMAGE_MAX_SIZE,
                        annotation_root=ANNOTATION_ROOT,
                        tar_root=TAR_ROOT,
                        cache_root=CACHE_ROOT,
                    )
                else:
                    json_name, tar_name, samples = load_pack_samples(
                        dataset=dataset,
                        model=model,
                        count=int(count),
                        pack_root=PACK_ROOT,
                    )
            except FileNotFoundError as e:
                st.error(str(e))
                return

        st.session_state["payload"] = {
            "json_name": json_name,
            "tar_name": tar_name,
            "samples": samples,
        }

    payload = st.session_state["payload"]
    samples = payload["samples"]
    total_samples = len(samples)

    if total_samples == 0:
        st.warning("No samples found.")
        return

    # Initialize sample index
    if "sample_idx" not in st.session_state:
        st.session_state["sample_idx"] = 0

    idx = st.session_state["sample_idx"]
    idx = max(0, min(idx, total_samples - 1))
    st.session_state["sample_idx"] = idx

    # Info bar
    st.markdown(
        f"**Shard**: `{payload['json_name']}` | **Tar**: `{payload['tar_name']}` | "
        f"**Samples**: {total_samples}"
    )

    # Navigation
    nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
    with nav_col1:
        if st.button("< Previous"):
            st.session_state["sample_idx"] = (idx - 1) % total_samples
            st_rerun()
    with nav_col2:
        st.markdown(
            f"<div style='text-align: center; padding: 0.5rem;'>"
            f"<strong>Sample {idx + 1} of {total_samples}</strong> (sorted by score, highest first)"
            f"</div>",
            unsafe_allow_html=True,
        )
    with nav_col3:
        if st.button("Next >"):
            st.session_state["sample_idx"] = (idx + 1) % total_samples
            st_rerun()

    st.divider()

    # Render current sample
    model_label = MODEL_LABELS.get(model, model)
    sample = samples[idx]
    render_sample(sample, model_label)


if __name__ == "__main__":
    main()
