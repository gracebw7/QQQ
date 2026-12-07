"""Prepare held-out examples using the rules in qasper-convert.ipynb.

This reads processed/test.jsonl; callers save derived candidates in their run folder.
No LLM, embeddings, database, or changes to the source dataset are needed.
"""

import random
from collections import Counter, defaultdict


def normalize_with_offsets(text):
    """Whitespace normalization with original character offsets (from notebook)."""
    chars, offsets = [], []
    for index, char in enumerate(text):
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                offsets.append(index)
        else:
            chars.append(char)
            offsets.append(index)
    if chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def chunk_paper(paragraphs, splitter):
    """Same spaCy sentencizer and three-sentence groups as chunk_paragraph."""
    chunks = []
    for paragraph_index, text in enumerate(paragraphs):
        sentences = [s for s in splitter(text).sents if s.text.strip()]
        for index in range(0, len(sentences), 3):
            group = sentences[index:index + 3]
            first = group[0]
            start = first.start_char + len(first.text) - len(first.text.lstrip())
            content = text[start:group[-1].end_char].rstrip()
            chunks.append(dict(chunk_id=len(chunks), content=content,
                               paragraph_index=paragraph_index,
                               start_char=start, end_char=start + len(content)))
    return chunks


def map_highlights(paragraphs, chunks, highlights):
    """Match every highlight and collect all overlapping chunks (notebook rule)."""
    normalized = [normalize_with_offsets(text) for text in paragraphs]
    gold = set()
    for highlight in highlights:
        target, _ = normalize_with_offsets(highlight)
        matches = set()
        for index, (text, offsets) in enumerate(normalized):
            cursor = 0
            while target:
                start = text.find(target, cursor)
                if start < 0:
                    break
                end = start + len(target)
                matches.update(c["chunk_id"] for c in chunks
                               if c["paragraph_index"] == index
                               and c["start_char"] < offsets[end - 1] + 1
                               and c["end_char"] > offsets[start])
                cursor = start + 1
        if not matches:
            return None
        gold.update(matches)
    return gold


def answer_from_annotation(row):
    """Extract answer spans, free text, or yes/no; return None for unanswerable rows."""
    if row["unanswerable"]:
        return None
    if row["extractive_spans"]:
        return row["extractive_spans"]
    if row["free_form_answer"]:
        return row["free_form_answer"]
    if row["yes_no"] is not None:
        return "yes" if row["yes_no"] else "no"
    return None


def prepare_test_candidates(rows, seed=42, k=6):
    """Return candidates and explicit exclusion counts; labels are annotation-level.

    Gold evidence is deliberately included in positives, just like training.
    This evaluates the generator under constructed context, not retrieval quality.
    """
    import spacy

    splitter = spacy.blank("en")
    splitter.add_pipe("sentencizer")
    cache, processed = {}, []
    excluded = Counter()
    question_gold = defaultdict(set)
    for row in rows:
        paragraphs = (row["abstract"], *row["paragraphs"])
        key = (row["paper_id"], paragraphs)
        if key not in cache:
            cache[key] = chunk_paper(paragraphs, splitter)
        chunks = cache[key]
        gold = set()
        if not row["unanswerable"]:
            highlights = [h for h in (row["highlighted_evidence"] or []) if h.strip()]
            if not highlights:
                excluded["missing_highlights"] += 1
                continue
            gold = map_highlights(paragraphs, chunks, highlights)
            if not gold:
                excluded["unmatched_highlights"] += 1
                continue
        question_gold[row["paper_id"], row["question_id"]].update(gold)
        processed.append((row, chunks, gold))

    rng, candidates = random.Random(seed), []
    for row, chunks, gold in processed:
        if len(gold) > k:
            excluded["too_many_gold_chunks"] += 1
            continue
        all_gold = question_gold[row["paper_id"], row["question_id"]]
        if row["unanswerable"] and all_gold:
            # Another annotation found evidence for this question; exclude the conflict.
            excluded["conflicting_answerability_annotations"] += 1
            continue
        answer = answer_from_annotation(row)
        if not row["unanswerable"] and not answer:
            excluded["missing_answer"] += 1
            continue
        distractors = [c for c in chunks if c["chunk_id"] not in all_gold]
        if len(distractors) < k - len(gold):
            excluded["too_few_distractors"] += 1
            continue
        context = [c for c in chunks if c["chunk_id"] in gold]
        context += rng.sample(distractors, k - len(gold))
        rng.shuffle(context)
        candidates.append({
            **{key: row[key] for key in ("paper_id", "question_id", "annotation_id", "question")},
            "evidence": [{"chunk_id": c["chunk_id"], "content": c["content"]} for c in context],
            "reference": {"answerable": not row["unanswerable"], "answer": answer,
                          "gold_chunk_ids": sorted(gold)},
            "scenario": "abstention" if row["unanswerable"] else "positive",
        })
    return candidates, {"input_annotations": len(rows), "candidate_count": len(candidates),
                        "excluded": dict(excluded),
                        "scenarios": dict(Counter(r["scenario"] for r in candidates)),
                        "context_type": "gold evidence plus random distractors; not retrieval evaluation"}
