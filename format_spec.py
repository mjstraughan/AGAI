REQUIRED_PREFIX = "summary:"
REQUIRED_SEP = "|"
REQUIRED_MID = "points:"
REQUIRED_END = "end"


def score_format_tokens(token_ids: list[int], inv_vocab: dict[int, str]) -> tuple[float, dict]:
    """
    Scores a completion sequence against the target format:
      summary: <words> | points: <words> | end
    Returns (reward, breakdown_dict).
    """
    words = [inv_vocab.get(int(t), "<UNK>").lower() for t in token_ids]
    content = [w for w in words if w not in ("<pad>", "<unk>")]

    has_prefix = len(content) > 0 and content[0] == REQUIRED_PREFIX
    has_sep = REQUIRED_SEP in content
    has_mid = REQUIRED_MID in content
    has_end = len(content) > 0 and content[-1] == REQUIRED_END

    ordered_markers = False
    if has_prefix and has_sep and has_mid and has_end:
        i_sum = content.index(REQUIRED_PREFIX)
        i_sep1 = content.index(REQUIRED_SEP)
        i_mid = content.index(REQUIRED_MID)
        i_end = len(content) - 1 - content[::-1].index(REQUIRED_END)
        ordered_markers = i_sum < i_sep1 < i_mid < i_end

    unique_ratio = (len(set(content)) / len(content)) if content else 0.0
    length_ok = 8 <= len(content) <= 32

    reward = 0.0
    reward += 2.0 if has_prefix else -1.0
    reward += 1.5 if has_mid else -0.5
    reward += 1.5 if has_sep else -0.5
    reward += 2.0 if has_end else -1.0
    reward += 2.0 if ordered_markers else -1.0
    reward += 1.0 if length_ok else -0.5
    reward += 1.0 * unique_ratio

    details = {
        "has_prefix": has_prefix,
        "has_sep": has_sep,
        "has_mid": has_mid,
        "has_end": has_end,
        "ordered_markers": ordered_markers,
        "length_ok": length_ok,
        "word_count": len(content),
        "unique_ratio": round(unique_ratio, 3),
        "compliant": bool(ordered_markers and length_ok and unique_ratio >= 0.45),
    }
    return reward, details