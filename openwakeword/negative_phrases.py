def build_negative_phrases(targets, custom_negatives, n_samples, generate_adversarial_texts):
    """Build one split's negative phrases without labeling a wake phrase as negative."""
    candidates = list(custom_negatives)
    for target in targets:
        candidates.extend(generate_adversarial_texts(
            input_text=target,
            N=n_samples//len(targets),
            include_partial_phrase=1.0,
            include_input_words=0.2))

    # Pad normalized text so "verona" matches "hey verona" but not "veronas".
    def normalize(text):
        return " " + " ".join(text.casefold().split()) + " "

    wake_phrases = [normalize(target) for target in targets]
    negatives = []
    for text in candidates:
        normalized = normalize(text)
        if not any(phrase in normalized for phrase in wake_phrases):
            negatives.append(text)
    if not negatives:
        raise ValueError("No negative phrases remain. Add custom_negative_phrases that do not contain a target phrase.")
    return negatives
