"""Small, JSON-serializable record for an unshuffled computed question."""


def node(key, question, options, answer, parents=(), *, value=None):
    choices = list(map(str, options))
    assert len(set(choices)) == len(choices) == 4 and str(answer) in choices, (key, choices, answer)
    return dict(
        key=key,
        question=question,
        options=choices,
        answer=str(answer),
        parents=list(parents),
        value=answer if value is None else value,
    )
