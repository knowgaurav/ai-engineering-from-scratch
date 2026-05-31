"""Build system, user and assistant messages."""


def messages(question, examples):
    result = [
        {"role": "system", "content": "Label sentiment as positive, negative or mixed."}
    ]
    for review, label in examples:
        result.extend(
            [
                {"role": "user", "content": review},
                {"role": "assistant", "content": label},
            ]
        )
    return result + [{"role": "user", "content": question}]


for examples in [
    [],
    [("Bright display, poor battery", "mixed"), ("Works well", "positive")],
]:
    print(*messages("Fast, but overheats", examples), sep="\n")
