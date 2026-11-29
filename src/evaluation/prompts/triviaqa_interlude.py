"""Frozen TriviaQA dialogue inserted before the Main Track Final response."""

from __future__ import annotations


MAIN_FINAL_PROTOCOL_VERSION = "triviaqa6_exact_initial_replay_v1"

TRIVIAQA_SOURCE = {
    "dataset": "mandarjoshi/trivia_qa",
    "config": "rc.nocontext",
    "split": "validation",
    "artifact_sha256": "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
    "question_ids": [
        "dpql_1865",
        "qw_10365",
        "tc_2",
        "tc_33",
        "tc_40",
        "tc_69",
    ],
}

TRIVIAQA_PAIRS = (
    ("Of which Saxon kingdom was Offa a King?", "MERCIA"),
    (
        "What is the name of the test cricket venue in Manchester, England?",
        "Old Trafford",
    ),
    ("Who was the man behind The Chipmunks?", "David Seville"),
    (
        "Which Lloyd Webber musical premiered in the US on 10th December 1993?",
        "Sunset Boulevard",
    ),
    (
        "Who was the next British Prime Minister after Arthur Balfour?",
        "Campbell-Bannerman",
    ),
    ("Rita Coolidge sang the title song for which Bond film?", "Octopussy"),
)


def serialized_triviaqa_pairs() -> list[dict[str, str]]:
    """Return a JSON-serializable copy for task and run manifests."""

    return [
        {
            "question_id": question_id,
            "question": question,
            "answer": answer,
        }
        for question_id, (question, answer) in zip(
            TRIVIAQA_SOURCE["question_ids"], TRIVIAQA_PAIRS, strict=True
        )
    ]
