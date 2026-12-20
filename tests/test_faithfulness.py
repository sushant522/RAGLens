from src.evaluation.faithfulness import faithfulness_proxy


def test_supported_answer_has_full_lexical_support():
    result = faithfulness_proxy(
        "Dense passage retrieval uses a dual encoder architecture.",
        "Dense passage retrieval uses a dual-encoder architecture for open-domain question answering.",
    )
    assert result["faithfulness_proxy"] == 1.0
    assert result["supported_claim_count"] == 1


def test_unsupported_answer_has_low_support():
    result = faithfulness_proxy(
        "The system uses blockchain payments and satellite imagery.",
        "The paper studies dense passage retrieval for question answering.",
    )
    assert result["faithfulness_proxy"] == 0.0


def test_abstention_is_not_scored_as_a_faithful_answer():
    result = faithfulness_proxy(
        "I cannot answer this question from the provided documents.",
        "Some unrelated evidence.",
    )
    assert result["faithfulness_proxy"] is None
    assert result["claim_count"] == 0
