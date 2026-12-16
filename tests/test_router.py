from pathlib import Path

from eval.router_sim import cross_validate_embedding_router, oracle_decisions
from gateway.router import (
    AlwaysHostedRouter,
    AlwaysLocalRouter,
    EmbeddingRouter,
    RuleRouter,
)
from tests.test_cache_semantic import FakeEmbedder


def test_always_routers() -> None:
    """Verify AlwaysLocalRouter and AlwaysHostedRouter return fixed routes."""
    assert AlwaysLocalRouter().route("anything") == ("local", "always_local")
    assert AlwaysHostedRouter().route("anything") == ("hosted", "always_hosted")


def test_rule_router_decisions_on_hand_written_prompts() -> None:
    """Verify RuleRouter triggers on number count, keywords, and length."""
    router = RuleRouter(
        min_numbers=2,
        keywords=["how many", "how much", "total", "per", "percent"],
        max_prompt_chars=50,
    )

    assert router.route("Where is my card?")[0] == "local"
    assert router.route("Ask a person about my account")[0] == "local"
    assert router.route("Alice has 3 apples and buys 5 more.")[0] == "hosted"
    assert router.route("How many days until delivery?")[0] == "hosted"
    assert router.route("What is the total fee?")[0] == "hosted"
    assert router.route("What does it cost per item?")[0] == "hosted"
    assert router.route("x" * 51)[0] == "hosted"


def test_embedding_router_fit_save_and_load(tmp_path: Path) -> None:
    """Verify EmbeddingRouter trains, saves with joblib, and reloads predictions."""
    embedder = FakeEmbedder(
        {
            "card missing": [1.0, 0.0],
            "lost card": [0.9, 0.1],
            "solve 12 + 34": [0.0, 1.0],
            "compute 5 * 8": [0.1, 0.9],
        }
    )
    router = EmbeddingRouter(embedder=embedder)
    router.fit(
        [
            ("card missing", False),
            ("lost card", False),
            ("solve 12 + 34", True),
            ("compute 5 * 8", True),
        ]
    )

    model_file = tmp_path / "router_model.joblib"
    router.save(model_file)
    reloaded = EmbeddingRouter.load(model_file, embedder=embedder)

    assert reloaded.route("card missing")[0] == "local"
    assert reloaded.route("solve 12 + 34")[0] == "hosted"


def test_cross_validation_has_no_train_test_overlap() -> None:
    """Verify 5-fold stratified CV keeps train and test sets strictly disjoint."""
    vectors = {}
    joined = []
    for idx in range(20):
        kind = "hard" if idx < 10 else "faq"
        prompt = f"prompt-{idx}"
        vectors[prompt] = [0.0, 1.0] if kind == "hard" else [1.0, 0.0]
        joined.append(
            {
                "request_id": f"r{idx}",
                "kind": kind,
                "prompt": prompt,
                "reference": "1",
                "local": {"status": "ok", "cost_usd": 0.0},
                "hosted": {"status": "ok", "cost_usd": 0.001},
            }
        )

    fold_records: list[tuple[set[int], set[int]]] = []
    decisions = cross_validate_embedding_router(
        joined=joined,
        embedding_model="fake",
        n_splits=5,
        seed=42,
        embedder=FakeEmbedder(vectors),
        on_fold=lambda tr, te: fold_records.append((set(tr), set(te))),
    )

    assert len(fold_records) == 5
    seen_test: set[int] = set()
    for train_set, test_set in fold_records:
        assert train_set.isdisjoint(test_set)
        assert len(train_set) + len(test_set) == len(joined)
        seen_test.update(test_set)
    assert seen_test == set(range(len(joined)))
    assert decisions[:10] == ["hosted"] * 10
    assert decisions[10:] == ["local"] * 10


def test_oracle_policy_routes_only_failed_hard_to_hosted() -> None:
    """Verify oracle sends hard to hosted only when local answer was wrong."""
    joined = [
        {
            "request_id": "faq1",
            "kind": "faq",
            "prompt": "hi",
            "reference": "card_arrival",
            "local": {"status": "ok", "content": "ok"},
            "hosted": {"status": "ok", "content": "ok"},
        },
        {
            "request_id": "hard_right",
            "kind": "hard",
            "prompt": "1+1",
            "reference": "2",
            "local": {"status": "ok", "content": "Answer: 2"},
            "hosted": {"status": "ok", "content": "Answer: 2"},
        },
        {
            "request_id": "hard_wrong",
            "kind": "hard",
            "prompt": "9*9",
            "reference": "81",
            "local": {"status": "ok", "content": "Answer: 80"},
            "hosted": {"status": "ok", "content": "Answer: 81"},
        },
    ]

    assert oracle_decisions(joined) == ["local", "local", "hosted"]
