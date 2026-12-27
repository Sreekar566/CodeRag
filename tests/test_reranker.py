"""
Unit tests for query keyword extraction, multi-signal re-ranking, and chunk deduplication.
"""
import pytest

from src.rag.reranker import (
    extract_query_keywords,
    compute_lexical_score,
    compute_path_score,
    compute_definition_score,
    _extract_line_int,
    _extract_score,
    merge_overlapping_chunks,
    ReRanker,
    rerank_chunks,
)


class TestReRanker:
    def test_extract_query_keywords(self):
        query = "How does User.check_password verify hashed passwords in app/models.py?"
        keywords = extract_query_keywords(query)
        # Should contain parsed parts and lowercased tokens
        assert "user" in keywords
        assert "password" in keywords
        assert "passwords" in keywords
        assert "verify" in keywords
        assert "hashed" in keywords
        assert "models" in keywords
        # Stopwords like "how", "does", "in" should be filtered
        assert "how" not in keywords
        assert "does" not in keywords
        assert "in" not in keywords

    def test_extract_camel_and_snake_case(self):
        query = "handleUserLogin and parse_auth_header"
        keywords = extract_query_keywords(query)
        assert "user" in keywords
        assert "login" in keywords
        assert "parse" in keywords
        assert "auth" in keywords
        assert "header" in keywords

    def test_compute_lexical_score(self):
        text = "def check_password(self, password):\n    return check_password_hash(self.password_hash, password)"
        keywords = ["check", "password", "hash"]
        score = compute_lexical_score(text, keywords)
        assert score == 1.0

        keywords_partial = ["check", "password", "unrelated"]
        score_partial = compute_lexical_score(text, keywords_partial)
        assert 0.6 < score_partial < 0.7

    def test_compute_path_score(self):
        path = "app/auth/routes.py"
        keywords = ["auth", "routes", "database"]
        score = compute_path_score(path, keywords)
        assert abs(score - 2 / 3) < 0.01

    def test_compute_definition_score(self):
        python_code = "def authenticate_user(username, password):\n    pass"
        assert compute_definition_score(python_code, ["authenticate_user"]) == 1.0
        assert compute_definition_score(python_code, ["other_func"]) == 0.0

        js_code = "const renderLoginForm = () => { return null; };"
        assert compute_definition_score(js_code, ["renderloginform"]) == 1.0

        class_code = "class DatabaseConnection:\n    pass"
        assert compute_definition_score(class_code, ["databaseconnection"]) == 1.0

    def test_merge_overlapping_chunks(self):
        chunk1 = {
            "path": "app/auth/routes.py",
            "start_line": 10,
            "end_line": 15,
            "text": "line10\nline11\nline12\nline13\nline14\nline15",
            "similarity": 0.8,
        }
        chunk2 = {
            "path": "app/auth/routes.py",
            "start_line": 14,
            "end_line": 18,
            "text": "line14\nline15\nline16\nline17\nline18",
            "similarity": 0.85,
        }
        merged = merge_overlapping_chunks([chunk1, chunk2])
        assert len(merged) == 1
        m = merged[0]
        assert m["path"] == "app/auth/routes.py"
        assert m["start_line"] == 10
        assert m["end_line"] == 18
        assert m["similarity"] == 0.85
        assert m["text"] == "line10\nline11\nline12\nline13\nline14\nline15\nline16\nline17\nline18"

    def test_merge_adjacent_chunks(self):
        chunk1 = {
            "path": "app/auth/routes.py",
            "start_line": 1,
            "end_line": 5,
            "text": "l1\nl2\nl3\nl4\nl5",
        }
        chunk2 = {
            "path": "app/auth/routes.py",
            "start_line": 6,
            "end_line": 8,
            "text": "l6\nl7\nl8",
        }
        merged = merge_overlapping_chunks([chunk1, chunk2])
        assert len(merged) == 1
        assert merged[0]["start_line"] == 1
        assert merged[0]["end_line"] == 8
        assert merged[0]["text"] == "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8"

    def test_merge_chunks_non_overlapping_separate_files(self):
        c1 = {"path": "a.py", "start_line": 1, "end_line": 10, "text": "a"}
        c2 = {"path": "b.py", "start_line": 1, "end_line": 10, "text": "b"}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 2

    def test_merge_chunks_multi_repo_same_relative_path(self):
        """Ensure chunks from distinct repositories with identical paths are never merged together."""
        c1 = {
            "repo": "ownerA/repoA",
            "path": "README.md",
            "start_line": 1,
            "end_line": 10,
            "text": "Repo A Readme",
            "similarity": 0.8,
        }
        c2 = {
            "repo": "ownerB/repoB",
            "path": "README.md",
            "start_line": 1,
            "end_line": 10,
            "text": "Repo B Readme",
            "similarity": 0.9,
        }
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 2
        repos = {m.get("repo") for m in merged}
        assert repos == {"ownerA/repoA", "ownerB/repoB"}

    def test_merge_chunks_enclosed_chunk_updates_similarity(self):
        """Ensure an overlapping chunk fully enclosed within an earlier chunk updates similarity."""
        c1 = {
            "path": "app/models.py",
            "start_line": 1,
            "end_line": 50,
            "text": "\n".join(f"line {i}" for i in range(1, 51)),
            "similarity": 0.5,
        }
        c2 = {
            "path": "app/models.py",
            "start_line": 10,
            "end_line": 20,
            "text": "\n".join(f"line {i}" for i in range(10, 21)),
            "similarity": 0.95,
        }
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["similarity"] == 0.95
        assert merged[0]["start_line"] == 1
        assert merged[0]["end_line"] == 50

    def test_reranker_prioritizes_exact_matches_and_definitions(self):
        generic_chunk = {
            "path": "app/utils.py",
            "start_line": 1,
            "end_line": 20,
            "text": "# General utilities\nimport os\nprint('starting')",
            "similarity": 0.85,  # High dense similarity
        }
        target_chunk = {
            "path": "app/auth/routes.py",
            "start_line": 10,
            "end_line": 30,
            "text": "def login():\n    # handles user login and authentication\n    return 'login'",
            "similarity": 0.80,  # Slightly lower semantic score
        }

        reranker = ReRanker()
        results = reranker.rerank("How does login authentication route work?", [generic_chunk, target_chunk])
        assert len(results) == 2
        # Target chunk should be boosted to #1 because of path matching, lexical match, and 'def login' definition match
        assert results[0]["path"] == "app/auth/routes.py"
        assert results[0]["rerank_score"] > results[1]["rerank_score"]

    def test_merge_chunks_none_line_numbers(self):
        """Ensure chunks with None start_line or end_line do not crash and are kept separate."""
        c1 = {"path": "a.py", "text": "foo", "start_line": None, "end_line": None}
        c2 = {"path": "a.py", "text": "bar", "start_line": None, "end_line": None}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 2
        assert merged[0]["text"] == "foo"
        assert merged[1]["text"] == "bar"

    def test_merge_chunks_mixed_line_numbers(self):
        """Ensure mixing None line numbers and valid integers sorts and handles chunks safely."""
        c1 = {"path": "a.py", "text": "unnumbered chunk", "start_line": None, "end_line": None}
        c2 = {"path": "a.py", "text": "line1\nline2", "start_line": 1, "end_line": 2}
        c3 = {"path": "a.py", "text": "line2\nline3", "start_line": 2, "end_line": 3}
        merged = merge_overlapping_chunks([c1, c2, c3])
        # c2 and c3 should merge, c1 remains separate
        assert len(merged) == 2
        numbered = [m for m in merged if m.get("start_line") == 1]
        assert len(numbered) == 1
        assert numbered[0]["end_line"] == 3

    def test_merge_chunks_string_line_numbers(self):
        """Ensure string representations of line numbers from JSON are converted and merged cleanly."""
        c1 = {"path": "a.py", "text": "line10\nline11", "start_line": "10", "end_line": "11"}
        c2 = {"path": "a.py", "text": "line11\nline12", "start_line": "11", "end_line": "12"}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["start_line"] == 10
        assert merged[0]["end_line"] == 12
        assert merged[0]["text"] == "line10\nline11\nline12"

    def test_merge_chunks_none_text(self):
        """Ensure None text values are handled without raising AttributeError."""
        c1 = {"path": "a.py", "text": None, "start_line": 1, "end_line": 10}
        c2 = {"path": "a.py", "text": "content", "start_line": 5, "end_line": 15}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["start_line"] == 1
        assert merged[0]["end_line"] == 15
        assert "content" in merged[0]["text"]

    def test_merge_chunks_none_similarity(self):
        """Ensure None similarity scores do not cause TypeError during comparison."""
        c1 = {"path": "a.py", "text": "l1\nl2", "start_line": 1, "end_line": 2, "similarity": None}
        c2 = {"path": "a.py", "text": "l2\nl3", "start_line": 2, "end_line": 3, "similarity": 0.85}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["similarity"] == 0.85

    def test_merge_chunks_metadata_isolation(self):
        """Ensure merging does not mutate the original chunk's metadata dict."""
        meta1 = {"path": "a.py", "start_line": 1, "end_line": 2}
        meta2 = {"path": "a.py", "start_line": 2, "end_line": 3}
        c1 = {"path": "a.py", "text": "l1\nl2", "start_line": 1, "end_line": 2, "metadata": meta1}
        c2 = {"path": "a.py", "text": "l2\nl3", "start_line": 2, "end_line": 3, "metadata": meta2}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert meta1["end_line"] == 2
        assert merged[0]["metadata"]["end_line"] == 3

    def test_reranker_with_none_metadata(self):
        chunks = [
            {"path": "a.py", "text": "def compute_sum(a, b): return a + b", "metadata": None},
            {"path": None, "text": "def compute_product(a, b): return a * b", "metadata": None},
        ]
        reranked = rerank_chunks("compute_sum", chunks)
        assert len(reranked) == 2
        assert reranked[0]["path"] == "a.py"

    def test_empty_inputs_return_empty_or_zero(self):
        assert extract_query_keywords("") == []
        assert compute_lexical_score("", ["auth"]) == 0.0
        assert compute_lexical_score("def auth(): pass", []) == 0.0
        assert compute_path_score("", ["auth"]) == 0.0
        assert compute_path_score("app/auth.py", []) == 0.0
        assert compute_definition_score("", ["auth"]) == 0.0
        assert compute_definition_score("def auth(): pass", []) == 0.0
        assert merge_overlapping_chunks([]) == []
        assert ReRanker().rerank("auth", []) == []

    def test_extract_line_int_metadata_and_invalid_values(self):
        chunk_meta = {"metadata": {"start_line": "12", "end_line": 20}}
        assert _extract_line_int(chunk_meta, "start_line") == 12
        assert _extract_line_int(chunk_meta, "end_line") == 20
        assert _extract_line_int(chunk_meta, "missing") is None

        chunk_invalid = {"start_line": "not-an-int", "metadata": {"start_line": 5}}
        assert _extract_line_int(chunk_invalid, "start_line") is None

        chunk_invalid_type = {"start_line": {"bad": True}}
        assert _extract_line_int(chunk_invalid_type, "start_line") is None

    def test_extract_score_invalid_values_use_default(self):
        assert _extract_score({"similarity": "0.75"}, "similarity", 0.1) == 0.75
        assert _extract_score({"similarity": "bad"}, "similarity", 0.25) == 0.25
        assert _extract_score({"similarity": None}, "similarity", 0.3) == 0.3
        assert _extract_score({"similarity": [1, 2]}, "similarity", 0.4) == 0.4

    def test_compute_definition_score_multiple_languages(self):
        assert compute_definition_score("function verifyToken(t) {}", ["verifytoken"]) == 1.0
        assert compute_definition_score("pub fn parse_config() {}", ["parse_config"]) == 1.0
        assert compute_definition_score("let authState = {};", ["authstate"]) == 1.0
        assert compute_definition_score("var sessionId = null;", ["sessionid"]) == 1.0

    def test_merge_chunks_single_chunk_returns_copy(self):
        original = {"path": "a.py", "start_line": 1, "end_line": 3, "text": "x"}
        merged = merge_overlapping_chunks([original])
        assert len(merged) == 1
        assert merged[0] == original
        assert merged[0] is not original

    def test_merge_chunks_same_file_with_gap_kept_separate(self):
        meta1 = {"path": "app/service.py", "start_line": 1, "end_line": 3}
        meta2 = {"path": "app/service.py", "start_line": 10, "end_line": 12}
        c1 = {
            "path": "app/service.py",
            "start_line": 1,
            "end_line": 3,
            "text": "l1\nl2\nl3",
            "metadata": meta1,
        }
        c2 = {
            "path": "app/service.py",
            "start_line": 10,
            "end_line": 12,
            "text": "l10\nl11\nl12",
            "metadata": meta2,
        }
        merged = merge_overlapping_chunks([c2, c1])
        assert len(merged) == 2
        assert merged[0]["start_line"] == 1
        assert merged[0]["end_line"] == 3
        assert merged[1]["start_line"] == 10
        assert merged[1]["end_line"] == 12
        assert merged[1]["metadata"] is not meta2

    def test_merge_chunks_valid_followed_by_missing_end_line(self):
        meta2 = {"path": "a.py", "start_line": 10}
        c1 = {"path": "a.py", "start_line": 1, "end_line": 4, "text": "l1\nl2\nl3\nl4"}
        c2 = {"path": "a.py", "start_line": 10, "end_line": None, "text": "tail", "metadata": meta2}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 2
        assert merged[0]["start_line"] == 1
        assert merged[0]["end_line"] == 4
        assert merged[1]["text"] == "tail"
        assert merged[1]["metadata"] is not meta2

    def test_merge_chunks_preserves_max_score_and_repo_prefixed_id(self):
        c1 = {
            "repo": "acme/web",
            "path": "src/auth.py",
            "start_line": 10,
            "end_line": 14,
            "text": "l10\nl11\nl12\nl13\nl14",
            "score": 0.4,
            "similarity": 0.4,
        }
        c2 = {
            "repo": "acme/web",
            "path": "src/auth.py",
            "start_line": 13,
            "end_line": 16,
            "text": "l13\nl14\nl15\nl16",
            "score": 0.9,
            "similarity": 0.85,
        }
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["id"] == "acme/web:src/auth.py:10-16"
        assert merged[0]["score"] == 0.9
        assert merged[0]["similarity"] == 0.85

    def test_merge_chunks_fallback_when_line_count_mismatches_range(self):
        c1 = {
            "path": "a.py",
            "start_line": 1,
            "end_line": 5,
            "text": "a\nb\nc\nd\ne",
        }
        c2 = {
            "path": "a.py",
            "start_line": 2,
            "end_line": 8,
            "text": "b\nf",
        }
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["end_line"] == 8
        assert merged[0]["text"] == "a\nb\nc\nd\ne\nf"

    def test_merge_chunks_uses_metadata_line_numbers(self):
        c1 = {"metadata": {"path": "m.py", "start_line": 1, "end_line": 2}, "text": "a\nb"}
        c2 = {"metadata": {"path": "m.py", "start_line": 2, "end_line": 3}, "text": "b\nc"}
        merged = merge_overlapping_chunks([c1, c2])
        assert len(merged) == 1
        assert merged[0]["start_line"] == 1
        assert merged[0]["end_line"] == 3
        assert merged[0]["text"] == "a\nb\nc"

    def test_reranker_invalid_similarity_and_clamping(self):
        chunks = [
            {"metadata": {"path": "a.py"}, "text": "plain text", "similarity": "invalid"},
            {"metadata": {"path": "b.py"}, "text": "plain text", "similarity": 1.8},
            {"metadata": {"path": "c.py"}, "text": "plain text", "similarity": -0.5},
        ]
        reranked = ReRanker(
            semantic_weight=1.0,
            lexical_weight=0.0,
            path_weight=0.0,
            definition_weight=0.0,
        ).rerank("unrelated", chunks)
        by_path = {c["metadata"]["path"]: c["rerank_score"] for c in reranked}
        assert by_path["a.py"] == 0.5
        assert by_path["b.py"] == 1.0
        assert by_path["c.py"] == 0.0

    def test_reranker_respects_merge_overlapping_false(self):
        c1 = {"path": "a.py", "start_line": 1, "end_line": 3, "text": "l1\nl2\nl3", "score": 0.6}
        c2 = {"path": "a.py", "start_line": 2, "end_line": 4, "text": "l2\nl3\nl4", "score": 0.9}
        reranked = rerank_chunks("line", [c1, c2], merge_overlapping=False)
        assert len(reranked) == 2
        assert reranked[0]["score"] == 0.9
