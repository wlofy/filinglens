from filinglens.evals.metrics import mrr, numeric_match, parse_numbers, recall_at_k


class TestParseNumbers:
    def test_plain_and_separators(self):
        assert parse_numbers("revenue was 1,234,567 dollars") == [1234567.0]

    def test_million_scale(self):
        assert parse_numbers("$1,577.0 million")[0] == 1_577_000_000.0

    def test_billion_scale(self):
        assert parse_numbers("$4.2 billion")[0] == 4_200_000_000.0

    def test_accounting_negative(self):
        assert parse_numbers("a loss of (4.5) million")[0] == -4_500_000.0

    def test_percent(self):
        assert parse_numbers("grew 12.3% year over year")[0] == 12.3

    def test_no_numbers(self):
        assert parse_numbers("no figures here") == []


class TestNumericMatch:
    def test_exact(self):
        assert numeric_match("EPS was $2.05", "2.05")

    def test_tolerance(self):
        assert numeric_match("about $2.06", "2.05", rel_tol=0.02)
        assert not numeric_match("$2.50", "2.05", rel_tol=0.02)

    def test_scale_forgiveness(self):
        # "$1,577 million" and "$1.577 billion" and bare "1577" all agree
        assert numeric_match("$1,577 million", "$1.577 billion")
        assert numeric_match("capex was 1577", "$1,577.00 million")

    def test_scale_strict_mode(self):
        assert not numeric_match("capex was 1577", "$1,577.00 million", scale_invariant=False)

    def test_wrong_number_fails(self):
        assert not numeric_match("revenue was $9.9 billion", "$4.2 billion")

    def test_gold_without_numbers_is_unmatchable(self):
        assert not numeric_match("anything", "increased due to demand")


class TestRankingMetrics:
    ranked = [("d", 3), ("d", 7), ("d", 1)]

    def test_recall_hit(self):
        assert recall_at_k(self.ranked, {("d", 7)}, k=2) == 1.0

    def test_recall_miss(self):
        assert recall_at_k(self.ranked, {("d", 7)}, k=1) == 0.0

    def test_recall_empty_gold(self):
        assert recall_at_k(self.ranked, set(), k=3) == 0.0

    def test_mrr(self):
        assert mrr(self.ranked, {("d", 7)}) == 0.5
        assert mrr(self.ranked, {("x", 0)}) == 0.0
