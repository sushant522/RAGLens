import unittest
from evaluate import is_abstention, expected_terms_match, chunk_is_relevant, retrieval_metrics, display_metric

class EvaluationMetricTests(unittest.TestCase):
    def test_abstention_detection(self):
        self.assertTrue(is_abstention("I cannot answer this question from the provided documents."))
        self.assertFalse(is_abstention("The answer is 360 MWh [1]."))
    def test_required_terms(self):
        self.assertTrue(expected_terms_match("It generated 360 MWh.", ["360 MWh", "360 megawatt-hours"]))
        self.assertFalse(expected_terms_match("It generated 300 kW.", ["360 MWh", "360 megawatt-hours"]))
    def test_relevant_page_matching(self):
        case={"relevant_sources":["RAGLens_Test_01_Solar_Energy.pdf"],"relevant_pages":[2]}
        chunk={"metadata":{"source":"f34658a99eed_RAGLens_Test_01_Solar_Energy.pdf","page":2}}
        self.assertTrue(chunk_is_relevant(chunk,case))
    def test_optional_metric_formats_without_crashing(self):
        self.assertEqual(display_metric(None), "N/A (not measured in this partial run)")
        self.assertEqual(display_metric(0.5), "0.500")
    def test_retrieval_metrics(self):
        rows=[{"answerable":True,"relevant_retrieved":1,"relevant_total_chunks":2,"retrieved_count":5},
              {"answerable":True,"relevant_retrieved":0,"relevant_total_chunks":1,"retrieved_count":5}]
        metrics=retrieval_metrics(rows,5)
        self.assertAlmostEqual(metrics["hit_rate_at_k"],0.5)
        self.assertAlmostEqual(metrics["precision_at_k"],0.1)
        self.assertAlmostEqual(metrics["recall_at_k"],0.25)

if __name__ == "__main__": unittest.main()
