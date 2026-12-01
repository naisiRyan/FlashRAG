import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flashrag.entity_evidence import EntityEvidenceGraph


class EntityEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.corpus = Path(tmp.name) / "corpus.jsonl"
        self.names = Path(tmp.name) / "entities.json"
        self.docs = [
            {"id": 1, "contents": "设计\n采用H7模组", "source": "design.txt"},
            {"id": "2", "contents": "会议\n时间安排"},
            {"id": 3, "contents": "采购\n海岳七型由青岚供货", "source": "ledger.txt"},
            {"id": 4, "contents": "其他\nH70XL"},
        ]
        self.write_corpus(self.docs)
        self.names.write_text(json.dumps({"海岳七型": ["H7"]}), encoding="utf-8")

    def write_corpus(self, docs):
        self.corpus.write_text("\n".join(json.dumps(doc) for doc in docs), encoding="utf-8")

    def graph(self, **kwargs):
        return EntityEvidenceGraph(self.corpus, self.names, **kwargs)

    def test_bridge_keeps_evidence_and_score_alignment(self):
        docs, scores = self.graph().fuse(self.docs[:2], [9, 2], 2)
        self.assertEqual([doc["id"] for doc in docs], [1, 3])
        self.assertEqual(docs[1]["entity_evidence"]["via"], [{"seed_id": "1", "entity": "海岳七型"}])
        self.assertEqual(docs[1]["source"], "ledger.txt")
        self.assertIsNone(docs[1]["entity_evidence"]["direct_score"])
        self.assertEqual([doc["score"] for doc in docs], scores)
        self.assertNotIn("score", self.docs[0])

    def test_direct_and_graph_agreement_deduplicates(self):
        docs, scores = self.graph().fuse([self.docs[0], self.docs[2], self.docs[2]], [8, 7, 6], 3)
        self.assertEqual([d["id"] for d in docs], [3, 1])
        self.assertEqual(docs[0]["entity_evidence"]["direct_score"], 7)
        self.assertGreater(scores[0], scores[1])

    def test_empty_unlinked_and_identifier_boundary(self):
        graph = self.graph()
        self.assertEqual(graph.fuse([], [], 2), ([], []))
        for doc in (self.docs[1], self.docs[3], {"id": 8, "contents": "extra"}):
            docs, _ = graph.fuse([doc], [1], 5)
            self.assertEqual([doc["id"]], [d["id"] for d in docs])

    def test_frequent_entity_is_excluded(self):
        self.write_corpus([*self.docs, {"id": "5", "contents": "h7"}])
        docs, _ = self.graph(max_degree=2).fuse(self.docs[:2], [8, 7], 2)
        self.assertEqual([d["id"] for d in docs], [1, "2"])

    def test_invalid_inputs(self):
        graph = self.graph()
        with self.assertRaisesRegex(ValueError, "one score"):
            graph.fuse(self.docs, [], 2)
        with self.assertRaisesRegex(ValueError, "differs"):
            graph.fuse([{"id": "1", "contents": "different"}], [1], 2)
        self.write_corpus([*self.docs, {"id": "1", "contents": "duplicate"}])
        with self.assertRaisesRegex(ValueError, "duplicate passage"):
            self.graph()
        self.names.write_text('{"A":["link"],"B":["LINK"]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.graph()

    def test_two_seeds_recover_both_paths(self):
        docs = [{"id": i, "contents": text} for i, text in enumerate(("X1", "Y2", "X1 and Y2", "X1"))]
        self.write_corpus(docs)
        self.names.write_text('{"X1": [], "Y2": []}', encoding="utf-8")
        result, _ = self.graph(seed_count=2).fuse(docs[:2], [0.9, 0.8], limit=2)
        self.assertEqual([doc["id"] for doc in result], [0, 2])
        self.assertEqual(result[1]["entity_evidence"]["via"], [
            {"seed_id": "0", "entity": "X1"}, {"seed_id": "1", "entity": "Y2"},
        ])

    def test_pipeline_run_with_injected_model_and_retriever(self):
        # Exercise the upstream run method with isolated stand-ins for optional ML dependencies.
        deps = {name: MagicMock() for name in (
            "flashrag.evaluator", "flashrag.dataset.utils", "flashrag.utils", "flashrag.prompt"
        )}
        path = Path(__file__).resolve().parents[1] / "flashrag/pipeline/pipeline.py"
        with patch.dict("sys.modules", deps):
            pipeline_class = runpy.run_path(str(path))["SequentialPipeline"]
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = {"device": "cpu", "refiner_name": None, "use_fid": False,
                          "save_retrieval_cache": False, "retrieval_topk": 2,
                          "corpus_path": self.corpus}
                if enabled:
                    config["entity_evidence"] = {"glossary_path": self.names}
                retriever, generator, template = MagicMock(), MagicMock(), MagicMock()
                retriever.batch_search.return_value = ([self.docs[:2], []], [[9, 2], []])
                template.get_string.side_effect = lambda question, retrieval_result: [
                    doc["contents"] for doc in retrieval_result]
                generator.generate.return_value = ["answer", "empty"]
                dataset = SimpleNamespace(question=["供应商", "other"])
                dataset.update_output = lambda key, value: setattr(dataset, key, value)
                pipeline = pipeline_class(config, template, retriever, generator)
                self.assertIs(pipeline.run(dataset, do_eval=False), dataset)
                expected = [self.docs[0], self.docs[2 if enabled else 1]]
                generator.generate.assert_called_once_with([[doc["contents"] for doc in expected], []])
                self.assertEqual(dataset.retrieval_result[1], [])
                if enabled:
                    self.assertEqual(dataset.direct_ranking[0][1], {"id": "2", "score": 2})
                    self.assertEqual(dataset.doc_scores[0], [d["score"] for d in dataset.retrieval_result[0]])
                else:
                    self.assertEqual(dataset.doc_scores, [[9, 2], []])
                    self.assertFalse(hasattr(dataset, "direct_ranking"))
