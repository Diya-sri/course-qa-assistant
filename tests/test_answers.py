from courseqa import CourseQA
from courseqa.chunker import Chunk
from courseqa.generators import NOT_FOUND, OllamaGenerator, build_messages, parse_citations
from courseqa.retrieval import Hit


def _hits():
    return [Hit(Chunk(0, "l1.pdf", 4, "Gradient descent: The learning rate sets the step size.", "Gradient descent"), 0.9, 1),
            Hit(Chunk(1, "l2.pdf", 7, "Adam: Adam uses a default learning rate of 0.001.", "Adam"), 0.8, 2)]


def test_prompt_numbers_sources_with_file_and_page():
    msgs = build_messages("What is the learning rate?", _hits())
    assert msgs[0]["role"] == "system" and NOT_FOUND in msgs[0]["content"]
    assert "[1] l1.pdf, page 4:" in msgs[1]["content"]
    assert "[2] l2.pdf, page 7:" in msgs[1]["content"]


def test_parse_citations_maps_numbers_and_ignores_invalid_ones():
    cites = parse_citations("It sets the step size [1]. Adam uses 0.001 [2][2]. Also [9].", _hits())
    assert [(c.n, c.source, c.page) for c in cites] == [(1, "l1.pdf", 4), (2, "l2.pdf", 7)]


class FakeLLM:
    name = "fake-llm"

    def generate(self, question, hits):
        return "The step size is set by the learning rate [1]."


def test_pipeline_works_with_any_generator(lsa_index):
    qa = CourseQA(lsa_index, generator=FakeLLM())
    ans = qa.ask("What sets the step size?")
    assert ans.backend == "fake-llm"
    assert ans.citations and ans.citations[0].n == 1
    d = ans.to_dict()
    assert d["answer"] and d["sources"] and not d["abstained"]


def test_extractive_answers_with_a_correct_citation(lsa_index):
    qa = CourseQA(lsa_index, generator="extractive")
    ans = qa.ask("Why do we divide by the square root of d_k in attention?")
    assert "square root" in ans.text
    assert any(c.source == "lecture03_transformers.pdf" and c.page == 3 for c in ans.citations)


def test_extractive_abstains_when_materials_do_not_cover_question(lsa_index):
    ans = CourseQA(lsa_index, generator="extractive").ask("Who won the 2022 FIFA World Cup?")
    assert ans.abstained and ans.text == NOT_FOUND and ans.citations == []


def test_ollama_generator_sends_chat_request(monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "Answer [1]."}}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return Resp()

    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    out = OllamaGenerator("llama3.2").generate("q?", _hits())
    assert out == "Answer [1]."
    assert sent["url"].endswith("/api/chat")
    assert sent["body"]["model"] == "llama3.2" and sent["body"]["stream"] is False
