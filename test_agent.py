import json
import agent


def scripted(*steps):
    """Fake model that returns the given (tool, arguments) calls one by one."""
    items = iter(steps)

    def fake(messages, **options):
        try:
            name, args = next(items)
        except StopIteration:
            return {"role": "assistant", "content": "done"}
        call = {"id": "1", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"role": "assistant", "tool_calls": [call]}
    return fake


def test_step_limit(monkeypatch):
    monkeypatch.setattr(agent, "ask_llm", scripted(*[("web_search", {"query": "x"})] * 10))
    monkeypatch.setattr(agent.tools, "web_search", lambda q: [])
    result = agent.run_agent("test", max_steps=3)
    assert result["steps"] == 3
    assert "Insufficient evidence" in result["answer"]


def test_unknown_tool(monkeypatch):
    monkeypatch.setattr(agent, "ask_llm",
                        scripted(("delete_database", {}), ("delete_database", {})))
    result = agent.run_agent("test", max_steps=5)
    assert "Unknown tool" in result["messages"][-2]["content"]


def test_failed_fetch_is_recorded(monkeypatch):
    def broken(url):
        raise RuntimeError("404")
    monkeypatch.setattr(agent, "ask_llm", scripted(
        ("web_search", {"query": "x"}), ("fetch_page", {"url": "https://a.com"})))
    monkeypatch.setattr(agent.tools, "web_search",
                        lambda q: [{"title": "t", "url": "https://a.com"}])
    monkeypatch.setattr(agent.tools, "fetch_page", broken)
    result = agent.run_agent("test", max_steps=5)
    assert result["sources"] == {}
    assert any("Tool failed" in str(m.get("content")) for m in result["messages"])


def test_same_page_not_read_twice(monkeypatch):
    monkeypatch.setattr(agent, "ask_llm", scripted(
        ("web_search", {"query": "x"}),
        ("fetch_page", {"url": "https://a.com"}),
        ("fetch_page", {"url": "https://a.com/"})))
    monkeypatch.setattr(agent.tools, "web_search",
                        lambda q: [{"title": "t", "url": "https://a.com"},
                                   {"title": "t", "url": "https://a.com/"}])
    monkeypatch.setattr(agent.tools, "fetch_page", lambda url: "text " * 50)
    result = agent.run_agent("test", max_steps=6)
    assert len(result["sources"]) == 1


def test_citation_check(monkeypatch):
    kept = [("S1", "some verified quote")]
    monkeypatch.setattr(agent, "ask_llm",
                        lambda m, **o: {"content": "A fact. [S9]"})
    assert agent.write_answer("q", kept) is None
    monkeypatch.setattr(agent, "ask_llm",
                        lambda m, **o: {"content": "A fact. [S1]"})
    assert agent.write_answer("q", kept) == "A fact. [S1]"