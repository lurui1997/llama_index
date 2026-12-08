from typing import Any, List
from unittest.mock import AsyncMock, MagicMock

import pytest

from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.bridge.pydantic import Field
from llama_index.core.graph_stores.types import PropertyGraphStore
from llama_index.core.indices.property_graph.sub_retrievers.text_to_cypher import (
    DEFAULT_SUMMARY_TEMPLATE,
    TextToCypherRetriever,
)
from llama_index.core.llms.mock import MockLLM
from llama_index.core.prompts import PromptTemplate


class _ScriptedCypherLLM(MockLLM):
    """Returns scripted completions and records each formatted prompt."""

    responses: List[str] = Field(default_factory=list)
    prompts: List[str] = Field(default_factory=list)

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        self.prompts.append(prompt)
        return CompletionResponse(text=self.responses.pop(0))

    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return self.complete(prompt, formatted=formatted, **kwargs)


def _mock_graph_store(rows: List[dict]) -> MagicMock:
    graph_store = MagicMock(spec=PropertyGraphStore)
    graph_store.supports_structured_queries = True
    graph_store.get_schema_str.return_value = "Flight"
    graph_store.aget_schema_str = AsyncMock(return_value="Flight")
    graph_store.structured_query.return_value = rows
    graph_store.astructured_query = AsyncMock(return_value=rows)
    return graph_store


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("custom_template", [False, True])
async def test_summary_keeps_original_question(
    use_async: bool,
    custom_template: bool,
) -> None:
    """Summarization must see the natural-language question, not the Cypher."""
    question = "How many flights are there? Answer in Spanish."
    cypher = "MATCH (f:Flight) RETURN count(f) AS count"
    rows = [{"count": 42, "internal": "hidden"}]
    cleaned_rows = [{"count": 42}]
    summary_template = (
        PromptTemplate("Question: {question}\nResults: {context}")
        if custom_template
        else DEFAULT_SUMMARY_TEMPLATE
    )
    llm = _ScriptedCypherLLM(max_tokens=None)
    llm.responses = [cypher, "42 vuelos"]
    graph_store = _mock_graph_store(rows)
    retriever = TextToCypherRetriever(
        graph_store,
        llm=llm,
        text_to_cypher_template="Schema: {schema}\nQuestion: {question}",
        summarize_response=True,
        summarization_template=summary_template if custom_template else None,
        allowed_output_fields=["count"],
        include_raw_response_as_metadata=True,
    )

    nodes = (
        await retriever.aretrieve(question)
        if use_async
        else retriever.retrieve(question)
    )

    assert len(nodes) == 1
    assert nodes[0].node.get_content() == "42 vuelos"
    assert nodes[0].node.metadata == {"query": cypher, "response": cleaned_rows}
    assert llm.prompts[1] == summary_template.format(
        question=question, context=str(cleaned_rows)
    )
    assert question in llm.prompts[1]
    assert cypher not in llm.prompts[1]
    if use_async:
        graph_store.astructured_query.assert_awaited_once_with(cypher)
        graph_store.structured_query.assert_not_called()
    else:
        graph_store.structured_query.assert_called_once_with(cypher)
        graph_store.astructured_query.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("custom_template", [False, True])
async def test_unsummarized_response_keeps_executed_cypher(
    use_async: bool,
    custom_template: bool,
) -> None:
    """Without summarization, the node text still embeds the executed Cypher."""
    question = "How many flights are there? Answer in Spanish."
    cypher = "MATCH (f:Flight) RETURN count(f) AS count"
    rows = [{"count": 42, "internal": "hidden"}]
    cleaned_rows = [{"count": 42}]
    summary_template = (
        PromptTemplate("Question: {question}\nResults: {context}")
        if custom_template
        else DEFAULT_SUMMARY_TEMPLATE
    )
    llm = _ScriptedCypherLLM(max_tokens=None)
    llm.responses = [cypher, "42 vuelos"]
    graph_store = _mock_graph_store(rows)
    retriever = TextToCypherRetriever(
        graph_store,
        llm=llm,
        text_to_cypher_template="Schema: {schema}\nQuestion: {question}",
        summarize_response=False,
        summarization_template=summary_template if custom_template else None,
        allowed_output_fields=["count"],
        include_raw_response_as_metadata=True,
    )

    nodes = (
        await retriever.aretrieve(question)
        if use_async
        else retriever.retrieve(question)
    )

    assert len(nodes) == 1
    assert nodes[0].node.metadata == {"query": cypher, "response": cleaned_rows}
    assert nodes[0].node.get_content() == retriever.response_template.format(
        query=cypher, response=str(cleaned_rows)
    )
    assert len(llm.prompts) == 1
    assert question in llm.prompts[0]
    if use_async:
        graph_store.astructured_query.assert_awaited_once_with(cypher)
        graph_store.structured_query.assert_not_called()
    else:
        graph_store.structured_query.assert_called_once_with(cypher)
        graph_store.astructured_query.assert_not_called()
