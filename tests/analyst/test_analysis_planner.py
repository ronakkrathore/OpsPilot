import json
from unittest.mock import AsyncMock
import pytest
from opspilot.analyst.analysis_planner import AnalysisPlanner


@pytest.fixture
def mock_llm():
    return AsyncMock()

@pytest.fixture
def planner(mock_llm):
    return AnalysisPlanner(llm=mock_llm)

@pytest.mark.asyncio
async def test_plans_sql_only(planner, mock_llm):
    mock_llm.generate.return_value = json.dumps({
        "analysis_mode": "sql_only",
        "analysis_plan": "Retrieve and aggregate revenue data using SQL.",
        "visualization_required": False,
        "visualization_type": None,
    })

    result = await planner.plan("What is the total revenue?")

    assert result["analysis_mode"] == "sql_only"
    assert "revenue" in result["analysis_plan"].lower()
    mock_llm.generate.assert_awaited_once()

@pytest.mark.asyncio
async def test_plans_sql_python(planner, mock_llm):
    mock_llm.generate.return_value = json.dumps({
        "analysis_mode": "sql_python",
        "analysis_plan": "Retrieve records and perform statistical analysis.",
        "visualization_required": False,
        "visualization_type": None,
    })

    result = await planner.plan("Analyze sales trends using statistical methods.")

    assert result["analysis_mode"] == "sql_python"

@pytest.mark.asyncio
async def test_rejects_empty_question(planner):
    with pytest.raises(ValueError, match="Business question cannot be empty"):
        await planner.plan("   ")

@pytest.mark.asyncio
async def test_rejects_invalid_json(planner, mock_llm):
    mock_llm.generate.return_value = "This is not JSON"

    with pytest.raises(ValueError, match="invalid JSON"):
        await planner.plan("Show total revenue")

@pytest.mark.asyncio
async def test_rejects_invalid_analysis_mode(planner, mock_llm):
    mock_llm.generate.return_value = json.dumps({
        "analysis_mode": "python_only",
        "analysis_plan": "Perform analysis.",
    })

    with pytest.raises(ValueError, match="invalid analysis mode"):
        await planner.plan("Analyze revenue")

@pytest.mark.asyncio
async def test_rejects_missing_analysis_plan(planner, mock_llm):
    mock_llm.generate.return_value = json.dumps({
        "analysis_mode": "sql_only",
    })

    with pytest.raises(ValueError, match="invalid analysis plan"):
        await planner.plan("Show total revenue")

@pytest.mark.asyncio
async def test_rejects_non_object_response(planner, mock_llm):
    mock_llm.generate.return_value = json.dumps([
        {"analysis_mode": "sql_only"}
    ])

    with pytest.raises(ValueError, match="JSON object"):
        await planner.plan("Show total revenue")

@pytest.mark.asyncio
async def test_iqr_analysis_instructs_planner_to_use_sql_python(
    planner,
    mock_llm,
):
    mock_llm.generate.return_value = json.dumps({
        "analysis_mode": "sql_python",
        "analysis_plan": (
            "Retrieve order totals and calculate IQR bounds "
            "and outliers using Python."
        ),
        "visualization_required": False,
        "visualization_type": None,
    })

    result = await planner.plan(
        "Identify outliers in order values using the IQR method."
    )

    assert result["analysis_mode"] == "sql_python"

    prompt = mock_llm.generate.await_args.args[0]

    assert "Statistical analysis must use sql_python" in prompt
    assert "IQR" in prompt
    assert "Python should perform the statistical calculations" in prompt

@pytest.mark.asyncio
async def test_plans_bar_visualization(planner, mock_llm):
    mock_llm.generate.return_value = json.dumps({
        "analysis_mode": "sql_only",
        "analysis_plan": "Aggregate order counts by status.",
        "visualization_required": True,
        "visualization_type": "bar",
    })

    result = await planner.plan(
        "Show me a bar chart of orders by status."
    )

    assert result["analysis_mode"] == "sql_only"
    assert result["visualization_required"] is True
    assert result["visualization_type"] == "bar"

    prompt = mock_llm.generate.await_args.args[0]
    assert "VISUALIZATION POLICY" in prompt
    assert "bar" in prompt