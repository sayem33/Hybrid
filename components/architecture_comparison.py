import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st


ARCHITECTURES: "OrderedDict[str, Tuple[str, str]]" = OrderedDict(
    [
        ("Monolithic", ("monolithic_results.json", "monolithic-card")),
        ("RAG", ("rag_results.json", "rag-card")),
        ("Hybrid", ("hybrid_results.json", "hybrid-card")),
        ("Fine-Tuned", ("fine_tuned_results.json", "finetuned-card")),
        ("Multi-Agent", ("multi_agent_results.json", "multiagent-card")),
    ]
)


@st.cache_data(show_spinner=False)
def load_results() -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {}
    for architecture, (filename, _) in ARCHITECTURES.items():
        path = Path(filename)
        if path.exists():
            with path.open("r", encoding="utf-8") as stream:
                try:
                    results[architecture] = json.load(stream)
                except json.JSONDecodeError:
                    st.warning(f"⚠️ Could not parse `{filename}`. Skipping this file.")
        else:
            st.info(f"ℹ️ `{filename}` not found. `{architecture}` results will be omitted.")
    return results


def get_score_class(score: float) -> str:
    if score >= 8:
        return "score-high"
    if score >= 6:
        return "score-medium"
    return "score-low"


def render_score_badges(scores: Dict[str, Any]) -> str:
    badges: List[str] = []
    for metric, value in scores.items():
        if metric == "overall":
            continue
        score_label = metric.replace("_", " ").title()
        if isinstance(value, (int, float)):
            score_class = get_score_class(float(value))
            badges.append(
                f'<span class="score-badge {score_class}">{score_label}: {float(value):.1f}</span>'
            )
        elif value is not None:
            badges.append(
                f'<span class="score-badge score-medium">{score_label}: {value}</span>'
            )
    return "".join(badges)


FLOAT_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
OVERALL_PATTERN = re.compile(r"(?:OVERALL|Average Score)\s*[:\-]\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def _parse_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = FLOAT_PATTERN.search(value)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
    return None


def normalize_scores(test_result: Dict[str, Any]) -> Dict[str, Any]:
    llm_eval = test_result.get("llm_evaluation") or {}
    raw_scores = llm_eval.get("scores") or {}
    normalized: Dict[str, Any] = {}
    if isinstance(raw_scores, dict):
        for metric, value in raw_scores.items():
            parsed = _parse_float(value)
            normalized[metric] = parsed if parsed is not None else value
    return normalized


def infer_overall_score(test_result: Dict[str, Any], scores: Dict[str, Any]) -> float | None:
    overall_value = scores.get("overall")
    if isinstance(overall_value, (int, float)):
        return float(overall_value)

    if isinstance(overall_value, str):
        parsed = _parse_float(overall_value)
        if parsed is not None:
            return parsed

    llm_eval = test_result.get("llm_evaluation") or {}
    text_to_search = " ".join(
        str(part)
        for part in [
            llm_eval.get("reasoning", ""),
            llm_eval.get("raw_evaluation", ""),
        ]
        if part
    )
    match = OVERALL_PATTERN.search(text_to_search)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    numeric_metrics = [
        float(value)
        for metric, value in scores.items()
        if metric != "overall" and isinstance(value, (int, float))
    ]
    if numeric_metrics:
        return sum(numeric_metrics) / len(numeric_metrics)

    return None


def build_test_index(results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    test_index: Dict[str, Dict[str, Any]] = {}
    for architecture, tests in results.items():
        for test in tests:
            test_id = test.get("test_id")
            if not test_id:
                continue
            entry = test_index.setdefault(
                test_id,
                {
                    "meta": {},
                    "architectures": {},
                },
            )
            entry["architectures"][architecture] = test
            meta = entry["meta"]
            for field in ("task_type", "material_id", "instruction", "reference_answer"):
                if field not in meta and test.get(field) is not None:
                    meta[field] = test[field]
    return test_index


def _format_answer_value(answer: Any, options: List[Any]) -> str:
    if isinstance(answer, list):
        return ", ".join(_format_answer_value(item, options) for item in answer)
    if isinstance(answer, (dict, tuple, set)):
        return json.dumps(answer, ensure_ascii=False)
    if not isinstance(answer, str):
        return str(answer)

    cleaned = answer.strip()
    if options and len(cleaned) == 1 and cleaned.upper().isalpha():
        idx = ord(cleaned.upper()) - 65
        if 0 <= idx < len(options):
            return f"{cleaned.upper()} ({options[idx]})"
    return cleaned


def _format_quiz_questions(data: Any) -> str | None:
    questions: List[Dict[str, Any]] | None = None
    answer_key_section: List[str] = []

    if isinstance(data, dict):
        if isinstance(data.get("questions"), list):
            questions = data["questions"]  # type: ignore[assignment]
        elif isinstance(data.get("sample"), list):
            questions = data["sample"]  # type: ignore[assignment]
        elif isinstance(data.get("items"), list):
            questions = data["items"]  # type: ignore[assignment]

        answers_map = data.get("answers") or data.get("answer_key")
        if isinstance(answers_map, dict):
            answer_key_section.append("**Answer Key**")
            for key, value in answers_map.items():
                answer_key_section.append(f"- {key}: {_format_answer_value(value, [])}")

    elif isinstance(data, list) and data and isinstance(data[0], dict):
        questions = data  # type: ignore[assignment]

    if not questions:
        return None

    lines: List[str] = []
    for idx, question in enumerate(questions, 1):
        if not isinstance(question, dict):
            continue

        prompt = (
            question.get("question")
            or question.get("stem")
            or question.get("prompt")
            or question.get("text")
        )
        if not prompt:
            continue

        lines.append(f"**Q{idx}. {prompt}**")

        q_type = question.get("type") or question.get("format")
        if isinstance(q_type, str):
            lines.append(f"*Type:* `{q_type}`")

        options = question.get("options") or question.get("choices")
        option_list: List[str] = []
        if isinstance(options, list) and options:
            option_list = [
                option if isinstance(option, str) else json.dumps(option, ensure_ascii=False)
                for option in options
            ]
            for opt_idx, option in enumerate(option_list):
                label = chr(65 + opt_idx)
                lines.append(f"- {label}) {option}")

        answer_value = question.get("answer") or question.get("correct_answer")
        if answer_value is not None:
            lines.append(f"*Answer:* **{_format_answer_value(answer_value, option_list)}**")

        explanation = question.get("explanation") or question.get("rationale")
        if explanation:
            lines.append(f"*Explanation:* {explanation}")

        lines.append("")  # Blank line between questions

    if not lines:
        return None

    if answer_key_section:
        lines.append("")
        lines.extend(answer_key_section)

    return "\n".join(lines).strip()


def prepare_output_markdown(output: Any) -> str:
    if output is None:
        return "_No output available_"

    if isinstance(output, (dict, list)):
        formatted_quiz = _format_quiz_questions(output)
        if formatted_quiz:
            return formatted_quiz
        return f"```json\n{json.dumps(output, indent=2, ensure_ascii=False)}\n```"

    if isinstance(output, str):
        stripped = output.strip()
        if not stripped:
            return "_No output available_"
        if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
            try:
                parsed = json.loads(stripped)
            except (json.JSONDecodeError, TypeError):
                pass
            else:
                formatted_quiz = _format_quiz_questions(parsed)
                if formatted_quiz:
                    return formatted_quiz
                return f"```json\n{json.dumps(parsed, indent=2, ensure_ascii=False)}\n```"
        return output

    return str(output)


def architecture_comparison() -> None:
    results = load_results()
    if not results:
        st.error("No results files found. Please ensure the JSON files are available.")
        return

    test_index = build_test_index(results)
    if not test_index:
        st.warning("No test cases found in the results files.")
        return

    st.markdown(
        """
        <style>
        .big-title {
            font-size: 3em;
            font-weight: bold;
            color: #31396e;
            text-align: left;
            margin-bottom: 30px;
        }
    .architecture-card {
        background-color: rgba(49, 57, 110, 0.08);
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid;
        border: 1px solid rgba(49, 57, 110, 0.15);
        margin-bottom: 15px;
    }
        .monolithic-card { border-left-color: #FF6B6B; }
        .rag-card { border-left-color: #4ECDC4; }
        .hybrid-card { border-left-color: #AA96DA; }
        .finetuned-card { border-left-color: #95E1D3; }
        .multiagent-card { border-left-color: #F38181; }
        .arch-title {
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 10px;
        }
        .score-badge {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 20px;
            font-weight: bold;
            margin: 3px;
            font-size: 0.9em;
        }
        .score-high { background-color: #d4edda; color: #155724; }
        .score-medium { background-color: #fff3cd; color: #856404; }
        .score-low { background-color: #f8d7da; color: #721c24; }
    .output-text {
        background-color: rgba(49, 57, 110, 0.08);
        color: inherit;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(49, 57, 110, 0.15);
        margin-top: 10px;
        font-size: 0.95em;
        line-height: 1.6;
        max-height: 320px;
        overflow-y: auto;
    }
        .reference-box {
            background-color: #ffffff;
            padding: 15px;
            border-radius: 8px;
            border: 2px solid #0066cc;
            margin: 20px 0;
            color: #000000;
        }
        .test-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin: 30px 0 20px 0;
        }
        .metric-row {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="big-title">🔬 LLM Architecture Comparison</div>', unsafe_allow_html=True)

    sidebar_placeholder = st.sidebar.container()
    with sidebar_placeholder:
        st.markdown("---")
        st.header("🔍 Filters")

    task_types = sorted(
        {
            details["meta"].get("task_type")
            for details in test_index.values()
            if details["meta"].get("task_type")
        }
    )
    material_ids = sorted(
        {
            details["meta"].get("material_id")
            for details in test_index.values()
            if details["meta"].get("material_id")
        }
    )

    with sidebar_placeholder:
        selected_task = st.selectbox("Task Type", ["All"] + task_types)
        selected_material = st.selectbox("Material", ["All"] + material_ids)

    filtered_tests = [
        test_id
        for test_id, details in sorted(test_index.items())
        if (
            selected_task in ("All", details["meta"].get("task_type"))
            and selected_material in ("All", details["meta"].get("material_id"))
        )
    ]

    with sidebar_placeholder:
        st.markdown(f"**{len(filtered_tests)} tests** match filters")

    if not filtered_tests:
        st.warning("No tests match the selected filters.")
        return

    selected_test_id = st.selectbox(
        "Select Test Case",
        filtered_tests,
        index=0,
        key="architecture_comparison_test_selector",
    )

    selected_entry = test_index.get(selected_test_id)
    if not selected_entry:
        st.warning("No data found for the selected test.")
        return

    meta = selected_entry["meta"]

    st.markdown(
        f"""
        <div class="test-header">
            <h2 style="margin:0;">📝 {selected_test_id}</h2>
            <p style="margin:5px 0 0 0; opacity:0.9;">
                <strong>Task:</strong> {meta.get("task_type", "—")} |
                <strong>Material:</strong> {meta.get("material_id", "—")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if instruction := meta.get("instruction"):
        st.markdown("### 📋 Instruction")
        st.info(instruction)

    if reference := meta.get("reference_answer"):
        st.markdown("### ✅ Reference Answer")
        st.markdown(f'<div class="reference-box">{reference}</div>', unsafe_allow_html=True)

    st.markdown("### 🏗️ Architecture Outputs")

    architectures_for_test = [
        architecture
        for architecture in ARCHITECTURES
        if architecture in selected_entry["architectures"]
    ]

    num_architectures = len(architectures_for_test)
    if num_architectures == 0:
        st.warning("No architectures have results for this test case.")
        return

    if num_architectures <= 3:
        columns = st.columns(num_architectures)
    else:
        first_row = st.columns(3)
        second_row = st.columns(num_architectures - 3)
        columns = first_row + second_row

    for idx, architecture in enumerate(architectures_for_test):
        test_result = selected_entry["architectures"][architecture]
        _, color_class = ARCHITECTURES[architecture]
        scores = normalize_scores(test_result)
        inferred_overall = infer_overall_score(test_result, scores)
        if inferred_overall is not None:
            overall_display = f"{inferred_overall:.1f}/10"
        else:
            raw_overall = scores.get("overall")
            if isinstance(raw_overall, str) and raw_overall.strip():
                overall_display = raw_overall.strip()
            else:
                overall_display = "No score"

        with columns[idx]:
            badges_html = render_score_badges(scores)
            metrics_html = (
                f'<div class="metric-row">{badges_html}</div>' if badges_html else ""
            )

            st.markdown(
                f"""
                <div class="architecture-card {color_class}">
                    <div class="arch-title">{architecture}</div>
                    <div style="font-size: 2em; font-weight: bold; color: #31396e; margin: 10px 0;">
                        {overall_display}
                    </div>
                    {metrics_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div style="font-weight: bold; font-size: 1.1em; margin: 10px 0; color: #31396e;">📄 {architecture} Output:</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="output-text">', unsafe_allow_html=True)
            if test_result.get("error"):
                st.error(f"Error: {test_result['error']}")
            else:
                st.markdown(prepare_output_markdown(test_result.get("generated_output")))
            st.markdown("</div>", unsafe_allow_html=True)

            with st.expander("📊 Detailed Metrics", expanded=False):
                # Automated metrics
                auto_metrics = test_result.get("automated_metrics") or {}
                if auto_metrics:
                    st.write("**Basic Metrics:**")
                    for metric, value in auto_metrics.items():
                        if isinstance(value, (int, float)):
                            st.write(f"  • {metric.replace('_', ' ').title()}: {float(value):.3f}")
                        else:
                            st.write(f"  • {metric.replace('_', ' ').title()}: {value}")
                
                # Advanced metrics (ROUGE, METEOR, BERTScore)
                adv_metrics = test_result.get("advanced_metrics") or {}
                if adv_metrics:
                    st.write("**Advanced Metrics:**")
                    if 'rouge1_f1' in adv_metrics:
                        st.write(f"  • ROUGE-1 F1: {float(adv_metrics['rouge1_f1']):.3f}")
                    if 'rouge2_f1' in adv_metrics:
                        st.write(f"  • ROUGE-2 F1: {float(adv_metrics['rouge2_f1']):.3f}")
                    if 'rougeL_f1' in adv_metrics:
                        st.write(f"  • ROUGE-L F1: {float(adv_metrics['rougeL_f1']):.3f}")
                    if 'meteor' in adv_metrics:
                        st.write(f"  • METEOR: {float(adv_metrics['meteor']):.3f}")
                    if 'bertscore_f1' in adv_metrics:
                        st.write(f"  • BERTScore F1: {float(adv_metrics['bertscore_f1']):.3f}")
                
                if not auto_metrics and not adv_metrics:
                    st.write("No metrics available.")

                if latency := test_result.get("latency_seconds"):
                    st.write(f"**Latency:** {float(latency):.2f}s")

                llm_eval = test_result.get("llm_evaluation") or {}
                reasoning = llm_eval.get("reasoning")
                raw_eval = llm_eval.get("raw_evaluation")
                if reasoning:
                    st.write("**Evaluation Reasoning:**")
                    st.write(reasoning)
                elif raw_eval:
                    st.write("**Raw Evaluation:**")
                    st.write(raw_eval)

    st.markdown("---")
    st.markdown("### 📈 Overall Statistics")

    stats_architectures = [
        architecture for architecture in ARCHITECTURES if architecture in results
    ]
    stats_columns = st.columns(len(stats_architectures))

    for idx, architecture in enumerate(stats_architectures):
        architecture_results = results[architecture]
        overall_scores = []
        for test in architecture_results:
            scores = normalize_scores(test)
            inferred_overall = infer_overall_score(test, scores)
            if inferred_overall is not None:
                overall_scores.append(inferred_overall)

        avg_overall = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0
        latencies = [
            float(test.get("latency_seconds"))
            for test in architecture_results
            if isinstance(test.get("latency_seconds"), (int, float))
        ]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        errors = sum(1 for test in architecture_results if test.get("error"))

        with stats_columns[idx]:
            st.metric(
                architecture,
                f"{avg_overall:.2f}/10" if overall_scores else "N/A",
                f"{avg_latency:.2f}s avg",
            )
            if errors:
                st.error(f"⚠️ {errors} errors")


def architecture_comparison_page() -> None:
    """
    Convenience wrapper for running the comparison page standalone with its own page config.
    """
    st.set_page_config(page_title="Architecture Comparison", layout="wide")
    architecture_comparison()

