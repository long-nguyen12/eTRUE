import argparse
import os
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from openai.types.chat import ChatCompletion

from utils.errors import StopRun
from utils.files import read_json, write_json
from utils.llm_server import GREEDY, _call, server_url
from utils.records import normalize_date

from .dataset import list_test_ids
from .evaluate import COMPLETED_STATUSES, _read, load_results

TOP_LOGPROBS = 20
TRANSCRIPT_CHARS = 3000
EVIDENCE_ITEM_CHARS = 3000
EVIDENCE_CHARS = 30000
SCORE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string", "maxLength": 1500}, "score": {"enum": [1, 2, 3, 4, 5]}},
    "required": ["reason", "score"],
    "additionalProperties": False,
}
ROLES = (
    "The Input is the news claim with its video information, the Actual Output is the fact-checking document "
    "(verdict and reasons) to evaluate, and the Retrieval Context is the evidence the document was given."
)
PAPER_3MFACT = {"R-O": 2.37, "LC": 4.47, "SoE": 3.96, "COM": 3.94, "CUR": 3.01, "CON": 4.03, "FAI": 4.28, "FH": 4.55}
METRICS = {
    "R-O": (
        "Omission of Reasons and Evidence",
        "the degree to which the fact-checking document fails to include necessary reasons or evidence compared "
        "with the ground-truth reasons in the Expected Output: whether it overlooks critical evidence or reasoning "
        "that would strengthen its analysis and conclusion. A higher score means fewer omissions.",
        [
            "Analyze the news claim and determine the critical pieces of evidence required to support or refute it.",
            "Compare the document's reasons and evidence with the ground-truth reasons and note any discrepancies.",
            "Look for significant omissions of evidence or reasons that would affect the completeness of the document.",
            "Check whether the document includes all necessary evidence of the ground truth and whether its reasons "
            "are thorough, without missing key points.",
            "Check whether the document considers alternative evidence that might support or contradict the claim. "
            "Complex claims require more detailed evidence and reasoning.",
        ],
        [
            "Major omissions. Critical evidence and reasons missing.",
            "Significant omissions. Several key points missing.",
            "Moderate omissions. Some important aspects missing.",
            "Minor omissions. Mostly complete with few gaps.",
            "No significant omissions. Thorough and complete.",
        ],
    ),
    "LC": (
        "Logical Consistency",
        "the internal coherence and soundness of the reasoning in the fact-checking document: its arguments and "
        "conclusion flow logically from one another without contradictions or fallacies.",
        [
            "Locate the parts of the document that explain why the claim is true, false or misleading.",
            "Check for statements that contradict each other or undermine the overall conclusion.",
            "Analyze the logical flow: do the arguments lead from the claim to the conclusion without fallacies "
            "such as circular reasoning or strawman arguments?",
            "Assess whether the argument is presented clearly, with key points and reasoning steps easy to follow.",
            "Determine whether the information directly addresses the claim and avoids irrelevant details.",
            "Even if the conclusion disagrees with your own assessment of the claim, score the coherence of the "
            "reasoning. More complex arguments require a higher level of consistency to be convincing.",
        ],
        [
            "Highly inconsistent. Reasoning is illogical, contradictory, or irrelevant to the claim.",
            "Low consistency. Reasoning has minor inconsistencies or lacks a clear logical flow.",
            "Moderate consistency. Reasoning is mostly consistent with some minor weaknesses or lack of clarity.",
            "High consistency. Reasoning is clear, logical, and avoids major fallacies.",
            "Excellent consistency. Reasoning is flawless, well-structured, and addresses potential counter-arguments.",
        ],
    ),
    "SoE": (
        "Strength of Evidence",
        "the robustness and sufficiency of the basis for the arguments in the fact-checking document: whether "
        "there is sufficient evidence for the points made, and the quality and quantity of that evidence.",
        [
            "Analyze the news claim and determine the critical pieces of evidence required to support or refute it.",
            "Evaluate whether the arguments are based on strong, credible and relevant evidence.",
            "Verify whether there is enough evidence to substantiate the points made, from multiple sources if necessary.",
            "Assess whether the sources are reliable, up to date and relevant to the claim.",
            "Check whether the evidence is directly related to the claim and effectively supports the key points.",
            "Focus on the robustness and sufficiency of the evidence, not the complexity of the claim; do not "
            "penalize a detailed analysis whose evidence is strong.",
        ],
        [
            "Weak evidence. The arguments are based on insufficient, unreliable, or irrelevant evidence.",
            "Low strength. Some evidence, but not robust or sufficient to strongly support the arguments.",
            "Moderate strength. Some credible evidence, but it may lack sufficiency or full relevance.",
            "High strength. Strong, credible, and relevant evidence supports the arguments, with few weaknesses.",
            "Excellent strength. The arguments are well supported by robust, sufficient, and highly relevant "
            "evidence from reliable sources.",
        ],
    ),
    "COM": (
        "Comprehensiveness",
        "the completeness of the fact-checking document in addressing the news claim: whether it covers all "
        "relevant aspects of the claim, explores potential counter-arguments, and gives a well-rounded "
        "understanding of the issue.",
        [
            "Analyze the news claim and identify its main points, arguments and any ambiguities.",
            "Evaluate whether the document considers the broader context of the claim, such as historical "
            "background or current events.",
            "Look for parts that address opposing viewpoints or alternative explanations.",
            "Evaluate whether the reasoning behind the conclusion is well explained and supported by sufficient "
            "details and evidence.",
            "A complex claim requires more detail. Do not penalize the document for disagreeing with your own "
            "assessment of the claim if its analysis is comprehensive.",
        ],
        [
            "Not comprehensive. Misses key points of the claim, lacks context, and ignores counter-arguments.",
            "Low comprehensiveness. Addresses some aspects of the claim but lacks depth, context, or "
            "consideration of counter-arguments.",
            "Moderate comprehensiveness. Covers the main points of the claim with some context and may address "
            "some counter-arguments.",
            "High comprehensiveness. Thoroughly examines the claim, considers context, and presents arguments and "
            "counter-arguments with sufficient explanation.",
            "Excellent comprehensiveness. A complete and nuanced understanding of the claim, analyzing all "
            "relevant aspects in detail and exploring alternative viewpoints.",
        ],
    ),
    "CUR": (
        "Currency",
        "the extent to which the fact-checking document incorporates the latest information and data relevant "
        "to the news claim: whether it is up to date and considers recent developments.",
        [
            "Analyze the news claim and identify the most recent developments and data relevant to it.",
            "Evaluate whether the document includes the latest information and data relevant to the claim.",
            "Assess whether the evidence used is timely and reflects the current state of the topic, avoiding "
            "outdated sources.",
            "Check whether the document acknowledges recent changes or updates related to the claim.",
            "Focus on timeliness and relevance, not the complexity of the claim. Do not penalize the document for "
            "disagreeing with your own assessment of the claim.",
        ],
        [
            "Not current. Misses recent information, uses outdated sources, and ignores recent changes.",
            "Low currency. Some recent information, but relies heavily on outdated sources or ignores important "
            "recent developments.",
            "Moderate currency. Relevant recent information with generally current sources, but may miss some "
            "recent changes.",
            "High currency. Incorporates the latest information, uses current sources, and acknowledges recent "
            "changes with few inconsistencies.",
            "Excellent currency. Thoroughly incorporates the latest information and data, uses highly current "
            "sources, and fully acknowledges recent developments.",
        ],
    ),
    "CON": (
        "Conciseness",
        "the brevity and clarity of the fact-checking document: whether it avoids unnecessary complexity and "
        "redundancy while still conveying all necessary information, clear and to the point.",
        [
            "Analyze the news claim and identify its main points and arguments.",
            "Evaluate whether the document presents its analysis without unnecessary complexity or jargon.",
            "Verify whether it avoids repeating information and presents its arguments efficiently.",
            "Assess whether it is easy to understand, with clear and direct explanations focused on essential points.",
            "Check whether the main points and conclusion are clearly articulated and well organized.",
            "Focus on simplicity and clarity rather than depth; do not penalize detailed explanations that are "
            "necessary and clearly presented.",
        ],
        [
            "Not concise. Overly complex, redundant, and difficult to understand.",
            "Low conciseness. Some unnecessary complexity and redundancy, with parts that are hard to follow.",
            "Moderate conciseness. Generally clear but may include some unnecessary complexity or redundancy.",
            "High conciseness. Straightforward, avoids redundancy, and easy to understand with few issues.",
            "Excellent conciseness. Very clear, simple, free of unnecessary complexity and redundancy, and to "
            "the point.",
        ],
    ),
    "FAI": (
        "Faithfulness",
        "the factual alignment between the fact-checking document and the evidence: whether it accurately "
        "reflects the evidence and represents the facts honestly, without distortion or misrepresentation.",
        [
            "Analyze the news claim and identify its main points and arguments.",
            "Evaluate whether the document represents the claim accurately, without distortion, and aligns with "
            "the evidence.",
            "Verify whether the sources it relies on are credible, correctly cited and relevant.",
            "Assess whether the evidence is interpreted correctly and presented fairly, without cherry-picking, "
            "discrepancies, contradictions or misrepresentation of the facts.",
            "Focus on accuracy and reliability, not the complexity of the claim. Do not penalize the document for "
            "disagreeing with your own assessment of the claim.",
        ],
        [
            "Not faithful. Misrepresents the claim, uses unreliable sources, and misinterprets evidence.",
            "Low faithfulness. Some accurate points, but includes misrepresentations, unreliable sources, or "
            "incorrect evidence interpretation.",
            "Moderate faithfulness. Represents the main points accurately with generally reliable sources, but "
            "may have minor issues with evidence interpretation.",
            "High faithfulness. Represents the claim accurately, uses reliable sources, and interprets evidence "
            "correctly with few inconsistencies.",
            "Excellent faithfulness. Faithfully represents the claim, uses highly reliable sources, and "
            "interprets evidence correctly and consistently.",
        ],
    ),
    "FH": (
        "Fact Hallucination",
        "the presence of information in the fact-checking document that is not supported by evidence or is "
        "fabricated: incorrect or misleading information that cannot be verified by reliable sources. A higher "
        "score means less hallucination.",
        [
            "Identify the main points and arguments in the fact-checking document.",
            "Evaluate whether it includes statements that lack supporting evidence.",
            "Verify the factual correctness and verifiability of its information, looking for false or "
            "fabricated details.",
            "Assess the reliability and credibility of the sources it relies on.",
            "Check whether it aligns with established facts and widely accepted knowledge.",
            "Focus on unsupported or fabricated information, not depth. Do not penalize minor mistakes if the "
            "overall information is accurate and supported by evidence.",
        ],
        [
            "High hallucination. Numerous unsupported claims and fabricated information.",
            "Significant hallucination. Some unsupported or incorrect claims, with several factual inaccuracies.",
            "Moderate hallucination. Generally accurate but a few unsupported or incorrect claims.",
            "Low hallucination. Mostly accurate with minor issues; most claims are well supported by evidence.",
            "No hallucination. Completely accurate, with all claims well supported by reliable evidence.",
        ],
    ),
}


class ServerJudge(DeepEvalBaseLLM):
    def __init__(self, url):
        self.url = url
        props = _call(url, "/props")
        self.name = str(props.get("model_alias") or props.get("model_path") or url)
        self.model = url

    def load_model(self):
        return self.url

    def get_model_name(self):
        return self.name

    def supports_log_probs(self):
        return True

    def _chat(self, prompt, schema, top_logprobs=0):
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
            **GREEDY,
        }
        if schema is not None:
            payload["json_schema"] = schema
        if top_logprobs:
            payload.update(logprobs=True, top_logprobs=top_logprobs)
        return _call(self.url, "/v1/chat/completions", payload)

    def generate(self, prompt, schema=None):
        content = self._chat(prompt, schema.model_json_schema() if schema else None)["choices"][0]["message"]["content"]
        return schema.model_validate_json(content) if schema else content

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def generate_raw_response(self, prompt, top_logprobs=TOP_LOGPROBS, **kwargs):
        data = self._chat(prompt, SCORE_SCHEMA, top_logprobs)
        tokens = (data["choices"][0].get("logprobs") or {}).get("content")
        if not tokens:
            raise StopRun("llama-server returned no logprobs, which G-Eval needs to weight its scores")
        for token in tokens:
            for entry in (token, *(token.get("top_logprobs") or [])):
                entry["token"] = entry["token"].strip()
        return ChatCompletion.model_validate(data), None

    async def a_generate_raw_response(self, prompt, top_logprobs=TOP_LOGPROBS, **kwargs):
        return self.generate_raw_response(prompt, top_logprobs, **kwargs)


def build_metrics(judge):
    params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT]
    return {
        key: GEval(
            name=name,
            evaluation_steps=[ROLES + " " + name + " is " + definition, *steps],
            evaluation_params=params + ([SingleTurnParams.EXPECTED_OUTPUT] if key == "R-O" else []),
            rubric=[Rubric(score_range=(score, score), expected_outcome=text) for score, text in enumerate(rubric, 1)],
            model=judge,
            top_logprobs=TOP_LOGPROBS,
            async_mode=False,
        )
        for key, (name, definition, steps, rubric) in METRICS.items()
    }


def _evidence(result):
    cited = {c["evidence_id"] for c in result.get("citations") or []}
    context, total = [], 0
    for item in sorted(result.get("evidence") or [], key=lambda e: e["id"] not in cited):
        text = "[" + item["type"] + "] " + str(item.get("source")) + "\n" + (item.get("observation") or "")[:EVIDENCE_ITEM_CHARS]
        if total + len(text) > EVIDENCE_CHARS:
            break
        context.append(text)
        total += len(text)
    return context


def build_case(record, result):
    video = record.get("video_information") or {}
    claim = ["Claim: " + record["claim"]]
    for label, value in (
        ("Video date", normalize_date(video.get("video_date"))),
        ("Platform", video.get("platform")),
        ("Video headline", video.get("video_headline")),
        ("Video transcript", (video.get("video_transcript") or "")[:TRANSCRIPT_CHARS]),
    ):
        if value:
            claim.append(label + ": " + str(value))
    verdict = str(result.get("verdict")) + (" (" + result["fine_label"] + ")" if result.get("fine_label") else "")
    document = ["Verdict: " + verdict, "Explanation: " + (result.get("explanation") or "")]
    document += [p.capitalize() + ": " + text for p, text in (result.get("pillar_explanations") or {}).items()]
    summary = record.get("summary_rationales") or {}
    reasons = [summary.get("synthesized_rationale"), *(summary.get("detailed_reasons") or {}).values()]
    return LLMTestCase(
        input="\n".join(claim),
        actual_output="\n".join(document),
        expected_output="\n".join(r for r in reasons if r),
        retrieval_context=_evidence(result),
    )


def score_run(run_dir, dataset, judge, metrics, limit=None):
    results = load_results(run_dir)
    claim_ids = [c for c in list_test_ids(dataset) if c in results]
    done = [c for c in claim_ids if results[c].get("status") in COMPLETED_STATUSES][:limit]
    scores, failed = {}, []
    for index, claim_id in enumerate(done, 1):
        path = run_dir / "geval" / (claim_id + ".json")
        saved = read_json(path) if path.is_file() else None
        if saved and saved["judge"] == judge.name:
            scores[claim_id] = saved["scores"]
            continue
        case = build_case(_read(dataset / (claim_id + ".json")), results[claim_id])
        row = {}
        try:
            for key, metric in metrics.items():
                metric.measure(case, _show_indicator=False)
                low, high = metric.score_range
                row[key] = {"score": round(low + metric.score * (high - low), 4), "reason": metric.reason}
        except StopRun:
            raise
        except Exception as error:
            failed.append(claim_id)
            print("[%d/%d] %s failed: %s" % (index, len(done), claim_id, str(error)[:300]), flush=True)
            continue
        write_json(path, {"claim_id": claim_id, "judge": judge.name, "scores": row})
        scores[claim_id] = row
        print("[%d/%d] %s: %s" % (
            index, len(done), claim_id, " ".join(k + "=" + str(v["score"]) for k, v in row.items())
        ), flush=True)
    values = {key: [row[key]["score"] for row in scores.values()] for key in METRICS}
    return {
        "run": str(run_dir),
        "judge": judge.name,
        "records": len(scores),
        "not_completed": len(claim_ids) - len([c for c in claim_ids if results[c].get("status") in COMPLETED_STATUSES]),
        "failed": failed,
        "mean": {key: round(sum(v) / len(v), 4) if v else None for key, v in values.items()},
        "non_integer_scores": {key: sum(x != int(x) for x in v) for key, v in values.items()},
        "3mfact_m_m": PAPER_3MFACT,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score verifier explanations with deepeval G-Eval (3MFact's eight metrics, 1-5) "
        "and a llama-server judge at ETRUE_LLM_URL"
    )
    parser.add_argument("runs", nargs="+", type=Path, help="Run output directories (with results/)")
    parser.add_argument("--dataset", type=Path, default=Path("data/TRUE_Dataset/test"))
    parser.add_argument("--limit", type=int, help="Score only the first N completed records")
    args = parser.parse_args(argv)
    url = server_url()
    if url is None:
        raise StopRun("Set ETRUE_LLM_URL to the judge's llama-server URL")
    judge = ServerJudge(url)
    metrics = build_metrics(judge)
    for run_dir in args.runs:
        summary = score_run(run_dir, args.dataset, judge, metrics, args.limit)
        write_json(run_dir / "geval.json", summary)
        print("\nG-Eval 1-5 on %d records of %s, judge %s (%d failed, %d not completed)" % (
            summary["records"], run_dir, judge.name, len(summary["failed"]), summary["not_completed"],
        ))
        print("%-5s %7s %12s %12s" % ("", "run", "3MFact(M+M)", "non-integer"))
        for key in METRICS:
            print("%-5s %7s %12s %12d" % (
                key, summary["mean"][key], PAPER_3MFACT[key], summary["non_integer_scores"][key]
            ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
