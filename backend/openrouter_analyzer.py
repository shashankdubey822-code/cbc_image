"""
openrouter_analyzer.py — OpenRouter Free AI model integration for RAIL-SENSE
Sends local CV/CNN parameters to the selected free LLM and receives a
structured railway-engineering diagnostic report.
"""

import os
import json
import base64
import requests
from io import BytesIO
from PIL import Image

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")
APP_SITE_URL        = os.getenv("APP_SITE_URL", "http://localhost:8000")
APP_TITLE           = os.getenv("APP_TITLE", "RAIL-SENSE")

# Free models available on OpenRouter
FREE_MODELS = {
    "fastest":  "liquid/lfm-2.5-1.2b-instruct:free",
    "balanced": "openai/gpt-oss-20b:free",
    "standard": "nvidia/nemotron-nano-9b-v2:free",
    "vision":   "nvidia/nemotron-nano-12b-v2-vl:free",   # vision capable
}

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "openai/gpt-oss-20b:free")


def _build_text_prompt(cnn_result: dict, coach_meta: dict) -> str:
    """Build a structured expert prompt for text-only LLMs."""
    status = cnn_result.get("status", "UNKNOWN")
    defect_score = cnn_result.get("defect_score", 0)
    confidence = cnn_result.get("confidence", 0)
    rust = cnn_result.get("rust_level", 0)
    edge = cnn_result.get("edge_density", 0)
    alignment = cnn_result.get("alignment_ok", True)
    bbox = cnn_result.get("bbox")

    coach_info = f"""
- Coach Number: {coach_meta.get('coach_number', 'N/A')}
- Coach Type: {coach_meta.get('coach_type', 'LHB')}
- Depot: {coach_meta.get('depot', 'N/A')}
- Railway Zone: {coach_meta.get('zone', 'N/A')}
- Inspector: {coach_meta.get('inspector_name', 'N/A')}
""".strip()

    bbox_info = f"Defect region detected at coordinates: xmin={bbox['xmin']}, ymin={bbox['ymin']}, xmax={bbox['xmax']}, ymax={bbox['ymax']}" if bbox else "No specific defect region localized."

    return f"""You are a Senior Mechanical Inspector at Indian Railways (RDSO certified) specializing in CBC (Center Buffer Coupler) H-type Tightlock Couplers used in LHB coaches.

COACH INFORMATION:
{coach_info}

AI VISION ANALYSIS RESULTS:
- CNN Classification: {status}
- Defect Probability: {defect_score:.1f}%
- Model Confidence: {confidence:.1f}%
- Rust/Corrosion Level: {rust:.1f}%
- Surface Edge Anomaly Density: {edge:.1f}%
- Coupler Alignment: {"NORMAL" if alignment else "DEVIATION DETECTED"}
- Bounding Box: {bbox_info}

Based on the above computer vision analysis of the CBC coupler image, provide a professional inspection report in the following JSON format ONLY (no extra text):

{{
  "knuckle_lock": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "coupler_alignment": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "structural_integrity": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "pin_assembly": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "corrosion_wear": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "overall_diagnosis": "One paragraph summary from a railway engineering perspective",
  "risk_assessment": "LOW/MEDIUM/HIGH/CRITICAL",
  "immediate_action": "Specific maintenance instruction for the loco pilot / maintenance crew",
  "final_decision": "FIT FOR RUN / MONITOR CLOSELY / UNFIT - SEND TO WORKSHOP",
  "workshop_code": "NONE / PERIODIC / URGENT / EMERGENCY"
}}"""


def _build_vision_prompt(pil_img: Image.Image, coach_meta: dict) -> list:
    """Build a multimodal message list for vision-capable LLMs."""
    buf = BytesIO()
    pil_img_resized = pil_img.resize((512, 512), Image.LANCZOS)
    pil_img_resized.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    coach_info = f"Coach: {coach_meta.get('coach_number','N/A')}, Type: {coach_meta.get('coach_type','LHB')}, Zone: {coach_meta.get('zone','N/A')}"

    text_prompt = f"""You are a Senior Mechanical Inspector at Indian Railways (RDSO certified).
Inspect the CBC (Center Buffer Coupler) H-type Tightlock Coupler image for LHB coach ({coach_info}).

Check ALL of these:
1. Knuckle lock position (locked down = OK, raised = CRITICAL)
2. Coupler body alignment (straight = OK, sagging/tilted = WARNING)
3. Structural cracks on knuckle, body, welds
4. Pin and lock lift assembly presence and condition
5. Rust, corrosion, and surface wear

If you detect a defect, provide the bounding box location as normalized coordinates (0-1000 scale):
"bbox": {{"ymin": int, "xmin": int, "ymax": int, "xmax": int}}

Respond in JSON ONLY:
{{
  "knuckle_lock": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "coupler_alignment": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "structural_integrity": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "pin_assembly": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "corrosion_wear": {{"status": "OK/WARNING/CRITICAL", "detail": "..."}},
  "overall_diagnosis": "...",
  "risk_assessment": "LOW/MEDIUM/HIGH/CRITICAL",
  "immediate_action": "...",
  "final_decision": "FIT FOR RUN / MONITOR CLOSELY / UNFIT - SEND TO WORKSHOP",
  "workshop_code": "NONE / PERIODIC / URGENT / EMERGENCY",
  "bbox": null
}}"""

    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": text_prompt},
            ],
        }
    ]


def _call_openrouter(messages: list, model: str) -> str:
    headers = {
        "Authorization":  f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer":   APP_SITE_URL,
        "X-Title":        APP_TITLE,
        "Content-Type":   "application/json",
    }
    payload = {
        "model":    model,
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 0.3,
    }
    resp = requests.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _parse_json_response(raw: str) -> dict:
    """Extract JSON from LLM response (handles markdown code fences)."""
    raw = raw.strip()
    if "```" in raw:
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        raw   = raw[start:end]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: return a safe default
        return {
            "knuckle_lock":       {"status": "UNKNOWN", "detail": "Parse error"},
            "coupler_alignment":  {"status": "UNKNOWN", "detail": "Parse error"},
            "structural_integrity": {"status": "UNKNOWN", "detail": "Parse error"},
            "pin_assembly":       {"status": "UNKNOWN", "detail": "Parse error"},
            "corrosion_wear":     {"status": "UNKNOWN", "detail": "Parse error"},
            "overall_diagnosis":  raw[:500],
            "risk_assessment":    "UNKNOWN",
            "immediate_action":   "Manual inspection required",
            "final_decision":     "MONITOR CLOSELY",
            "workshop_code":      "PERIODIC",
            "bbox":               None,
        }


def analyze(
    cnn_result: dict,
    coach_meta: dict,
    model_key: str = "balanced",
    pil_img: Image.Image = None,
) -> dict:
    """
    Main analysis function.
    - model_key: one of 'fastest', 'balanced', 'standard', 'vision'
    - pil_img: required only when model_key == 'vision'
    Returns merged result dict with AI checklist and decision.
    """
    if not OPENROUTER_API_KEY:
        return {"error": "OpenRouter API key not configured"}

    model = FREE_MODELS.get(model_key, DEFAULT_MODEL)
    is_vision = model_key == "vision" and pil_img is not None

    try:
        if is_vision:
            messages = _build_vision_prompt(pil_img, coach_meta)
        else:
            prompt_text = _build_text_prompt(cnn_result, coach_meta)
            messages = [{"role": "user", "content": prompt_text}]

        raw_response = _call_openrouter(messages, model)
        parsed = _parse_json_response(raw_response)

        # If vision model returned a bbox, normalize it to pixel coords
        ai_bbox = None
        if is_vision and parsed.get("bbox") and pil_img:
            b = parsed["bbox"]
            w, h = pil_img.size
            ai_bbox = {
                "xmin": int(b.get("xmin", 0) / 1000 * w),
                "ymin": int(b.get("ymin", 0) / 1000 * h),
                "xmax": int(b.get("xmax", 1000) / 1000 * w),
                "ymax": int(b.get("ymax", 1000) / 1000 * h),
            }

        # Map final_decision to status code
        decision = parsed.get("final_decision", "")
        if "UNFIT" in decision:
            ai_status = "UNFIT"
        elif "MONITOR" in decision:
            ai_status = "MONITOR"
        else:
            ai_status = "FIT"

        return {
            "ai_model":    model,
            "ai_status":   ai_status,
            "ai_checklist": {
                "knuckle_lock":         parsed.get("knuckle_lock", {}),
                "coupler_alignment":    parsed.get("coupler_alignment", {}),
                "structural_integrity": parsed.get("structural_integrity", {}),
                "pin_assembly":         parsed.get("pin_assembly", {}),
                "corrosion_wear":       parsed.get("corrosion_wear", {}),
            },
            "ai_diagnosis":     parsed.get("overall_diagnosis", ""),
            "risk_assessment":  parsed.get("risk_assessment", "UNKNOWN"),
            "ai_action":        parsed.get("immediate_action", ""),
            "final_decision":   parsed.get("final_decision", ""),
            "workshop_code":    parsed.get("workshop_code", "NONE"),
            "ai_bbox":          ai_bbox,
        }

    except requests.exceptions.Timeout:
        return {"error": "OpenRouter request timed out. Using local result only."}
    except requests.exceptions.RequestException as e:
        return {"error": f"OpenRouter API error: {str(e)}"}
    except Exception as e:
        return {"error": f"Analysis failed: {str(e)}"}
