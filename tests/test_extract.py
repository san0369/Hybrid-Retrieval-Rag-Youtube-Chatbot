import json
import ast
import re

def extract_answer(answer):
    """Extract readable text from string, dict, or Gemini content blocks."""
    if not answer:
        return ""

    if isinstance(answer, list):
        text_parts = []
        for item in answer:
            if isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    text_parts.append(extract_answer(item["text"]))
                elif "text" in item:
                    text_parts.append(extract_answer(item["text"]))
                elif "content" in item:
                    text_parts.append(extract_answer(item["content"]))
                else:
                    text_parts.append(extract_answer(item))
            elif isinstance(item, str):
                text_parts.append(extract_answer(item))
            else:
                text_parts.append(str(item))
        return "\n\n".join(part for part in text_parts if part)

    if isinstance(answer, dict):
        for key in ("answer", "content", "response", "text"):
            if key in answer:
                return extract_answer(answer[key])
        return "\n\n".join(extract_answer(v) for v in answer.values() if v)

    if isinstance(answer, str):
        answer_str = answer.strip()

        # Handle JSON strings
        try:
            parsed = json.loads(answer_str)
            if isinstance(parsed, (dict, list)):
                return extract_answer(parsed)
        except (json.JSONDecodeError, TypeError):
            pass

        # Handle Python repr strings like "[{'type': 'text', 'text': '...'}]"
        if (answer_str.startswith("[") and answer_str.endswith("]")) or (
            answer_str.startswith("{") and answer_str.endswith("}")
        ):
            try:
                parsed = ast.literal_eval(answer_str)
                if isinstance(parsed, (dict, list)):
                    return extract_answer(parsed)
            except (ValueError, SyntaxError):
                pass

            # Fallback regex extraction if ast.literal_eval fails due to unescaped quotes
            matches = re.findall(
                r"['\"]text['\"]\s*:\s*['\"](.*?)['\"](?:\s*,\s*|\s*\}|\s*$)",
                answer_str,
                flags=re.DOTALL,
            )
            if matches:
                return "\n\n".join(
                    m.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'").strip()
                    for m in matches
                    if m.strip()
                )

        return answer_str

    return str(answer)

def test_extract_answer():
    # 1. Plain text
    assert extract_answer("Hello world") == "Hello world"

    # 2. List of dicts (Gemini/LangChain style)
    raw_list = [{"type": "text", "text": "This is an answer."}]
    assert extract_answer(raw_list) == "This is an answer."

    # 3. Stringified list (what rag.py was producing with str(response.content))
    str_list = str(raw_list)
    assert extract_answer(str_list) == "This is an answer."

    # 4. JSON string
    json_str = json.dumps(raw_list)
    assert extract_answer(json_str) == "This is an answer."

    # 5. Dict with answer key
    d = {"answer": [{"type": "text", "text": "Deep answer"}]}
    assert extract_answer(d) == "Deep answer"

    # 6. Multiple text blocks
    multi = [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]
    assert extract_answer(multi) == "Part 1\n\nPart 2"
    assert extract_answer(str(multi)) == "Part 1\n\nPart 2"

    # Test _extract_text from app.rag
    from app.rag import _extract_text
    assert _extract_text(raw_list) == "This is an answer."
    assert _extract_text(str_list) == "This is an answer."
    assert _extract_text(multi) == "Part 1\n\nPart 2"

if __name__ == "__main__":
    test_extract_answer()
    print("SUCCESS: All extract_answer assertions passed!")

