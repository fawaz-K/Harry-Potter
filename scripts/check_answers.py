"""Ask the running web app hard questions. Uses provider quota; needs the server on 8791.

A question passes when the answer contains its expected word. An expected word of null means
the books don't say, so the app must abstain.
"""

import json
import sys
import uuid
from urllib.request import Request, urlopen

QUESTIONS = [
    ("Who killed the last Horcrux?", "Neville"),
    ("Who killed Nagini?", "Neville"),
    ("Who destroyed the locket Horcrux?", "Ron"),
    ("Who destroyed the cup Horcrux?", "Hermione"),
    ("Which spell did Harry use to defeat Voldemort?", "Expelliarmus"),
    ("Who is the Half-Blood Prince?", "Snape"),
    ("Who killed Dobby?", "Bellatrix"),
    ("Who betrayed Harry's parents?", "Pettigrew"),
    ("Who is Sirius Black?", "godfather"),
    ("Who destroyed the ring Horcrux?", "Dumbledore"),
    ("Who destroyed the diary Horcrux?", "Harry"),
    ("What destroyed the diadem Horcrux?", "fire"),
    ("What killed Moaning Myrtle?", "basilisk"),
    ("Who was hiding as Ron's pet rat?", "Pettigrew"),
    ("What is Hermione's telephone number?", None),
    ("What job does Harry's son Albus get after he leaves Hogwarts?", None),
]


def ask(question):
    body = dict(conversation_id=str(uuid.uuid4()), question=question, provider=sys.argv[1])
    request = Request(
        "http://127.0.0.1:8791/api/chat",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    with urlopen(request, timeout=300) as reply:
        for line in reply:
            if line.startswith(b"data:") and (b'"pipeline_completed"' in line or b'"pipeline_failed"' in line):
                return json.loads(line[5:])["metadata"]["result"]
    raise RuntimeError("No result")


if __name__ == "__main__":
    sys.argv += ["groq"][len(sys.argv) - 1 :]
    passed = 0
    for question, expected in QUESTIONS:
        result = ask(question)
        answer = result["answer"]
        if result.get("failure"):
            ok = False
        elif expected is None:
            ok = bool(result.get("insufficient_evidence"))
        else:
            ok = not result.get("insufficient_evidence") and expected.casefold() in answer.casefold()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {question} | {answer[:160]}", flush=True)
    print(f"{passed}/{len(QUESTIONS)} passed")
