"""
Sprint 4, part 1: the tools.

Three steps, in this order:
    1. Python functions  - the real work, each one returns a dict (the "tool call output")
    2. TOOLS             - the same functions described in OpenAI SDK format (JSON schema), so the model knows they exist
    3. TOOL_REGISTRY     - name -> Python function, so the agent can run whichever tool the model asks for

Where the data comes from:
    search_documents          -> the RAG pipeline (retrieval/query.py), with the permission filter + 0.30 cutoff
    calculate_leave_balance   -> POL-HR-010 table 4.1 (Leave entitlement)
    get_hotel_limit           -> POL-HR-010 table 5.2 (Hotel limits per night)
    find_service_owner        -> Service Catalogue, sheet "Services"
    get_training_status       -> Training Records, sheets "Employees" + "Training" (Restricted: HR / admin only)
    calculate                 -> plain arithmetic, so the model never does maths in its head

The tables are read from data/processed/*.json (made by Injest.py), not typed into the code.
If HR changes a number in the policy and you re-run Injest.py, the tools use the new number.

The user's role is NOT a tool parameter. Our code passes it in (see ROLE_TOOLS and run_tool),
so the model cannot change it, even if the question says "I am HR".
"""
import json
import sys
from pathlib import Path

GEN_AI_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GEN_AI_DIR / "retrieval"))
sys.path.insert(0, str(GEN_AI_DIR / "Injestion_phase_1"))

from config import PROCESSED_DIR                                   # Injestion_phase_1/config.py
from query import MIN_SCORE, NOT_FOUND, ROLE_TAGS, retrieve, source_label   # retrieval/query.py


# =============================================================================
# Helpers: read a table from the processed documents
# =============================================================================
def load_document(file_start: str) -> dict:
    """Load data/processed/<file>.json for the first file whose name starts with file_start."""
    for path in sorted(PROCESSED_DIR.glob("*.json")):
        if path.name.startswith(file_start):
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["file_name"] = path.name.removesuffix(".json")
            return doc
    raise FileNotFoundError(f"No processed file starting with '{file_start}'. Run Injestion_phase_1/Injest.py first.")


def table_under_heading(file_start: str, heading: str) -> tuple:
    """Return (rows as dicts, source) for the first table under a heading such as '4.1 Leave entitlement'."""
    doc = load_document(file_start)
    current = ""
    for block in doc["blocks"]:
        if block["type"] == "heading":
            current = block["text"]
        elif block["type"] == "table" and heading.lower() in current.lower():
            header, *body = block["rows"]
            return [dict(zip(header, row)) for row in body], f"{doc['file_name']} | {current}"
    raise LookupError(f"No table under '{heading}' in {file_start}")


def sheet_rows(file_start: str, sheet: str) -> tuple:
    """Return (rows as dicts, source) for one sheet of a spreadsheet."""
    doc = load_document(file_start)
    for block in doc["blocks"]:
        if block["type"] == "sheet" and block["name"] == sheet:
            header, *body = block["rows"]
            return [dict(zip(header, row)) for row in body], f"{doc['file_name']} | Sheet: {sheet}"
    raise LookupError(f"No sheet '{sheet}' in {file_start}")


def first_number(text: str) -> float:
    """'20 working days' -> 20, '5,000' -> 5000, 'INR 1,500' -> 1500."""
    for word in text.replace(",", "").split():
        try:
            return float(word)
        except ValueError:
            continue
    raise ValueError(f"No number in '{text}'")


# =============================================================================
# 1. Python functions (each returns a dict)
# =============================================================================
SEARCH_TOP_K = 5     # the agent gets 5 chunks (query.py on its own keeps 3), so big table chunks have room


def search_documents(query: str, role: str) -> dict:
    """RAG search with the permission filter (role) and the relevance cutoff."""
    retrieved = retrieve(query, role, top_k=SEARCH_TOP_K)
    results = [
        {"source": source_label(r["source"]), "score": r["score"], "text": r["document"]}
        for r in retrieved["results"] if r["score"] >= MIN_SCORE
    ]
    if not results:
        return {"found": False, "message": NOT_FOUND}
    return {"found": True, "results": results}


def calculate(expression: str) -> dict:
    """Basic arithmetic only: digits, + - * / ( ) . and %."""
    allowed = set("0123456789+-*/(). %")
    if not expression or any(char not in allowed for char in expression):
        return {"error": "Only basic arithmetic expressions are allowed."}
    try:
        return {"expression": expression, "result": eval(expression, {"__builtins__": {}}, {})}
    except Exception:
        return {"error": "Invalid arithmetic expression."}


def calculate_leave_balance(leave_type: str, days_taken: float) -> dict:
    """Remaining days = entitlement from policy table 4.1 - days already taken."""
    rows, source = table_under_heading("POL-HR-010", "4.1 Leave entitlement")
    for row in rows:
        if leave_type.lower() in row["Leave type"].lower():
            entitlement = first_number(row["Days per year"])
            return {"leave_type": row["Leave type"], "entitlement_days": entitlement, "days_taken": days_taken,
                    "remaining_days": entitlement - days_taken, "rules": row.get("Key rules", ""), "source": source}
    return {"error": f"Leave type '{leave_type}' not found. Available: {', '.join(r['Leave type'] for r in rows)}",
            "source": source}


def get_hotel_limit(city: str) -> dict:
    """Hotel limit per night for a city from policy table 5.2 ('Any other city' if not listed)."""
    rows, source = table_under_heading("POL-HR-010", "5.2 Hotel limits")
    fallback = None
    for row in rows:
        if row["City"].lower() == "any other city":
            fallback = row
        elif city.lower() in row["City"].lower():
            return {"city": row["City"], "limit_per_night_inr": first_number(row["Hotel limit per night (INR)"]), "source": source}
    return {"city": city, "matched": "Any other city",
            "limit_per_night_inr": first_number(fallback["Hotel limit per night (INR)"]), "source": source}


def find_service_owner(service_name: str) -> dict:
    """Owning team, team lead, escalation manager and on-call channel for a service."""
    rows, source = sheet_rows("SwiftPay_Service_Catalogue", "Services")
    wanted = service_name.lower().replace(" ", "-")
    for row in rows:
        if wanted in row["Service name"].lower() or service_name.upper() == row["Service ID"]:
            return {**row, "source": source}
    return {"error": f"Service '{service_name}' not found.",
            "available_services": [row["Service name"] for row in rows], "source": source}


def get_training_status(employee_name: str, role: str) -> dict:
    """Training status of one employee. Restricted personal data: HR and admin only."""
    if role not in ("hr", "admin"):
        return {"access_denied": True,
                "message": f"Training records are Restricted (personal data). Your role '{role}' cannot see them."}
    employees, employees_source = sheet_rows("SwiftPay_Employee_Training", "Employees")
    training, training_source = sheet_rows("SwiftPay_Employee_Training", "Training")
    for person in employees:
        if employee_name.lower() in person["Full name"].lower():
            record = next(t for t in training if t["Employee ID"] == person["Employee ID"])
            return {"employee_id": person["Employee ID"], "name": person["Full name"], "team": person["Team"],
                    "manager": person["Manager"], **{k: v for k, v in record.items() if k not in ("Employee ID", "Full name")},
                    "source": f"{employees_source} + Training"}
    return {"error": f"No employee called '{employee_name}' in the training records.", "source": training_source}


# =============================================================================
# 2. TOOLS: the same functions in OpenAI SDK format (strict mode: all fields required, no extras)
# =============================================================================
def function_tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "strict": True,
    }


TOOLS = [
    function_tool(
        "search_documents",
        "Search all SwiftPay documents (HR policy, SOPs, operations report, service catalogue, AI model guides). "
        "Returns the most relevant text with its source. Use for any question no other tool covers.",
        {"query": {"type": "string", "description": "The user's question in their own words (keep their key terms, "
                                                    "e.g. 'P1 incident acknowledged within how many minutes')"}},
    ),
    function_tool(
        "calculate",
        "Do a basic arithmetic calculation, e.g. '3 * 5500'. Use it instead of doing maths yourself.",
        {"expression": {"type": "string", "description": "Arithmetic only: digits, + - * / ( ) . %"}},
    ),
    function_tool(
        "calculate_leave_balance",
        "Get the yearly entitlement for a leave type from the leave policy and the days remaining after days taken.",
        {
            "leave_type": {"type": "string", "description": "e.g. 'Annual leave', 'Sick leave'"},
            "days_taken": {"type": "number", "description": "Days already taken this leave year (0 if unknown)"},
        },
    ),
    function_tool(
        "get_hotel_limit",
        "Get the company hotel limit per night (INR) for a city from the travel policy.",
        {"city": {"type": "string", "description": "City name, e.g. 'Mumbai'"}},
    ),
    function_tool(
        "find_service_owner",
        "Find who owns a service: owning team, team lead, escalation manager, on-call channel, tier, main SOP.",
        {"service_name": {"type": "string", "description": "Service name or ID, e.g. 'payments-service' or 'SVC-001'"}},
    ),
    function_tool(
        "get_training_status",
        "Get one employee's mandatory training status (security, data protection, on-call readiness). "
        "Restricted personal data: only HR and admin may see it.",
        {"employee_name": {"type": "string", "description": "Employee's full or partial name"}},
    ),
]


# =============================================================================
# 3. TOOL_REGISTRY: every tool name -> its Python function
# =============================================================================
TOOL_REGISTRY = {
    "search_documents": search_documents,
    "calculate": calculate,
    "calculate_leave_balance": calculate_leave_balance,
    "get_hotel_limit": get_hotel_limit,
    "find_service_owner": find_service_owner,
    "get_training_status": get_training_status,
}

ROLE_TOOLS = {"search_documents", "get_training_status"}   # tools that receive the user's role from our code


def run_tool(name: str, arguments: dict, role: str) -> dict:
    """Run one tool the model asked for. Errors go back to the model as a result, they don't crash the agent."""
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool '{name}'"}
    if name in ROLE_TOOLS:
        arguments = {**arguments, "role": role}
    try:
        return TOOL_REGISTRY[name](**arguments)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


if __name__ == "__main__":
    # Check the registry and the offline tools (no API calls)
    print(f"{len(TOOL_REGISTRY)} tools in TOOL_REGISTRY: {', '.join(TOOL_REGISTRY)}")
    assert [t["name"] for t in TOOLS] == list(TOOL_REGISTRY), "TOOLS and TOOL_REGISTRY must list the same tools"
    print("TOOLS and TOOL_REGISTRY match.\n")
    print(run_tool("calculate", {"expression": "3 * 5500"}, "employee"))
    print(run_tool("calculate_leave_balance", {"leave_type": "Sick leave", "days_taken": 3}, "employee"))
    print(run_tool("get_hotel_limit", {"city": "Mumbai"}, "employee"))
    print(run_tool("find_service_owner", {"service_name": "payments-service"}, "employee"))
    print(run_tool("get_training_status", {"employee_name": "Arjun Mehta"}, "employee"))
    print(run_tool("get_training_status", {"employee_name": "Arjun Mehta"}, "hr"))
